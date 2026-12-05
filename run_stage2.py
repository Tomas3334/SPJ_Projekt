"""Hybridné vyhľadávanie GND a experiment s lokálnym LLM nad rovnakými kandidátmi."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data import load_gnd, load_split
from evaluation import average_recall, evaluate
from fusion import DENSE_WEIGHTS, bootstrap, coverage, fuse, sample_by_group
from llm_rerank import OllamaReranker


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/llms4subjects/shared-task-datasets"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="frozen_config.json z vývojovej množiny")
    parser.add_argument("--llm-model", help="Lokálny Ollama model na ladenie na dev")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--shortlists", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--llm-per-group", type=int, help="Náhodná vzorka pre LLM z každej skupiny typ × jazyk")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.split == "test" and (args.config is None or args.llm_model):
        parser.error("Pre test zadajte --config z dev. Model preberá z konfigurácie.")
    if args.split == "dev" and args.config:
        parser.error("--config sa používa iba na teste.")
    if args.llm_per_group is not None and args.llm_per_group < 1:
        parser.error("--llm-per-group musí byť kladné.")
    if args.bootstrap < 1 or any(n < 5 or n > 50 for n in args.shortlists):
        parser.error("--bootstrap musí byť kladné a --shortlists v rozsahu 5 až 50.")
    return args


def load_baseline(records, directory, split, encoder, parameters):
    info = json.loads((directory / "run_info.json").read_text(encoding="utf-8"))
    expected_index = "train" if split == "dev" else "train+dev"
    if (
        info["split"] != split or info["encoder"] != encoder
        or info["collection"] != "tib-core-subjects" or info["method"] != "knn"
        or info["index"] != expected_index or info["n_queries"] != len(records)
        or info["best_params"] != parameters
        or (encoder == "dense" and info["model"] != "intfloat/multilingual-e5-base")
    ):
        raise ValueError(f"{directory} neobsahuje očakávaný úplný baseline pre {split}.")
    predictions = []
    for record in records:
        path = directory / "predictions" / record.rec_type / record.lang / f"{record.rec_id}.json"
        ranking = json.loads(path.read_text(encoding="utf-8"))["dcterms:subject"]
        if (
            not isinstance(ranking, list) or not 1 <= len(ranking) <= 50
            or any(not isinstance(code, str) or not code for code in ranking)
            or len(set(ranking)) != len(ranking)
        ):
            raise ValueError(f"Neplatný zoznam kandidátov v {path}.")
        predictions.append(ranking)
    return predictions


def metrics_row(name, tables):
    overall = tables["type_lang"].loc["Overall"]
    row = {"variant": name, "n": int(overall["n"]), "avgR": average_recall(tables["type_lang"])}
    for k in (5, 10, 20, 50):
        for metric in ("precision", "recall", "f1"):
            row[f"{metric}@{k}"] = overall[f"{metric}@{k}"]
    return row


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rank_hybrid(records, dense, lexical, config):
    return [
        fuse(d, l, config["language_weights"].get(record.lang, config["dense_weight"]))
        for record, d, l in zip(records, dense, lexical, strict=True)
    ]


def tune_fusion(records, dense, lexical, destination):
    rows = []
    for weight in DENSE_WEIGHTS:
        config = {"dense_weight": weight, "language_weights": {}}
        tables = evaluate(records, rank_hybrid(records, dense, lexical, config))
        rows.append({
            **metrics_row(f"rrf_{weight}", tables), "dense_weight": weight,
            **{f"avgR_{lang}": float(tables["type_lang"].loc[
                tables["type_lang"].index.str.endswith(f"/{lang}"),
                tables["type_lang"].columns.str.startswith("recall@"),
            ].to_numpy().mean()) for lang in ("de", "en")
               if any(r.lang == lang and r.subjects for r in records)},
        })
    best = max(rows, key=lambda row: row["avgR"])
    config = {"dense_weight": best["dense_weight"], "language_weights": {}}
    balanced = {**config, "language_weights": {
        lang: max(rows, key=lambda row: row[f"avgR_{lang}"])["dense_weight"]
        for lang in ("de", "en") if f"avgR_{lang}" in best
    }}
    tables = evaluate(records, rank_hybrid(records, dense, lexical, balanced))
    aware_metrics = metrics_row("rrf_by_language", tables)
    rows.append({**aware_metrics, **{f"dense_weight_{lang}": weight
                                   for lang, weight in balanced["language_weights"].items()}})
    pd.DataFrame(rows).to_csv(destination / "fusion_dev_grid.csv", index=False)
    return balanced if aware_metrics["avgR"] > best["avgR"] + 1e-12 else config


def save_variant(destination, name, records, predictions):
    root = destination / name
    root.mkdir(exist_ok=True)
    tables = evaluate(records, predictions)
    for level, table in tables.items():
        table.to_csv(root / f"metrics_{level}.csv")
    for record, ranking in zip(records, predictions, strict=True):
        target = root / "predictions" / record.rec_type / record.lang / f"{record.rec_id}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, {"dcterms:subject": ranking})
    return metrics_row(name, tables)


def run_llm(args, config, records, dense, lexical, hybrid):
    llm_dir = args.out_dir / "llm_comparison"
    llm_dir.mkdir()
    sample = sample_by_group(records, args.llm_per_group, config["seed"])
    selected = {(r.rec_type, r.lang, r.rec_id) for r in sample}
    keep = [i for i, r in enumerate(records) if (r.rec_type, r.lang, r.rec_id) in selected]
    # Všetky varianty na vzorke majú rovnaké dopyty v rovnakom poradí.
    rows = [save_variant(llm_dir, name, sample, [pred[i] for i in keep])
            for name, pred in (("e5", dense), ("tfidf", lexical), ("hybrid", hybrid))]
    ranking = [hybrid[i] for i in keep]
    write_json(llm_dir / "records.json", sorted(selected))

    model = args.llm_model if args.split == "dev" else config["llm"]["model"]
    reranker = OllamaReranker(args.ollama_url, model, args.baseline_dir / "stage2_llm_cache", config["seed"])
    if args.split == "test" and (config["llm"]["digest"] != reranker.digest
                                  or config["llm"]["ollama_version"] != reranker.version):
        raise ValueError("Model alebo verzia Ollama sa od ladenia na dev zmenili.")
    dictionary = {entry["Code"]: entry for entry in load_gnd(
        args.data_root / "GND/dataset/GND-Subjects-tib-core.json"
    )}

    comparisons = {}
    diagnostics = {}
    shortlists = sorted(set(args.shortlists)) if args.split == "dev" else [config["llm"]["shortlist"]]
    llm_rows = []
    for shortlist in shortlists:
        name = f"llm_{shortlist}"
        started = time.monotonic()
        reordered, statuses = [], []
        for record, candidates in zip(sample, ranking, strict=True):
            result, status = reranker.rerank(record, candidates, dictionary, shortlist)
            reordered.append(result)
            statuses.append(status)
            if len(statuses) % 25 == 0:
                print(f"[{name}] {len(statuses)}/{len(sample)}", flush=True)
        result_row = save_variant(llm_dir, name, sample, reordered)
        llm_rows.append((shortlist, result_row))
        rows.append(result_row)
        gold = [r.subjects for r in sample]
        pd.DataFrame([
            {"type": r.rec_type, "language": r.lang, "id": r.rec_id, "status": status,
             "baseline_gold_hits_at_5": len(set(g).intersection(dense[i][:5])),
             "hybrid_gold_hits_at_5": len(set(g).intersection(before[:5])),
             "llm_gold_hits_at_5": len(set(g).intersection(after[:5])),
             "gold_in_hybrid_50": len(set(g).intersection(before)), "n_gold": len(set(g))}
            for r, i, g, status, before, after in zip(sample, keep, gold, statuses, ranking, reordered, strict=True)
        ]).to_csv(llm_dir / f"{name}_records.csv", index=False)
        diagnostics[name] = {"status": dict(Counter(statuses)), "runtime_s": time.monotonic() - started}
        if args.split == "test":
            comparisons[name] = {
                "vs_hybrid": bootstrap(sample, ranking, reordered, args.bootstrap, config["seed"]),
                "vs_e5": bootstrap(sample, [dense[i] for i in keep], reordered, args.bootstrap, config["seed"]),
            }

    pd.DataFrame(rows).to_csv(llm_dir / "comparison.csv", index=False)
    write_json(llm_dir / "diagnostics.json", diagnostics)
    if comparisons:
        write_json(llm_dir / "bootstrap.json", comparisons)
    if args.split == "dev":
        shortlist, _ = max(llm_rows, key=lambda pair: (pair[1]["recall@5"], pair[1]["f1@5"]))
        config["llm"] = {
            "shortlist": shortlist, "model": reranker.model, "digest": reranker.digest,
            "ollama_version": reranker.version,
        }


def main():
    args = parse_args()
    started = time.monotonic()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {"seed": args.seed}
    coll = args.data_root / "TIBKAT/tib-core-subjects/data"
    records = load_split(coll / ("dev" if args.split == "dev" else "test/gold-standard-testset"))
    dense = load_baseline(
        records, args.baseline_dir / f"knn_multilingual-e5-base_tib-core-subjects_{args.split}",
        args.split, "dense", {"k_neighbors": 200, "power": 64},
    )
    lexical = load_baseline(
        records, args.baseline_dir / f"knn_tfidf_tib-core-subjects_{args.split}",
        args.split, "tfidf", {"k_neighbors": 300, "power": 3},
    )

    args.out_dir.mkdir(parents=True, exist_ok=False)
    if args.split == "dev":
        config.update(tune_fusion(records, dense, lexical, args.out_dir))
    hybrid = rank_hybrid(records, dense, lexical, config)
    rows = [save_variant(args.out_dir, name, records, predictions)
            for name, predictions in (("e5", dense), ("tfidf", lexical), ("hybrid", hybrid))]
    pd.DataFrame(rows).to_csv(args.out_dir / "comparison.csv", index=False)
    write_json(args.out_dir / "candidate_coverage.json", coverage(records, dense, lexical, hybrid))
    if args.split == "test":
        write_json(args.out_dir / "bootstrap.json", {
            "hybrid_vs_e5": bootstrap(records, dense, hybrid, args.bootstrap, config["seed"]),
            "hybrid_vs_tfidf": bootstrap(records, lexical, hybrid, args.bootstrap, config["seed"]),
        })
    if args.llm_model or "llm" in config:
        run_llm(args, config, records, dense, lexical, hybrid)

    write_json(args.out_dir / "frozen_config.json", config)
    write_json(args.out_dir / "run_info.json", {
        "split": args.split, "n": len(records), "llm_per_group": args.llm_per_group,
        "baseline_dir": str(args.baseline_dir), "data_root": str(args.data_root),
        "bootstrap_repeats": args.bootstrap, "runtime_s": time.monotonic() - started,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    })
    print(pd.DataFrame(rows)[["variant", "n", "avgR", "recall@5", "f1@5", "recall@50"]].to_string(index=False))
    print(f"Výstupy: {args.out_dir}")


if __name__ == "__main__":
    main()
