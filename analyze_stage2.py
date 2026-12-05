"""Doplnková analýza výstupov run_stage2.py: rozpis podľa jazyka a typu, rozklad chýb a príklady.

Príklad:
    python analyze_stage2.py --run-dir runs/stage2_test --split test
Výstupy sa uložia do <run-dir>/analysis/.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data import load_gnd, load_split
from evaluation import K_VALUES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/llms4subjects/shared-task-datasets"))
    parser.add_argument("--examples", type=int, default=8, help="Počet príkladov chybných predikcií")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def variant_dirs(run_dir):
    """Varianty na celej množine a varianty LLM (tie môžu byť na vzorke)."""
    dirs = {name: run_dir / name for name in ("e5", "tfidf", "hybrid") if (run_dir / name).exists()}
    llm_root = run_dir / "llm_comparison"
    if llm_root.exists():
        for path in sorted(llm_root.glob("llm_*")):
            if path.is_dir():
                dirs[path.name] = path
        dirs["hybrid_on_llm_sample"] = llm_root / "hybrid"
    return dirs


def breakdown(dirs, level):
    """R@5, F1@5 a avgR pre každý riadok tabuľky metrics_<level>.csv."""
    rows = []
    for name, path in dirs.items():
        table = pd.read_csv(path / f"metrics_{level}.csv", index_col=0)
        for group, row in table.iterrows():
            rows.append({
                "variant": name, level: group, "n": int(row["n"]),
                "recall@5": row["recall@5"], "f1@5": row["f1@5"],
                "avgR": row[[f"recall@{k}" for k in K_VALUES]].mean(),
            })
    return pd.DataFrame(rows)


def load_predictions(path, records):
    return [
        json.loads((path / "predictions" / r.rec_type / r.lang / f"{r.rec_id}.json")
                   .read_text(encoding="utf-8"))["dcterms:subject"]
        for r in records
    ]


def error_decomposition(records, dense, lexical, hybrid):
    """Mikro rozklad všetkých referenčných hesiel podľa toho, kde skončili."""
    counts = Counter()
    by_lang = {lang: Counter() for lang in ("de", "en")}
    for record, d, l, h in zip(records, dense, lexical, hybrid, strict=True):
        union = set(d) | set(l)
        for code in set(record.subjects):
            if code in h[:5]:
                bucket = "top5"
            elif code in h:
                bucket = "rank_6_50"
            elif code in union:
                bucket = "cut_by_fusion"
            else:
                bucket = "not_retrieved"
            counts[bucket] += 1
            by_lang[record.lang][bucket] += 1

    def shares(counter):
        total = sum(counter.values())
        return {"n_gold": total, **{k: counter[k] / total for k in
                                    ("top5", "rank_6_50", "cut_by_fusion", "not_retrieved")}}

    return {"overall": shares(counts), **{lang: shares(c) for lang, c in by_lang.items()}}


def llm_effect(run_dir):
    """Počty záznamov, kde LLM zvýšil, znížil alebo nezmenil počet správnych hesiel v top 5."""
    result = {}
    for path in sorted((run_dir / "llm_comparison").glob("llm_*_records.csv")):
        frame = pd.read_csv(path)
        diff = frame["llm_gold_hits_at_5"] - frame["hybrid_gold_hits_at_5"]
        summary = {"n": len(frame), "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
                   "same": int((diff == 0).sum()), "status": frame["status"].value_counts().to_dict()}
        for lang, group in frame.groupby("language"):
            d = group["llm_gold_hits_at_5"] - group["hybrid_gold_hits_at_5"]
            summary[lang] = {"n": len(group), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        result[path.stem.removesuffix("_records")] = summary
    return result


def label(dictionary, code):
    entry = dictionary.get(code)
    return entry["Name"] if entry else code


def examples(records, hybrid, llm, dictionary, count, seed):
    """Náhodné záznamy, v ktorých LLM zhoršil top 5, a záznamy s chýbajúcim kandidátom."""
    rng = random.Random(seed)
    worse, missing = [], []
    for i, record in enumerate(records):
        gold = set(record.subjects)
        if not gold:
            continue
        if llm is not None and len(gold & set(llm[i][:5])) < len(gold & set(hybrid[i][:5])):
            worse.append(i)
        if not gold & set(hybrid[i]):
            missing.append(i)
    chosen = [("LLM zhoršil top 5", i) for i in rng.sample(worse, min(count // 2, len(worse)))]
    chosen += [("žiadne referenčné heslo medzi 50 kandidátmi", i)
               for i in rng.sample(missing, min(count - len(chosen), len(missing)))]

    lines = ["# Príklady chybných predikcií", "",
             "Hviezdička (*) označuje heslo, ktoré je v referenčnej anotácii.", ""]
    for reason, i in chosen:
        record = records[i]
        gold = set(record.subjects)

        def fmt(codes):
            return "; ".join(f"{label(dictionary, c)}{' *' if c in gold else ''}" for c in codes[:5])

        lines += [
            f"## {record.rec_type}/{record.lang}/{record.rec_id} ({reason})", "",
            f"**Názov:** {record.title[:200]}", "",
            f"- referencia: {'; '.join(label(dictionary, c) for c in record.subjects)}",
            f"- hybrid top 5: {fmt(hybrid[i])}",
        ]
        if llm is not None:
            lines.append(f"- LLM top 5: {fmt(llm[i])}")
        lines.append("")
    return "\n".join(lines)


def main():
    args = parse_args()
    out = args.run_dir / "analysis"
    out.mkdir(exist_ok=True)
    dirs = variant_dirs(args.run_dir)
    for level in ("language", "type", "type_lang"):
        breakdown(dirs, level).to_csv(out / f"breakdown_{level}.csv", index=False)

    coll = args.data_root / "TIBKAT/tib-core-subjects/data"
    records = load_split(coll / ("dev" if args.split == "dev" else "test/gold-standard-testset"))
    dense, lexical, hybrid = (load_predictions(dirs[n], records) for n in ("e5", "tfidf", "hybrid"))
    report = {"error_decomposition_hybrid": error_decomposition(records, dense, lexical, hybrid)}
    if (args.run_dir / "llm_comparison").exists():
        report["llm_effect"] = llm_effect(args.run_dir)
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dictionary = {e["Code"]: e for e in load_gnd(args.data_root / "GND/dataset/GND-Subjects-tib-core.json")}
    llm_names = [n for n in dirs if n.startswith("llm_")]
    llm, sample = None, records
    if llm_names:
        ids = {tuple(x) for x in json.loads((args.run_dir / "llm_comparison/records.json").read_text(encoding="utf-8"))}
        sample = [r for r in records if (r.rec_type, r.lang, r.rec_id) in ids]
        llm = load_predictions(dirs[llm_names[0]], sample)
    hybrid_sample = load_predictions(dirs["hybrid"], sample)
    (out / "examples.md").write_text(
        examples(sample, hybrid_sample, llm, dictionary, args.examples, args.seed) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Výstupy: {out}")


if __name__ == "__main__":
    main()
