"""Fúzia poradí a párové porovnanie s makropriemerom podľa typu a jazyka."""
from __future__ import annotations

from collections import defaultdict
import random

import numpy as np

from evaluation import K_VALUES


DENSE_WEIGHTS = (0.25, 0.50, 0.75)


def fuse(dense, lexical, dense_weight):
    """Vážené RRF. Heslo mimo jedného zoznamu má z daného zoznamu nulový príspevok."""
    scores = defaultdict(float)
    for ranking, weight in ((dense, dense_weight), (lexical, 1 - dense_weight)):
        for rank, code in enumerate(ranking, 1):
            scores[code] += weight / (60 + rank)
    return sorted(scores, key=lambda code: (-scores[code], code))[:50]


def sample_by_group(records, limit, seed):
    if limit is None:
        return records
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[record.rec_type, record.lang].append(i)
    indices = sorted(i for group in groups.values() for i in rng.sample(group, min(limit, len(group))))
    return [records[i] for i in indices]


def bootstrap(records, reference, challenger, repeats, seed):
    """Párový bootstrap v skupinách. Rozdiel = rozšírenie mínus porovnávací variant."""
    groups = defaultdict(list)

    def recalls(gold, ranking):
        return np.array([len(gold.intersection(ranking[:k])) / len(gold) for k in K_VALUES])

    for record, before, after in zip(records, reference, challenger, strict=True):
        gold = set(record.subjects)
        if gold:
            delta = recalls(gold, after) - recalls(gold, before)
            groups[record.rec_type, record.lang].append([delta[0], delta.mean()])

    rng = np.random.default_rng(seed)
    observed = np.zeros(2)
    resampled = np.zeros((repeats, 2))
    for group in groups.values():
        values = np.asarray(group)
        observed += values.mean(axis=0)
        # Obmedzenie pamäte pri veľkých skupinách.
        for start in range(0, repeats, 128):
            end = min(start + 128, repeats)
            indices = rng.integers(len(group), size=(end - start, len(group)))
            resampled[start:end] += values[indices].mean(axis=1)
    observed /= len(groups)
    bounds = np.quantile(resampled / len(groups), [0.025, 0.975], axis=0)
    return {
        label: {"delta": float(observed[i]), "ci95": bounds[:, i].tolist()}
        for i, label in enumerate(("recall@5", "avgR"))
    }


def coverage(records, dense, lexical, hybrid):
    """Makropriemer typu × jazyka pre pokrytie kandidátov a oracle Recall@5."""
    rows = defaultdict(list)
    for r, d, l, h in zip(records, dense, lexical, hybrid, strict=True):
        gold = set(r.subjects)
        if gold:
            rows[r.rec_type, r.lang].append([
                len(gold.intersection(set(d) | set(l))) / len(gold),
                min(5, len(gold.intersection(h))) / len(gold),
            ])
    pooled, oracle = np.mean([np.mean(group, axis=0) for group in rows.values()], axis=0)
    return {"union_recall": float(pooled), "hybrid_oracle_recall@5": float(oracle)}
