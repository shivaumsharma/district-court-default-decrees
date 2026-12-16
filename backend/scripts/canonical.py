"""The canonical dev setup, in one place (24 Nov 2026). Everything that needs a court name or a fold goes through here, so no script can build folds in its own way.

  court_key(x)        the court identifier used to group the REGISTERED folds: the FULL court string ("complex, district, state") of a case dict's source.court, a row's 'court', or a plain string.
                      (The first comma-separated part alone is NOT unique: "Court of Senior Civil Judge" exists in several districts. The C+H2 bundle's round-robin folds used that coarser
                      first part, see court_first_part; it is stricter, not leaky, and it is named so nobody mixes the two by accident.)
  court_first_part(x) the coarser first comma-separated part (used by scripts/paper1_bundle.py and its priors)
  registered_folds(rows)   the five registered court-grouped folds (scripts.paper1_supervised.fold_ids: StratifiedGroupKFold, seed 11) for the registered winner-task rows
  roundrobin_folds(courts) the court-shuffled round-robin folds of the C+H2 bundle (seed 11)
  check_folds(courts, folds)  FAILS LOUDLY (raises) if a court is split across folds, a court has no fold, fewer than five folds are used, or a fold is empty
  CANONICAL: supervised baselines are trained on CONTESTED rows only with the registered folds; scoring sets are all contested and the fully contested subset.
"""
from __future__ import annotations

import numpy as np


def court_key(x) -> str:
    if isinstance(x, dict):
        s = (x.get("source") or {}).get("court") if "source" in x else x.get("court")
    else:
        s = x
    return " ".join(str(s or "?").split()) or "?"


def court_first_part(x) -> str:
    return court_key(x).split(",")[0].strip() or "?"


def registered_folds(rows: list[dict]) -> np.ndarray:
    from scripts import paper1_supervised as sup

    f = np.asarray(sup.fold_ids(rows))
    check_folds([court_key(r) for r in rows], f)
    return f


def roundrobin_folds(courts: list[str], k: int = 5, seed: int = 11) -> dict[str, int]:
    import random

    uniq = sorted({court_first_part(c) for c in courts})
    random.Random(seed).shuffle(uniq)
    return {c: i % k for i, c in enumerate(uniq)}


def check_folds(courts, folds, k: int = 5) -> None:
    folds = np.asarray(folds)
    if len(courts) != len(folds):
        raise ValueError(f"fold check: {len(courts)} courts but {len(folds)} fold labels")
    if (folds < 0).any():
        raise ValueError("fold check: a row has no fold (label < 0)")
    by = {}
    for c, f in zip(map(court_key, courts), folds):
        by.setdefault(c, set()).add(int(f))
    split = [c for c, s in by.items() if len(s) > 1]
    if split:
        raise ValueError(f"fold check: {len(split)} court(s) are split across folds, e.g. {split[:3]}: the folds are not court-grouped")
    used = sorted(set(int(f) for f in folds))
    if len(used) < k or any(int((folds == f).sum()) == 0 for f in used):
        raise ValueError(f"fold check: expected {k} non-empty folds, found {used}")
