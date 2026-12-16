"""Paper 1: agreement between our outcome label (decreed / dismissed) and the docket's disposal field on the held-out rows. No call, no spend.

Rows: the 1,966 answered fully contested H1+H2 rows (eci_docket_heldout.pooled_rows()), docket fields from E-DOCKET-HELDOUT (heldout.json).
Docket DECREED or ALLOWED counts as decreed; DISMISSED or DISMISSED_IN_DEFAULT as dismissed; anything else (missing, UNKNOWN, JUDGMENT) is
reported as not comparable and left out. Agreement and Cohen's kappa with a court-cluster bootstrap (10,000 replicates, seed 11).

Run (from backend/):  python -E -X utf8 -m scripts.docket_outcome_agreement
"""
from __future__ import annotations

import collections
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import scripts.eci_docket_heldout as eh  # noqa: E402

DEC, DIS = {"DECREED", "ALLOWED"}, {"DISMISSED", "DISMISSED_IN_DEFAULT"}


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    return (po - pe) / (1 - pe)


def main() -> int:
    v1 = {}
    for d in ("heldout_apts", "heldout_apts2"):
        for r in json.loads((eh.DATA / "paper1" / d / "case_layers.json").read_text(encoding="utf-8")):
            v1[r["case_id"]] = r.get("v1")
    dock = json.loads(eh.OUT.read_text(encoding="utf-8"))["rows"]
    R = eh.pooled_rows()
    other = collections.Counter()
    ours, theirs, courts = [], [], []
    for r in R:
        t = str((dock.get(r["id"]) or {}).get("disposalType"))
        if t in DEC or t in DIS:
            ours.append(v1[r["id"]] == "decreed")
            theirs.append(t in DEC)
            courts.append(r["court"])
        else:
            other[t] += 1
    a, b = np.array(ours), np.array(theirs)
    by = collections.defaultdict(list)
    for i, c in enumerate(courts):
        by[c].append(i)
    keys = sorted(by)
    rng = np.random.default_rng(11)
    ag, ka = [], []
    for _ in range(10000):
        idx = np.concatenate([by[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        ag.append(np.mean(a[idx] == b[idx]))
        ka.append(kappa(a[idx], b[idx]))
    out = {"rows": len(R), "comparable": int(len(a)), "courts": len(keys), "not_comparable": dict(other),
           "table": {"ours_decreed_docket_decreed": int(np.sum(a & b)), "ours_decreed_docket_dismissed": int(np.sum(a & ~b)),
                     "ours_dismissed_docket_decreed": int(np.sum(~a & b)), "ours_dismissed_docket_dismissed": int(np.sum(~a & ~b))},
           "agreement": float(np.mean(a == b)), "agreement_ci95": [float(np.percentile(ag, 2.5)), float(np.percentile(ag, 97.5))],
           "kappa": kappa(a, b), "kappa_ci95": [float(np.percentile(ka, 2.5)), float(np.percentile(ka, 97.5))]}
    (eh.DATA / "paper1" / "eci_docket" / "outcome_agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
