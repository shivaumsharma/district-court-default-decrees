"""Paper 1: the fixed random half of the held-out set for the closed-model check (written 18 Dec 2026, before any held-out call).

draw     Simple random sampling of 983 of the 1,966 fully contested H1+H2 held-out rows with a fixed seed. Only the sorted list of case ids is used:
         no label, prediction, court, category or text is read by the sampling step. Writes research/paper/openrouter_check/heldout_half_983.txt
         (one id per line, sorted, LF line ends) and prints its SHA-256. Refuses to overwrite an existing file.
compare  Scores, on exactly those 983 rows and nothing else, the canonical case type and every model with held-out answers on disk (sarvam with
         and without the case-type line, Nemotron 3 Ultra A and B, and Gemini 4 Carbon A once complete), three ways (probability > 0.75, own
         yes/no, AUROC), labels v1 and v2, court-cluster paired bootstrap, 10,000 replicates, seed 11 (the loading and scoring of audit check 8).
         No model call. Writes data_cache/paper1/openrouter/half_compare.json and .md.
Run from backend/:  python -m scripts.openrouter_half draw   |   python -m scripts.openrouter_half compare
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

SEED = 20261218          # the draw's seed (the date it was set); recorded in PREREGISTRATION.md
N_HALF = 983
ROOT = Path(__file__).resolve().parents[2]
ID_FILE = ROOT / "research" / "paper" / "openrouter_check" / "heldout_half_983.txt"


def file_sha256(p: Path = ID_FILE) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def half_ids(expected_sha: str | None = None) -> list[str]:
    """The 983 ids, checked against the recorded SHA-256 when one is given."""
    if expected_sha and file_sha256() != expected_sha:
        raise SystemExit(f"refusing: {ID_FILE} SHA-256 {file_sha256()} is not the recorded {expected_sha}")
    return [x for x in ID_FILE.read_text(encoding="utf-8").split("\n") if x]


def cmd_draw() -> None:
    import scripts.frontier_heldout as fh

    if ID_FILE.exists():
        raise SystemExit(f"refusing: {ID_FILE} exists (sha256 {file_sha256()}); the draw is made once")
    _system, _items, rows = fh.build_items()
    ids = sorted({r["case_id"] for r in rows})            # ids only; nothing else from the rows is read
    assert len(ids) == fh.EXPECTED_ROWS == 1966, len(ids)
    pick = sorted(random.Random(SEED).sample(ids, N_HALF))
    ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    ID_FILE.write_bytes(("\n".join(pick) + "\n").encode("utf-8"))
    print(json.dumps({"file": str(ID_FILE.relative_to(ROOT)), "rows": len(pick), "of": len(ids), "seed": SEED,
                      "method": "random.Random(seed).sample(sorted(ids), 983), then sorted (Python " + sys.version.split()[0] + ")",
                      "sha256": file_sha256()}, indent=1))


def cmd_compare() -> None:
    import numpy as np

    import scripts.frontier_check as fc
    import scripts.frontier_heldout as fh
    import scripts.openrouter_check as oc
    import scripts.paper1_d6 as d6
    from scripts import paper1_district_dev as dd
    from scripts.heldout_apts_score import dev_fits
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1

    m = oc.cfg()
    half = set(half_ids(m.get("heldout_subset_sha256")))
    enc, ctm, thr, _ = dev_fits()
    system, items, rows = fh.build_items()
    R = {r["case_id"]: r for r in rows}
    ids = [r["case_id"] for r in rows if r["case_id"] in half]
    assert len(ids) == N_HALF, len(ids)
    v2 = oc.v2_labels(ids)
    Y = {"v1": {i: bool(R[i]["y"]) for i in ids}, "v2": {i: v2.get(i) for i in ids}}
    cats = enc.transform(np.array([[str(R[i]["cat"])] for i in ids]))
    CT_P, CT_B = dict(zip(ids, ctm.predict_proba(cats)[:, 1])), dict(zip(ids, ctm.predict(cats).astype(bool)))

    S = {}
    data = fc.ROOT / "backend" / "data_cache" / "paper1"
    ck = {d: dd.Checkpoint(data / d / "chh2_checkpoint.jsonl") for d in ("heldout_apts", "heldout_apts2")}
    za = dd.Checkpoint(data / "arms" / "z_ho" / "checkpoint.jsonl")
    trip = lambda z: (True, bool(z["claimant_prevailed_ai"]), float(z["claimant_win_probability"]))  # noqa: E731
    S["sarvam_line"] = {i: trip(ck["heldout_apts" if R[i]["set"] == "H1" else "heldout_apts2"].get("C", i)) for i in ids}
    S["sarvam_noline"] = {i: trip(za.get("z_ho", i)) for i in ids}

    def from_cache(cache, mm, conds_names, sys_, items_):
        got = {}
        for c, r, p in items_:
            if r in half and c in conds_names:
                got[(c, r)] = cache.get(fc.cache_key(mm["provider"], mm["model_id"], c, r, sys_, p))
        for c, name in conds_names.items():
            out = {}
            for i in ids:
                row = got.get((c, i))
                ps = row["parsed_strict"] if row else None
                pr = ps.get("claimant_win_probability") if ps else None
                ok = ps is not None and isinstance(pr, (int, float))
                out[i] = (ok, bool(ps["claimant_prevailed_ai"]) if ps else False, float(pr) if ok else None)
            S[name] = (out, sum(1 for i in ids if got.get((c, i))))
        return S

    nm = next(x for x in fc.load_config()["models"] if x["name"] == "nvidia_nemotron_3_ultra")
    from_cache(fc.load_cache(), nm, {"A": "nemotron_line", "B": "nemotron_noline"}, system, items)
    oc.use_folder(oc.OUT)
    from_cache(fc.load_cache(), m, {"A": "carbon_line"}, system, items)
    present = {}
    for k in list(S):
        if isinstance(S[k], tuple):
            S[k], present[k] = S[k]
        else:
            present[k] = len(ids)
    incomplete = {k: n for k, n in present.items() if n != len(ids)}
    for k in incomplete:
        del S[k]

    def block(lab):
        sel = [i for i in ids if Y[lab][i] is not None]
        y = np.array([Y[lab][i] for i in sel], bool)
        courts = [R[i]["court"] for i in sel]
        bt = Boot(courts, reps=fh.REPS, seed=fh.SEED)
        ctb, ctp = np.array([CT_B[i] for i in sel], bool), np.array([CT_P[i] for i in sel])
        b0, a0 = bt.mcc(y, ctb), d6.boot_auc(y, ctp, courts, reps=fh.REPS, seed=fh.SEED)
        auc0 = float(d6.auc_weighted(y, ctp, np.ones(len(y))))
        o = {"rows": len(sel), "courts": len(set(courts)), "claimant_rate": float(y.mean()), "case_type_mcc": mcc1(y, ctb), "case_type_auroc": auc0}
        for name, sd in S.items():
            valid = np.array([sd[i][0] for i in sel], bool)
            yes = np.array([sd[i][1] for i in sel], bool)
            prob = np.array([sd[i][2] if sd[i][0] else np.nan for i in sel])
            e = {"invalid": int((~valid).sum())}
            for way, pred in (("threshold_0.75", np.where(valid, np.nan_to_num(prob, nan=0.0) > thr, ~y)), ("own_answer", np.where(valid, yes, ~y))):
                b1 = bt.mcc(y, pred)
                e[way] = {"mcc": mcc1(y, pred), "minus_case_type": mcc1(y, pred) - mcc1(y, ctb), "ci95": ci(b1 - b0)}
            p_auc = np.where(valid, np.nan_to_num(prob, nan=0.5), 0.5)
            a1 = d6.boot_auc(y, p_auc, courts, reps=fh.REPS, seed=fh.SEED)
            da = a1 - a0
            da = da[np.isfinite(da)]
            auc1 = float(d6.auc_weighted(y, p_auc, np.ones(len(y))))
            e["auroc"] = {"auroc": auc1, "minus_case_type": auc1 - auc0, "ci95": ci(da)}
            o[name] = e
        return o

    res = {"rows": len(ids), "id_file_sha256": file_sha256(), "threshold": thr, "systems_scored": list(S), "not_scored_incomplete_rows_cached": incomplete,
           "results": {lab: block(lab) for lab in ("v1", "v2")}}
    out = oc.OUT / "half_compare.json"
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = [f"# Held-out half ({len(ids)} rows, id file sha256 {res['id_file_sha256'][:12]}): case type and every model on the same rows", "",
         f"Not scored (incomplete on these rows): {incomplete or 'none'}.", ""]
    for lab, b in res["results"].items():
        L += [f"## Labels {lab}: n {b['rows']}, {b['courts']} courts, claimant {100 * b['claimant_rate']:.1f}%, case type MCC {f3(b['case_type_mcc'])}, AUROC {b['case_type_auroc']:.3f}", "",
              "| system | p > 0.75: MCC; minus case type (95% CI) | own yes/no: MCC; minus case type (95% CI) | AUROC; minus case type (95% CI) | no answer |", "|---|---|---|---|---|"]
        for name in S:
            e = b[name]
            cell = lambda w: f"{f3(e[w]['mcc'])}; {f3(e[w]['minus_case_type'])} ({f3(e[w]['ci95'][0])} to {f3(e[w]['ci95'][1])})"  # noqa: E731
            L.append(f"| {name} | {cell('threshold_0.75')} | {cell('own_answer')} | {e['auroc']['auroc']:.3f}; {f3(e['auroc']['minus_case_type'])} "
                     f"({f3(e['auroc']['ci95'][0])} to {f3(e['auroc']['ci95'][1])}) | {e['invalid']} |")
        L.append("")
    (oc.OUT / "half_compare.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"draw": cmd_draw, "compare": cmd_compare}[sys.argv[1]]()
