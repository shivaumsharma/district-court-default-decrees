"""Procedural-cue probe (Paper 1). PREPARED, NOT RUN on the district data: no LLM or paid API is called by anything in this file.

Question: how much of a model's accuracy comes from reading PROCEDURAL STATUS (ex parte, absence, default) instead of the merits? This answers the "just report Macro-F1" objection:
macro-F1 corrects for class imbalance, it does not remove an easy sub-population whose outcome is fixed by procedure.

Two INPUT VERSIONS (amended 11 Nov 2026), the registered decision points:
  just_before_judgment  everything known before the decision, procedural-status cues KEPT (primary). The procedure-only model runs on this version only.
  at_filing             the same inputs with every procedural-status cue sentence masked and the appearance flag cleared (secondary, S2 in the pre-registration).
`mask` writes both files (inputs_just_before_judgment.json, inputs_at_filing.json; masked_cases.json is the same as inputs_at_filing.json).

Four tools, one module (all offline):
  probe      procedure-only model. Features come ONLY from the pre-decision part of the judgment text: "set ex parte" wording, absence wording, written statement filed or not, number of
             adjournments / hearings, defendant represented, and the existing respondent-appearance extractor (scripts/extract_respondent_appearance.appearance). Logistic regression and a small
             gradient-boosted model, 5-fold out-of-fold on dev. Accuracy, balanced accuracy, macro-F1 and MCC overall, on default cases and on contested cases.
  mask       removes every sentence containing a cue from the model INPUTS (case description and the respondent-defence summary), and blanks the appearance flag, writing a "masked" case file
             in the same format as the original and an empty appearance file. Later the LLM systems are run on original vs masked inputs (commands below) and the drop is compared on default vs contested.
  decompose  pooled accuracy = default share x default accuracy + contested share x contested accuracy, per system, with a stacked-bar figure; given a masked predictions file it also reports the
             drop from original to masked on each group (paired, with exact intervals).
  audit      checks that every cue is genuinely PRE-decision: lists each cue phrase, where it occurs (before or after the decision cut, which decile of the judgment), whether it sits in the same
             sentence as an operative-order marker, and example snippets. The features can only use text before the cut and sentences with no operative marker; the audit proves that on real text.

Default vs contested: group = ending tag "ex_parte_decreed" (the district runs carry it; it is an outcome-side tag used here ONLY to define the reporting groups, never as a feature). Where a case file has no
ending tag (the High Court pilot), --group appearance defines default = the appearance extractor says the respondent did not take part; then the group is itself built from features, so the default-group
accuracy of the procedure-only model is circular and the report says so.

Run (from backend/, on the laptop where the corpus is):
  python -m scripts.procedural_cue_probe audit --predictions data_cache/paper1/district_dev/predictions.json --cases data_cache/eval_judgments_with_signals.json --out data_cache/paper1/cue_probe
  python -m scripts.procedural_cue_probe probe --predictions data_cache/paper1/district_dev/predictions.json --cases data_cache/eval_judgments_with_signals.json --out data_cache/paper1/cue_probe
  python -m scripts.procedural_cue_probe mask  --predictions data_cache/paper1/district_dev/predictions.json --cases data_cache/eval_judgments_with_signals.json --out data_cache/paper1/cue_probe
  # then (this calls the Sarvam API: only when the author says so), same flags as the original run but on the masked file, an empty appearance file and a separate output folder:
  DIGINYAYA_APPEARANCE_PATH=data_cache/paper1/cue_probe/empty_appearance.json python -m scripts.paper1_district_dev --cases data_cache/paper1/cue_probe/masked_cases.json --out data_cache/paper1/district_dev_masked --systems llm_zero_shot llm_zero_shot_retrieval llm_pipeline --workers 5
  python -m scripts.procedural_cue_probe decompose --predictions data_cache/paper1/district_dev/predictions.json --masked-predictions data_cache/paper1/district_dev_masked/predictions.json --out data_cache/paper1/cue_probe
"""
from __future__ import annotations

import argparse
import bisect
import collections
import functools
import copy
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

SEED = 11
FOLDS = 5
DEFAULT_ENDING = "ex_parte_decreed"

# ------------------------------------------------------------------ cue registry
# group -> list of (name, regex). Absence/written-statement cues also include the existing extractor's own patterns, imported so the two can never drift apart.
_I = re.I
_OWN: dict[str, list[tuple[str, re.Pattern]]] = {
    "ex_parte": [
        ("set ex parte", re.compile(r"\b(?:set|placed|proceeded|declared|heard)\s+ex[\s\-]?parte\b", _I)),
    ],
    "absence": [
        ("not represented", re.compile(r"\bnot\s+represented\b|\bunrepresented\b", _I)),
        ("failed to appear", re.compile(r"\bfailed\s+to\s+(?:appear|enter\s+(?:an\s+)?appearance)\b", _I)),
    ],
    "written_statement": [
        ("time for written statement expired", re.compile(r"\btime\s+(?:granted\s+)?(?:for|to)\s+(?:filing|file)\s+(?:the\s+)?written\s+statement\s+(?:expired|lapsed|was\s+over)\b", _I)),
    ],
    "hearings": [
        ("adjourn", re.compile(r"\badjourn(?:ed|ment|ments)?\b", _I)),
        ("posted / next date", re.compile(r"\bposted\s+(?:for|to)\b|\bnext\s+(?:date|hearing)\b", _I)),
        ("hearing", re.compile(r"\bhearings?\b", _I)),
    ],
    "representation": [
        ("counsel for defendant", re.compile(r"\b(?:learned\s+)?(?:counsel|advocate|vakil)\s+(?:appearing\s+)?(?:for|on\s+behalf\s+of)\s+(?:the\s+)?(?:defendants?|respondents?|opposite\s+part(?:y|ies))\b", _I)),
        ("defendant represented", re.compile(r"\b(?:defendants?|respondents?)(?:\s+no\.?\s*\d+)?\s+(?:was|were|is|are)\s+represented\b|\bentered\s+appearance\s+through\s+(?:a\s+)?counsel\b", _I)),
    ],
}


@functools.lru_cache(maxsize=1)
def cue_registry() -> dict[str, list[tuple[str, re.Pattern]]]:
    from scripts import extract_respondent_appearance as ea

    reg = {g: list(v) for g, v in _OWN.items()}
    reg["ex_parte"] = [(f"extractor: {n}", rx) for n, rx in ea._ABSENT if n == "ex parte"] + reg["ex_parte"]
    reg["absence"] = [(f"extractor: {n}", rx) for n, rx in ea._ABSENT if n in ("none appeared", "did not appear", "remained absent")] + reg["absence"]
    reg["written_statement"] = [(f"extractor: {n}", rx) for n, rx in ea._ABSENT if n == "no written statement"] + [(f"extractor: {n}", rx) for n, rx in ea._PRESENT if n == "written statement filed"] + reg["written_statement"]
    reg["defence_evidence"] = [(f"extractor: {n}", rx) for n, rx in ea._PRESENT if n != "written statement filed"]
    return reg


FEATURES = ["ex_parte_set", "ex_parte_word", "absence_phrases", "ws_filed", "ws_not_filed", "n_adjournments", "n_hearing_words", "defendant_represented", "not_represented",
            "defence_evidence", "appearance_false", "appearance_true"]


@functools.lru_cache(maxsize=1)
def _operative_markers() -> list[tuple[str, re.Pattern]]:
    from scripts.build_leakage_free_control import DECISION_MARKERS

    return DECISION_MARKERS


def sentences(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^.!?\n]+[.!?]?", text) if m.group(0).strip()]


def is_operative(sentence: str) -> str | None:
    for name, rx in _operative_markers():
        if rx.search(sentence):
            return name
    return None


def pre_cut(text: str | None):
    """(kept_text, start_offset) of the pre-decision part, or None when too short (same cut the appearance extractor uses)."""
    from scripts.build_leakage_free_control import pre_decision_text

    cut = pre_decision_text(text or "", max_fraction=0.6, min_keep=400, min_len=300)
    if cut is None:
        return None
    return cut["text"], len(text) - len(text.lstrip())


def cue_features(text: str | None) -> dict:
    """Features from the pre-decision part ONLY, and only from sentences with no operative-order marker."""
    from scripts.extract_respondent_appearance import appearance

    f = {k: 0 for k in FEATURES}
    f["usable"] = 0
    cut = pre_cut(text)
    if cut is None:
        return f
    kept, _off = cut
    f["usable"] = 1
    reg = cue_registry()
    body = " ".join(s for _a, _b, s in sentences(kept) if is_operative(s) is None)
    hit = lambda g, pred=lambda n: True: [n for n, rx in reg[g] if pred(n) and rx.search(body)]  # noqa: E731
    f["ex_parte_set"] = int(bool(hit("ex_parte", lambda n: n == "set ex parte")))
    f["ex_parte_word"] = int(bool(hit("ex_parte", lambda n: n.startswith("extractor"))))
    f["absence_phrases"] = len(hit("absence"))
    f["ws_filed"] = int(bool(hit("written_statement", lambda n: n == "extractor: written statement filed")))
    f["ws_not_filed"] = int(bool(hit("written_statement", lambda n: n in ("extractor: no written statement", "time for written statement expired"))))
    f["n_adjournments"] = sum(len(rx.findall(body)) for n, rx in reg["hearings"] if n in ("adjourn", "posted / next date"))
    f["n_hearing_words"] = sum(len(rx.findall(body)) for n, rx in reg["hearings"] if n == "hearing")
    rep, notrep = hit("representation"), [n for n, rx in reg["absence"] if n == "not represented" and rx.search(body)]
    f["defendant_represented"], f["not_represented"] = int(bool(rep)), int(bool(notrep))
    f["defence_evidence"] = int(bool(reg["defence_evidence"] and any(rx.search(body) for _n, rx in reg["defence_evidence"])))
    ap = appearance(text)["appeared"]
    f["appearance_false"], f["appearance_true"] = int(ap is False), int(ap is True)
    return f


# ------------------------------------------------------------------ data
def load_raw(case: dict) -> str | None:
    """A `text` field on the case wins (fixtures); then the district cache; then the High Court text folders."""
    if isinstance(case.get("text"), str):
        return case["text"]
    try:
        from scripts.build_leakage_free_control import load_raw_text
        t = load_raw_text(case)
        if t:
            return t
    except Exception:  # noqa: BLE001
        pass
    try:
        from scripts.paper1_leakage_hc import load_text
        return load_text(case)
    except Exception:  # noqa: BLE001
        return None


def group_of(case: dict, how: str, text_features: dict | None = None) -> str | None:
    if how == "ending":
        e = case.get("ending")
        return None if e is None else ("default" if e == DEFAULT_ENDING else "contested")
    if how in ("appearance", "respondent_appeared"):
        if text_features is not None:
            if not text_features.get("usable"):
                return None
            return "default" if text_features["appearance_false"] else "contested"
        v = case.get("respondent_appeared")
        return None if v is None else ("default" if v is False else "contested")
    raise ValueError(how)


INPUT_CUTS = ("just_before_judgment", "at_filing")


def build_table(pred_doc: dict, raw_cases: dict[str, dict], how: str, cut: str = "just_before_judgment") -> list[dict]:
    """cut = just_before_judgment: cues kept (the procedure-only model's registered input). cut = at_filing: the text is cue-masked first, so every cue feature is 0 by construction; that is a check, not a model."""
    if cut not in INPUT_CUTS:
        raise ValueError(cut)
    rows = []
    for c in pred_doc["cases"]:
        rc = raw_cases.get(c["case_id"])
        text = load_raw(rc) if rc else None
        if cut == "at_filing" and text:
            text = mask_text(text)[0]
        feats = cue_features(text)
        rows.append({"case_id": c["case_id"], "y": bool(c["y"]), "group": group_of(c, how, feats if cut == "just_before_judgment" else None), "features": feats, "ending": c.get("ending")})
    return rows


# ------------------------------------------------------------------ models
def _metrics(y, p):
    from scripts import paper1_metrics as pm

    return pm.metrics(list(y), list(p))


def oof_predictions(rows: list[dict], seed: int = SEED, folds: int = FOLDS) -> dict:
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    X = np.array([[r["features"][k] for k in FEATURES] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=int)
    X = np.log1p(X)
    k = max(2, min(folds, int(y.sum()), int(len(y) - y.sum())))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    out = {"logistic": np.zeros(len(y), dtype=int), "boosted": np.zeros(len(y), dtype=int)}
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        out["logistic"][te] = lr.predict(sc.transform(X[te]))
        w = np.where(y[tr] == 1, 0.5 / max(1, y[tr].sum()), 0.5 / max(1, (y[tr] == 0).sum())) * len(tr)          # balanced sample weights (this estimator has no class_weight option)
        gb = GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.1, min_samples_leaf=5, subsample=1.0, random_state=seed).fit(X[tr], y[tr], sample_weight=w)
        out["boosted"][te] = gb.predict(X[te])
    return {"folds": k, **{name: [bool(v) for v in arr] for name, arr in out.items()}}


def probe(rows: list[dict], seed: int = SEED, folds: int = FOLDS, cut: str = "just_before_judgment") -> dict:
    usable = [r for r in rows if r["features"]["usable"]]
    if len(usable) < 20 or len({r["y"] for r in usable}) < 2:
        return {"error": "fewer than 20 usable cases or a single outcome class", "n_usable": len(usable), "n": len(rows)}
    oof = oof_predictions(usable, seed, folds)
    y = [r["y"] for r in usable]
    res = {"n": len(rows), "n_usable": len(usable), "folds": oof["folds"], "models": {}, "base_rate_claimant": sum(y) / len(y), "cut": cut,
           "cut_note": "registered input: cues kept" if cut == "just_before_judgment" else "DEGENERATE: cues masked, so every procedural feature is 0; reported only to show the mask removes what the model reads"}
    systems = {"always_claimant": [True] * len(y), "procedure_logistic": oof["logistic"], "procedure_boosted": oof["boosted"]}
    for name, preds in systems.items():
        res["models"][name] = {}
        for g in ("all", "default", "contested"):
            idx = [i for i, r in enumerate(usable) if g == "all" or r["group"] == g]
            if not idx:
                res["models"][name][g] = None
                continue
            m = _metrics([y[i] for i in idx], [preds[i] for i in idx])
            res["models"][name][g] = {k: m[k] for k in ("n", "base_rate_claimant", "accuracy", "balanced_accuracy", "macro_f1", "mcc")}
    res["group_sizes"] = dict(collections.Counter(str(r["group"]) for r in usable))
    return res


def probe_report(res: dict, how: str, path: Path) -> None:
    L = ["# Procedure-only model (pre-decision procedural cues only; no merits)", ""]
    if "error" in res:
        path.write_text("\n".join(L + [f"Not run: {res['error']} (usable {res['n_usable']} of {res['n']})."]) + "\n", encoding="utf-8")
        return
    L += [f"Input version: **{res['cut']}** ({res['cut_note']}).", ""]
    L += [f"Cases {res['n']} ({res['n_usable']} with usable pre-decision text); {res['folds']}-fold out-of-fold on dev; claimant base rate {100 * res['base_rate_claimant']:.1f}%.",
          f"Groups ({'ending tag ex_parte_decreed' if how == 'ending' else 'respondent-appearance extractor'}): {res['group_sizes']}."]
    if how == "appearance":
        L.append("**Caution:** the groups are defined by a feature the model also reads, so the default-group result is circular.")
    f = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    for g in ("all", "default", "contested"):
        L += ["", f"## {g}", "", "| model | n | accuracy | balanced acc. | macro-F1 | MCC |", "|---|---|---|---|---|---|"]
        for name, per in res["models"].items():
            m = per[g]
            L.append(f"| {name} | {m['n']} | {f(m['accuracy'])} | {f(m['balanced_accuracy'])} | {f(m['macro_f1'])} | {'n/a' if m['mcc'] is None else format(m['mcc'], '.2f')} |" if m else f"| {name} | 0 | n/a | n/a | n/a | n/a |")
    L += ["", "Reading: where the procedure-only row is close to an LLM system's row, that system's score is largely procedural status, not the merits. Balanced accuracy and MCC are undefined (n/a) inside a group that has one outcome class (default cases are almost all claimant wins)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ masking
def all_cue_patterns() -> list[tuple[str, str, re.Pattern]]:
    return [(g, n, rx) for g, lst in cue_registry().items() for n, rx in lst]


def mask_text(text: str | None) -> tuple[str, list[dict]]:
    """Remove every sentence that contains a cue. Returns (masked text, [{sentence, cues}]). Idempotent."""
    if not text:
        return text or "", []
    pats, kept, removed = all_cue_patterns(), [], []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not part.strip():
            continue
        cues = sorted({f"{g}:{n}" for g, n, rx in pats if rx.search(part)})
        if cues:
            removed.append({"sentence": part.strip(), "cues": cues})
        else:
            kept.append(part.strip())
    return " ".join(kept), removed


def mask_case(case: dict) -> dict:
    """Same schema as the input case. Changes only the model-facing inputs: the case description, the respondent-defence summary and the appearance flag."""
    c = copy.deepcopy(case)
    removed_all: list[dict] = []
    if isinstance(c.get("case_description"), str):
        c["case_description"], rem = mask_text(c["case_description"])
        removed_all += [{**r, "field": "case_description"} for r in rem]
    sig = c.get("signals")
    if isinstance(sig, dict) and isinstance(sig.get("respondent_defense_summary"), str):
        masked, rem = mask_text(sig["respondent_defense_summary"])
        sig["respondent_defense_summary"] = masked or None
        removed_all += [{**r, "field": "signals.respondent_defense_summary"} for r in rem]
    c["respondent_appeared"] = None
    c["_masked"] = {"removed": removed_all, "n_removed": len(removed_all), "appearance_flag_cleared": True}
    return c


# ------------------------------------------------------------------ decomposition
def correctness(cases: list[dict], preds: list) -> list[bool]:
    """Abstention, escalation or failure counts as wrong, as everywhere in Paper 1."""
    out = []
    for c, p in zip(cases, preds):
        a = p.get("claimant_prevailed_ai") if isinstance(p, dict) else None
        out.append(isinstance(a, bool) and a == c["y"])
    return out


def decompose_system(cases: list[dict], preds: list, how: str = "ending") -> dict | None:
    groups = [group_of(c, how) for c in cases]
    keep = [i for i, g in enumerate(groups) if g]
    if not keep:
        return None
    ok = correctness(cases, preds)
    n = len(keep)
    d = [i for i in keep if groups[i] == "default"]
    r = [i for i in keep if groups[i] == "contested"]
    acc = lambda idx: (sum(ok[i] for i in idx) / len(idx)) if idx else None  # noqa: E731
    sd, sr = len(d) / n, len(r) / n
    ad, ar = acc(d), acc(r)
    pooled = sum(ok[i] for i in keep) / n
    recon = sd * (ad or 0.0) + sr * (ar or 0.0)
    assert abs(pooled - recon) < 1e-9, (pooled, recon)             # the identity, checked on every call
    return {"n": n, "default_n": len(d), "contested_n": len(r), "default_share": sd, "contested_share": sr, "acc_default": ad, "acc_contested": ar, "pooled_accuracy": pooled,
            "default_contribution": sd * (ad or 0.0), "contested_contribution": sr * (ar or 0.0), "share_of_correct_from_default": (sd * (ad or 0.0) / pooled) if pooled else None}


def decompose(pred_doc: dict, how: str = "ending", systems: list[str] | None = None) -> dict:
    out = {}
    for s in systems or list(pred_doc["predictions"]):
        out[s] = decompose_system(pred_doc["cases"], pred_doc["predictions"][s], how)
    return out


def drop_table(orig: dict, masked: dict, how: str = "ending", systems: list[str] | None = None) -> dict:
    """Per system: accuracy original vs masked on the SAME cases, per group, with a paired exact interval on the difference in the share correct (bootstrap-free: Wilson-free normal approx on paired
    differences is avoided; the paired bootstrap of scripts/paper1_metrics is used)."""
    from scripts import paper1_metrics as pm

    ids_m = {c["case_id"]: i for i, c in enumerate(masked["cases"])}
    res = {}
    for s in systems or [k for k in orig["predictions"] if k in masked["predictions"]]:
        a_ok, b_ok, grp = [], [], []
        ok_o, ok_m = correctness(orig["cases"], orig["predictions"][s]), correctness(masked["cases"], masked["predictions"][s])
        for i, c in enumerate(orig["cases"]):
            j = ids_m.get(c["case_id"])
            g = group_of(c, how)
            if j is None or g is None:
                continue
            a_ok.append(ok_o[i]); b_ok.append(ok_m[j]); grp.append(g)  # noqa: E702
        res[s] = {}
        for g in ("default", "contested", "all"):
            idx = [i for i, x in enumerate(grp) if g == "all" or x == g]
            if len(idx) < 10:
                res[s][g] = {"n": len(idx), "drop": None}
                continue
            A, B = [a_ok[i] for i in idx], [b_ok[i] for i in idx]
            ci = pm.paired_diff_ci(A, B)
            res[s][g] = {"n": len(idx), "acc_original": sum(A) / len(A), "acc_masked": sum(B) / len(B), "drop": sum(A) / len(A) - sum(B) / len(B), "ci": ci}
    return res


def stacked_bar(dec: dict, path: Path, title: str = "Pooled accuracy = default share x default accuracy + contested share x contested accuracy") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [s for s, d in dec.items() if d]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.62 * len(names) + 2.5), 3.4))
    d = [100 * dec[s]["default_contribution"] for s in names]
    r = [100 * dec[s]["contested_contribution"] for s in names]
    ax.bar(names, d, color="#c07a00", label="from default cases")
    ax.bar(names, r, bottom=d, color="#1f4e79", label="from contested cases")
    for i, s in enumerate(names):
        ax.text(i, d[i] + r[i] + 1, f"{100 * dec[s]['pooled_accuracy']:.0f}%", ha="center", fontsize=7)
    ax.set_ylabel("share of all cases answered correctly (%)", fontsize=8)
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title(title, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def decompose_report(dec: dict, drops: dict | None, path: Path) -> None:
    p = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Decomposition of pooled accuracy by default vs contested cases", "", "Abstentions and failures count as wrong. default share x default accuracy + contested share x contested accuracy = pooled accuracy (asserted).", "",
         "| system | default share | default acc. | contested share | contested acc. | pooled acc. | share of correct answers from default cases |", "|---|---|---|---|---|---|---|"]
    for s, d in dec.items():
        if d:
            L.append(f"| {s} | {p(d['default_share'])} | {p(d['acc_default'])} | {p(d['contested_share'])} | {p(d['acc_contested'])} | {p(d['pooled_accuracy'])} | {p(d['share_of_correct_from_default'])} |")
    if drops:
        L += ["", "## Accuracy drop when procedural cues are masked (original minus masked, same cases)", "", "| system | group | n | original | masked | drop (95% CI) |", "|---|---|---|---|---|---|"]
        for s, per in drops.items():
            for g, v in per.items():
                if v.get("drop") is None:
                    L.append(f"| {s} | {g} | {v['n']} | n/a | n/a | n/a |")
                else:
                    ci = v["ci"]
                    L.append(f"| {s} | {g} | {v['n']} | {p(v['acc_original'])} | {p(v['acc_masked'])} | {100 * v['drop']:+.1f} pts ({100 * ci['lo']:+.1f} to {100 * ci['hi']:+.1f}) |")
        L += ["", "Reading: a larger drop on default than on contested cases means the system was using procedural status; equal drops mean the cues carried no special weight."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ audit: is every cue pre-decision?
def audit_text(text: str, reg=None) -> list[dict]:
    """Every cue match in the FULL text with: before/after the decision cut, decile of the judgment, and whether its sentence carries an operative-order marker."""
    reg = reg or cue_registry()
    cut = pre_cut(text)
    if cut is None:
        return []
    kept, off = cut
    cut_end = off + len(kept)
    sents = sentences(text)
    starts = [a for a, _b, _s in sents]
    ops = [bool(is_operative(s)) for _a, _b, s in sents]
    rows = []
    for g, lst in reg.items():
        for name, rx in lst:
            for m in rx.finditer(text):
                k = bisect.bisect_right(starts, m.start()) - 1
                in_sent = k >= 0 and m.start() < sents[k][1]
                rows.append({"group": g, "cue": name, "phrase": m.group(0).lower(), "pos_frac": m.start() / max(1, len(text)), "pre_cut": m.start() < cut_end,
                             "operative_sentence": bool(in_sent and ops[k]), "snippet": text[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")})
    return rows


def audit(texts: list[str]) -> dict:
    reg = cue_registry()
    agg: dict = {}
    n_usable = 0
    for t in texts:
        rows = audit_text(t, reg)
        if rows or pre_cut(t):
            n_usable += 1
        seen = set()
        for r in rows:
            a = agg.setdefault((r["group"], r["cue"]), {"matches": 0, "cases": set(), "pre_cut": 0, "post_cut": 0, "operative_sentence": 0, "deciles": [0] * 10, "phrases": collections.Counter(), "examples": []})
            a["matches"] += 1
            a["pre_cut"] += r["pre_cut"]; a["post_cut"] += (not r["pre_cut"]); a["operative_sentence"] += r["operative_sentence"]  # noqa: E702
            a["deciles"][min(9, int(r["pos_frac"] * 10))] += 1
            a["phrases"][r["phrase"]] += 1
            if len(a["examples"]) < 3 and r["pre_cut"] and not r["operative_sentence"]:
                a["examples"].append(r["snippet"])
            a["cases"].add(id(t))
    out = []
    for (g, cue), a in sorted(agg.items()):
        usable_pre = a["pre_cut"] - 0
        flag = []
        if a["matches"] and a["post_cut"] / a["matches"] > 0.5:
            flag.append("mostly after the decision cut (reasoning or operative part): used only when it also appears before the cut")
        if a["matches"] and a["operative_sentence"] / a["matches"] > 0.1:
            flag.append("often inside an operative-order sentence (those sentences are excluded from the features)")
        out.append({"group": g, "cue": cue, "matches": a["matches"], "cases_with_cue": len(a["cases"]), "pre_cut": a["pre_cut"], "post_cut": a["post_cut"], "operative_sentence": a["operative_sentence"],
                    "deciles": a["deciles"], "top_phrases": a["phrases"].most_common(5), "examples": a["examples"], "flags": flag, "usable_pre_cut": usable_pre})
    return {"n_texts": len(texts), "n_with_usable_pre_decision_text": n_usable, "cues": out}


def verify_invariant(text: str) -> list[str]:
    """Violations of 'features use only pre-cut, non-operative sentences'. Empty means clean. Recomputed independently of cue_features."""
    cut = pre_cut(text)
    if cut is None:
        return []
    kept, off = cut
    bad = []
    for a, b, s in sentences(kept):
        if is_operative(s) is None:
            continue
        for g, n, rx in all_cue_patterns():
            if rx.search(s):
                bad.append(f"operative sentence with cue {g}:{n}: {s.strip()[:100]}")
    return bad     # these sentences exist but are never read by cue_features; the list is informational for the audit report


def audit_report(a: dict, path: Path) -> None:
    L = ["# Cue audit: where each procedural cue occurs", "", f"Texts scanned {a['n_texts']}; with a usable pre-decision part {a['n_with_usable_pre_decision_text']}.",
         "The model features read ONLY text before the first decision marker (the cut) and skip any sentence containing an operative-order marker (`in the result`, `suit is decreed`, `directed to pay`, ...).", "",
         "| group | cue | cases | matches | before cut | after cut | in operative sentence | position by decile of judgment (0-9) | top phrases |", "|---|---|---|---|---|---|---|---|---|"]
    for c in a["cues"]:
        L.append(f"| {c['group']} | {c['cue']} | {c['cases_with_cue']} | {c['matches']} | {c['pre_cut']} | {c['post_cut']} | {c['operative_sentence']} | {' '.join(map(str, c['deciles']))} | {'; '.join(f'{p} ({n})' for p, n in c['top_phrases'])} |")
    L += ["", "## Flags", ""]
    flagged = [c for c in a["cues"] if c["flags"]]
    L += [f"* **{c['group']}: {c['cue']}**: " + "; ".join(c["flags"]) for c in flagged] or ["None."]
    L += ["", "## Example snippets (before the cut, not operative)", ""]
    for c in a["cues"]:
        for ex in c["examples"][:2]:
            L.append(f"* {c['group']} / {c['cue']}: ...{ex}...")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ cli
def _load(pred_path: str, cases_path: str | None):
    doc = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    raw = {}
    if cases_path:
        recs = json.loads(Path(cases_path).read_text(encoding="utf-8"))
        raw = {r["case_id"]: r for r in (recs.values() if isinstance(recs, dict) else recs) if isinstance(r, dict) and r.get("case_id")}
    return doc, raw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "mask", "audit", "decompose"):
        p = sub.add_parser(name)
        p.add_argument("--predictions", required=True, help="predictions.json from paper1_district_dev / paper1_hc_dev (cases with y, ending, ... and per-system predictions)")
        p.add_argument("--cases", help="case records in the original format (raw text lookup; eval_judgments_with_signals.json)")
        p.add_argument("--out", required=True)
        p.add_argument("--group", choices=["ending", "appearance"], default="ending")
        if name == "probe":
            p.add_argument("--cut", choices=list(INPUT_CUTS), default="just_before_judgment", help="input version; the registered procedure-only model uses just_before_judgment")
        if name == "decompose":
            p.add_argument("--masked-predictions")
            p.add_argument("--systems", nargs="+")
        if name == "audit":
            p.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc, raw = _load(a.predictions, getattr(a, "cases", None))

    if a.cmd == "probe":
        rows = build_table(doc, raw, a.group, a.cut)
        res = probe(rows, cut=a.cut)
        (out / "procedure_only.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        probe_report(res, a.group, out / "PROCEDURE_ONLY.md")
        print(json.dumps(res.get("models", res), indent=1)[:1800])
        return 0
    if a.cmd == "mask":
        ids = {c["case_id"] for c in doc["cases"]}
        masked = [mask_case(c) for cid, c in raw.items() if cid in ids]
        (out / "masked_cases.json").write_text(json.dumps(masked, ensure_ascii=False), encoding="utf-8")
        (out / "inputs_at_filing.json").write_text(json.dumps(masked, ensure_ascii=False), encoding="utf-8")
        before = [{**c, "_input_cut": "just_before_judgment"} for cid, c in raw.items() if cid in ids]
        (out / "inputs_just_before_judgment.json").write_text(json.dumps(before, ensure_ascii=False), encoding="utf-8")
        (out / "empty_appearance.json").write_text("{}", encoding="utf-8")
        ledger = collections.Counter(cue for c in masked for r in c["_masked"]["removed"] for cue in r["cues"])
        (out / "masking_ledger.json").write_text(json.dumps({"cases": len(masked), "cases_with_removal": sum(1 for c in masked if c["_masked"]["n_removed"]),
                                                             "sentences_removed": sum(c["_masked"]["n_removed"] for c in masked), "by_cue": dict(ledger)}, indent=1), encoding="utf-8")
        print(f"masked {len(masked)} cases -> {out / 'masked_cases.json'}; ledger {out / 'masking_ledger.json'}")
        return 0
    if a.cmd == "audit":
        texts = [t for t in (load_raw(rc) for cid, rc in list(raw.items())[: a.limit]) if t]
        res = audit(texts)
        (out / "cue_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        audit_report(res, out / "CUE_AUDIT.md")
        print(f"audited {res['n_texts']} texts; report {out / 'CUE_AUDIT.md'}")
        return 0
    if a.cmd == "decompose":
        dec = decompose(doc, a.group, a.systems)
        drops = None
        if a.masked_predictions:
            masked = json.loads(Path(a.masked_predictions).read_text(encoding="utf-8"))
            drops = drop_table(doc, masked, a.group, a.systems)
        (out / "decomposition.json").write_text(json.dumps({"decomposition": dec, "drops": drops}, indent=1, default=str), encoding="utf-8")
        decompose_report(dec, drops, out / "DECOMPOSITION.md")
        stacked_bar(dec, out / "decomposition_stacked.png")
        print(f"wrote {out / 'DECOMPOSITION.md'} and decomposition_stacked.png")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
