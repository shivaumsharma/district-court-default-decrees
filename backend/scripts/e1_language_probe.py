"""E1 step (a): how many English civil judgments does each candidate state have? (docs/paper/PREREGISTRATION.md, 24 Nov 2026 13:13 entry and the 13:20 amendment). No outcome, tag, party name or judge name is read
or kept; only characters, script shares and the presence of a text layer per sampled PDF. Text layer only (PyMuPDF), no OCR, no LLM. Download cap 600 MB. Seed 20261125.

Run (from backend/):  python -u -m scripts.e1_language_probe
Output: data_cache/paper1/review_fixes/e1_language_probe.json and E1_LANGUAGE_PROBE.md
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

sys.path.insert(0, ".")
from scripts import ecourts_common as ec  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "review_fixes"
B = "indian-district-court-judgments-test"
SEED, CAP, YEARS = 20261125, 600e6, (2024, 2025, 2026)
# copied from scripts/source_district_court_judgments.py (CIVIL_CASE_TYPE_CODES and STATE_CIVIL_CASE_TYPE_CODES)
CIVIL = {"CS", "CS SCJ", "CS DJ", "CS (COMM)", "CS (COMM.)", "CS DJ ADJ", "CIV SUIT", "RC ARC"}
STATE_CIVIL = {"29": {"OS"}, "2": {"OS"}, "8": {"TITLE SUIT"}}
EXCLUDE_STATES = {2, 29}
EXT = os.environ.get("E1_EXT") == "1"                  # pass (a2), 13:43 entry: the code set extended by the exact codes below
EXT_CODES = {"OS", "CIVILSUIT", "TITLESUIT", "RCS", "MONEYSUIT", "SPLCS"}
SUFFIX = "_ext" if EXT else ""


def norm(code: str) -> str:
    return code.replace(".", "").replace(" ", "").upper()
NEED_STATE_CASES, PER_STATE, COMPLEXES, PER_COMPLEX = 1500, 40, 4, 10


def code_of(case_type: str) -> str:
    return str(case_type or "").split(" - ")[0].strip().upper()


def script_shares(text: str) -> dict:
    latin = indic = other = 0
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("LATIN"):
            latin += 1
        elif any(name.startswith(p) for p in ("DEVANAGARI", "TELUGU", "TAMIL", "KANNADA", "MALAYALAM", "BENGALI", "GUJARATI", "GURMUKHI", "ORIYA", "ODIA", "SINHALA")):
            indic += 1
        else:
            other += 1
    tot = latin + indic + other
    return {"alpha_chars": tot, "latin_share": round(latin / tot, 4) if tot else None, "indic_share": round(indic / tot, 4) if tot else None}


def main() -> int:
    import fitz

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, read_timeout=60, retries={"max_attempts": 3}), region_name="ap-south-1")
    used = {"bytes": 0}

    def get(key, rng_=None):
        kw = {"Bucket": B, "Key": key}
        if rng_:
            kw["Range"] = rng_
        b = s3.get_object(**kw)["Body"].read()
        used["bytes"] += len(b)
        if used["bytes"] > CAP:
            raise RuntimeError("download cap reached")
        return b

    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    frozen = set(man["dev_ids"]) | set(man["test_ids"])
    rng = random.Random(SEED)
    have_tar = collections.defaultdict(set)        # (year, state) -> {(district, complex)} with a data.index.json
    states = collections.defaultdict(set)
    for y in YEARS:
        r = s3.list_objects_v2(Bucket=B, Prefix=f"data/tar/year={y}/", Delimiter="/")
        for p in r.get("CommonPrefixes", []):
            st = int(p["Prefix"].split("state=")[1].strip("/"))
            if st not in EXCLUDE_STATES:
                states[st].add(y)
    print(f"states with PDF tars in {YEARS}: {len(states)}", flush=True)
    meta, names, topcodes = collections.defaultdict(list), {}, collections.defaultdict(collections.Counter)
    for st, ys in sorted(states.items()):
        for y in sorted(ys):
            rows = ec.read_parquet_rows(get, f"metadata/parquet/year={y}/state={st}/cases.parquet", ["case_no", "case_type", "state_name", "district_code", "complex_code", "final_orders", "has_pdf", "cino"], log=lambda m: print("  " + m, flush=True))
            if rows is None:
                continue
            tars = set()
            tok = None
            while True:
                kw = {"Bucket": B, "Prefix": f"data/tar/year={y}/state={st}/", "MaxKeys": 1000}
                if tok:
                    kw["ContinuationToken"] = tok
                r = s3.list_objects_v2(**kw)
                for o in r.get("Contents", []):
                    m = re.search(r"district=([^/]+)/complex=([^/]+)/data\.index\.json$", o["Key"])
                    if m:
                        tars.add((m.group(1), m.group(2)))
                tok = r.get("NextContinuationToken")
                if not tok:
                    break
            have_tar[(y, st)] = tars
            codes = CIVIL | STATE_CIVIL.get(str(st), set())
            codes_n = {norm(c) for c in codes} | (EXT_CODES if EXT else set())
            for r in rows:
                names[st] = r["state_name"]
                topcodes[st][code_of(r["case_type"])] += 1
                if (norm(code_of(r["case_type"])) in codes_n if EXT else code_of(r["case_type"]) in codes) and str(r["has_pdf"]) == "True" and str(r["final_orders"]).isdigit() and int(r["final_orders"]) > 0 and (str(r["district_code"]), str(r["complex_code"])) in tars \
                        and ("DC-EVAL-" + str(r["cino"])) not in frozen:
                    meta[st].append((y, str(r["district_code"]), str(r["complex_code"]), str(r["case_no"])))
        print(f"state {st} ({names.get(st)}): civil cases with a PDF tar {len(meta[st])}; {used['bytes'] / 1e6:.0f} MB so far", flush=True)
    summary = {"states": {}, "bytes_read_mb_metadata": round(used["bytes"] / 1e6, 1)}
    cand = [st for st in meta if len(meta[st]) >= NEED_STATE_CASES]
    for st in sorted(states):
        summary["states"][str(st)] = {"name": names.get(st), "years_with_tars": sorted(states[st]), "civil_cases_with_pdf_tar": len(meta[st]), "candidate": st in cand, "top_case_type_codes": topcodes[st].most_common(10)}
    stopped = None
    for st in sorted(cand):
        by_cx = collections.defaultdict(list)
        for y, d, c, cn in meta[st]:
            by_cx[(y, d, c)].append(cn)
        order, files, picks, cov = ec.pps(list(by_cx), [len(v) for v in by_cx.values()], len(by_cx), rng), [], [], {"complexes_tried": 0, "cases_in_tried_complexes": 0, "cases_with_a_pdf_member": 0}
        try:
            for (y, d, c) in order:
                if len(picks) >= COMPLEXES or cov["complexes_tried"] >= 12:
                    break
                base = f"data/tar/year={y}/state={st}/district={d}/complex={c}/"
                idx = json.loads(get(base + "data.index.json"))
                cov["complexes_tried"] += 1
                tokmap = {}
                for part in idx["parts"]:
                    for f in part["files"]:
                        for tkn in re.split(r"[_.]", f):
                            if len(tkn) >= 10 and tkn.isdigit():
                                tokmap.setdefault(tkn, (part["name"], f))
                cov["cases_in_tried_complexes"] += len(by_cx[(y, d, c)])
                have = [cn for cn in by_cx[(y, d, c)] if cn in tokmap]
                cov["cases_with_a_pdf_member"] += len(have)
                if not have:
                    continue                                    # metadata says a PDF exists, the tar does not hold it (known gap of the mirror); try the next complex
                picks.append((y, d, c))
                want = rng.sample(have, min(PER_COMPLEX, len(have)))
                by_part = collections.defaultdict(dict)
                for cn in want:
                    pname, fname = tokmap[cn]
                    by_part[pname][fname] = cn
                for pname, tgt in by_part.items():
                    found, _h = ec.walk_tar(get, base + pname, set(tgt), max_headers=6000)
                    for nm, (o, sz) in found.items():
                        pdf = get(base + pname, f"bytes={o}-{o + sz - 1}")
                        try:
                            doc = fitz.open(stream=pdf, filetype="pdf")
                            text = "".join(p.get_text() for p in doc)
                            pages = len(doc)
                            doc.close()
                        except Exception:  # noqa: BLE001
                            text, pages = "", 0
                        ss = script_shares(text)
                        files.append({"year": y, "chars": len(text.strip()), "pages": pages, "has_text_layer": len(text.strip()) >= 200, **ss})
        except RuntimeError as e:
            stopped = str(e)
        english = [f for f in files if f["chars"] >= 800 and (f["latin_share"] or 0) >= 0.85]
        indic = [f for f in files if f["chars"] >= 800 and (f["indic_share"] or 0) >= 0.5]
        notext = [f for f in files if not f["has_text_layer"]]
        summary["states"][str(st)]["sample"] = {"files": len(files), "english": len(english), "indic_script": len(indic), "no_text_layer": len(notext), "complexes": [list(p) for p in picks], "pdf_member_coverage": cov,
                                                "english_share": round(len(english) / max(1, len(files)), 3),
                                                "estimated_english_civil_suits_with_pdf": round(len(meta[st]) * (cov["cases_with_a_pdf_member"] / max(1, cov["cases_in_tried_complexes"])) * (len(english) / max(1, len(files))))}
        print(f"state {st} ({names.get(st)}): {len(files)} PDFs, English {len(english)}, Indic {len(indic)}, no text layer {len(notext)}", flush=True)
        if stopped:
            break
    summary["stopped"], summary["bytes_read_mb_total"] = stopped, round(used["bytes"] / 1e6, 1)
    (OUT / f"e1_language_probe{SUFFIX}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    L = ["# E1 step (a): language of the judgments in the candidate states (text layer only; 40 PDFs per state; no outcomes read)", "",
         f"Metadata years {YEARS}; states with PDF tars in those years (AP and Telangana excluded): {len(states)}; candidates (at least {NEED_STATE_CASES:,} civil-coded cases with a final order, a PDF and a tar): {len(cand)}. MB read: {summary['bytes_read_mb_total']}. Stopped: {stopped}.", "",
         "| state | name | years with PDFs | civil cases with PDF tar | sampled | English | Indic script | no text layer | civil cases whose PDF is in the tar (tried complexes) |", "|---|---|---|---|---|---|---|---|---|"]
    for st, d in sorted(summary["states"].items(), key=lambda kv: -kv[1]["civil_cases_with_pdf_tar"]):
        s = d.get("sample")
        L.append(f"| {st} | {d['name']} | {d['years_with_tars']} | {d['civil_cases_with_pdf_tar']:,} | {s['files'] if s else ''} | {s['english'] if s else ''} | {s['indic_script'] if s else ''} | {s['no_text_layer'] if s else ''} | {(str(round(100 * s['pdf_member_coverage']['cases_with_a_pdf_member'] / max(1, s['pdf_member_coverage']['cases_in_tried_complexes']), 1)) + '%') if s else ''} |")
    L += ["", "Most common case-type codes per state (information only; the registered civil set is the one used for the counts):", ""]
    for st, d in sorted(summary["states"].items(), key=lambda kv: -kv[1]["civil_cases_with_pdf_tar"]):
        L.append(f"* {st} {d['name']}: " + ", ".join(f"{c} ({n:,})" for c, n in d["top_case_type_codes"]))
    (OUT / f"E1_LANGUAGE_PROBE{SUFFIX.upper()}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
