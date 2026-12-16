"""E1 add-on (docs/paper/PREREGISTRATION.md, 24 Nov 2026 14:52 entry): list the civil cases of a state that have judgment PDFs in the mirror (metadata + tar indexes only; no PDF is read) and write the member map used by
scripts.e1_delhi_fetch (which is parameterised by E1_STATE, E1_YEARS, E1_DIR). Civil = registered civil set plus the six codes of the 13:43 entry, compared after removing dots and spaces.

Run (from backend/):  python -m scripts.e1_state_prep <state> <years comma-separated> <out dir name>      e.g.  3 2024,2025,2026 e1_karnataka
Output: data_cache/paper1/<out dir>/member_map.json and a count summary on stdout (cases, members, estimated GB at the mirror's 183 KB per member).
"""
from __future__ import annotations

import collections
import io
import json
import re
import sys
from pathlib import Path

import boto3
import pyarrow.parquet as pq
from botocore import UNSIGNED
from botocore.config import Config

DATA = Path(__file__).resolve().parent.parent / "data_cache"
B = "indian-district-court-judgments-test"
CIVIL = {"CS", "CSSCJ", "CSDJ", "CS(COMM)", "CS(COMM.)", "CSDJADJ", "CIVSUIT", "RCARC", "OS", "CIVILSUIT", "TITLESUIT", "RCS", "MONEYSUIT", "SPLCS"}


def norm(code: str) -> str:
    return code.replace(".", "").replace(" ", "").upper()


def main(state: int, years: list[int], out_name: str) -> int:
    out = DATA / "paper1" / out_name
    out.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, read_timeout=60, retries={"max_attempts": 4}), region_name="ap-south-1")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    frozen = set(man["dev_ids"]) | set(man["test_ids"])
    cases, used = {}, 0
    for y in years:
        try:
            b = s3.get_object(Bucket=B, Key=f"metadata/parquet/year={y}/state={state}/cases.parquet")["Body"].read()
        except Exception:  # noqa: BLE001
            print(f"year {y}: no metadata file (skipped)")
            continue
        used += len(b)
        for r in pq.read_table(io.BytesIO(b), columns=["case_no", "case_type", "district_code", "complex_code", "final_orders", "has_pdf", "cino"]).to_pylist():
            if norm(str(r["case_type"]).split(" - ")[0].strip()) in CIVIL and str(r["has_pdf"]) == "True" and str(r["final_orders"]).isdigit() and int(r["final_orders"]) > 0 and "DC-EVAL-" + str(r["cino"]) not in frozen:
                cases[(y, str(r["district_code"]), str(r["complex_code"]), str(r["case_no"]))] = r
    print(f"state {state}: civil cases with a final order and a PDF flag: {len(cases):,} (metadata {used / 1e6:.1f} MB)")
    members, idx_bytes, total_members = {}, 0, 0
    for (y, d, c) in sorted({k[:3] for k in cases}):
        try:
            raw = s3.get_object(Bucket=B, Key=f"data/tar/year={y}/state={state}/district={d}/complex={c}/data.index.json")["Body"].read()
        except Exception:  # noqa: BLE001
            continue
        idx_bytes += len(raw)
        toks = collections.defaultdict(list)
        for p in json.loads(raw)["parts"]:
            for f in p["files"]:
                total_members += 1
                m = re.match(r"orders_\d+_(\d+)_(\d+)\.pdf$", f)
                if m:
                    toks[m.group(1)].append((p["name"], f, int(m.group(2))))
        for k in [k for k in cases if k[:3] == (y, d, c)]:
            if k[3] in toks:
                members[k] = toks[k[3]]
    n_mem = sum(len(v) for v in members.values())
    print(f"cases with members in the tars: {len(members):,}; members: {n_mem:,}; estimated read {n_mem * 183e3 / 1e9:.2f} GB; index {idx_bytes / 1e6:.1f} MB; complexes {len({k[:3] for k in members})}")
    (out / "member_map.json").write_text(json.dumps({"|".join(map(str, k)): v for k, v in members.items()}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]), [int(y) for y in sys.argv[2].split(",")], sys.argv[3]))
