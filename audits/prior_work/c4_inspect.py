"""C4 step 1 (registration entries DL1): structure of the four downloaded public test files. Descriptive only; reads files, executes nothing.

  python -I audits/prior_work/c4_inspect.py        (run with -I: the downloaded files are untrusted data)
Reads backend/data_cache/prior_work_downloads/*/ . Prints columns, row counts and label counts; lists zip members (flags absolute or '..' paths).
"""
import collections
import csv
import sys
import zipfile
from pathlib import Path

csv.field_size_limit(sys.maxsize)
BASE = Path(__file__).resolve().parents[2] / "backend" / "data_cache" / "prior_work_downloads"


def inspect_csv(path: Path) -> None:
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        rows = 0
        lens = collections.defaultdict(int)
        counts = {c: collections.Counter() for c in cols}
        for r in rows_iter(rd):
            rows += 1
            for c in cols:
                v = r.get(c) or ""
                lens[c] += len(v)
                if len(v) < 40:
                    counts[c][v] += 1
    print(f"\n== {path.relative_to(BASE)}  rows={rows}")
    for c in cols:
        small = counts[c].most_common(6)
        distinct_small = len(counts[c])
        print(f"   {c!r:40} mean_len={lens[c] / max(rows, 1):10.0f}  short-value counts (top): {small if distinct_small <= 12 else '(many)'}")


def rows_iter(rd):
    for r in rd:
        yield r


def inspect_zip(path: Path) -> None:
    z = zipfile.ZipFile(path)
    infos = z.infolist()
    print(f"\n== {path.relative_to(BASE)}  members={len(infos)}  uncompressed={sum(i.file_size for i in infos):,} bytes")
    bad = [i.filename for i in infos if i.filename.startswith(("/", "\\")) or ".." in Path(i.filename).parts]
    print("   unsafe member names:", bad or "none")
    for i in infos[:8]:
        print(f"   {i.filename}  {i.file_size:,}")


for p in sorted(BASE.rglob("*.csv")):
    inspect_csv(p)
for p in sorted(BASE.rglob("*.zip")):
    inspect_zip(p)
