"""Shared helpers for the eCourts mirror samplers (D2-large, Paper 2 hearing history). 24 Nov 2026.

The earlier samplers (`ecourts_disp_random.py`, `ecourts_history_pilot.py`) skipped a year/state parquet file SILENTLY on any read error (`except Exception: continue`), so a transient network
failure quietly shrank the list of eligible court complexes. `read_parquet_rows` below retries, treats only "the file does not exist" as a legitimate skip (and logs it), and raises on every
other failure. `tests/test_ecourts_common.py` covers it.

DEV ONLY use: callers keep only dev case ids; no party, advocate or judge field is ever kept here.
"""
from __future__ import annotations

import io
import math
import os
import time


class FileReadError(RuntimeError):
    """A file that exists in the mirror could not be read after the retries (never skipped silently)."""


def _is_missing(exc: Exception) -> bool:
    code = str(((getattr(exc, "response", None) or {}).get("Error") or {}).get("Code", ""))
    return code in {"NoSuchKey", "404", "NotFound"}


def read_parquet_rows(get, key: str, columns: list[str], retries: int = 3, wait: float = 5.0, log=None, parse=None):
    """Return the parquet file's rows (list of dicts) or None when the key does not exist. Raise FileReadError after `retries` failed attempts of any other kind (network, corrupt file)."""
    import pyarrow.parquet as pq

    parse = parse or (lambda b: pq.read_table(io.BytesIO(b), columns=columns).to_pylist())
    last = None
    for attempt in range(1, retries + 1):
        try:
            return parse(get(key))
        except RuntimeError:
            raise                                   # the download cap: never swallowed
        except Exception as exc:  # noqa: BLE001
            if _is_missing(exc):
                if log:
                    log(f"missing in the mirror (skipped, not an error): {key}")
                return None
            last = exc
            if log:
                log(f"read failed ({attempt}/{retries}) {key}: {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(wait * attempt)
    raise FileReadError(f"could not read {key} after {retries} attempts: {type(last).__name__}: {last}")


def pps(items, weights, k, rng):
    """Probability-proportional-to-size draw without replacement."""
    items, weights, out = list(items), list(weights), []
    for _ in range(min(k, len(items))):
        t = rng.uniform(0, sum(weights))
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if t <= acc:
                out.append(items.pop(i))
                weights.pop(i)
                break
    return out


def walk_tar(get, key: str, targets: set[str], max_headers: int = 40000):
    """Find the byte offsets of the wanted members of a tar by reading only the 512-byte headers (ranged reads). Returns ({name: (data_offset, size)}, headers_read)."""
    off, found, headers = 0, {}, 0
    while headers < max_headers and len(found) < len(targets):
        h = get(key, f"bytes={off}-{off + 511}")
        headers += 1
        if not h.strip(b"\0"):
            break
        nm = os.path.basename(h[:100].split(b"\0")[0].decode("utf-8", "replace"))
        sz = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
        if nm in targets:
            found[nm] = (off + 512, sz)
        off += 512 + math.ceil(sz / 512) * 512
    return found, headers
