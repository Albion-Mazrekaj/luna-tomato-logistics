"""Locked merge-on-write into trajectories_gtogeo.json, so several passes can add records without clobbering."""
import json, os, time
from pathlib import Path


def merge_save(out: Path, e: int, l: int, recs: list[dict]) -> int:
    """Add ``recs`` for pair (e, l) under the next free "e,l[#k]" keys; skip exact duplicates. Returns # added."""
    if not recs:
        return 0
    lock = out.with_suffix(".lock")
    for _ in range(3000):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            time.sleep(0.1)
    try:
        data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        base = f"{e},{l}"
        have = {(round(v["dv"], 3), round(v["tof_days"], 3)) for k, v in data.items() if k.split("#")[0] == base}
        added = 0
        for r in recs:
            sig = (round(r["dv"], 3), round(r["tof_days"], 3))
            if sig in have:
                continue
            k = 1
            while (base if k == 1 else f"{base}#{k}") in data:
                k += 1
            data[base if k == 1 else f"{base}#{k}"] = r
            have.add(sig)
            added += 1
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        for _ in range(200):  # a reader holding the file open on Windows blocks the replace briefly
            try:
                tmp.replace(out)
                break
            except PermissionError:
                time.sleep(0.25)
        return added
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
