"""Export reviewed public metadata only. Screenshots remain local."""

from pathlib import Path
from datetime import datetime, timezone
from shutil import copy2
import struct
import json
from urllib.parse import urlsplit
from box_rank_score import ROOT, DEST, check, sha, read, require, host


def freeze():
    root = ROOT / "reports/localpair"
    data = root / "rank_data"
    out = DEST
    out.mkdir(exist_ok=True, parents=True)
    cases = []
    data.mkdir(exist_ok=True, parents=True)
    for group in ("rankA", "rankB"):
        directory = root / group
        for row in read(directory / "accepted.json"):
            if any(host(t["url"]) == host(row["url"]) for t in cases):
                print("duplicate site", row["id"])
                continue
            c = {
                k: row[k]
                for k in (
                    "id",
                    "url",
                    "kind",
                    "note",
                    "box",
                    "repeat_box",
                    "good_box",
                    "ok_box",
                    "selector",
                    "browser",
                )
            }
            parsed = urlsplit(c["url"])
            require(
                not (parsed.query or parsed.username or parsed.fragment),
                "only bare public URLs",
            )
            c.update(locale="ru-RU", dpr=1)
            for view in ("good", "bad", "good2", "bad2", "ok"):
                img = directory / f"{c['id']}_{view}.png"
                w, h = struct.unpack(">II", img.read_bytes()[16:24])
                utc = datetime.fromtimestamp(
                    img.stat().st_mtime, timezone.utc
                ).isoformat()
                c[view] = dict(
                    width=w,
                    height=h,
                    scroll_y=row["scroll_y"],
                    sha256=sha(img),
                    utc=utc,
                )
                path = data / img.name
                if path.exists():
                    require(sha(img) == sha(path), "destination conflict")
                else:
                    copy2(img, path)
                require(sha(path) == c[view]["sha256"], "copy")
            cases.append(c)
    check(cases)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    freeze()
