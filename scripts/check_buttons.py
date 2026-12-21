"""Recount the exploratory button subset in the MISIS draft from the saved scores."""
import csv
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "results/paired"
ids = {s["id"] for s in json.loads((root / "design.json").read_text("utf-8")) if s["role"] == "btn"}
assert len(ids) == 27
with (root / "challenge.csv").open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))
for run, expected in enumerate([(21, 25, 2), (22, 26, 1), (19, 26, 1)]):
    cases = [r for r in rows if r["model"] == f"pair_s{run}" and r["id"] in ids]
    assert len(cases) == len(ids) and {r["id"] for r in cases} == ids
    hits = {r["id"] for r in cases if float(r["target"]) >= .03}
    alerts = {r["id"] for r in cases if float(r["benign"]) >= .03}
    result = len(hits), len(alerts), len(hits - alerts)
    assert result == expected, result
    print(run, "hits, controls with alerts, joint successes", result)
