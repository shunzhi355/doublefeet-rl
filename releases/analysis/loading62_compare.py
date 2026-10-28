"""Summarize all48 recorded three-policy loading comparisons, no new simulation."""

import hashlib
import json
import statistics
from pathlib import Path

path = Path("C:/Users/user/AppData/Local/Temp/doublefeet-loading62-review-full.json")
raw = path.read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "d36714b6fc69958b7abf572486767e68bee6f350dab9d3bdc7a2da872e81b61d"
)
review = json.loads(raw)
assert review["all144_starts_reviewed"] and len(review["results"]) == 12
assert sum(r["survivors"] for r in review["results"]) == 144
rows = []
for case in review["comparisons"]:
    envs = case["per_environment"]
    assert [e["index"] for e in envs] == list(range(len(envs)))
    values = {}
    for key in envs[0]["deltas"]:
        item = {}
        for label in ("61", "62a", "62b", "b_minus_a", "b_minus61"):
            data = [e["deltas"][key][label] for e in envs]
            item[label] = dict(
                mean=statistics.fmean(data),
                median=statistics.median(data),
                minimum=min(data),
                maximum=max(data),
            )
            if label.startswith("b_minus"):
                item[label].update(
                    lower=sum(x < 0 for x in data),
                    equal=sum(x == 0 for x in data),
                    higher=sum(x > 0 for x in data),
                )
        values[key] = item
    rows.append(dict(case=case["case"], triplets=len(envs), metrics=values))
assert sum(r["triplets"] for r in rows) == 48
print(
    json.dumps(
        dict(
            review_sha256=hashlib.sha256(raw).hexdigest(),
            manifest_sha256=review["manifest_sha256"],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            all48_triplets_included=True,
            rows=rows,
            accepted=False,
            hardware_qualified=False,
            scope="Descriptive maxima per original first episode; no calibrated safety "
            "threshold, new gate, or causal attribution.",
        )
    )
)
