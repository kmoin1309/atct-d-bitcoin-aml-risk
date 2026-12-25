"""Fixed RF specification, retrospective evaluation at three later origins."""

import json
from pathlib import Path
import run_v2_leakage_sensitivity as audit
from atct.baselines import ExpandingWindowRF
from sklearn.metrics import average_precision_score

audit._init_worker()
data = audit._W_DATA
rows = []
for width, subset in [(18, "tx_only_18"), (48, "causal_48")]:
    for end, last in [(34, 38), (38, 42), (42, 46), (45, 49)]:
        train = audit._make_batch(
            data,
            [s for s in data.snapshots if s.timestamp <= end],
            audit.SUBSETS[subset],
        )
        test = audit._make_batch(
            data,
            [s for s in data.snapshots if end < s.timestamp <= last],
            audit.SUBSETS[subset],
        )
        model = ExpandingWindowRF(trees=300, seed=7, min_samples_leaf=5).fit(train, end)
        ap = average_precision_score(test.labels, model.predict_proba_array(test.raw))
        rows.append(dict(width=width, end=end, last=last, ap=float(ap)))
        print(rows[-1], flush=True)
Path(__file__).with_name("origins.json").write_text(json.dumps(rows, indent=2))
