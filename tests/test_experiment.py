from atct.experiment import run_experiment


def test_small_protocol_executes():
    config = {
        "experiment": {"name": "test", "seeds": [2], "output_dir": "results/test"},
        "stream": {"snapshots": 18, "nodes": 18, "drift_at": 10, "train_end": 7, "validation_end": 10},
        "model": {"retrain_window": 6, "trees": 10},
        "drift": {"reference_window": 4, "recent_window": 2, "threshold": 0.1},
        "ablation": {"rewiring_fraction": 0.2},
    }
    frame, summary = run_experiment(config)
    assert len(frame) == 1
    assert "adaptive_minus_static_f1" in summary
