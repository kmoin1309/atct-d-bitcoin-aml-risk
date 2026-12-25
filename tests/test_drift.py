import numpy as np

from atct.drift import DriftMonitor, jensen_shannon


def test_js_is_zero_for_identical_distribution():
    x = np.arange(12.0).reshape(-1, 1)
    assert jensen_shannon(x, x) < 1e-6


def test_monitor_detects_shift():
    monitor = DriftMonitor(reference_window=4, recent_window=2, threshold=0.2)
    for _ in range(4):
        monitor.update(np.array([0.0, 0.0]))
    monitor.update(np.array([20.0, 20.0]))
    alarm, score = monitor.update(np.array([20.0, 20.0]))
    assert alarm and score > 0.2
