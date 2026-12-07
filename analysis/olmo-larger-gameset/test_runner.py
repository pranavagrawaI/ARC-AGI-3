"""Unit tests for the OLMo ARC-AGI-3 runner and power-law KL learning-rate fitter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import runner  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fit_kl_learning_rate",
    REPO_ROOT / "analysis" / "cognitive-map-derisk" / "fit_kl_learning_rate.py",
)
assert _spec and _spec.loader
fit_kl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit_kl)


def test_parse_discrete_action():
    text = "The player moved up and hit a wall, so try moving right.\nAction: RIGHT\n"
    aid, data, thought, act_str = runner.parse_action_from_text(text, [1, 2, 3, 4])
    assert aid == 4
    assert data is None
    assert "hit a wall" in thought
    assert act_str == "RIGHT"


def test_parse_click_action_and_clamp():
    text = "Click object 0.\nAction: CLICK 18, 99\n"
    aid, data, thought, act_str = runner.parse_action_from_text(text, [6])
    assert aid == 6
    assert data == {"x": 18, "y": 63}
    assert "object 0" in thought


def test_parse_rejects_unavailable_action():
    text = "Try clicking.\nAction: CLICK 10 10\n"
    aid, data, _, _ = runner.parse_action_from_text(text, [1, 2, 3, 4])
    assert aid is None
    assert data is None


def test_summarize_observation_detects_object_and_diff():
    g0 = np.zeros((64, 64), dtype=np.int32)
    g0[10:14, 20:24] = 8
    g1 = np.zeros((64, 64), dtype=np.int32)
    g1[12:16, 20:24] = 8
    text, objs, changed = runner.summarize_observation(
        g1, g0, [1, 2, 3, 4, 6], levels_completed=1, win_levels=8, state_name="NOT_FINISHED", step_idx=3
    )
    assert changed == 16
    assert len(objs) == 1
    assert objs[0]["color"] == 8
    assert "Levels: 1/8" in text
    assert "CLICK <x> <y>" in text


def test_compute_rhae_matches_baseline_ratio():
    # Win 1 of 2 levels (weights 1, 2 -> total 3) with exact baseline actions -> 1/3
    score = runner.compute_rhae(1, 2, [20], [20, 40])
    assert abs(score - (1.0 / 3.0)) < 1e-9
    # Twice as many actions -> (20/40)^2 = 0.25 -> 0.25/3
    score_slow = runner.compute_rhae(1, 2, [40], [20, 40])
    assert abs(score_slow - (0.25 / 3.0)) < 1e-9


def test_power_law_fit_recovers_synthetic_parameters():
    t = np.geomspace(1.0, 4000.0, 60)
    y = 0.8 * np.power(t, -0.4) + 0.05
    res = fit_kl.fit_curve(t, y)
    assert res["converged"] is True
    assert abs(res["a"] - 0.8) < 1e-3
    assert abs(res["b"] - 0.4) < 1e-3
    assert abs(res["c"] - 0.05) < 1e-3
    assert res["r2"] > 0.9999


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
