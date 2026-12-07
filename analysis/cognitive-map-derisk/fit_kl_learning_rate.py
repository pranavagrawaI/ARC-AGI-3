"""Fit power-law learning curves KL(t) = a * t^(-b) + c to OLMo in-context HMM trajectories.

Reads per-sequence cached forward passes (*.meta.npz) from CACHE (or --cache-dir),
computes exact step-by-step KL_restr(t) and KL_full(t) against the Bayesian HMM
predictor, and fits KL(t) = a * t^(-b) + c via scipy.optimize.curve_fit on both
raw positions (t = 1..N) and bin-averaged trajectories (log-spaced and fixed-width)
so per-symbol emission noise does not obscure slow in-context decay.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmlib import hmm as H
from cmlib.common import CACHE, RES, lm_metrics

DEFAULT_EXTERNAL_CACHE = "/home/pranav/projects/arc-agi-3/analysis/cognitive-map-derisk/cache"


def power_law(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * np.power(t, -b) + c


def _r2_rmse(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    resid = y - yhat
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return r2, rmse


def fit_curve(t: np.ndarray, y: np.ndarray) -> dict:
    """Fit KL(t) = a * t^(-b) + c with non-negative decay constraints (a>=0, 0<=b<=5, c>=0)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(t) & np.isfinite(y) & (t > 0)
    t, y = t[mask], y[mask]

    y_end = float(np.mean(y[max(0, len(y) - max(1, len(y) // 5)) :]))
    y_start = float(np.mean(y[: max(1, len(y) // 10)]))
    a0 = max(1e-3, y_start - y_end)
    c0 = max(0.0, y_end)

    best = None
    inits = [
        (a0, 0.3, c0),
        (max(0.05, a0 * 2.0), 0.1, max(0.0, c0 * 0.5)),
        (max(0.05, y_start), 0.7, max(0.0, c0 * 0.8)),
        (0.5, 0.5, 0.05),
    ]
    lower = (0.0, 0.0, 0.0)
    upper = (1e3, 5.0, 1e2)

    for p0 in inits:
        p0_clipped = tuple(float(np.clip(v, lo + 1e-6, hi - 1e-6)) for v, lo, hi in zip(p0, lower, upper))
        try:
            popt, pcov = curve_fit(
                power_law,
                t,
                y,
                p0=p0_clipped,
                bounds=(lower, upper),
                maxfev=20000,
            )
            yhat = power_law(t, *popt)
            r2, rmse = _r2_rmse(y, yhat)
            if best is None or rmse < best["rmse"]:
                se = np.sqrt(np.maximum(np.diag(pcov), 0.0)) if np.all(np.isfinite(pcov)) else np.full(3, np.nan)
                a, b, c = [float(x) for x in popt]
                at_bound = (
                    a <= 1e-6
                    or b <= 1e-5
                    or b >= 4.999
                    or c <= 1e-6
                )
                best = {
                    "a": a,
                    "b": b,
                    "c": c,
                    "se_a": float(se[0]) if np.isfinite(se[0]) else None,
                    "se_b": float(se[1]) if np.isfinite(se[1]) else None,
                    "se_c": float(se[2]) if np.isfinite(se[2]) else None,
                    "r2": r2,
                    "rmse": rmse,
                    "n_points": int(len(t)),
                    "boundary_hit": bool(at_bound),
                    "y_early_mean": float(np.mean(y[: max(1, len(y) // 10)])),
                    "y_late_mean": float(np.mean(y[int(len(y) * 0.75) :])),
                    "delta_late_minus_early": float(
                        np.mean(y[int(len(y) * 0.75) :]) - np.mean(y[: max(1, len(y) // 10)])
                    ),
                    "converged": True,
                }
        except Exception:
            continue

    if best is None:
        return {"converged": False, "n_points": int(len(t))}
    return best


def bin_fixed(y: np.ndarray, width: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Average y[0..N-1] (t = 1..N) into fixed-width non-overlapping bins."""
    n = len(y)
    n_bins = n // width
    trimmed = y[: n_bins * width].reshape(n_bins, width)
    t_mid = np.arange(n_bins, dtype=np.float64) * width + (width + 1) / 2.0
    return t_mid, trimmed.mean(axis=1)


def bin_log(y: np.ndarray, n_bins: int = 40, t_min: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Average y[t_min-1..N-1] (t = t_min..N) into log-spaced bins covering [t_min, N]."""
    n = len(y)
    edges = np.unique(np.round(np.geomspace(t_min, n + 1, n_bins + 1)).astype(int))
    ts, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        seg = y[lo - 1 : hi - 1]
        if len(seg) == 0:
            continue
        ts.append(float(np.sqrt(lo * (hi - 1))))
        ys.append(float(np.mean(seg)))
    return np.asarray(ts, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def resolve_cache_dir(cli_cache: str | None) -> Path:
    if cli_cache:
        return Path(cli_cache)
    local = Path(CACHE)
    if local.is_dir() and any(local.glob("*_A_s0.meta.npz")):
        return local
    ext = Path(DEFAULT_EXTERNAL_CACHE)
    if ext.is_dir() and any(ext.glob("*_A_s0.meta.npz")):
        return ext
    raise FileNotFoundError(f"Could not find cached *.meta.npz files in {local} or {ext}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=None, help="Directory with *.meta.npz files")
    parser.add_argument("--out", default=os.path.join(RES, "exp1_kl_learning_rate_fits.json"))
    parser.add_argument("--alphabets", nargs="+", default=["A", "B"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    cache_dir = resolve_cache_dir(args.cache_dir)
    out: dict = {
        "model": "allenai/OLMo-2-0425-1B",
        "formula": "KL(t) = a * t^(-b) + c (bounds: a >= 0, 0 <= b <= 5, c >= 0)",
        "cache_dir": str(cache_dir),
        "t_definition": "t = position + 1 in [1, 4000]; position 0 uses BOS only",
        "hmms": {},
    }

    for name, ctor in H.HMMS.items():
        hmm = ctor()
        out["hmms"][name] = {}
        for alpha in args.alphabets:
            curves = {"kl_restr": [], "kl_full": []}
            per_seed: dict[str, dict] = {}
            for s in args.seeds:
                path = cache_dir / f"{name}_{alpha}_s{s}.meta.npz"
                if not path.is_file():
                    continue
                z = np.load(path)
                xs = z["xs"]
                n = len(xs)
                p_true = hmm.next_probs(hmm.beliefs(xs)[:n])
                m = lm_metrics(z["logp"], p_true, alpha, hmm.n_sym)
                per_seed[str(s)] = {}
                t_raw = np.arange(1, n + 1, dtype=np.float64)
                for metric in ("kl_restr", "kl_full"):
                    y = m[metric]
                    curves[metric].append(y)
                    t_log, y_log = bin_log(y, n_bins=40, t_min=1)
                    t_log10, y_log10 = bin_log(y, n_bins=40, t_min=10)
                    t_fix, y_fix = bin_fixed(y, width=50)
                    per_seed[str(s)][metric] = {
                        "raw": fit_curve(t_raw, y),
                        "raw_t10": fit_curve(t_raw[9:], y[9:]),
                        "log_binned_40": fit_curve(t_log, y_log),
                        "log_binned_40_t10": fit_curve(t_log10, y_log10),
                        "fixed_binned_50": fit_curve(t_fix, y_fix),
                        "mean_all": float(np.mean(y)),
                        "mean_t0_250": float(np.mean(y[:250])),
                        "mean_t3000_4000": float(np.mean(y[3000:])),
                    }
            if not per_seed:
                continue
            mean_fits: dict[str, dict] = {}
            for metric in ("kl_restr", "kl_full"):
                arr = np.asarray(curves[metric], dtype=np.float64)
                y_mean = arr.mean(axis=0)
                t_raw = np.arange(1, len(y_mean) + 1, dtype=np.float64)
                t_log, y_log = bin_log(y_mean, n_bins=40, t_min=1)
                t_log10, y_log10 = bin_log(y_mean, n_bins=40, t_min=10)
                t_fix, y_fix = bin_fixed(y_mean, width=50)
                seed_bs = [
                    per_seed[str(s)][metric]["log_binned_40_t10"]["b"]
                    for s in args.seeds
                    if str(s) in per_seed and per_seed[str(s)][metric]["log_binned_40_t10"].get("converged")
                ]
                seed_r2s = [
                    per_seed[str(s)][metric]["log_binned_40_t10"]["r2"]
                    for s in args.seeds
                    if str(s) in per_seed and per_seed[str(s)][metric]["log_binned_40_t10"].get("converged")
                ]
                mean_fits[metric] = {
                    "raw": fit_curve(t_raw, y_mean),
                    "raw_t10": fit_curve(t_raw[9:], y_mean[9:]),
                    "log_binned_40": fit_curve(t_log, y_log),
                    "log_binned_40_t10": fit_curve(t_log10, y_log10),
                    "fixed_binned_50": fit_curve(t_fix, y_fix),
                    "per_seed_b_log40_t10_mean": float(np.mean(seed_bs)) if seed_bs else None,
                    "per_seed_b_log40_t10_sd": float(np.std(seed_bs, ddof=1)) if len(seed_bs) > 1 else None,
                    "per_seed_r2_log40_t10_mean": float(np.mean(seed_r2s)) if seed_r2s else None,
                }
            out["hmms"][name][alpha] = {
                "n_seeds": len(per_seed),
                "seed_averaged": mean_fits,
                "per_seed": per_seed,
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")

    for name in H.HMMS:
        for alpha in args.alphabets:
            block = out["hmms"][name].get(alpha)
            if not block:
                continue
            for metric in ("kl_restr", "kl_full"):
                f1 = block["seed_averaged"][metric]["log_binned_40"]
                f10 = block["seed_averaged"][metric]["log_binned_40_t10"]
                print(
                    f"{name:5s} {alpha} {metric:8s} t>=1 : "
                    f"a={f1['a']:.4f} b={f1['b']:.4f} c={f1['c']:.4f} "
                    f"R2={f1['r2']:.4f} RMSE={f1['rmse']:.4f} bound={f1['boundary_hit']}"
                )
                print(
                    f"{name:5s} {alpha} {metric:8s} t>=10: "
                    f"a={f10['a']:.4f} b={f10['b']:.4f} c={f10['c']:.4f} "
                    f"R2={f10['r2']:.4f} RMSE={f10['rmse']:.4f} bound={f10['boundary_hit']}"
                )


if __name__ == "__main__":
    main()
