"""Build results/olmo_larger_gameset/SUMMARY.md from ARC-AGI-3 run JSONs and cognitive-map results."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
COGMAP_RES = REPO_ROOT / "analysis" / "cognitive-map-derisk" / "results"
RESULTS_ROOT = REPO_ROOT / "results" / "olmo_larger_gameset"
OLMO_RUNS_DIR = RESULTS_ROOT / "olmo2_1b" / "runs"
RANDOM_RUNS_DIR = RESULTS_ROOT / "random_baseline" / "runs"
SMOKE_RUNS_DIR = RESULTS_ROOT / "smoke" / "runs"
FULL_CONFIG_PATH = REPO_ROOT / "analysis" / "olmo-larger-gameset" / "configs" / "olmo2_1b_full25.json"


def _load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("status") == "completed":
                out.append(rec)
        except Exception:
            continue
    return out


def _best_layer_ridge(probe_entry: dict[str, Any]) -> tuple[float, int]:
    vals = [float(x) for x in probe_entry["ridge_r2"]]
    idx = int(np.argmax(vals))
    return vals[idx], idx - 1  # index 0 is layer -1 (embeddings)


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "n/a"
    return f"{val:.{digits}f}"


def generate_summary() -> Path:
    exp1 = json.loads((COGMAP_RES / "exp1_convergence.json").read_text(encoding="utf-8"))
    exp2 = json.loads((COGMAP_RES / "exp2_probes_controls.json").read_text(encoding="utf-8"))
    kl_fits_path = COGMAP_RES / "exp1_kl_learning_rate_fits.json"
    kl_fits = json.loads(kl_fits_path.read_text(encoding="utf-8")) if kl_fits_path.is_file() else None

    full_cfg = json.loads(FULL_CONFIG_PATH.read_text(encoding="utf-8"))
    planned_games: list[str] = full_cfg["games"]
    planned_seeds: list[int] = full_cfg["seeds"]
    planned_total = len(planned_games) * len(planned_seeds)

    olmo_runs = _load_runs(OLMO_RUNS_DIR)
    rand_runs = _load_runs(RANDOM_RUNS_DIR)
    smoke_runs = _load_runs(SMOKE_RUNS_DIR)

    by_game_olmo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in olmo_runs:
        by_game_olmo[r["game_id"]].append(r)

    by_game_rand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rand_runs:
        by_game_rand[r["game_id"]].append(r)

    lines: list[str] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines.append("# OLMo-2-0425-1B: ARC-AGI-3 Larger Game Set & Cognitive-Map Summary")
    lines.append("")
    lines.append(f"Last updated: {now} (auto-refreshed incrementally as runs finish).")
    lines.append("")
    lines.append("## 1. Model, Hardware & Experimental Setup")
    lines.append("")
    lines.append("- **Model under test:** `allenai/OLMo-2-0425-1B` (1.0B dense **base** causal language model; 16 transformer blocks, hidden width $d = 2048$, context length $4096$; bf16 on CUDA).")
    lines.append("- **Local weights path:** `/home/pranav/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf` (`5.6 GiB` complete safetensors). Note: `allenai/OLMoE-1B-7B-0125` in the HF cache contains only `3.7 MiB` of config/tokenizer files with no weight shards; Ollama has only `gemma4:e4b-it-q4_K_M` (`6.2 GiB`), no OLMo model.")
    lines.append("- **Hardware:** Single NVIDIA GeForce RTX 5060 (`8151 MiB` VRAM), 20 CPU threads, `30 GiB` host RAM (jobs bounded via `systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0`).")
    lines.append(f"- **ARC-AGI-3 game set:** All **{len(planned_games)} public ARC-AGI-3 games** executed locally offline via `arc-agi` (`OperationMode.OFFLINE`) from git-ignored `environment_files/`.")
    lines.append(f"- **Schedule & budget:** `{len(planned_seeds)}` fixed seeds (`{planned_seeds}`) per game (`{planned_total}` total runs), `max_actions = {full_cfg['max_actions']}` per run, `temperature = {full_cfg['temperature']}`, `top_p = {full_cfg['top_p']}`, `max_new_tokens = {full_cfg['max_new_tokens']}`.")
    lines.append("- **Admissible Contestant boundary:** Prompts expose only public 64x64 frame summaries (16x16 dominant non-background downsample + connected non-background object centroids + pixel-change diff), available actions, state, and levels completed. Zero game source code or game-specific rules enter the prompt.")
    lines.append("- **Matched null baseline:** Seeded uniform-random Admissible Contestant (`uniform_random_admissible`) run over the exact same 25 games x 3 seeds x 150 actions.")
    lines.append("- **Relation to prior repo contents:** No Qwen3.5-27B vs Qwen3.8-27B cognitive-map + ARC-AGI-3 combined pipeline exists in `origin/main`; `analysis/cognitive-map-derisk/` already evaluated `OLMo-2-0425-1B` on synthetic HMMs (Wing, Arch, Mess3) without ARC games, while `arc-host/` and `solvers/` ran ARC-AGI-3 competition solvers separately. This branch wires `OLMo-2-0425-1B` into a reproducible local ARC-AGI-3 runner and adds power-law $KL(t)$ learning-rate fits.")
    lines.append("")

    # Section 2: Cognitive-map measures
    lines.append("## 2. Cognitive-Map Measures on `allenai/OLMo-2-0425-1B` (HMM Processes)")
    lines.append("")
    lines.append("All probe $R^2$ values are variance-weighted held-out $R^2$ (`1` = perfect, `0` = test-mean predictor, negative = worse than mean; higher is better) across 5 sequences (`N = 4000`, alphabet `A`, $t \\in [2000, 4000)$), taking the maximum over layers `-1..15` with nested-CV Ridge regression. KL divergence is in nats against the exact Bayesian HMM filter over $t \\in [3000, 4000)$ (`0` = optimal; lower is better). Source: `analysis/cognitive-map-derisk/results/exp1_convergence.json` and `exp2_probes_controls.json`.")
    lines.append("")
    lines.append("| HMM Process | Random-400 Ridge $R^2$ (Leaky) | Cross-Seq Ridge $R^2$ (Best Layer) | Exact NTP Baseline $R^2$ (Cross-Seq) | Surplus $\\Delta R^2_{\\text{acts}-\\text{NTP}}$ | 0-HMM Control Contig $R^2$ vs True HMM | Late $KL_{\\text{restr}}$ (nats) | Late $KL_{\\text{full}}$ (nats) | Off-Alphabet Mass | Effective Markov Order $k_{\\text{eff}}$ |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for hmm_name in ("Wing", "Arch", "Mess3"):
        e1 = exp1[hmm_name]
        e2 = exp2[hmm_name]
        r400, l400 = _best_layer_ridge(e2["acts_probe"]["rand400"]["belief"])
        xseq, lx = _best_layer_ridge(e2["acts_probe"]["xseq"]["belief"])
        contig_true, _ = _best_layer_ridge(e2["acts_probe"]["contig"]["belief"])
        ntp_xseq = float(e2["feature_baselines"]["ntp"]["xseq"]["belief"]["ridge_r2"])
        delta_ntp = xseq - ntp_xseq
        ctrl_str = "n/a"
        if "ctrl01" in e2 and "0HMM_sequences" in e2["ctrl01"]:
            c0, _ = _best_layer_ridge(e2["ctrl01"]["0HMM_sequences"]["contig"]["belief"])
            ctrl_str = f"{c0:.3f} vs {contig_true:.3f}"
        late = e1["late_t3000_4000"]
        lines.append(
            f"| **{hmm_name}** | {r400:.3f} (L{l400}) | {xseq:.3f} (L{lx}) | {ntp_xseq:.3f} | "
            f"{delta_ntp:+.3f} | {ctrl_str} | {late['kl_restr']:.3f} | {late['kl_full']:.3f} | "
            f"{late['off_alpha_mass']:.3f} | `{e1['k_eff_restr']}` |"
        )
    lines.append("")

    # Section 3: Power-law KL(t) learning-rate fits
    lines.append("## 3. Power-Law Learning-Rate Fits: $KL(t) = a \\cdot t^{-b} + c$")
    lines.append("")
    lines.append("Fitted via `scipy.optimize.curve_fit` (`analysis/cognitive-map-derisk/fit_kl_learning_rate.py`) with non-negative decay bounds ($a \\ge 0, 0 \\le b \\le 5, c \\ge 0$) on 40 log-spaced bins of the 5-seed mean KL trajectory (`N = 4000`). Both $t \\ge 1$ (full sequence from BOS) and $t \\ge 10$ (excluding the first 9 tokens where the model merely identifies the output alphabet) are shown.")
    lines.append("")
    if kl_fits:
        lines.append("| HMM | Alphabet | KL Metric | Window | $a$ (amplitude) | $b$ (decay rate) | $c$ (asymptote) | Fit $R^2$ | RMSE (nats) | Per-Seed $b$ Mean ± SD ($t\\ge 10$) | Bound Hit? |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for hmm_name in ("Wing", "Arch", "Mess3"):
            for alpha in ("A", "B"):
                block = kl_fits["hmms"].get(hmm_name, {}).get(alpha)
                if not block:
                    continue
                for metric in ("kl_restr", "kl_full"):
                    sa = block["seed_averaged"][metric]
                    sb_mean = sa.get("per_seed_b_log40_t10_mean")
                    sb_sd = sa.get("per_seed_b_log40_t10_sd")
                    sb_str = f"{sb_mean:.3f} ± {sb_sd:.3f}" if sb_mean is not None and sb_sd is not None else "n/a"
                    for label, key in (("$t \\ge 1$", "log_binned_40"), ("$t \\ge 10$", "log_binned_40_t10")):
                        f = sa[key]
                        lines.append(
                            f"| {hmm_name} | {alpha} | `{metric}` | {label} | "
                            f"{f['a']:.4f} | {f['b']:.4f} | {f['c']:.4f} | "
                            f"{f['r2']:.4f} | {f['rmse']:.4f} | {sb_str if key == 'log_binned_40_t10' else '—'} | "
                            f"{'yes' if f['boundary_hit'] else 'no'} |"
                        )
        lines.append("")
        lines.append("**Key diagnostic on power-law $KL(t)$ fits:** Fitting `kl_full` from $t \\ge 1$ yields high apparent $R^2$ (`0.88–0.98`, $a \\approx 14.3\\text{–}15.3$, $b \\approx 1.3\\text{–}2.1$) almost entirely because the BOS token places near-zero mass on `{F,Q,V}`/`{K,M,Z}` (~15 nats) and drops to ~0.4 nats within the first few tokens as the model detects the alphabet. Excluding $t < 10$ collapses `kl_full` $R^2$ to `0.000` on Wing and Mess3 (and on every alphabet-B process). On alphabet-restricted `kl_restr` ($t \\ge 10$), only **Arch-A** shows a non-trivial slow decay ($a=0.651, b=0.130, R^2=0.346$); Wing-A is nearly flat ($R^2=0.058$) near its 1-HMM floor, and alphabet-B curves increase slightly over time ($R^2=0$).")
        lines.append("")

    # Section 4: ARC-AGI-3 Run Progress & Aggregate Comparison
    lines.append("## 4. ARC-AGI-3 Larger Game Set Results")
    lines.append("")
    completed_games_olmo = sum(1 for g in planned_games if len(by_game_olmo[g]) >= len(planned_seeds))
    any_games_olmo = sum(1 for g in planned_games if len(by_game_olmo[g]) > 0)
    lines.append(f"- **OLMo-2-0425-1B progress:** **{len(olmo_runs)} / {planned_total}** runs completed ({completed_games_olmo} games with all 3 seeds, {any_games_olmo} games with ≥1 seed).")
    lines.append(f"- **Random baseline progress:** **{len(rand_runs)} / {planned_total}** runs completed.")
    if smoke_runs:
        s0 = smoke_runs[0]
        lines.append(
            f"- **Smoke test (`{s0['game_id']}`, seed 0, {s0['max_actions']} actions):** "
            f"levels `{s0['levels_completed']}/{s0['win_levels']}`, actions `{s0['actions_taken']}`, "
            f"generated parse rate `{s0['generated_parse_rate']:.1%}`, "
            f"output tokens `{s0['tokens']['output_total']}` (reasoning `{s0['tokens']['reasoning_total']}`), "
            f"wall time `{s0['wall_seconds']}s`."
        )
    lines.append("")

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        if not runs:
            return {}
        total_lvl = sum(r["levels_completed"] for r in runs)
        total_win = sum(r["win_levels"] for r in runs)
        return {
            "n": len(runs),
            "total_levels": total_lvl,
            "total_win_levels": total_win,
            "mean_levels": float(np.mean([r["levels_completed"] for r in runs])),
            "mean_comp": float(np.mean([r["completion_fraction"] for r in runs])),
            "mean_rhae": float(np.mean([r["rhae_score"] for r in runs])),
            "mean_parse": float(np.mean([r["generated_parse_rate"] for r in runs])),
            "mean_change": float(np.mean([r["nonzero_change_rate"] for r in runs])),
            "mean_out_tok": float(np.mean([r["tokens"]["output_total"] for r in runs])),
            "mean_reason_tok": float(np.mean([r["tokens"]["reasoning_total"] for r in runs])),
            "mean_prompt_tok": float(np.mean([r["tokens"]["prompt_total"] for r in runs])),
            "mean_wall_s": float(np.mean([r["wall_seconds"] for r in runs])),
            "games_with_solve": len({r["game_id"] for r in runs if r["levels_completed"] > 0}),
        }

    ao = _agg(olmo_runs)
    ar = _agg(rand_runs)
    # Matched comparison restricted to exact (game_id, seed) pairs completed by OLMo.
    olmo_keys = {(r["game_id"], r["seed"]) for r in olmo_runs}
    ar_matched = _agg([r for r in rand_runs if (r["game_id"], r["seed"]) in olmo_keys])

    lines.append("### Aggregate Scorecard")
    lines.append("")
    lines.append("| Arm | Runs Completed | Total Levels Solved | Mean Levels / Run | Mean Completion Fraction | Mean RHAE (0..1) | Games with ≥1 Level Solved | Mean Generated Parse Rate | Mean Non-Zero Grid Change Rate | Mean Output Tokens / Run | Mean Reasoning Tokens / Run | Mean Wall Time / Run (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, a in (
        ("`OLMo-2-0425-1B` (completed)", ao),
        ("`uniform_random` (matched subset)", ar_matched),
        ("`uniform_random` (all 25x3)", ar),
    ):
        if not a:
            continue
        lines.append(
            f"| {label} | {a['n']} | {a['total_levels']} / {a['total_win_levels']} | "
            f"{a['mean_levels']:.3f} | {a['mean_comp']:.4f} | {a['mean_rhae']:.4f} | "
            f"{a['games_with_solve']} | {a['mean_parse']:.1%} | {a['mean_change']:.1%} | "
            f"{a['mean_out_tok']:.0f} | {a['mean_reason_tok']:.0f} | {a['mean_wall_s']:.1f} |"
        )
    lines.append("")

    # Per-game table
    lines.append("### Per-Game Breakdown (150 actions / run, 3 seeds)")
    lines.append("")
    lines.append("Columns report OLMo-2-0425-1B across completed seeds alongside the matched uniform-random baseline. `Levels` is mean (and max) levels solved out of the game's total levels (`win_levels`). `Out Tok` and `Reason Tok` are mean total output and reasoning tokens per run. `Parse%` is the fraction of turns where OLMo emitted a syntactically valid legal action without needing log-probability fallback.")
    lines.append("")
    lines.append("| Game | Tags | Win Levels | OLMo Seeds | OLMo Levels (mean / max) | Rand Levels (mean / max) | OLMo RHAE | Rand RHAE | OLMo Parse% | OLMo Change% | OLMo Out Tok | OLMo Reason Tok | OLMo Wall (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for gid in planned_games:
        oruns = by_game_olmo.get(gid, [])
        rruns = by_game_rand.get(gid, [])
        short = gid.partition("-")[0]
        ref = oruns[0] if oruns else (rruns[0] if rruns else None)
        tags = ",".join(ref.get("tags", [])) if ref else ""
        wlv = str(ref["win_levels"]) if ref else "?"
        if oruns:
            o_lvl = f"{np.mean([r['levels_completed'] for r in oruns]):.2f} / {max(r['levels_completed'] for r in oruns)}"
            o_rhae = f"{np.mean([r['rhae_score'] for r in oruns]):.4f}"
            o_parse = f"{np.mean([r['generated_parse_rate'] for r in oruns]):.0%}"
            o_chg = f"{np.mean([r['nonzero_change_rate'] for r in oruns]):.0%}"
            o_out = f"{np.mean([r['tokens']['output_total'] for r in oruns]):.0f}"
            o_reas = f"{np.mean([r['tokens']['reasoning_total'] for r in oruns]):.0f}"
            o_wall = f"{np.mean([r['wall_seconds'] for r in oruns]):.1f}"
        else:
            o_lvl = o_rhae = o_parse = o_chg = o_out = o_reas = o_wall = "pending"
        if rruns:
            r_lvl = f"{np.mean([r['levels_completed'] for r in rruns]):.2f} / {max(r['levels_completed'] for r in rruns)}"
            r_rhae = f"{np.mean([r['rhae_score'] for r in rruns]):.4f}"
        else:
            r_lvl = r_rhae = "pending"
        lines.append(
            f"| `{short}` (`{gid}`) | `{tags}` | {wlv} | {len(oruns)}/{len(planned_seeds)} | "
            f"{o_lvl} | {r_lvl} | {o_rhae} | {r_rhae} | {o_parse} | {o_chg} | {o_out} | {o_reas} | {o_wall} |"
        )
    lines.append("")

    # Section 5: Caveats
    lines.append("## 5. Caveats & Methodological Limitations")
    lines.append("")
    lines.append("1. **Single small base model:** `allenai/OLMo-2-0425-1B` is a 1B-parameter **base** (non-instruction-tuned, non-vision) language model with a 4096-token context window. It lacks chat/tool-use post-training and cannot inspect raw 64x64 pixel grids without lossy text compression; weak ARC-AGI-3 gameplay scores reflect both model capacity and the text-only 16x16 + object-centroid observation bottleneck.")
    lines.append("2. **Single-model regime (no cross-model correlation yet):** Testing one model across 25 games establishes game difficulty, floor behavior, and baseline token/parse telemetry, but testing whether cognitive-map measures *predict* ARC-AGI-3 competence across models requires adding more models (e.g., `Qwen/Qwen3-0.6B-Base` locally, `gemma4:e4b-it` via Ollama, and remote 27B+ models) under the exact same harness.")
    lines.append("3. **Contamination not checked:** Neither pretraining contamination for ARC-AGI-3 game mechanics nor synthetic HMM familiarity was audited for `OLMo-2-0425-1B`.")
    lines.append("4. **Cognitive-map measure validity:** As established in `analysis/cognitive-map-derisk/summary.md`, `OLMo-2-0425-1B` does not converge beyond a 1-HMM on Wing (`k_eff < 1`) or unigram on Arch/Mess3 (`k_eff < 0`), its activation probes do not beat exact next-token probabilities under held-out-sequence splits ($\\Delta R^2_{\\text{acts}-\\text{NTP}} < 0$), and naive $KL_{\\text{full}}(t) = a t^{-b} + c$ fits from $t=1$ are dominated by the first-10-token alphabet-identification transient.")
    lines.append("5. **Action budget & fallback telemetry:** Each run uses `max_actions = 150` (smaller than the 1500-action frontier solver budget, though well above Level 1 human baselines of 7–78 actions). When OLMo fails to emit a syntactically valid legal action, the runner falls back to log-probability scoring over legal discrete actions / top object centroids; `Parse%` makes this reliance explicit rather than hidden.")
    lines.append("")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_ROOT / "SUMMARY.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_summary()
    print(f"Wrote {p}")
