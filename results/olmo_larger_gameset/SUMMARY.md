# OLMo-2-0425-1B: ARC-AGI-3 Larger Game Set & Cognitive-Map Summary

Last updated: 2026-12-07 18:14 UTC (auto-refreshed incrementally as runs finish).

## 1. Model, Hardware & Experimental Setup

- **Model under test:** `allenai/OLMo-2-0425-1B` (1.0B dense **base** causal language model; 16 transformer blocks, hidden width $d = 2048$, context length $4096$; bf16 on CUDA).
- **Local weights path:** `/home/pranav/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf` (`5.6 GiB` complete safetensors). Note: `allenai/OLMoE-1B-7B-0125` in the HF cache contains only `3.7 MiB` of config/tokenizer files with no weight shards; Ollama has only `gemma4:e4b-it-q4_K_M` (`6.2 GiB`), no OLMo model.
- **Hardware:** Single NVIDIA GeForce RTX 5060 (`8151 MiB` VRAM), 20 CPU threads, `30 GiB` host RAM (jobs bounded via `systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0`).
- **ARC-AGI-3 game set:** All **25 public ARC-AGI-3 games** executed locally offline via `arc-agi` (`OperationMode.OFFLINE`) from git-ignored `environment_files/`.
- **Schedule & budget:** `3` fixed seeds (`[0, 1, 2]`) per game (`75` total runs), `max_actions = 150` per run, `temperature = 0.7`, `top_p = 0.9`, `max_new_tokens = 64`.
- **Admissible Contestant boundary:** Prompts expose only public 64x64 frame summaries (16x16 dominant non-background downsample + connected non-background object centroids + pixel-change diff), available actions, state, and levels completed. Zero game source code or game-specific rules enter the prompt.
- **Matched null baseline:** Seeded uniform-random Admissible Contestant (`uniform_random_admissible`) run over the exact same 25 games x 3 seeds x 150 actions.
- **Relation to prior repo contents:** No Qwen3.5-27B vs Qwen3.8-27B cognitive-map + ARC-AGI-3 combined pipeline exists in `origin/main`; `analysis/cognitive-map-derisk/` already evaluated `OLMo-2-0425-1B` on synthetic HMMs (Wing, Arch, Mess3) without ARC games, while `arc-host/` and `solvers/` ran ARC-AGI-3 competition solvers separately. This branch wires `OLMo-2-0425-1B` into a reproducible local ARC-AGI-3 runner and adds power-law $KL(t)$ learning-rate fits.

## 2. Cognitive-Map Measures on `allenai/OLMo-2-0425-1B` (HMM Processes)

All probe $R^2$ values are variance-weighted held-out $R^2$ (`1` = perfect, `0` = test-mean predictor, negative = worse than mean; higher is better) across 5 sequences (`N = 4000`, alphabet `A`, $t \in [2000, 4000)$), taking the maximum over layers `-1..15` with nested-CV Ridge regression. KL divergence is in nats against the exact Bayesian HMM filter over $t \in [3000, 4000)$ (`0` = optimal; lower is better). Source: `analysis/cognitive-map-derisk/results/exp1_convergence.json` and `exp2_probes_controls.json`.

| HMM Process | Random-400 Ridge $R^2$ (Leaky) | Cross-Seq Ridge $R^2$ (Best Layer) | Exact NTP Baseline $R^2$ (Cross-Seq) | Surplus $\Delta R^2_{\text{acts}-\text{NTP}}$ | 0-HMM Control Contig $R^2$ vs True HMM | Late $KL_{\text{restr}}$ (nats) | Late $KL_{\text{full}}$ (nats) | Off-Alphabet Mass | Effective Markov Order $k_{\text{eff}}$ |
|---|---|---|---|---|---|---|---|---|---|
| **Wing** | 0.950 (L8) | 0.817 (L0) | 0.880 | -0.063 | 0.824 vs 0.755 | 0.083 | 1.966 | 0.750 | `<1` |
| **Arch** | 0.903 (L15) | 0.488 (L5) | 0.727 | -0.239 | 0.665 vs 0.133 | 0.167 | 0.387 | 0.192 | `<0` |
| **Mess3** | 0.967 (L4) | 0.955 (L1) | 1.000 | -0.045 | n/a | 0.331 | 0.665 | 0.280 | `<0` |

## 3. Power-Law Learning-Rate Fits: $KL(t) = a \cdot t^{-b} + c$

Fitted via `scipy.optimize.curve_fit` (`analysis/cognitive-map-derisk/fit_kl_learning_rate.py`) with non-negative decay bounds ($a \ge 0, 0 \le b \le 5, c \ge 0$) on 40 log-spaced bins of the 5-seed mean KL trajectory (`N = 4000`). Both $t \ge 1$ (full sequence from BOS) and $t \ge 10$ (excluding the first 9 tokens where the model merely identifies the output alphabet) are shown.

| HMM | Alphabet | KL Metric | Window | $a$ (amplitude) | $b$ (decay rate) | $c$ (asymptote) | Fit $R^2$ | RMSE (nats) | Per-Seed $b$ Mean ± SD ($t\ge 10$) | Bound Hit? |
|---|---|---|---|---|---|---|---|---|---|---|
| Wing | A | `kl_restr` | $t \ge 1$ | 0.3181 | 0.2555 | 0.0315 | 0.1202 | 0.1884 | — | no |
| Wing | A | `kl_restr` | $t \ge 10$ | 0.6213 | 1.0512 | 0.0969 | 0.0579 | 0.0535 | 2.769 ± 2.218 | no |
| Wing | A | `kl_full` | $t \ge 1$ | 14.5193 | 1.2856 | 0.2866 | 0.8834 | 0.9396 | — | no |
| Wing | A | `kl_full` | $t \ge 10$ | 0.0000 | 4.9588 | 0.4451 | 0.0000 | 0.5273 | 4.514 ± 0.670 | yes |
| Wing | B | `kl_restr` | $t \ge 1$ | 0.0711 | 0.9810 | 0.1306 | 0.0217 | 0.0900 | — | no |
| Wing | B | `kl_restr` | $t \ge 10$ | 0.0000 | 4.9389 | 0.1297 | -0.0000 | 0.0692 | 3.249 ± 2.086 | yes |
| Wing | B | `kl_full` | $t \ge 1$ | 14.3330 | 2.0870 | 1.7136 | 0.5907 | 1.9981 | — | no |
| Wing | B | `kl_full` | $t \ge 10$ | 0.0000 | 2.8636 | 1.8683 | 0.0000 | 2.0990 | 5.000 ± 0.000 | yes |
| Arch | A | `kl_restr` | $t \ge 1$ | 0.6793 | 0.3171 | 0.1860 | 0.5964 | 0.1255 | — | no |
| Arch | A | `kl_restr` | $t \ge 10$ | 0.6506 | 0.1300 | 0.0000 | 0.3457 | 0.1091 | 0.776 ± 1.400 | yes |
| Arch | A | `kl_full` | $t \ge 1$ | 14.9162 | 1.3819 | 0.3442 | 0.9633 | 0.5121 | — | no |
| Arch | A | `kl_full` | $t \ge 10$ | 0.6732 | 0.0709 | 0.0000 | 0.2798 | 0.0942 | 1.397 ± 1.803 | yes |
| Arch | B | `kl_restr` | $t \ge 1$ | 0.0000 | 5.0000 | 0.3317 | -0.0000 | 0.1206 | — | yes |
| Arch | B | `kl_restr` | $t \ge 10$ | 0.0000 | 4.7322 | 0.3488 | -0.0000 | 0.1301 | 2.807 ± 2.573 | yes |
| Arch | B | `kl_full` | $t \ge 1$ | 15.2502 | 1.4982 | 0.4624 | 0.9760 | 0.4150 | — | no |
| Arch | B | `kl_full` | $t \ge 10$ | 0.0000 | 5.0000 | 0.5491 | -0.0000 | 0.2951 | 5.000 ± 0.000 | yes |
| Mess3 | A | `kl_restr` | $t \ge 1$ | 0.3245 | 0.3648 | 0.3405 | 0.2350 | 0.1319 | — | no |
| Mess3 | A | `kl_restr` | $t \ge 10$ | 0.4876 | 0.0402 | 0.0000 | 0.1402 | 0.0697 | 1.171 ± 1.614 | yes |
| Mess3 | A | `kl_full` | $t \ge 1$ | 14.7308 | 1.3140 | 0.3705 | 0.9463 | 0.6224 | — | no |
| Mess3 | A | `kl_full` | $t \ge 10$ | 1000.0000 | 4.2970 | 0.5154 | 0.0105 | 0.0827 | 3.658 ± 0.826 | no |
| Mess3 | B | `kl_restr` | $t \ge 1$ | 0.0000 | 0.0000 | 0.4017 | -0.0000 | 0.1549 | — | yes |
| Mess3 | B | `kl_restr` | $t \ge 10$ | 0.0000 | 4.8261 | 0.4202 | -0.0000 | 0.1408 | 4.746 ± 0.525 | yes |
| Mess3 | B | `kl_full` | $t \ge 1$ | 15.1335 | 1.5235 | 0.5085 | 0.9704 | 0.4578 | — | no |
| Mess3 | B | `kl_full` | $t \ge 10$ | 0.0000 | 5.0000 | 0.6036 | 0.0000 | 0.2738 | 4.849 ± 0.337 | yes |

**Key diagnostic on power-law $KL(t)$ fits:** Fitting `kl_full` from $t \ge 1$ yields high apparent $R^2$ (`0.88–0.98`, $a \approx 14.3\text{–}15.3$, $b \approx 1.3\text{–}2.1$) almost entirely because the BOS token places near-zero mass on `{F,Q,V}`/`{K,M,Z}` (~15 nats) and drops to ~0.4 nats within the first few tokens as the model detects the alphabet. Excluding $t < 10$ collapses `kl_full` $R^2$ to `0.000` on Wing and Mess3 (and on every alphabet-B process). On alphabet-restricted `kl_restr` ($t \ge 10$), only **Arch-A** shows a non-trivial slow decay ($a=0.651, b=0.130, R^2=0.346$); Wing-A is nearly flat ($R^2=0.058$) near its 1-HMM floor, and alphabet-B curves increase slightly over time ($R^2=0$).

## 4. ARC-AGI-3 Larger Game Set Results

- **OLMo-2-0425-1B progress:** **6 / 75** runs completed (2 games with all 3 seeds, 2 games with ≥1 seed).
- **Random baseline progress:** **75 / 75** runs completed.
- **Smoke test (`ls20-9607627b`, seed 0, 20 actions):** levels `0/7`, actions `20`, generated parse rate `80.0%`, output tokens `489` (reasoning `421`), wall time `8.95s`.

### Aggregate Scorecard

| Arm | Runs Completed | Total Levels Solved | Mean Levels / Run | Mean Completion Fraction | Mean RHAE (0..1) | Games with ≥1 Level Solved | Mean Generated Parse Rate | Mean Non-Zero Grid Change Rate | Mean Output Tokens / Run | Mean Reasoning Tokens / Run | Mean Wall Time / Run (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `OLMo-2-0425-1B` (completed) | 6 | 0 / 45 | 0.000 | 0.0000 | 0.0000 | 0 | 95.5% | 55.9% | 3414 | 2534 | 51.2 |
| `uniform_random` (matched subset) | 6 | 0 / 45 | 0.000 | 0.0000 | 0.0000 | 0 | 0.0% | 92.6% | 0 | 0 | 0.2 |
| `uniform_random` (all 25x3) | 75 | 3 / 549 | 0.040 | 0.0067 | 0.0011 | 3 | 0.0% | 79.0% | 0 | 0 | 0.2 |

### Per-Game Breakdown (150 actions / run, 3 seeds)

Columns report OLMo-2-0425-1B across completed seeds alongside the matched uniform-random baseline. `Levels` is mean (and max) levels solved out of the game's total levels (`win_levels`). `Out Tok` and `Reason Tok` are mean total output and reasoning tokens per run. `Parse%` is the fraction of turns where OLMo emitted a syntactically valid legal action without needing log-probability fallback.

| Game | Tags | Win Levels | OLMo Seeds | OLMo Levels (mean / max) | Rand Levels (mean / max) | OLMo RHAE | Rand RHAE | OLMo Parse% | OLMo Change% | OLMo Out Tok | OLMo Reason Tok | OLMo Wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ls20` (`ls20-9607627b`) | `keyboard` | 7 | 3/3 | 0.00 / 0 | 0.00 / 0 | 0.0000 | 0.0000 | 92% | 100% | 2933 | 2350 | 44.5 |
| `ar25` (`ar25-0c556536`) | `keyboard_click` | 8 | 3/3 | 0.00 / 0 | 0.00 / 0 | 0.0000 | 0.0000 | 99% | 12% | 3896 | 2717 | 57.9 |
| `lp85` (`lp85-305b61c3`) | `click` | 8 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `re86` (`re86-8af5384d`) | `keyboard_click` | 8 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `s5i5` (`s5i5-18d95033`) | `click` | 8 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `sb26` (`sb26-7fbdac44`) | `keyboard_click` | 8 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `sk48` (`sk48-d8078629`) | `keyboard_click` | 8 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `ft09` (`ft09-0d8bbf25`) | `` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `cd82` (`cd82-fb555c5d`) | `keyboard_click` | 6 | 0/3 | pending | 0.33 / 1 | pending | 0.0159 | pending | pending | pending | pending | pending |
| `tr87` (`tr87-cd924810`) | `keyboard` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `m0r0` (`m0r0-492f87ba`) | `keyboard_click` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `tu93` (`tu93-0768757b`) | `keyboard_click` | 9 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `bp35` (`bp35-0a0ad940`) | `keyboard_click` | 9 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `cn04` (`cn04-2fe56bfb`) | `keyboard_click` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `dc22` (`dc22-fdcac232`) | `keyboard_click` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `g50t` (`g50t-5849a774`) | `keyboard` | 7 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `ka59` (`ka59-38d34dbb`) | `keyboard_click` | 7 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `lf52` (`lf52-271a04aa`) | `click` | 10 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `r11l` (`r11l-495a7899`) | `click` | 6 | 0/3 | pending | 0.33 / 1 | pending | 0.0033 | pending | pending | pending | pending | pending |
| `sc25` (`sc25-635fd71a`) | `keyboard_click` | 6 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `sp80` (`sp80-589a99af`) | `keyboard_click` | 6 | 0/3 | pending | 0.33 / 1 | pending | 0.0086 | pending | pending | pending | pending | pending |
| `su15` (`su15-1944f8ab`) | `click` | 9 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `tn36` (`tn36-ef4dde99`) | `click` | 7 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `vc33` (`vc33-5430563c`) | `click` | 7 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |
| `wa30` (`wa30-ee6fef47`) | `keyboard` | 9 | 0/3 | pending | 0.00 / 0 | pending | 0.0000 | pending | pending | pending | pending | pending |

## 5. Caveats & Methodological Limitations

1. **Single small base model:** `allenai/OLMo-2-0425-1B` is a 1B-parameter **base** (non-instruction-tuned, non-vision) language model with a 4096-token context window. It lacks chat/tool-use post-training and cannot inspect raw 64x64 pixel grids without lossy text compression; weak ARC-AGI-3 gameplay scores reflect both model capacity and the text-only 16x16 + object-centroid observation bottleneck.
2. **Single-model regime (no cross-model correlation yet):** Testing one model across 25 games establishes game difficulty, floor behavior, and baseline token/parse telemetry, but testing whether cognitive-map measures *predict* ARC-AGI-3 competence across models requires adding more models (e.g., `Qwen/Qwen3-0.6B-Base` locally, `gemma4:e4b-it` via Ollama, and remote 27B+ models) under the exact same harness.
3. **Contamination not checked:** Neither pretraining contamination for ARC-AGI-3 game mechanics nor synthetic HMM familiarity was audited for `OLMo-2-0425-1B`.
4. **Cognitive-map measure validity:** As established in `analysis/cognitive-map-derisk/summary.md`, `OLMo-2-0425-1B` does not converge beyond a 1-HMM on Wing (`k_eff < 1`) or unigram on Arch/Mess3 (`k_eff < 0`), its activation probes do not beat exact next-token probabilities under held-out-sequence splits ($\Delta R^2_{\text{acts}-\text{NTP}} < 0$), and naive $KL_{\text{full}}(t) = a t^{-b} + c$ fits from $t=1$ are dominated by the first-10-token alphabet-identification transient.
5. **Action budget & fallback telemetry:** Each run uses `max_actions = 150` (smaller than the 1500-action frontier solver budget, though well above Level 1 human baselines of 7–78 actions). When OLMo fails to emit a syntactically valid legal action, the runner falls back to log-probability scoring over legal discrete actions / top object centroids; `Parse%` makes this reliance explicit rather than hidden.

