"""Reproducible, resumable ARC-AGI-3 runner for local HuggingFace models and baselines.

Designed for Admissible Contestant evaluation: observations use only public 64x64
frames, available_actions, state, and levels_completed — never game source code or
game-specific rules. Writes each (game, seed) result atomically as soon as it
finishes and skips completed pairs on restart.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
from scipy import ndimage

import arc_agi
from arc_agi.base import OperationMode
from arcengine import GameAction

ACTION_ID_TO_LABEL: dict[int, str] = {
    0: "RESET",
    1: "UP",
    2: "DOWN",
    3: "LEFT",
    4: "RIGHT",
    5: "SPACEBAR",
    6: "CLICK",
    7: "UNDO",
}
LABEL_TO_ACTION_ID: dict[str, int] = {v: k for k, v in ACTION_ID_TO_LABEL.items()}
LABEL_ALIASES: dict[str, int] = {
    "ACTION0": 0,
    "ACTION1": 1,
    "ACTION2": 2,
    "ACTION3": 3,
    "ACTION4": 4,
    "ACTION5": 5,
    "ACTION6": 6,
    "ACTION7": 7,
    "NORTH": 1,
    "SOUTH": 2,
    "WEST": 3,
    "EAST": 4,
    "SPACE": 5,
    "ACT": 5,
}
HEX_CHARS = "0123456789abcdef"


def quiet_arc_logging() -> None:
    for name in ("arc_agi", "arc_agi.scorecard", "arcengine"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False


def extract_objects(grid: np.ndarray, bg_color: int, max_objects: int = 10) -> list[dict[str, Any]]:
    """Find salient connected components of non-background colors on the public 64x64 grid."""
    objects: list[dict[str, Any]] = []
    colors, counts = np.unique(grid, return_counts=True)
    for color, count in sorted(zip(colors.tolist(), counts.tolist()), key=lambda kv: -kv[1]):
        if color == bg_color or count == 0:
            continue
        mask = grid == color
        labeled, n_comp = ndimage.label(mask)
        slices = ndimage.find_objects(labeled)
        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ys, xs = slc
            sub = labeled[slc] == comp_idx
            area = int(sub.sum())
            if area == 0:
                continue
            py, px = np.nonzero(sub)
            cy = int(round(ys.start + float(py.mean())))
            cx = int(round(xs.start + float(px.mean())))
            objects.append(
                {
                    "color": int(color),
                    "hex": HEX_CHARS[int(color) % 16],
                    "area": area,
                    "bbox": [int(xs.start), int(ys.start), int(xs.stop - 1), int(ys.stop - 1)],
                    "cx": cx,
                    "cy": cy,
                }
            )
    # Prefer compact interactive-sized objects plus largest structures (avoid huge borders dominating).
    objects.sort(key=lambda o: (o["area"] > 1200, -o["area"], o["cy"], o["cx"]))
    return objects[:max_objects]


def downsample_grid_ascii(grid: np.ndarray, bg_color: int, block: int = 4) -> str:
    """Downsample 64x64 grid to 16x16 ASCII showing dominant non-background color per 4x4 block."""
    h, w = grid.shape
    rows: list[str] = []
    for y in range(0, h, block):
        chars: list[str] = []
        for x in range(0, w, block):
            patch = grid[y : y + block, x : x + block].ravel()
            non_bg = patch[patch != bg_color]
            if non_bg.size == 0:
                chars.append(".")
            else:
                vals, cnts = np.unique(non_bg, return_counts=True)
                dom = int(vals[int(np.argmax(cnts))])
                chars.append(HEX_CHARS[dom % 16])
        rows.append("".join(chars))
    return "\n".join(rows)


def summarize_observation(
    grid: np.ndarray,
    prev_grid: np.ndarray | None,
    available_actions: list[int],
    levels_completed: int,
    win_levels: int,
    state_name: str,
    step_idx: int,
) -> tuple[str, list[dict[str, Any]], int]:
    """Construct compact, admissible text summary of one public ARC-AGI-3 observation."""
    vals, cnts = np.unique(grid, return_counts=True)
    bg_color = int(vals[int(np.argmax(cnts))])
    objects = extract_objects(grid, bg_color, max_objects=8)
    ascii_map = downsample_grid_ascii(grid, bg_color, block=4)

    changed_pixels = 0
    diff_line = "Diff: initial frame"
    if prev_grid is not None:
        diff_mask = grid != prev_grid
        changed_pixels = int(diff_mask.sum())
        if changed_pixels == 0:
            diff_line = "Diff: 0 pixels changed (no effect)"
        else:
            ys, xs = np.nonzero(diff_mask)
            diff_line = (
                f"Diff: {changed_pixels} pixels changed in box "
                f"x=[{int(xs.min())}..{int(xs.max())}], y=[{int(ys.min())}..{int(ys.max())}]"
            )

    avail_labels = [ACTION_ID_TO_LABEL[a] for a in available_actions if a in ACTION_ID_TO_LABEL]
    if 6 in available_actions:
        avail_str = ", ".join(lbl if lbl != "CLICK" else "CLICK <x> <y>" for lbl in avail_labels)
    else:
        avail_str = ", ".join(avail_labels)

    obj_lines = [
        f"  #{i}: color={o['hex']} area={o['area']} center=({o['cx']},{o['cy']}) "
        f"box=({o['bbox'][0]},{o['bbox'][1]})-({o['bbox'][2]},{o['bbox'][3]})"
        for i, o in enumerate(objects)
    ]
    obj_text = "\n".join(obj_lines) if obj_lines else "  (none)"

    text = (
        f"Step {step_idx} | State: {state_name} | Levels: {levels_completed}/{win_levels}\n"
        f"Available Actions: {avail_str}\n"
        f"{diff_line}\n"
        f"Grid (16x16 downsample of 64x64, bg={HEX_CHARS[bg_color % 16]} as '.'):\n"
        f"{ascii_map}\n"
        f"Objects (x,y in 0..63):\n"
        f"{obj_text}\n"
    )
    return text, objects, changed_pixels


BASE_HEADER = (
    "You are playing an unknown interactive 64x64 grid puzzle game. "
    "Infer the hidden rules from how the grid changes after each action and complete all levels.\n"
    "At each step, write one short Thought line and one Action line using ONLY an available action.\n\n"
)

EXAMPLE_DISCRETE = (
    "Example:\n"
    "Available Actions: UP, DOWN, LEFT, RIGHT\n"
    "Diff: 0 pixels changed (no effect)\n"
    "Thought: Moving UP had no effect, so try RIGHT to explore.\n"
    "Action: RIGHT\n\n"
)

EXAMPLE_CLICK = (
    "Example:\n"
    "Available Actions: CLICK <x> <y>\n"
    "Objects (x,y in 0..63):\n"
    "  #0: color=8 area=16 center=(20,36) box=(18,34)-(22,38)\n"
    "Thought: Click object #0 at its center (20, 36) to test its effect.\n"
    "Action: CLICK 20 36\n\n"
)


def build_prompt(history: list[str], current_obs_text: str, available_actions: list[int]) -> str:
    has_click = 6 in available_actions
    has_discrete = any(a != 6 for a in available_actions)
    examples = ""
    if has_discrete:
        examples += EXAMPLE_DISCRETE
    if has_click:
        examples += EXAMPLE_CLICK
    hist_block = ""
    if history:
        hist_block = "Recent History:\n" + "\n".join(history) + "\n\n"
    return f"{BASE_HEADER}{examples}--- Current Game ---\n{hist_block}{current_obs_text}Thought:"


def parse_action_from_text(
    text: str, available_actions: list[int]
) -> tuple[int | None, dict[str, int] | None, str, str]:
    """Parse Thought and Action from model completion.

    Returns (action_id_or_None, data_or_None, thought_text, action_text).
    """
    m_act = re.search(r"(?:^|\n)\s*Action\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m_act:
        thought_text = text[: m_act.start()].strip()
        action_text = m_act.group(1).strip()
    else:
        thought_text = text.strip()
        action_text = ""

    if not action_text:
        return None, None, thought_text, ""

    avail_set = set(available_actions)
    upper = action_text.upper()

    # Check CLICK x y first if CLICK (6) is available.
    if 6 in avail_set:
        m_click = re.search(r"CLICK\s*[\(\[]?\s*(\d{1,2})\s*[,\s]+\s*(\d{1,2})\s*[\)\]]?", upper)
        if m_click:
            x = max(0, min(63, int(m_click.group(1))))
            y = max(0, min(63, int(m_click.group(2))))
            return 6, {"x": x, "y": y}, thought_text, action_text

    # Check discrete action labels.
    tokens = re.findall(r"[A-Z0-9_]+", upper)
    for tok in tokens[:3]:
        aid = LABEL_TO_ACTION_ID.get(tok, LABEL_ALIASES.get(tok))
        if aid is not None and aid in avail_set and aid != 6:
            return aid, None, thought_text, action_text

    return None, None, thought_text, action_text


@dataclass
class StepDecision:
    action_id: int
    data: dict[str, int] | None
    selection_source: str
    prompt_tokens: int
    reasoning_tokens: int
    action_tokens: int
    output_tokens: int
    thought: str
    raw_output: str
    chosen_nll: float | None = None
    action_entropy: float | None = None


class RandomPolicy:
    """Admissible uniform-random baseline matching experiments/agents/0000-random-agent."""

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset_seed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def decide(
        self,
        prompt: str,
        available_actions: list[int],
        objects: list[dict[str, Any]],
    ) -> StepDecision:
        aid = self._rng.choice(available_actions)
        data = None
        if aid == 6:
            data = {"x": self._rng.randrange(64), "y": self._rng.randrange(64)}
        return StepDecision(
            action_id=aid,
            data=data,
            selection_source="random_policy",
            prompt_tokens=0,
            reasoning_tokens=0,
            action_tokens=0,
            output_tokens=0,
            thought="",
            raw_output=ACTION_ID_TO_LABEL[aid] if data is None else f"CLICK {data['x']} {data['y']}",
        )


class HFCausalLMPolicy:
    """Local HuggingFace causal LM policy (e.g. allenai/OLMo-2-0425-1B) on GPU/CPU."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

        self.torch = torch
        self.StoppingCriteria = StoppingCriteria
        self.StoppingCriteriaList = StoppingCriteriaList

        self.model_id: str = cfg["model_id"]
        self.local_files_only: bool = bool(cfg.get("local_files_only", True))
        self.device: str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype_name = cfg.get("dtype", "bfloat16")
        self.dtype = getattr(torch, dtype_name)
        self.temperature: float = float(cfg.get("temperature", 0.7))
        self.top_p: float = float(cfg.get("top_p", 0.9))
        self.max_new_tokens: int = int(cfg.get("max_new_tokens", 64))
        self.max_prompt_tokens: int = int(cfg.get("max_prompt_tokens", 3072))
        self.do_sample: bool = self.temperature > 0.0

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
            dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        self._rng = random.Random(0)

    def reset_seed(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)

    def _make_stop_criteria(self, prompt_len: int):
        tokenizer = self.tokenizer
        StoppingCriteria = self.StoppingCriteria
        StoppingCriteriaList = self.StoppingCriteriaList

        class StopAfterActionLine(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                gen = input_ids[0, prompt_len:]
                if gen.shape[0] < 4:
                    return False
                text = tokenizer.decode(gen, skip_special_tokens=True)
                if "\nStep " in text or "\n---" in text or "\nExample " in text:
                    return True
                m = re.search(r"(?:^|\n)\s*Action\s*:\s*[^\n]+\n", text, flags=re.IGNORECASE)
                return m is not None

        return StoppingCriteriaList([StopAfterActionLine()])

    def _score_candidate_strings(
        self, prefix_ids, candidates: list[str]
    ) -> tuple[list[float], float]:
        """Compute exact length-normalized log-probabilities of short candidate action strings."""
        torch = self.torch
        logps: list[float] = []
        with torch.no_grad():
            # Prefill prefix once using KV cache so scoring all candidates is cheap.
            out = self.model(input_ids=prefix_ids, use_cache=True)
            first_logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
            for cand in candidates:
                c_ids = self.tokenizer.encode(" " + cand, add_special_tokens=False)
                if not c_ids:
                    logps.append(-1e9)
                    continue
                if len(c_ids) == 1:
                    logps.append(float(first_logp[c_ids[0]].item()))
                else:
                    # Run short continuation without mutating shared cache.
                    full = torch.cat(
                        [prefix_ids, torch.tensor([c_ids], dtype=torch.long, device=self.device)],
                        dim=1,
                    )
                    logits = self.model(input_ids=full, use_cache=False).logits[0]
                    start = prefix_ids.shape[1] - 1
                    lp = torch.log_softmax(logits[start : start + len(c_ids)].float(), dim=-1)
                    score = sum(float(lp[i, tid].item()) for i, tid in enumerate(c_ids)) / len(c_ids)
                    logps.append(score)
        arr = np.asarray(logps, dtype=np.float64)
        arr = arr - np.max(arr)
        probs = np.exp(arr)
        probs /= probs.sum()
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        return probs.tolist(), entropy

    def decide(
        self,
        prompt: str,
        available_actions: list[int],
        objects: list[dict[str, Any]],
    ) -> StepDecision:
        torch = self.torch
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] > self.max_prompt_tokens:
            input_ids = input_ids[:, -self.max_prompt_tokens :]
        input_ids = input_ids.to(self.device)
        prompt_tokens = int(input_ids.shape[1])

        stop_criteria = self._make_stop_criteria(prompt_tokens)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "stopping_criteria": stop_criteria,
            "use_cache": True,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with torch.no_grad():
            out_ids = self.model.generate(input_ids, **gen_kwargs)

        gen_ids = out_ids[0, prompt_tokens:]
        output_tokens = int(gen_ids.shape[0])
        raw_output = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Trim any trailing synthetic next-step header produced before stopping triggered.
        raw_clean = re.split(r"\n(?:Step \d+|---|Example \d+)", raw_output, maxsplit=1)[0].strip()

        aid, data, thought, action_text = parse_action_from_text(raw_clean, available_actions)
        reasoning_tokens = (
            len(self.tokenizer.encode(thought, add_special_tokens=False)) if thought else 0
        )
        action_tokens = (
            len(self.tokenizer.encode(action_text, add_special_tokens=False)) if action_text else 0
        )

        if aid is not None:
            return StepDecision(
                action_id=aid,
                data=data,
                selection_source="generated",
                prompt_tokens=prompt_tokens,
                reasoning_tokens=reasoning_tokens,
                action_tokens=action_tokens,
                output_tokens=output_tokens,
                thought=thought,
                raw_output=raw_clean,
            )

        # Fallback: score legal action candidates using model log-probabilities.
        fallback_prefix = prompt + (f" {thought}\nAction:" if thought else " Explore.\nAction:")
        fb_ids = self.tokenizer(fallback_prefix, return_tensors="pt", add_special_tokens=True)[
            "input_ids"
        ]
        if fb_ids.shape[1] > self.max_prompt_tokens:
            fb_ids = fb_ids[:, -self.max_prompt_tokens :]
        fb_ids = fb_ids.to(self.device)

        candidates: list[tuple[str, int, dict[str, int] | None]] = []
        for a in available_actions:
            if a == 6:
                if objects:
                    for obj in objects[:6]:
                        candidates.append(
                            (f"CLICK {obj['cx']} {obj['cy']}", 6, {"x": obj["cx"], "y": obj["cy"]})
                        )
                else:
                    cx, cy = self._rng.randrange(64), self._rng.randrange(64)
                    candidates.append((f"CLICK {cx} {cy}", 6, {"x": cx, "y": cy}))
            elif a in ACTION_ID_TO_LABEL:
                candidates.append((ACTION_ID_TO_LABEL[a], a, None))

        if not candidates:
            aid = self._rng.choice(available_actions)
            data = {"x": self._rng.randrange(64), "y": self._rng.randrange(64)} if aid == 6 else None
            return StepDecision(
                action_id=aid,
                data=data,
                selection_source="random_fallback",
                prompt_tokens=prompt_tokens,
                reasoning_tokens=reasoning_tokens,
                action_tokens=action_tokens,
                output_tokens=output_tokens,
                thought=thought,
                raw_output=raw_clean,
            )

        probs, entropy = self._score_candidate_strings(fb_ids, [c[0] for c in candidates])
        if self.do_sample:
            idx = self._rng.choices(range(len(candidates)), weights=probs, k=1)[0]
        else:
            idx = int(np.argmax(probs))
        chosen_label, aid, data = candidates[idx]
        chosen_nll = float(-np.log(max(probs[idx], 1e-12)))
        src = "logprob_click_fallback" if aid == 6 else "logprob_fallback"
        return StepDecision(
            action_id=aid,
            data=data,
            selection_source=src,
            prompt_tokens=prompt_tokens,
            reasoning_tokens=reasoning_tokens,
            action_tokens=action_tokens,
            output_tokens=output_tokens,
            thought=thought,
            raw_output=raw_clean or f"[fallback -> {chosen_label}]",
            chosen_nll=chosen_nll,
            action_entropy=entropy,
        )


def compute_rhae(
    levels_completed: int,
    win_levels: int,
    level_actions: list[int],
    baseline_actions: list[int],
) -> float:
    """Compute ARC-AGI-3 RHAE score (0..1) from completed level action counts and baselines."""
    if win_levels <= 0 or levels_completed <= 0 or not baseline_actions:
        return 0.0
    total_weight = 0.0
    weighted_sum = 0.0
    for idx in range(win_levels):
        w = idx + 1  # ARC-AGI-3 triangular level weights
        total_weight += w
        if idx < levels_completed and idx < len(level_actions) and idx < len(baseline_actions):
            act = max(1, int(level_actions[idx]))
            base = max(1, int(baseline_actions[idx]))
            lvl_score = min(1.0, (base / act) ** 2)
            weighted_sum += w * lvl_score
    return float(weighted_sum / total_weight) if total_weight > 0 else 0.0


def load_game_metadata(env_dir: Path, game_id: str) -> dict[str, Any]:
    short_id, _, version = game_id.partition("-")
    candidates = [
        env_dir / short_id / version / "metadata.json",
        env_dir / short_id / "metadata.json",
    ]
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_single_episode(
    arcade: arc_agi.Arcade,
    policy: RandomPolicy | HFCausalLMPolicy,
    game_id: str,
    seed: int,
    max_actions: int,
    history_len: int,
    env_dir: Path,
    model_name: str,
    config_name: str,
) -> dict[str, Any]:
    t0 = time.time()
    # Deterministic per-(game, seed) RNG seed so runs are reproducible and distinct across seeds.
    game_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(game_id))
    run_rng_seed = (seed * 100003 + game_hash * 97 + 17) % (2**31 - 1)
    policy.reset_seed(run_rng_seed)

    meta = load_game_metadata(env_dir, game_id)
    baseline_actions = meta.get("baseline_actions", [])

    env = arcade.make(game_id, seed=seed)
    obs = env.reset()
    if obs is None or not obs.frame:
        raise RuntimeError(f"Failed to reset {game_id} seed={seed}")

    win_levels = int(obs.win_levels)
    prev_grid: np.ndarray | None = None
    history: list[str] = []

    actions_taken = 0
    level_start_action = 0
    level_actions: list[int] = []
    resets_on_game_over = 0
    nonzero_changes = 0
    source_counts: dict[str, int] = {}

    total_prompt_tokens = 0
    total_reasoning_tokens = 0
    total_action_tokens = 0
    total_output_tokens = 0
    entropies: list[float] = []
    nlls: list[float] = []
    sample_steps: list[dict[str, Any]] = []

    prev_levels = int(obs.levels_completed)

    while actions_taken < max_actions:
        state_name = obs.state.name if hasattr(obs.state, "name") else str(obs.state)
        if state_name == "WIN":
            break

        grid = np.asarray(obs.frame[-1], dtype=np.int32)
        avail = list(obs.available_actions)

        if state_name == "GAME_OVER" or not avail:
            obs_next = env.step(GameAction.RESET)
            actions_taken += 1
            resets_on_game_over += 1
            history.append(f"Step {actions_taken - 1}: AUTO_RESET after GAME_OVER")
            history = history[-history_len:]
            prev_grid = None
            if obs_next is None or not obs_next.frame:
                break
            obs = obs_next
            prev_levels = int(obs.levels_completed)
            continue

        obs_text, objects, _ = summarize_observation(
            grid=grid,
            prev_grid=prev_grid,
            available_actions=avail,
            levels_completed=int(obs.levels_completed),
            win_levels=win_levels,
            state_name=state_name,
            step_idx=actions_taken,
        )
        prompt = build_prompt(history, obs_text, avail)
        decision = policy.decide(prompt, avail, objects)

        total_prompt_tokens += decision.prompt_tokens
        total_reasoning_tokens += decision.reasoning_tokens
        total_action_tokens += decision.action_tokens
        total_output_tokens += decision.output_tokens
        source_counts[decision.selection_source] = source_counts.get(decision.selection_source, 0) + 1
        if decision.action_entropy is not None:
            entropies.append(decision.action_entropy)
        if decision.chosen_nll is not None:
            nlls.append(decision.chosen_nll)

        action_enum = GameAction.from_id(decision.action_id)
        obs_next = env.step(action_enum, data=decision.data)
        actions_taken += 1

        if obs_next is None or not obs_next.frame:
            break

        next_grid = np.asarray(obs_next.frame[-1], dtype=np.int32)
        changed = int((next_grid != grid).sum())
        if changed > 0:
            nonzero_changes += 1

        next_levels = int(obs_next.levels_completed)
        next_state = obs_next.state.name if hasattr(obs_next.state, "name") else str(obs_next.state)
        if next_levels > prev_levels:
            level_actions.append(actions_taken - level_start_action)
            level_start_action = actions_taken
            prev_levels = next_levels

        act_desc = (
            f"CLICK ({decision.data['x']},{decision.data['y']})"
            if decision.action_id == 6 and decision.data
            else ACTION_ID_TO_LABEL.get(decision.action_id, str(decision.action_id))
        )
        history.append(
            f"Step {actions_taken - 1}: {act_desc} -> changed_px={changed}, "
            f"levels={next_levels}/{win_levels}, state={next_state}"
        )
        history = history[-history_len:]

        if len(sample_steps) < 5:
            sample_steps.append(
                {
                    "step": actions_taken - 1,
                    "action": act_desc,
                    "source": decision.selection_source,
                    "changed_px": changed,
                    "output_tokens": decision.output_tokens,
                    "reasoning_tokens": decision.reasoning_tokens,
                    "raw_output": decision.raw_output[:240],
                }
            )

        prev_grid = grid
        obs = obs_next

    wall_seconds = time.time() - t0
    final_levels = int(obs.levels_completed)
    final_state = obs.state.name if hasattr(obs.state, "name") else str(obs.state)
    model_steps = sum(source_counts.values())
    gen_ok = source_counts.get("generated", 0)

    return {
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_name": config_name,
        "model_name": model_name,
        "game_id": game_id,
        "short_game_id": game_id.partition("-")[0],
        "seed": seed,
        "run_rng_seed": run_rng_seed,
        "tags": meta.get("tags", []),
        "max_actions": max_actions,
        "actions_taken": actions_taken,
        "model_decisions": model_steps,
        "resets_on_game_over": resets_on_game_over,
        "levels_completed": final_levels,
        "win_levels": win_levels,
        "completion_fraction": float(final_levels / win_levels) if win_levels > 0 else 0.0,
        "final_state": final_state,
        "level_actions": level_actions,
        "baseline_actions": baseline_actions,
        "rhae_score": compute_rhae(final_levels, win_levels, level_actions, baseline_actions),
        "tokens": {
            "prompt_total": total_prompt_tokens,
            "reasoning_total": total_reasoning_tokens,
            "action_total": total_action_tokens,
            "output_total": total_output_tokens,
            "prompt_per_step": float(total_prompt_tokens / model_steps) if model_steps else 0.0,
            "reasoning_per_step": float(total_reasoning_tokens / model_steps) if model_steps else 0.0,
            "output_per_step": float(total_output_tokens / model_steps) if model_steps else 0.0,
        },
        "selection_sources": source_counts,
        "generated_parse_rate": float(gen_ok / model_steps) if model_steps else 0.0,
        "nonzero_change_rate": float(nonzero_changes / max(1, actions_taken - resets_on_game_over)),
        "fallback_mean_entropy": float(np.mean(entropies)) if entropies else None,
        "fallback_mean_nll": float(np.mean(nlls)) if nlls else None,
        "wall_seconds": round(wall_seconds, 2),
        "sample_steps": sample_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to JSON experiment config")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional cap on new runs this invocation")
    parser.add_argument("--no-summarize", action="store_true", help="Skip SUMMARY.md refresh after each run")
    args = parser.parse_args()

    quiet_arc_logging()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    config_name = cfg.get("name", args.config.stem)
    provider = cfg["provider"]
    model_name = cfg.get("model_id", provider)
    env_dir = Path(cfg.get("environments_dir", "environment_files"))
    output_dir = Path(cfg["output_dir"])
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "runs.jsonl"

    games: list[str] = list(cfg["games"])
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    max_actions = int(cfg.get("max_actions", 150))
    history_len = int(cfg.get("history_len", 8))

    # Build ordered job list and filter already completed runs.
    jobs: list[tuple[str, int]] = [(g, s) for g in games for s in seeds]
    pending: list[tuple[str, int]] = []
    for g, s in jobs:
        out_file = runs_dir / f"{g}_seed{s}.json"
        if out_file.is_file():
            try:
                existing = json.loads(out_file.read_text(encoding="utf-8"))
                if existing.get("status") == "completed":
                    continue
            except Exception:
                pass
        pending.append((g, s))

    print(
        f"[{datetime.now(timezone.utc).isoformat()}] config={config_name} model={model_name} "
        f"total_jobs={len(jobs)} already_done={len(jobs) - len(pending)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("All jobs already completed.", flush=True)
        return

    if args.max_runs is not None:
        pending = pending[: args.max_runs]

    t_load = time.time()
    if provider == "random":
        policy: RandomPolicy | HFCausalLMPolicy = RandomPolicy()
    elif provider == "hf_causal_lm":
        policy = HFCausalLMPolicy(cfg)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    print(f"Loaded policy ({provider}: {model_name}) in {time.time() - t_load:.1f}s", flush=True)

    arcade = arc_agi.Arcade(
        operation_mode=OperationMode.OFFLINE,
        environments_dir=str(env_dir),
        recordings_dir=str(output_dir / "_tmp_recordings"),
    )

    summarize_script = Path(__file__).resolve().parent / "summarize.py"
    completed_this_session = 0
    for idx, (game_id, seed) in enumerate(pending, start=1):
        out_file = runs_dir / f"{game_id}_seed{seed}.json"
        try:
            rec = run_single_episode(
                arcade=arcade,
                policy=policy,
                game_id=game_id,
                seed=seed,
                max_actions=max_actions,
                history_len=history_len,
                env_dir=env_dir,
                model_name=model_name,
                config_name=config_name,
            )
            atomic_write_json(out_file, rec)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                compact = {k: v for k, v in rec.items() if k != "sample_steps"}
                fh.write(json.dumps(compact) + "\n")
            completed_this_session += 1
            print(
                f"[{idx}/{len(pending)}] {game_id} seed={seed}: "
                f"levels={rec['levels_completed']}/{rec['win_levels']} "
                f"actions={rec['actions_taken']} parse={rec['generated_parse_rate']:.2f} "
                f"out_tok={rec['tokens']['output_total']} reason_tok={rec['tokens']['reasoning_total']} "
                f"time={rec['wall_seconds']}s",
                flush=True,
            )
        except Exception as exc:
            err_rec = {
                "status": "error",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "config_name": config_name,
                "model_name": model_name,
                "game_id": game_id,
                "seed": seed,
                "error": f"{type(exc).__name__}: {exc}",
            }
            atomic_write_json(out_file, err_rec)
            print(f"[{idx}/{len(pending)}] ERROR {game_id} seed={seed}: {err_rec['error']}", flush=True)

        gc.collect()
        if provider == "hf_causal_lm":
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not args.no_summarize and summarize_script.is_file():
            try:
                import subprocess

                subprocess.run(
                    [sys.executable, str(summarize_script)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    print(
        f"[{datetime.now(timezone.utc).isoformat()}] Session finished: "
        f"{completed_this_session}/{len(pending)} runs completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
