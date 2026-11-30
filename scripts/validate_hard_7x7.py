"""Hard 7x7 stress-test validation: more boxes/slots + higher failure hazards.

Evaluates runs/ued_7x7_refined/model.zip across three escalating A*-verified
7x7 validation tiers with heavy boxes (tight energy budgets), fragile boxes
(crush-shatter hazards), denser walls (deadlock hazards), and 2-4 boxes/slots.

Outputs:
    runs/hard_validation_7x7/validation_report.json
    runs/hard_validation_7x7/levels/tier{1,2,3}_XX.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from levelforge.environment import SokobanEnv
from levelforge.grid import BOX_HEAVY, Level
from levelforge.gym_env import encode_obs
from levelforge.population import scramble_level
from levelforge.ppo_agent import PPOAgent
from levelforge.solver import solve

MODEL_PATH = Path("runs/ued_7x7_refined/model.zip")
OUT_DIR = Path("runs/hard_validation_7x7")
LVL_DIR = OUT_DIR / "levels"


def min_goal_dist(goals: List[Tuple[int, int]]) -> int:
    if len(goals) < 2:
        return 0
    return min(
        abs(goals[i][0] - goals[j][0]) + abs(goals[i][1] - goals[j][1])
        for i in range(len(goals))
        for j in range(i + 1, len(goals))
    )


def generate_hard_tier(
    rng: np.random.Generator,
    count: int,
    n_boxes: int,
    wall_frac: float,
    heavy_prob: float,
    fragile_prob: float,
    min_dist: int,
    energy_slack: int,
    min_opt_moves: int = 8,
) -> List[Tuple[Level, int]]:
    out: List[Tuple[Level, int]] = []
    tries = 0
    while len(out) < count and tries < count * 80:
        tries += 1
        try:
            lvl = scramble_level(
                rng,
                size=7,
                n_boxes=n_boxes,
                wall_frac=wall_frac,
                heavy_prob=heavy_prob,
                fragile_prob=fragile_prob,
                min_pulls=4,
                energy_slack=energy_slack,
            )
        except ValueError:
            continue
        if min_goal_dist(lvl.goals) < min_dist:
            continue
        if lvl.validate():
            continue
        moves, _, _ = solve(lvl, max_nodes=80_000, time_limit_s=1.5)
        if not moves or len(moves) < min_opt_moves:
            continue
        # Tighten energy budget to exact heavy-push requirement + small slack when heavy box exists
        has_heavy = any(k == BOX_HEAVY for _, _, k in lvl.boxes)
        if has_heavy:
            # Estimate exact heavy energy cost from optimal A* replay
            env_chk = SokobanEnv(Level(lvl.walls, lvl.goals, lvl.boxes, lvl.agent, 999), max_steps=len(moves) + 2)
            env_chk.reset()
            for a in moves:
                env_chk.step(a)
            used_energy = 999 - env_chk.level.energy
            tight_energy = max(3, used_energy + energy_slack)
            lvl = Level(lvl.walls, lvl.goals, lvl.boxes, lvl.agent, tight_energy)
            # Re-verify solvable under tight energy
            m2, _, _ = solve(lvl, max_nodes=80_000, time_limit_s=1.5)
            if m2 is None:
                continue
            moves = m2
        out.append((lvl, len(moves)))
    return out


def eval_suite(agent: PPOAgent, suite: List[Tuple[Level, int]], deterministic: bool = True, max_steps: int = 120) -> Dict:
    solved = 0
    steps_list = []
    opt_list = []
    failures: Dict[str, int] = {}
    invalid_pushes_total = 0

    for lvl, opt_len in suite:
        env = SokobanEnv(lvl, max_steps=max_steps)
        env.reset()
        while not env.done:
            obs = encode_obs(env.level)
            action = int(agent.act(obs[None], deterministic=deterministic)[0])
            _, _, _, info = env.step(action)
            invalid_pushes_total += int(info.get("invalid_push", False))
        if env.failure is None and env.done:
            solved += 1
        else:
            fkey = env.failure or "unknown"
            failures[fkey] = failures.get(fkey, 0) + 1
        steps_list.append(env.steps)
        opt_list.append(opt_len)

    n = max(1, len(suite))
    return {
        "count": len(suite),
        "solved": solved,
        "solve_rate_pct": round(100.0 * solved / n, 1),
        "mean_steps": round(float(np.mean(steps_list)), 1) if steps_list else 0.0,
        "mean_optimal_steps": round(float(np.mean(opt_list)), 1) if opt_list else 0.0,
        "invalid_heavy_push_events": invalid_pushes_total,
        "failures": failures,
    }


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {MODEL_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LVL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    t0 = time.time()

    print("[validate] Generating 3 hard 7x7 validation tiers (A*-verified)...")
    tier1 = generate_hard_tier(rng, count=30, n_boxes=2, wall_frac=0.15, heavy_prob=0.50, fragile_prob=0.50, min_dist=3, energy_slack=0, min_opt_moves=8)
    tier2 = generate_hard_tier(rng, count=30, n_boxes=3, wall_frac=0.12, heavy_prob=0.45, fragile_prob=0.45, min_dist=3, energy_slack=1, min_opt_moves=8)
    tier3 = generate_hard_tier(rng, count=20, n_boxes=4, wall_frac=0.08, heavy_prob=0.40, fragile_prob=0.40, min_dist=2, energy_slack=2, min_opt_moves=8)
    print(f"[validate] Generated {len(tier1)} Tier-1 (2-box), {len(tier2)} Tier-2 (3-box), {len(tier3)} Tier-3 (4-box) in {time.time() - t0:.1f}s")

    for t_idx, suite in enumerate((tier1, tier2, tier3), 1):
        for i, (lvl, _) in enumerate(suite, 1):
            lvl.save_json(LVL_DIR / f"tier{t_idx}_{i:02d}.json")

    dummy = [tier1[0][0]]
    agent = PPOAgent.load(MODEL_PATH, dummy, device="cpu", n_envs=1)

    report = {}
    print("\n" + "=" * 84)
    print("HARD 7x7 VALIDATION REPORT (MORE BOXES, DISTANT SLOTS, TIGHT ENERGY, FRAGILE/HEAVY)")
    print("=" * 84)
    for label, suite in [
        ("Tier 1: 2-box Heavy/Fragile Tight-Energy", tier1),
        ("Tier 2: 3-box Distant-Slot Multi-Hazard", tier2),
        ("Tier 3: 4-box Dense Multi-Slot Stress", tier3),
    ]:
        res_det = eval_suite(agent, suite, deterministic=True, max_steps=120)
        res_st = eval_suite(agent, suite, deterministic=False, max_steps=120)
        report[label] = {"deterministic": res_det, "stochastic": res_st}
        print(f"\n[{label}] (mean optimal A* = {res_det['mean_optimal_steps']} steps)")
        print(f"  Deterministic : {res_det['solved']}/{res_det['count']} ({res_det['solve_rate_pct']}%) | failures={res_det['failures']} | invalid_heavy_push={res_det['invalid_heavy_push_events']}")
        print(f"  Stochastic    : {res_st['solved']}/{res_st['count']} ({res_st['solve_rate_pct']}%) | failures={res_st['failures']} | invalid_heavy_push={res_st['invalid_heavy_push_events']}")

    report_path = OUT_DIR / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[validate] Saved report -> {report_path}")


if __name__ == "__main__":
    main()
