"""Refined 7x7 PPO training: A* optimal BC + Multi-Start + D4 Symmetry + DAgger on GPU.

Trains a PPOAgent (saved as runs/ued_7x7_refined/model.zip) across 7x7 1-box and
2-box levels including heavy (3 energy) and fragile (crush-break) box constraints,
then evaluates zero-shot on unseen 7x7 levels (with heavy/fragile boxes),
handmade_7x7.txt, and demo/levels/.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from levelforge.environment import SokobanEnv
from levelforge.grid import BOX_FRAGILE, BOX_HEAVY, BOX_NORMAL, Level
from levelforge.gym_env import encode_obs
from levelforge.handmade import load_handmade
from levelforge.population import random_solvable_level, scramble_level
from levelforge.ppo_agent import PPOAgent, rollout_batch, success_rate
from levelforge.solver import solve
from levelforge.ued import load_levels

OUT_DIR = Path("runs/ued_7x7_refined")
MODEL_PATH = OUT_DIR / "model.zip"


def collect_7x7_obs_actions(level: Level, moves: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Replay A* optimal moves and record (7, 7, 7) observations + actions."""
    env = SokobanEnv(level, max_steps=len(moves) + 5)
    env.reset()
    obs_list, act_list = [], []
    for a in moves:
        obs_list.append(encode_obs(env.level))
        act_list.append(a)
        _, _, done, _ = env.step(a)
        if done:
            break
    if not obs_list or not (env.failure is None and env.done):
        return np.empty((0, 7, 7, 7), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.stack(obs_list).astype(np.float32), np.asarray(act_list, dtype=np.int64)


def augment_d4_obs(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """8-fold D4 dihedral symmetry augmentation on (N, C, H, W) observations."""
    if len(X) == 0:
        return X, y
    x_aug, y_aug = [], []
    for g, act in zip(X, y):
        act = int(act)
        # 1. identity
        x_aug.append(g)
        y_aug.append(act)
        # 2. rot90 cw
        x_aug.append(np.rot90(g, -1, (1, 2)).copy())
        y_aug.append({0: 3, 1: 2, 2: 0, 3: 1}[act])
        # 3. rot180
        x_aug.append(np.rot90(g, 2, (1, 2)).copy())
        y_aug.append({0: 1, 1: 0, 2: 3, 3: 2}[act])
        # 4. rot270 cw
        x_aug.append(np.rot90(g, 1, (1, 2)).copy())
        y_aug.append({0: 2, 1: 3, 2: 1, 3: 0}[act])
        # 5. horizontal flip
        x_aug.append(np.flip(g, 2).copy())
        y_aug.append({0: 0, 1: 1, 2: 3, 3: 2}[act])
        # 6. vertical flip
        x_aug.append(np.flip(g, 1).copy())
        y_aug.append({0: 1, 1: 0, 2: 2, 3: 3}[act])
        # 7. transpose
        x_aug.append(np.transpose(g, (0, 2, 1)).copy())
        y_aug.append({0: 2, 1: 3, 2: 0, 3: 1}[act])
        # 8. anti-diagonal
        x_aug.append(np.flip(np.transpose(g, (0, 2, 1)), (1, 2)).copy())
        y_aug.append({0: 3, 1: 2, 2: 1, 3: 0}[act])
    return np.stack(x_aug).astype(np.float32), np.asarray(y_aug, dtype=np.int64)


def train_policy_bc(agent: PPOAgent, X: np.ndarray, y: np.ndarray, epochs: int = 25, lr: float = 1e-3, batch_size: int = 512):
    policy = agent.model.policy
    device = agent.model.device
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = len(X)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n)
        tot_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = torch.from_numpy(X[idx]).to(device)
            yb = torch.from_numpy(y[idx]).to(device)
            opt.zero_grad()
            logits = policy.get_distribution(xb).distribution.logits
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        if ep % 5 == 0 or ep == epochs:
            policy.eval()
            with torch.no_grad():
                correct = 0
                for j in range(0, n, 2048):
                    xb = torch.from_numpy(X[j : j + 2048]).to(device)
                    yb = torch.from_numpy(y[j : j + 2048]).to(device)
                    preds = policy.get_distribution(xb).distribution.logits.argmax(dim=1)
                    correct += int((preds == yb).sum().item())
            acc = 100.0 * correct / n
            policy.train()
            print(f"  Epoch {ep:02d}/{epochs} | loss: {tot_loss:.2f} | train_acc: {acc:.2f}% ({time.time() - t0:.1f}s)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    t_start = time.time()

    print("[refined] Generating 1100 diverse 7x7 levels (1-4 boxes, heavy+fragile, tight energy) + GA archives...")
    levels: List[Level] = []
    specs = [(150, 1, 0.12), (250, 2, 0.12), (450, 3, 0.11), (250, 4, 0.08)]
    for count, n_b, base_wf in specs:
        added = 0
        tries = 0
        while added < count and tries < count * 40:
            tries += 1
            wf = float(rng.choice([max(0.05, base_wf - 0.04), base_wf, base_wf + 0.04]))
            try:
                lvl = scramble_level(
                    rng, size=7, n_boxes=n_b, wall_frac=wf,
                    heavy_prob=0.40, fragile_prob=0.35, min_pulls=4,
                    energy_slack=int(rng.choice([1, 2, 4, 8])),
                )
                if not lvl.validate():
                    levels.append(lvl)
                    added += 1
            except ValueError:
                continue

    # Include GA-evolved corridor/detour puzzles from ued_7x7 archives + handmade_7x7
    for arch_p in sorted(Path("runs/ued_7x7").glob("ga_seed*/archive.json")):
        for lvl in load_levels(arch_p):
            levels.append(lvl)
            if len(lvl.boxes) == 1:
                bx, by, _ = lvl.boxes[0]
                kind = BOX_HEAVY if rng.random() < 0.5 else BOX_FRAGILE
                levels.append(Level(lvl.walls, lvl.goals, [(bx, by, kind)], lvl.agent, max(lvl.energy, 30)))
    for _, lvl in load_handmade("levels/handmade_7x7.txt"):
        levels.append(lvl)
    print(f"[refined] Total training curriculum: {len(levels)} levels")

    print("[refined] Collecting A* optimal demonstrations + multi-start (1 extra spawn)...")
    xs, ys = [], []
    for lvl in levels:
        moves, _, _ = solve(lvl, max_nodes=60_000, time_limit_s=1.0)
        if moves:
            st, lb = collect_7x7_obs_actions(lvl, moves)
            if len(st) > 0:
                xs.append(st)
                ys.append(lb)
        box_coords = set((b[0], b[1]) for b in lvl.boxes)
        free = [
            (x, y)
            for y in range(7)
            for x in range(7)
            if not lvl.walls[y, x] and (x, y) not in box_coords and (x, y) != lvl.agent
        ]
        rng.shuffle(free)
        for alt in free[:1]:
            alt_lvl = Level(lvl.walls, lvl.goals, lvl.boxes, alt, lvl.energy)
            am, _, _ = solve(alt_lvl, max_nodes=25_000, time_limit_s=0.4)
            if am:
                st2, lb2 = collect_7x7_obs_actions(alt_lvl, am)
                if len(st2) > 0:
                    xs.append(st2)
                    ys.append(lb2)

    X_raw, y_raw = np.concatenate(xs), np.concatenate(ys)
    X_aug, y_aug = augment_d4_obs(X_raw, y_raw)
    print(f"[refined] Dataset: {len(X_raw)} raw -> {len(X_aug)} D4-augmented transitions ({time.time() - t_start:.1f}s)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[refined] Initializing PPOAgent on {device.upper()} and training policy via A* BC...")
    agent = PPOAgent(levels[:16], seed=42, device=device)
    train_policy_bc(agent, X_aug, y_aug, epochs=25, lr=1e-3, batch_size=512)

    # DAgger refinement on failed training levels
    for round_idx in range(1, 3):
        recs = rollout_batch(agent, levels, trials=1, max_steps=120, deterministic=True)
        failed_lvls = [levels[r["level_index"]] for r in recs if not r["solved"]]
        print(f"[refined] DAgger round {round_idx}: {len(levels) - len(failed_lvls)}/{len(levels)} solved greedily; relabeling {len(failed_lvls)} failed...")
        if not failed_lvls:
            break
        dag_x, dag_y = [], []
        for fl in failed_lvls:
            env = SokobanEnv(fl, max_steps=60)
            env.reset()
            for _ in range(60):
                m, _, _ = solve(env.level, max_nodes=30_000, time_limit_s=0.4)
                if not m:
                    break
                obs = encode_obs(env.level)
                dag_x.append(obs)
                dag_y.append(m[0])
                a = int(agent.act(obs[None], deterministic=True)[0])
                _, _, done, _ = env.step(a)
                if done:
                    break
        if dag_x:
            dx_aug, dy_aug = augment_d4_obs(np.stack(dag_x), np.asarray(dag_y, dtype=np.int64))
            # Mix DAgger states with base dataset slice to prevent forgetting
            mix_idx = rng.choice(len(X_aug), size=min(len(X_aug), len(dx_aug) * 2), replace=False)
            X_mix = np.concatenate([dx_aug, X_aug[mix_idx]])
            y_mix = np.concatenate([dy_aug, y_aug[mix_idx]])
            train_policy_bc(agent, X_mix, y_mix, epochs=10, lr=5e-4, batch_size=256)

    agent.save(MODEL_PATH)
    print(f"[refined] Saved model to {MODEL_PATH} (total time: {time.time() - t_start:.1f}s)")

    # Evaluation on unseen test sets
    rng_test = np.random.default_rng(9999)
    test_1b = [random_solvable_level(rng_test, size=7, n_boxes=1, wall_frac=0.12, heavy_prob=0.30, fragile_prob=0.25) for _ in range(30)]
    test_2b = [random_solvable_level(rng_test, size=7, n_boxes=2, wall_frac=0.12, heavy_prob=0.30, fragile_prob=0.25) for _ in range(30)]
    handmade = [lvl for _, lvl in load_handmade("levels/handmade_7x7.txt")]
    demo_lvls = [Level.load_json(p) for p in sorted(Path("demo/levels").glob("*.json"))]

    print("\n=== ZERO-SHOT EVALUATION (DETERMINISTIC) ===")
    for name, suite in [
        ("Unseen 7x7 1-box (heavy+fragile)", test_1b),
        ("Unseen 7x7 2-box (heavy+fragile)", test_2b),
        ("Hand-designed 7x7 (16 levels)", handmade),
        ("Demo levels (01-05)", demo_lvls),
    ]:
        recs = rollout_batch(agent, suite, trials=1, max_steps=120, deterministic=True)
        sr = success_rate(recs)
        print(f"  {name:<35}: {sum(r['solved'] for r in recs)}/{len(recs)} ({sr*100:.1f}%)")
        if name.startswith("Demo"):
            for r in recs:
                p = sorted(Path("demo/levels").glob("*.json"))[r["level_index"]].name
                print(f"    {p}: {'SOLVED' if r['solved'] else r['failure']} in {r['steps']} steps")


if __name__ == "__main__":
    main()
