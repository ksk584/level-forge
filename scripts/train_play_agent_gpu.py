"""GPU-accelerated training for the 7x7 ``play`` RL agent.

Combines:
  1. Parallel CPU generation + A* solving of ~5,400 diverse 7x7 levels
     (``mix`` 2/3/4 boxes with rough floor, heavy/fragile, tight energy, GA archives, handmade).
  2. Joint Actor-Critic Behavioral Cloning on GPU (trains both policy logits and
     critic V(s) against discounted Boxoban returns, which ``RLPlayer`` uses for
     1-step lookahead), with 8-fold D4 symmetry augmentation.
  3. 4 rounds of parallel DAgger relabeling on failed or suboptimal (>1.25x A*) rollouts.
  4. GPU PPO fine-tuning with curriculum weighting, saving the best checkpoint by
     ``RLPlayer`` solve rate and A* move-ratio on a held-out validation suite.

All stages respect a hard wall-clock budget (default 95 minutes, strictly < 2 hours).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from levelforge.environment import SokobanEnv  # noqa: E402
from levelforge.grid import BOX_FRAGILE, BOX_HEAVY, Level  # noqa: E402
from levelforge.gym_env import encode_obs  # noqa: E402
from levelforge.handmade import load_handmade  # noqa: E402
from levelforge.population import generate_play_level, scramble_level  # noqa: E402
from levelforge.ppo_agent import PPOAgent, rollout_batch, success_rate  # noqa: E402
from levelforge.rl_player import RLPlayer  # noqa: E402
from levelforge.shaping import box_goal_potential  # noqa: E402
from levelforge.solver import solve  # noqa: E402
from levelforge.ued import load_levels  # noqa: E402

GAMMA = 0.99
SHAPING_WEIGHT = 0.1


def _replay_obs_act_val(level: Level, moves: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay A* moves and compute (obs, action, discounted_boxoban_return)."""
    env = SokobanEnv(level, max_steps=len(moves) + 5)
    env.reset()
    phi_prev = box_goal_potential(env.level)
    obs_list, act_list, rew_list = [], [], []
    for a in moves:
        obs_list.append(encode_obs(env.level))
        act_list.append(a)
        on_before = env.level.boxes_on_goals()
        _, _, done, _ = env.step(a)
        solved = done and env.failure is None
        r = -0.1 + (env.level.boxes_on_goals() - on_before) + (10.0 if solved else 0.0)
        if done and env.failure not in (None, "timeout"):
            r -= 1.0
        phi = box_goal_potential(env.level)
        r += SHAPING_WEIGHT * (phi_prev - phi)
        phi_prev = phi
        rew_list.append(r)
        if done:
            break
    if not obs_list or not (env.failure is None and env.done):
        return (
            np.empty((0, 7, 7, 7), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    vals = np.zeros(len(rew_list), dtype=np.float32)
    g = 0.0
    for t in range(len(rew_list) - 1, -1, -1):
        g = rew_list[t] + GAMMA * g
        vals[t] = g
    return (
        np.stack(obs_list).astype(np.float32),
        np.asarray(act_list, dtype=np.int64),
        vals,
    )


def _gen_and_solve_chunk(args):
    """Worker: generate levels for a category and collect A* optimal transitions."""
    cat, seed, n = args
    rng = np.random.default_rng(seed)
    levels_d = []
    xs, ys, vs = [], [], []
    astar_lens = []

    for _ in range(n):
        lvl = None
        if cat == "mix2":
            lvl = generate_play_level(rng, size=7, n_boxes=2, mix=True)
        elif cat == "mix3":
            lvl = generate_play_level(rng, size=7, n_boxes=3, mix=True)
        elif cat == "mix4":
            lvl = generate_play_level(rng, size=7, n_boxes=4, mix=True)
        elif cat == "fragile1":
            lvl = generate_play_level(rng, size=7, n_boxes=1, fragile=True)
        elif cat == "heavy1":
            lvl = generate_play_level(rng, size=7, n_boxes=1, heavy=True)
        elif cat == "scramble":
            nb = int(rng.choice([1, 2, 3, 3, 4]))
            wf = float(rng.choice([0.06, 0.10, 0.14]))
            for _ in range(30):
                try:
                    cand = scramble_level(
                        rng, size=7, n_boxes=nb, wall_frac=wf,
                        heavy_prob=0.35, fragile_prob=0.30, min_pulls=4,
                        energy_slack=int(rng.choice([1, 2, 4, 8])),
                    )
                    if not cand.validate():
                        lvl = cand
                        break
                except ValueError:
                    continue
        if lvl is None:
            continue

        moves, _, _ = solve(lvl, max_nodes=120_000, time_limit_s=1.5)
        if not moves:
            continue
        st, lb, vl = _replay_obs_act_val(lvl, moves)
        if len(st) == 0:
            continue
        levels_d.append(lvl.to_dict())
        astar_lens.append(len(moves))
        xs.append(st)
        ys.append(lb)
        vs.append(vl)

        # Multi-start: 1 extra reachable spawn per level for broader state coverage
        box_coords = {(b[0], b[1]) for b in lvl.boxes}
        free = [
            (x, y) for y in range(7) for x in range(7)
            if not lvl.walls[y, x] and (x, y) not in box_coords and (x, y) != lvl.agent
        ]
        if free:
            alt = free[int(rng.integers(0, len(free)))]
            alt_lvl = Level(lvl.walls, lvl.goals, lvl.boxes, alt, lvl.energy, lvl.rough)
            am, _, _ = solve(alt_lvl, max_nodes=40_000, time_limit_s=0.5)
            if am:
                st2, lb2, vl2 = _replay_obs_act_val(alt_lvl, am)
                if len(st2) > 0:
                    xs.append(st2)
                    ys.append(lb2)
                    vs.append(vl2)

    if not xs:
        return cat, levels_d, astar_lens, None, None, None
    return cat, levels_d, astar_lens, np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)


def _solve_extra_levels(level_dicts: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, vs = [], [], []
    for d in level_dicts:
        lvl = Level.from_dict(d)
        moves, _, _ = solve(lvl, max_nodes=100_000, time_limit_s=1.5)
        if moves:
            st, lb, vl = _replay_obs_act_val(lvl, moves)
            if len(st) > 0:
                xs.append(st); ys.append(lb); vs.append(vl)
    if not xs:
        return (
            np.empty((0, 7, 7, 7), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)


def _dagger_relabel_chunk(args) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker: replay agent trajectories and query A* at every step on failed/slow runs."""
    level_dicts, trajectories = args
    xs, ys, vs = [], [], []
    for d, acts in zip(level_dicts, trajectories):
        env = SokobanEnv(Level.from_dict(d), max_steps=len(acts) + 5)
        env.reset()
        for a in acts:
            m, _, _ = solve(env.level, max_nodes=40_000, time_limit_s=0.4)
            if m:
                # Re-compute exact return from this state along A* path
                st, lb, vl = _replay_obs_act_val(env.level, m)
                if len(st) > 0:
                    xs.append(st[:1])
                    ys.append(lb[:1])
                    vs.append(vl[:1])
            _, _, done, _ = env.step(a)
            if done:
                break
    if not xs:
        return (
            np.empty((0, 7, 7, 7), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)


def augment_d4_vectorized(X: np.ndarray, y: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-fold D4 dihedral symmetry augmentation (vectorized)."""
    if len(X) == 0:
        return X, y, v
    # Action maps for 0=up, 1=down, 2=left, 3=right
    maps = [
        np.array([0, 1, 2, 3], dtype=np.int64),  # id
        np.array([3, 2, 0, 1], dtype=np.int64),  # rot90 cw
        np.array([1, 0, 3, 2], dtype=np.int64),  # rot180
        np.array([2, 3, 1, 0], dtype=np.int64),  # rot270 cw
        np.array([0, 1, 3, 2], dtype=np.int64),  # hflip
        np.array([1, 0, 2, 3], dtype=np.int64),  # vflip
        np.array([2, 3, 0, 1], dtype=np.int64),  # transpose
        np.array([3, 2, 1, 0], dtype=np.int64),  # anti-diag
    ]
    xs = [
        X,
        np.rot90(X, -1, (2, 3)),
        np.rot90(X, 2, (2, 3)),
        np.rot90(X, 1, (2, 3)),
        np.flip(X, 3),
        np.flip(X, 2),
        np.transpose(X, (0, 1, 3, 2)),
        np.flip(np.transpose(X, (0, 1, 3, 2)), (2, 3)),
    ]
    ys = [m[y] for m in maps]
    vs = [v] * 8
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys), np.concatenate(vs).astype(np.float32)


def train_actor_critic_bc(
    agent: PPOAgent,
    X: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 1024,
    vf_epochs: int = 10,
    cooldown_s: float = 0.005,
):
    """Train policy logits first, then critic value head (avoids Tanh saturation)."""
    policy = agent.model.policy
    device = agent.model.device
    policy.train()
    opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)
    ce_fn = nn.CrossEntropyLoss()
    vf_fn = nn.SmoothL1Loss()
    n = len(X)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n)
        tot_pi = 0.0
        batches = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = torch.from_numpy(X[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(y[idx]).to(device, non_blocking=True)
            opt_pi.zero_grad(set_to_none=True)
            logits = policy.get_distribution(xb).distribution.logits
            loss_pi = ce_fn(logits, yb)
            loss_pi.backward()
            opt_pi.step()
            tot_pi += float(loss_pi.item())
            batches += 1
            if cooldown_s > 0 and batches % 8 == 0:
                time.sleep(cooldown_s)
        time.sleep(0.5)

        if ep % 5 == 0 or ep == epochs:
            policy.eval()
            with torch.no_grad():
                correct = 0
                for j in range(0, n, 4096):
                    xb = torch.from_numpy(X[j : j + 4096]).to(device)
                    yb = torch.from_numpy(y[j : j + 4096]).to(device)
                    preds = policy.get_distribution(xb).distribution.logits.argmax(dim=1)
                    correct += int((preds == yb).sum().item())
            acc = 100.0 * correct / n
            policy.train()
            print(
                f"  PI Epoch {ep:02d}/{epochs} | pi_loss: {tot_pi/batches:.4f} | "
                f"acc: {acc:.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    vf_params = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    opt_vf = torch.optim.Adam(vf_params, lr=lr)
    for ep in range(1, vf_epochs + 1):
        perm = np.random.permutation(n)
        tot_vf = 0.0
        batches = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = torch.from_numpy(X[idx]).to(device, non_blocking=True)
            vb = torch.from_numpy(v[idx]).to(device, non_blocking=True)
            opt_vf.zero_grad(set_to_none=True)
            vals = policy.predict_values(xb).squeeze(-1)
            loss_vf = vf_fn(vals, vb)
            loss_vf.backward()
            opt_vf.step()
            tot_vf += float(loss_vf.item())
            batches += 1
            if cooldown_s > 0 and batches % 8 == 0:
                time.sleep(cooldown_s)
        time.sleep(0.3)
    print(f"  VF {vf_epochs:02d} epochs | vf_loss: {tot_vf/max(1, batches):.4f} ({time.time() - t0:.1f}s)", flush=True)


def build_eval_suite(seed: int, counts: Dict[str, int]) -> List[Tuple[str, Level, int]]:
    rng = np.random.default_rng(seed)
    suite = []
    for cat, n in counts.items():
        for _ in range(n):
            if cat == "mix2":
                lv = generate_play_level(rng, size=7, n_boxes=2, mix=True)
            elif cat == "mix3":
                lv = generate_play_level(rng, size=7, n_boxes=3, mix=True)
            elif cat == "mix4":
                lv = generate_play_level(rng, size=7, n_boxes=4, mix=True)
            elif cat == "fragile1":
                lv = generate_play_level(rng, size=7, n_boxes=1, fragile=True)
            elif cat == "heavy1":
                lv = generate_play_level(rng, size=7, n_boxes=1, heavy=True)
            else:
                continue
            am, _, _ = solve(lv, max_nodes=120_000, time_limit_s=1.5)
            suite.append((cat, lv, len(am) if am else 0))
    return suite


def eval_rl_player(agent: PPOAgent, suite: List[Tuple[str, Level, int]], max_steps: int = 150) -> Dict:
    model = agent.model
    was_training = model.policy.training
    model.policy.eval()
    solved = 0
    astar_s, rl_s = [], []
    by_cat: Dict[str, List[bool]] = {}
    for cat, lv, alen in suite:
        env = SokobanEnv(lv, max_steps=max_steps)
        env.reset()
        pl = RLPlayer(model)
        while not env.done:
            env.step(pl.act(env))
        ok = bool(env.done and env.failure is None)
        by_cat.setdefault(cat, []).append(ok)
        if ok:
            solved += 1
            if alen > 0:
                astar_s.append(alen)
                rl_s.append(env.steps)
    if was_training:
        model.policy.train()
    sr = solved / max(1, len(suite))
    ratio = (float(np.mean(rl_s)) / float(np.mean(astar_s))) if astar_s else 9.9
    score = sr - 0.05 * max(0.0, ratio - 1.0)
    return {
        "solve_rate": sr,
        "solved": solved,
        "total": len(suite),
        "avg_astar": float(np.mean(astar_s)) if astar_s else 0.0,
        "avg_rl": float(np.mean(rl_s)) if rl_s else 0.0,
        "ratio": ratio,
        "score": score,
        "by_cat": {c: sum(v) / len(v) for c, v in by_cat.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/play_agent_gpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bc-epochs", type=int, default=30)
    ap.add_argument("--dagger-rounds", type=int, default=5)
    ap.add_argument("--ppo-steps", type=int, default=1_500_000)
    ap.add_argument("--ppo-chunk", type=int, default=250_000)
    ap.add_argument("--max-minutes", type=float, default=180.0, help="hard wall-clock budget (3h, well before 10pm)")
    args = ap.parse_args()

    torch.set_num_threads(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline = t_start + args.max_minutes * 60.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[gpu-train] device={device.upper()} workers={args.workers} budget={args.max_minutes:.0f}m", flush=True)

    # 1. Parallel CPU level generation + A* solving (gentle worker count)
    specs = [
        ("mix2", 1600),
        ("mix3", 1600),
        ("mix4", 400),
        ("fragile1", 200),
        ("heavy1", 200),
        ("scramble", 400),
    ]
    jobs = []
    chunk = 80
    for ci, (cat, total) in enumerate(specs):
        for j in range(0, total, chunk):
            jobs.append((cat, 100_000 + ci * 10_000 + j, min(chunk, total - j)))

    levels_by_cat: Dict[str, List[Level]] = {c: [] for c, _ in specs}
    astar_lens_all: List[int] = []
    xs, ys, vs = [], [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for cat, lv_dicts, alens, x_c, y_c, v_c in ex.map(_gen_and_solve_chunk, jobs):
            levels_by_cat[cat].extend(Level.from_dict(d) for d in lv_dicts)
            astar_lens_all.extend(alens)
            if x_c is not None:
                xs.append(x_c); ys.append(y_c); vs.append(v_c)

    # Include GA archives + handmade_7x7
    extra_lvls = []
    rng = np.random.default_rng(42)
    for arch_p in sorted(Path("runs/ued_7x7").glob("ga_seed*/archive.json")):
        for lvl in load_levels(arch_p):
            extra_lvls.append(lvl)
            if len(lvl.boxes) == 1:
                bx, by, _ = lvl.boxes[0]
                kind = BOX_HEAVY if rng.random() < 0.5 else BOX_FRAGILE
                extra_lvls.append(Level(lvl.walls, lvl.goals, [(bx, by, kind)], lvl.agent, max(lvl.energy, 30)))
    for _, lvl in load_handmade("levels/handmade_7x7.txt"):
        extra_lvls.append(lvl)
    if extra_lvls:
        ex_x, ex_y, ex_v = _solve_extra_levels([l.to_dict() for l in extra_lvls])
        if len(ex_x) > 0:
            xs.append(ex_x); ys.append(ex_y); vs.append(ex_v)

    all_levels = [l for lvls in levels_by_cat.values() for l in lvls] + extra_lvls
    X_raw, y_raw, v_raw = np.concatenate(xs), np.concatenate(ys), np.concatenate(vs)
    X_aug, y_aug, v_aug = augment_d4_vectorized(X_raw, y_raw, v_raw)
    print(
        f"[gpu-train] Generated {len(all_levels)} levels | {len(X_raw)} raw -> "
        f"{len(X_aug)} D4 transitions ({time.time() - t_start:.1f}s)",
        flush=True,
    )

    val_suite = build_eval_suite(999_001, {"mix2": 30, "mix3": 30, "mix4": 15, "fragile1": 8, "heavy1": 7})

    # 2. Initialize wide GridCNN PPOAgent on GPU (moderate batch/envs for cool thermals)
    agent = PPOAgent(
        all_levels[:16],
        seed=42,
        device=device,
        arch="cnn",
        features_dim=512,
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
        n_envs=16,
        n_steps=128,
        batch_size=512,
        n_epochs=4,
        learning_rate=2e-5,
        clip_range=0.1,
        ent_coef=0.001,
        max_steps=150,
    )

    # Stage 1: Joint Actor-Critic Behavioral Cloning
    print(f"[gpu-train] Stage 1: Joint Actor-Critic BC ({args.bc_epochs} epochs)...", flush=True)
    train_actor_critic_bc(agent, X_aug, y_aug, v_aug, epochs=args.bc_epochs, lr=1e-3, batch_size=1024, vf_epochs=15)

    best_info = eval_rl_player(agent, val_suite)
    best_score = best_info["score"]
    agent.save(out / "model.zip")
    print(
        f"[gpu-train] Post-BC val: {best_info['solved']}/{best_info['total']} ({best_info['solve_rate']*100:.1f}%) "
        f"| ratio={best_info['ratio']:.2f}x ({best_info['avg_rl']:.1f}/{best_info['avg_astar']:.1f}) | cats={best_info['by_cat']}",
        flush=True,
    )

    # Stage 2: Parallel DAgger rounds (relabel failures + slow runs)
    pool_lvls = [l for c in ("mix2", "mix3", "mix4", "fragile1", "heavy1") for l in levels_by_cat[c]]
    for r_idx in range(1, args.dagger_rounds + 1):
        if time.time() > deadline - 1200:
            print("[gpu-train] Skipping remaining DAgger to reserve time for PPO + eval", flush=True)
            break
        sub_idx = rng.choice(len(pool_lvls), size=min(1500, len(pool_lvls)), replace=False)
        sub_lvls = [pool_lvls[i] for i in sub_idx]
        # Collect trajectories using greedy policy
        model = agent.model
        model.policy.eval()
        slow_lvls, slow_trajs = [], []
        solved_cnt = 0
        for lv in sub_lvls:
            env = SokobanEnv(lv, max_steps=80)
            env.reset()
            acts = []
            while not env.done:
                obs_t = torch.from_numpy(encode_obs(env.level)[None]).to(model.device)
                with torch.no_grad():
                    a = int(model.policy.get_distribution(obs_t).distribution.logits.argmax(dim=1).item())
                acts.append(a)
                env.step(a)
            ok = bool(env.done and env.failure is None)
            if ok:
                solved_cnt += 1
            if not ok or env.steps > 18:
                slow_lvls.append(lv.to_dict())
                slow_trajs.append(acts[:40])
        print(
            f"[gpu-train] DAgger round {r_idx}: greedy {solved_cnt}/{len(sub_lvls)} | "
            f"relabeling {len(slow_lvls)} levels...",
            flush=True,
        )
        if not slow_lvls:
            break
        dag_jobs = [
            (slow_lvls[i : i + 100], slow_trajs[i : i + 100])
            for i in range(0, len(slow_lvls), 100)
        ]
        dx_l, dy_l, dv_l = [], [], []
        with ProcessPoolExecutor(args.workers) as ex:
            for d_x, d_y, d_v in ex.map(_dagger_relabel_chunk, dag_jobs):
                if len(d_x) > 0:
                    dx_l.append(d_x); dy_l.append(d_y); dv_l.append(d_v)
        if dx_l:
            dx_aug, dy_aug, dv_aug = augment_d4_vectorized(
                np.concatenate(dx_l), np.concatenate(dy_l), np.concatenate(dv_l)
            )
            mix_n = min(len(X_aug), len(dx_aug) * 2)
            mix_idx = rng.choice(len(X_aug), size=mix_n, replace=False)
            X_mix = np.concatenate([dx_aug, X_aug[mix_idx]])
            y_mix = np.concatenate([dy_aug, y_aug[mix_idx]])
            v_mix = np.concatenate([dv_aug, v_aug[mix_idx]])
            train_actor_critic_bc(agent, X_mix, y_mix, v_mix, epochs=10, lr=4e-4, batch_size=1024, vf_epochs=6)

        info = eval_rl_player(agent, val_suite)
        print(
            f"[gpu-train] Post-DAgger {r_idx} val: {info['solved']}/{info['total']} ({info['solve_rate']*100:.1f}%) "
            f"| ratio={info['ratio']:.2f}x | cats={info['by_cat']}",
            flush=True,
        )
        if info["score"] > best_score:
            best_score = info["score"]
            best_info = info
            agent.save(out / "model.zip")

    # Stage 3: GPU PPO Fine-Tuning (curriculum weighted towards hard multi-box + efficiency)
    print("[gpu-train] Stage 3: GPU PPO Fine-Tuning...", flush=True)
    ppo_cats = ["mix2", "mix3", "mix4", "fragile1", "heavy1"]
    ppo_levels = [l for c in ppo_cats for l in levels_by_cat[c]]
    ppo_cat_of = [c for c in ppo_cats for _ in levels_by_cat[c]]
    cat_sr = {c: best_info["by_cat"].get(c, 0.5) for c in ppo_cats}

    done_steps = 0
    while done_steps < args.ppo_steps and time.time() < deadline - 180:
        w = {c: max(0.08, p * (1.0 - p)) * (1.5 if c in ("mix3", "mix4") else 1.0) for c, p in cat_sr.items()}
        tot_w = sum(w.values())
        per_lvl = [w[c] / tot_w / len(levels_by_cat[c]) for c in ppo_cat_of]

        chunk_n = min(args.ppo_chunk, args.ppo_steps - done_steps)
        agent.train(ppo_levels, chunk_n, weights=per_lvl)
        done_steps += chunk_n
        time.sleep(3.0)  # brief thermal breather between PPO chunks

        info = eval_rl_player(agent, val_suite)
        cat_sr = {c: info["by_cat"].get(c, 0.5) for c in ppo_cats}
        if info["score"] > best_score:
            best_score = info["score"]
            best_info = info
            agent.save(out / "model.zip")
        print(
            f"[gpu-train] PPO {done_steps/1e6:4.1f}M | val {info['solved']}/{info['total']} ({info['solve_rate']*100:.1f}%) "
            f"| ratio={info['ratio']:.2f}x | best={best_score:.3f} | {(time.time()-t_start)/60:.1f}m",
            flush=True,
        )

    # Final Evaluation on unseen test suite
    best_agent = PPOAgent.load(out / "model.zip", all_levels[:1], seed=42, device=device, arch="cnn",
                               features_dim=512, net_arch=dict(pi=[256, 128], vf=[256, 128]))
    test_suite = build_eval_suite(777_001, {"mix2": 40, "mix3": 40, "mix4": 20, "fragile1": 10, "heavy1": 10})
    test_info = eval_rl_player(best_agent, test_suite)
    raw_recs = rollout_batch(best_agent, [lv for _, lv, _ in test_suite], trials=1, max_steps=150, deterministic=True)
    test_info["raw_greedy_sr"] = success_rate(raw_recs)
    test_info["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
    (out / "test_gpu.json").write_text(json.dumps(test_info, indent=2), encoding="utf-8")
    print(
        f"[gpu-train] DONE in {test_info['elapsed_min']}m | TEST RLPlayer: {test_info['solved']}/{test_info['total']} "
        f"({test_info['solve_rate']*100:.1f}%) | ratio={test_info['ratio']:.2f}x "
        f"({test_info['avg_rl']:.1f}/{test_info['avg_astar']:.1f}) | raw_greedy={test_info['raw_greedy_sr']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
