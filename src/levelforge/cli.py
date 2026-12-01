"""LevelForge command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .coevolution import DEFAULT_CONFIG, run_coevolution
from .dqn import DQNAgent
from .evaluation import failure_breakdown, summarise_run
from .grid import Level
from .training import evaluate_levels, generate_level_pool, train_on_levels
from .visualize import render_level


def cmd_train_baseline(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = generate_level_pool(args.pool, seed=args.seed, size=args.size, n_boxes=args.n_boxes,
                               wall_frac=args.wall_frac)
    if args.init_from:
        agent = DQNAgent.init_from(args.init_from, args.size, args.size, seed=args.seed)
        print(f"[levelforge] warm-starting from {args.init_from}")
    else:
        agent = DQNAgent(args.size, args.size, seed=args.seed,
                         arch=getattr(args, "arch", "cnn"),
                         hidden=getattr(args, "hidden", 128))
    history = train_on_levels(agent, pool, episodes=args.episodes, max_steps=args.max_steps, seed=args.seed,
                              shaping=args.shaping, shaping_weight=args.shaping_weight)
    agent.save(out / "baseline.pt")
    with open(out / "baseline_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=str)
    solved = sum(1 for h in history if h["solved"])
    print(f"[levelforge] baseline trained: {solved}/{len(history)} episodes solved (see {out})")


def cmd_evolve(args):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "size": args.size,
        "n_boxes": args.n_boxes,
        "population_size": args.population,
        "generations": args.generations,
        "pretrain_episodes": args.pretrain_episodes,
        "retrain_episodes": args.retrain_episodes,
        "pool_size": args.pool,
        "eval_trials": args.eval_trials,
        "eval_epsilon": args.eval_epsilon,
        "topk_retrain": args.topk,
        "heldout_size": args.heldout_size,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "init_from": args.init_from,
    })
    run_coevolution(cfg, out_dir=args.out, generator=args.generator, name=args.name)


def cmd_pretrain_bc(args):
    """Behaviour-cloning warm start: train the Q-network as a classifier on expert traces."""
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn

    from .dqn import DQNAgent, build_q_network
    from .expert import generate_expert_dataset
    from .population import random_solvable_level
    from .training import evaluate_levels

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y = generate_expert_dataset(args.levels, size=args.size, n_boxes=args.n_boxes,
                                   seed=args.seed, wall_frac=args.wall_frac,
                                   heavy_prob=args.heavy_prob, fragile_prob=args.fragile_prob,
                                   use_solver=getattr(args, "use_solver", True),
                                   multi_start=getattr(args, "multi_start", 2),
                                   include_toys=getattr(args, "include_toys", True),
                                   mix_boxes=getattr(args, "mix_boxes", False),
                                   augment=getattr(args, "augment", False))
    print(f"[levelforge] collected {len(X)} expert steps from {args.levels} levels in {time.time() - t0:.1f}s")

    net = build_q_network(args.size, args.size, arch=args.arch, hidden=args.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    counts = np.bincount(y, minlength=4).astype(np.float64)
    print(f"[levelforge] action distribution (0 up 1 down 2 left 3 right): {counts.astype(int)}")
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(X))
    cut = max(1, int(0.9 * len(X)))
    tr_x, tr_y = X[idx[:cut]], y[idx[:cut]]
    va_x, va_y = X[idx[cut:]], y[idx[cut:]]

    def chunked_argmax_acc(net, xs, ys, batch=4096):
        """Accuracy without materialising one giant forward pass (OOM-safe)."""
        net.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(xs), batch):
                pred = net(torch.from_numpy(xs[i:i + batch])).argmax(dim=1)
                correct += int((pred == torch.from_numpy(ys[i:i + batch])).sum().item())
        return correct / max(1, len(xs))

    history = []
    for epoch in range(args.epochs):
        net.train()
        perm = np.random.permutation(len(tr_x))
        total = 0.0
        for i in range(0, len(tr_x), args.batch_size):
            j = perm[i:i + args.batch_size]
            xb = torch.from_numpy(tr_x[j])
            yb = torch.from_numpy(tr_y[j])
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item())
        net.eval()
        acc = chunked_argmax_acc(net, va_x, va_y)
        tacc = chunked_argmax_acc(net, tr_x, tr_y)
        net.train()
        history.append(acc)
        print(f"[levelforge] epoch {epoch + 1}/{args.epochs}  train_loss~{total:.1f}  train_acc={tacc:.3f}  val_action_acc={acc:.3f}")

    ckpt_path = out / "bc_policy.pt"
    torch.save({"policy_state_dict": net.state_dict(),
                "target_state_dict": net.state_dict(),
                "height": args.size,
                "width": args.size,
                "epsilon": 0.05,
                "arch": args.arch,
                "hidden": args.hidden}, ckpt_path)

    # Greedy held-out evaluation with the imitation policy.
    agent = DQNAgent.load(ckpt_path, seed=args.seed + 1)
    held = [random_solvable_level(rng, size=args.size, n_boxes=args.n_boxes,
                                  wall_frac=args.wall_frac, heavy_prob=args.heavy_prob,
                                  fragile_prob=args.fragile_prob)
            for _ in range(args.eval_levels)]
    _records, held_agg = evaluate_levels(agent, held, trials=1,
                                         max_steps=args.max_steps, seed=args.seed + 2)
    print("[levelforge] held-out evaluation with BC policy:")
    print(json.dumps(held_agg, indent=2))
    with open(out / "bc_report.json", "w", encoding="utf-8") as f:
        json.dump({"val_action_acc_history": history, "heldout": held_agg,
                   "n_samples": int(len(X))}, f, indent=2)
    print(f"[levelforge] saved {ckpt_path}")


def cmd_evaluate(args):
    out = Path(args.out)
    heldout = [Level.load_json(p) for p in sorted(out.glob("heldout_*.json"))]
    if not heldout:
        print("[levelforge] no heldout_*.json found; generating a fresh held-out set")
        rng_pool = generate_level_pool(args.heldout_size, seed=args.seed + 7777, size=args.size, n_boxes=args.n_boxes)
        heldout = rng_pool
    agent = DQNAgent.load(args.checkpoint)
    records, agg = evaluate_levels(agent, heldout, trials=args.trials, max_steps=args.max_steps, seed=args.seed)
    agg["failure_breakdown_pct"] = failure_breakdown(records)
    print(json.dumps(agg, indent=2))
    with open(out / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump({"aggregate": agg, "records": records}, f, indent=2)


def cmd_render(args):
    level = Level.load_json(args.level)
    render_level(level, args.out, title=args.title)
    print(f"[levelforge] wrote {args.out}")


def cmd_watch(args):
    level = Level.load_json(args.level)
    if args.solver:
        from .solver import solve
        from .tk_viewer import run_solver
        print("[levelforge] solving...")
        moves, nodes, dt = solve(level, max_nodes=2_000_000, time_limit_s=60.0)
        if moves is None:
            print(f"[levelforge] solver could not solve it (nodes={nodes}, t={dt:.2f}s)")
            return
        print(f"[levelforge] solved in {len(moves)} moves ({nodes} explored nodes, {dt:.2f}s)")
        run_solver(level, moves, delay_ms=args.delay)
        return
    if args.ppo:
        from .tk_viewer import run_ppo
        run_ppo(level, args.ppo, delay_ms=args.delay, deterministic=args.deterministic, seed=args.seed,
                max_steps=args.max_steps or 120)
        return
    if not args.checkpoint:
        print("[levelforge] --checkpoint (DQN) or --ppo (PPO model.zip) is required unless --solver is set")
        return
    if args.tk:
        from .tk_viewer import run_agent
        run_agent(level, args.checkpoint, delay_ms=args.delay, explore=args.explore, seed=args.seed)
        return
    if args.text:
        from .replay import run_text
        run_text(level, args.checkpoint, delay_ms=args.delay, max_steps=args.max_steps or 500,
                 explore=args.explore, seed=args.seed)
        return
    from .qt_viewer import run_agent
    run_agent(level, args.checkpoint, delay_ms=args.delay, explore=args.explore, seed=args.seed)


def cmd_play(args):
    from .population import generate_play_level

    rng = np.random.default_rng(args.seed)

    if args.level:
        level = Level.load_json(args.level)
        size = args.size if args.size is not None else level.width
        boxes = args.boxes if args.boxes is not None else len(level.boxes)
        if args.heavy or args.fragile or args.mix:
            print("[levelforge] --heavy/--fragile/--mix apply to 'New random puzzle', not to the loaded level")
    else:
        size = args.size if args.size is not None else 7
        boxes = args.boxes if args.boxes is not None else (0 if args.mix else 1)   # 0: mix picks 2 or 3
        level = None
    if args.mix and (args.heavy or args.fragile):
        raise SystemExit("[levelforge] use --mix on its own: it already picks heavy/fragile/plain boxes")
    if args.heavy and args.fragile and boxes < 2:
        boxes = 2
        print("[levelforge] --heavy with --fragile needs 2 boxes; using 2")

    def generate_next():
        return generate_play_level(rng, size=size, n_boxes=boxes, heavy=args.heavy, fragile=args.fragile,
                                   mix=args.mix)

    if level is None:
        level = generate_next()
    # RL agent: --ppo, else the agent trained on play's own puzzles, else the UED GA agents; a copy
    # fine-tuned on your solves (in --learn-dir) is used only if it was tuned from that same model.
    from .player_learning import resolve_play_model

    ppo, base = resolve_play_model(args.learn_dir, args.ppo)
    note = "" if ppo == base else f" (tuned on your solves, from {base})"
    print(f"[levelforge] RL agent: {ppo or 'none found (pass --ppo <model.zip>)'}{note}")
    if args.tk:
        from .tk_viewer import run_game
        run_game(level, generate_next, delay_ms=args.delay, ppo_model=ppo, learn_dir=args.learn_dir,
                 base_model=base, raw_policy=args.raw_policy)
        return
    from .web_game import run_game
    run_game(level, generate_next, ppo_model=ppo, learn_dir=args.learn_dir, port=args.port,
             open_browser=not args.no_browser, base_model=base, raw_policy=args.raw_policy)


def cmd_solve(args):
    from .solver import solve
    level = Level.load_json(args.level)
    moves, nodes, dt = solve(level, max_nodes=args.max_nodes, time_limit_s=args.time_limit)
    if moves is None:
        print(f"failed (nodes={nodes}, t={dt:.2f}s, max_nodes={args.max_nodes})")
        return
    print(f"solved in {len(moves)} moves (nodes={nodes}, t={dt:.2f}s)")


def cmd_summarise(args):
    print(json.dumps(summarise_run(args.metrics), indent=2))


def cmd_demo(args):
    """Tiny end-to-end run to verify the pipeline on CPU."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "size": args.size,
        "population_size": 6,
        "generations": 2,
        "pretrain_episodes": 20,
        "retrain_episodes": 10,
        "pool_size": 8,
        "heldout_size": 3,
        "eval_trials": 1,
        "topk_retrain": 2,
        "max_steps": 120,
        "max_nodes": 10000,
        "seed": args.seed,
    })
    run_coevolution(cfg, out_dir=args.out, generator="ga", name="demo")


def _parse_delay(val: str) -> int:
    try:
        f = float(val)
        if f <= 10.0:
            return max(30, int(f * 1000))
        return max(30, int(f))
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid delay value: {val}")


# ---------------------------------------------------------------------- #
# UED experiment (PPO agent): pretrain / run / attack / analyze / bench
# ---------------------------------------------------------------------- #
def _ued_cfg(args) -> dict:
    from .ued import UED_DEFAULTS

    cfg = dict(UED_DEFAULTS)
    if getattr(args, "config", None):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    for key in ("cycles", "steps_per_cycle", "pretrain_steps", "population", "ga_generations",
                "levels_per_cycle", "fitness", "novelty_weight", "device", "threads"):
        v = getattr(args, key, None)
        if v is not None:
            cfg[key] = v
    return cfg


def cmd_ued_pretrain(args):
    from .ued import pretrain

    cfg = _ued_cfg(args)
    for seed in args.seeds:
        pretrain(cfg, seed, Path(args.exp))


def cmd_ued_run(args):
    from .ued import CONDITIONS, run_condition

    cfg = _ued_cfg(args)
    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    for seed in args.seeds:
        for cond in conditions:
            run_condition(cfg, cond, seed, Path(args.exp))


def cmd_ued_attack(args):
    from .attack import run_attack

    cfg = _ued_cfg(args)
    model = args.model or str(Path(args.exp) / f"pretrain_seed{args.seeds[0]}" / "model.zip")
    run_attack(model, cfg, Path(args.exp) / "attack", budget=args.budget, seeds=args.seeds)


def cmd_ued_analyze(args):
    from .analysis import analyze

    analyze(args.exp, do_cross_eval=not args.no_cross_eval)


def cmd_agent_bench(args):
    from .agent_bench import run_agent_bench

    run_agent_bench(_ued_cfg(args), Path(args.exp) / "agent_bench", total_steps=args.steps, seed=args.seeds[0])


def _add_ued_common(p, seeds_default=(0, 1, 2)):
    p.add_argument("--exp", default="runs/ued", help="experiment directory")
    p.add_argument("--config", default=None, help="JSON config overriding UED defaults (e.g. configs/ued_7x7.json)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(seeds_default))
    p.add_argument("--device", default=None, help="auto | cpu | cuda")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--cycles", type=int, default=None)
    p.add_argument("--steps-per-cycle", dest="steps_per_cycle", type=int, default=None)
    p.add_argument("--pretrain-steps", dest="pretrain_steps", type=int, default=None)
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--ga-generations", dest="ga_generations", type=int, default=None)
    p.add_argument("--levels-per-cycle", dest="levels_per_cycle", type=int, default=None)
    p.add_argument("--fitness", choices=["regret", "failure", "learnability"], default=None)
    p.add_argument("--novelty-weight", dest="novelty_weight", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="levelforge", description="LevelForge: GA + DQN adversarial level generation for Sokoban")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train-baseline", help="Train the DQN agent on random solvable levels")
    t.add_argument("--episodes", type=int, default=300)
    t.add_argument("--pool", type=int, default=40)
    t.add_argument("--size", type=int, default=10)
    t.add_argument("--n-boxes", type=int, default=3)
    t.add_argument("--wall-frac", type=float, default=0.12)
    t.add_argument("--max-steps", type=int, default=300)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--out", default="runs/baseline")
    t.add_argument("--arch", choices=["cnn", "mlp"], default="cnn", help="network architecture")
    t.add_argument("--hidden", type=int, default=128, help="hidden layer size")
    t.add_argument("--init-from", default=None, help="warm-start weights from a BC/DQN checkpoint (e.g. runs/bc/bc_policy.pt)")
    t.add_argument("--shaping", action="store_true", help="use potential-based distance shaping (recommended)")
    t.add_argument("--shaping-weight", type=float, default=0.5)
    t.set_defaults(func=cmd_train_baseline)

    e = sub.add_parser("evolve", help="Run the GA + DQN co-evolution loop")
    e.add_argument("--size", type=int, default=10)
    e.add_argument("--n-boxes", type=int, default=3)
    e.add_argument("--population", type=int, default=24)
    e.add_argument("--generations", type=int, default=10)
    e.add_argument("--pretrain-episodes", type=int, default=300)
    e.add_argument("--retrain-episodes", type=int, default=120)
    e.add_argument("--pool", type=int, default=40)
    e.add_argument("--eval-trials", type=int, default=4)
    e.add_argument("--eval-epsilon", type=float, default=0.1,
                   help="exploration rate when scoring levels for GA fitness; 0 = greedy, i.e. pass/fail fitness")
    e.add_argument("--topk", type=int, default=5)
    e.add_argument("--heldout-size", type=int, default=20)
    e.add_argument("--max-steps", type=int, default=300)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--out", default="runs")
    e.add_argument("--name", default="coevolution")
    e.add_argument("--generator", choices=["ga", "random"], default="ga",
                   help="'random' is the ablation baseline: fresh random levels instead of GA breeding")
    e.add_argument("--init-from", default=None, help="warm-start agent from a BC policy (e.g. runs/bc/bc_policy.pt)")
    e.set_defaults(func=cmd_evolve)

    v = sub.add_parser("evaluate", help="Evaluate a checkpoint on held-out levels")
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--out", required=True, help="run directory containing heldout_*.json or for saving eval_report.json")
    v.add_argument("--trials", type=int, default=3)
    v.add_argument("--size", type=int, default=10)
    v.add_argument("--n-boxes", type=int, default=3)
    v.add_argument("--heldout-size", type=int, default=20)
    v.add_argument("--max-steps", type=int, default=300)
    v.add_argument("--seed", type=int, default=42)
    v.set_defaults(func=cmd_evaluate)

    r = sub.add_parser("render", help="Render a level JSON to PNG")
    r.add_argument("--level", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--title", default=None)
    r.set_defaults(func=cmd_render)

    p = sub.add_parser("play", help="Play a random Sokoban level or load one from JSON")
    p.add_argument("--level", default=None, help="optional level JSON (otherwise generate a random solvable puzzle)")
    p.add_argument("--size", type=int, default=None, help="random board size (default: 7, or the loaded level's size)")
    p.add_argument("--boxes", type=int, default=None, help="random box count (default: 1, or the loaded level's count)")
    p.add_argument("--seed", type=int, default=None, help="optional RNG seed; by default each launch is random")
    p.add_argument("--delay", type=int, default=250, help="milliseconds between agent moves in the --tk window (30-5000)")
    p.add_argument("--tk", action="store_true", help="use the old Tkinter window instead of the browser game")
    p.add_argument("--port", type=int, default=8765, help="local port for the browser game (default 8765; any free port if taken)")
    p.add_argument("--no-browser", action="store_true", help="start the browser game server without opening a browser")
    p.add_argument("--heavy", action="store_true", help="every random puzzle has one heavy box (a push costs 3 energy)")
    p.add_argument("--fragile", action="store_true",
                   help="every random puzzle has one fragile box and rough floor tiles that break it")
    p.add_argument("--mix", action="store_true",
                   help="every random puzzle has a random combination of plain, heavy and fragile boxes "
                        "(2-3 boxes, or --boxes N)")
    p.add_argument("--ppo", default=None,
                   help="PPO model.zip for the RL agent (default: runs/play_agent/model.zip, else "
                        "runs/ued_7x7_payload/ga_seed0/model.zip, else runs/ued_7x7/ga_seed0/model.zip; "
                        "the copy tuned on your solves in --learn-dir is used when it derives from it)")
    p.add_argument("--raw-policy", action="store_true",
                   help="RL agent without play-time action masking / revisit penalty (as in the experiments)")
    p.add_argument("--learn-dir", default="runs/player_learning",
                   help="where your solved games (games.jsonl) and the player-tuned model (model.zip) are saved")
    p.set_defaults(func=cmd_play)

    w = sub.add_parser("watch", help="Watch an agent (PPO --ppo, DQN --checkpoint) or the A* solver play a level")
    w.add_argument("--level", required=True)
    w.add_argument("--checkpoint", default=None, help="path to a checkpoint .pt written by evolve/train-baseline (not needed with --solver)")
    w.add_argument("--delay", type=_parse_delay, default=350, help="milliseconds (e.g. 300) or seconds (e.g. 0.3) between agent moves; +/- keys adjust live")
    w.add_argument("--text", action="store_true", help="headless mode: print board frames to the terminal instead of opening a window")
    w.add_argument("--max-steps", type=int, default=None, help="step cap (default: 120 with --ppo, as in evaluation; 500 for --text)")
    w.add_argument("--ppo", default=None, help="PPO model.zip from the UED experiments (Tk viewer)")
    w.add_argument("--deterministic", action="store_true", help="with --ppo: greedy actions instead of sampling (evaluation samples)")
    w.add_argument("--explore", type=float, default=0.0, help="exploration epsilon for replay (0 = pure greedy). Try 0.2-0.3 to see the agent move when undertrained")
    w.add_argument("--seed", type=int, default=0, help="RNG seed for --explore sampling")
    w.add_argument("--tk", action="store_true", help="use the Tkinter viewer (no Qt required, recommended)")
    w.add_argument("--solver", action="store_true", help="replay the A* solver solution instead of a DQN checkpoint (no checkpoint required)")
    w.set_defaults(func=cmd_watch)

    s = sub.add_parser("summarise", help="Summarise a metrics.jsonl file")
    s.add_argument("--metrics", required=True)
    s.set_defaults(func=cmd_summarise)

    b = sub.add_parser("pretrain-bc", help="Behaviour-cloning warm start from generator traces (recommended before evolve/train-baseline)")
    b.add_argument("--size", type=int, default=8)
    b.add_argument("--n-boxes", type=int, default=2)
    b.add_argument("--levels", type=int, default=150)
    b.add_argument("--epochs", type=int, default=15)
    b.add_argument("--batch-size", type=int, default=256)
    b.add_argument("--lr", type=float, default=1e-3)
    b.add_argument("--hidden", type=int, default=256)
    b.add_argument("--arch", choices=["cnn", "mlp"], default="cnn", help="network architecture (cnn recommended for Sokoban)")
    b.add_argument("--wall-frac", type=float, default=0.12)
    b.add_argument("--heavy-prob", type=float, default=0.25)
    b.add_argument("--fragile-prob", type=float, default=0.20)
    b.add_argument("--eval-levels", type=int, default=30)
    b.add_argument("--max-steps", type=int, default=300)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="runs/bc")
    b.add_argument("--use-solver", action="store_true", default=True, help="use optimal A* paths instead of scramble traces")
    b.add_argument("--no-solver", dest="use_solver", action="store_false", help="use legacy reverse-scramble trace")
    b.add_argument("--multi-start", type=int, default=2, help="alternative start positions per level for robust navigation")
    b.add_argument("--include-toys", action="store_true", default=True, help="include hand-authored toy levels of matching size")
    b.add_argument("--no-toys", dest="include_toys", action="store_false")
    b.add_argument("--mix-boxes", action="store_true", help="include both 1-box and 2-box levels for multi-box capability")
    b.add_argument("--augment", action="store_true", help="augment dataset with D4 dihedral symmetries (rotations/reflections)")
    b.set_defaults(func=cmd_pretrain_bc)

    s = sub.add_parser("solve", help="Solve a level with A* and print stats")
    s.add_argument("--level", required=True)
    s.add_argument("--max-nodes", type=int, default=1_000_000)
    s.add_argument("--time-limit", type=float, default=30.0)
    s.set_defaults(func=cmd_solve)

    d = sub.add_parser("demo", help="Tiny end-to-end run that verifies the whole pipeline on CPU")
    d.add_argument("--size", type=int, default=8)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--out", default="runs")
    d.set_defaults(func=cmd_demo)

    u = sub.add_parser("ued-pretrain", help="[UED] pretrain the shared PPO checkpoint for each seed")
    _add_ued_common(u)
    u.set_defaults(func=cmd_ued_pretrain)

    u = sub.add_parser("ued-run", help="[UED] run one condition (or all) for the given seeds")
    _add_ued_common(u)
    u.add_argument("--condition", choices=["ga", "random_search", "random", "fixed", "all"], default="all")
    u.set_defaults(func=cmd_ued_run)

    u = sub.add_parser("ued-attack", help="[UED] frozen-agent search: GA vs random search at equal budget")
    _add_ued_common(u)
    u.add_argument("--model", default=None, help="PPO model.zip (default: the seed's pretrained checkpoint)")
    u.add_argument("--budget", type=int, default=1024, help="candidate levels evaluated per method per seed")
    u.set_defaults(func=cmd_ued_attack)

    u = sub.add_parser("ued-analyze", help="[UED] tables, significance tests and figures for an experiment")
    _add_ued_common(u)
    u.add_argument("--no-cross-eval", action="store_true", help="skip evaluating models on other seeds' GA levels")
    u.set_defaults(func=cmd_ued_analyze)

    u = sub.add_parser("agent-bench", help="[UED] DQN (from scratch) vs PPO at equal environment steps")
    _add_ued_common(u, seeds_default=(0,))
    u.add_argument("--steps", type=int, default=400_000)
    u.set_defaults(func=cmd_agent_bench)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
