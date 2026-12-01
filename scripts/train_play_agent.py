"""Train the RL agent that ``play`` uses, on the puzzles ``play`` actually generates.

Why: the UED agents were trained on 7x7 one-box levels whose rough tiles do not block the route,
so in ``play`` they break glass crates on gravel and almost never solve 2-3 crate (``--mix``)
puzzles (~5%).  This script continues PPO training from the payload GA agent on six categories of
``generate_play_level`` puzzles:

    plain1, heavy1, fragile1 (with route-blocking gravel), plain2, mix2, mix3

Curriculum: every chunk of PPO steps samples categories in proportion to their *learnability*
p(1-p) on a validation set (p = current success), with a floor so mastered categories are still
rehearsed.  This is the learnability idea used for the GA fitness, applied at category level.
Checkpoints are selected on the validation set; the final numbers come from a separate test set.

Output (``--out``, default runs/play_agent): model.zip (best on validation), metrics.jsonl
(one row per chunk), test.json (final test-set success per category, stochastic and greedy).

    py -3 scripts/train_play_agent.py --steps 4000000           # about 1-1.5 h on 8 CPU cores
    py -3 scripts/train_play_agent.py --init runs/play_agent/model.zip --focus mix2,mix3         --steps 6000000 --out runs/play_agent_mix               # continue, weighted towards mixed crates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from levelforge.grid import Level  # noqa: E402

CATEGORIES = {
    "plain1": dict(n_boxes=1),
    "heavy1": dict(n_boxes=1, heavy=True),
    "fragile1": dict(n_boxes=1, fragile=True),
    "plain2": dict(n_boxes=2),
    "mix2": dict(n_boxes=2, mix=True),
    "mix3": dict(n_boxes=3, mix=True),
}


def _make(args):
    from levelforge.population import generate_play_level

    cat, seed, n = args
    rng = np.random.default_rng(seed)
    return cat, [generate_play_level(rng, size=7, **CATEGORIES[cat]).to_dict() for _ in range(n)]


def build_sets(n_train: int, n_val: int, n_test: int, workers: int):
    """Disjoint seed ranges: train 1_000_000+, validation 2_000_000+, test 3_000_000+."""
    jobs = []
    chunk = 100
    for ci, cat in enumerate(CATEGORIES):
        for split, base, n in (("train", 1_000_000, n_train), ("val", 2_000_000, n_val), ("test", 3_000_000, n_test)):
            for j in range(0, n, chunk):
                jobs.append((split, cat, base + ci * 10_000 + j, min(chunk, n - j)))
    sets = {s: {c: [] for c in CATEGORIES} for s in ("train", "val", "test")}
    with ProcessPoolExecutor(workers) as ex:
        for (split, *_), (cat, levels) in zip(jobs, ex.map(_make, [(c, s, n) for _sp, c, s, n in jobs])):
            sets[split][cat] += [Level.from_dict(d) for d in levels]
    return sets


def evaluate(agent, levels_by_cat, max_steps, deterministic=False, trials=1):
    from levelforge.ppo_agent import rollout_batch, success_rate

    return {c: success_rate(rollout_batch(agent, lv, trials=trials, max_steps=max_steps, deterministic=deterministic))
            for c, lv in levels_by_cat.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/ued_7x7_payload/ga_seed0/model.zip", help="warm start ('' = scratch)")
    ap.add_argument("--out", default="runs/play_agent")
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--train-per-cat", type=int, default=1500)
    ap.add_argument("--val-per-cat", type=int, default=60)
    ap.add_argument("--test-per-cat", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=200, help="episode limit while training")
    ap.add_argument("--floor", type=float, default=0.04, help="minimum sampling weight per category")
    ap.add_argument("--focus", default="", help="comma-separated categories whose weight is multiplied")
    ap.add_argument("--focus-mult", type=float, default=3.0, help="weight multiplier for --focus categories")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="'cpu', 'cuda' or 'auto' (Colab GPU: cuda)")
    args = ap.parse_args()

    from levelforge.ppo_agent import PPOAgent, set_torch_threads

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sets = build_sets(args.train_per_cat, args.val_per_cat, args.test_per_cat, args.workers)
    print(f"[play-agent] built level sets in {time.time() - t0:.0f}s", flush=True)
    set_torch_threads()

    train_levels = [lvl for c in CATEGORIES for lvl in sets["train"][c]]
    cat_of = [c for c in CATEGORIES for _ in sets["train"][c]]
    overrides = dict(max_steps=args.max_steps)
    if args.init:
        agent = PPOAgent.load(args.init, train_levels[:1], seed=args.seed, device=args.device, **overrides)
    else:
        agent = PPOAgent(train_levels[:1], seed=args.seed, device=args.device, **overrides)

    def weights_for(val_sr):
        focus = set(filter(None, args.focus.split(",")))
        w = {c: max(args.floor, p * (1 - p)) * (args.focus_mult if c in focus else 1.0) for c, p in val_sr.items()}
        total = sum(w.values())
        per_level = [w[c] / total / len(sets["train"][c]) for c in cat_of]
        return per_level, {c: v / total for c, v in w.items()}

    val = evaluate(agent, sets["val"], 500)
    best = float(np.mean(list(val.values())))
    agent.save(out / "model.zip")
    log = open(out / "metrics.jsonl", "w", encoding="utf-8")
    log.write(json.dumps({"steps": 0, "val": val, "val_mean": best, "elapsed_s": round(time.time() - t0)}) + "\n")
    print(f"[play-agent] start  val {fmt(val)}  mean {best:.2f}", flush=True)

    done = 0
    while done < args.steps:
        per_level, cat_w = weights_for(val)
        n = min(args.chunk, args.steps - done)
        agent.train(train_levels, n, weights=per_level)
        done += n
        val = evaluate(agent, sets["val"], 500)
        mean = float(np.mean(list(val.values())))
        if mean > best:
            best = mean
            agent.save(out / "model.zip")
        row = {"steps": done, "val": val, "val_mean": mean, "best": best, "weights": cat_w,
               "elapsed_s": round(time.time() - t0)}
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"[play-agent] {done / 1e6:4.1f}M  val {fmt(val)}  mean {mean:.2f}  best {best:.2f}  "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    best_agent = PPOAgent.load(out / "model.zip", train_levels[:1], seed=args.seed, device=args.device, **overrides)
    test = {"stochastic": evaluate(best_agent, sets["test"], 500, trials=2),
            "greedy": evaluate(best_agent, sets["test"], 500, deterministic=True)}
    if args.init:
        init_agent = PPOAgent.load(args.init, train_levels[:1], seed=args.seed, device=args.device, **overrides)
        test["init_stochastic"] = evaluate(init_agent, sets["test"], 500, trials=2)
    json.dump(test, open(out / "test.json", "w"), indent=2)
    print(f"[play-agent] test stochastic {fmt(test['stochastic'])}", flush=True)
    if "init_stochastic" in test:
        print(f"[play-agent] init stochastic {fmt(test['init_stochastic'])}", flush=True)


def fmt(d):
    return " ".join(f"{c} {p:.2f}" for c, p in d.items())


if __name__ == "__main__":
    main()
