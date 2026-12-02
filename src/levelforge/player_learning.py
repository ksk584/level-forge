"""Learning from human players in ``play``.

Every puzzle a player solves without agent help is appended to ``<learn_dir>/games.jsonl``.
Right after each such solve, the PPO policy is fine-tuned by behaviour cloning on *all*
recorded games (maximise the log-probability of the player's actions) and saved to
``<learn_dir>/model.zip``; the next ``play`` session starts from that model.

The policy was trained by reinforcement learning (``ued-*`` commands); this adds imitation of
players on top of it.  Wall bumps and other moves that change nothing are not imitated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .environment import SokobanEnv
from .grid import Level
from .gym_env import encode_obs


def load_model(path):
    """Load a PPO model.zip for inference / fine-tuning (no environment needed)."""
    from stable_baselines3 import PPO

    return PPO.load(str(path), device="cpu")


def record_game(path, level: Level, actions: Sequence[int]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"level": level.to_dict(), "actions": [int(a) for a in actions]}) + "\n")


def load_games(path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def demonstrations(games: Sequence[Dict], shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, int]:
    """(observations, actions, games used) from games on ``shape`` (H, W) boards that replay to a solve."""
    obs, acts, used = [], [], 0
    for g in games:
        level = Level.from_dict(g["level"])
        if level.walls.shape != tuple(shape):
            continue
        env = SokobanEnv(level, max_steps=len(g["actions"]) + 1)
        o, a = [], []
        for act in g["actions"]:
            before = (env.level.agent, tuple(env.level.boxes))
            x = encode_obs(env.level)
            env.step(act)
            if (env.level.agent, tuple(env.level.boxes)) != before:   # skip wall bumps / blocked pushes
                o.append(x)
                a.append(act)
        if env.done and env.failure is None and a:
            obs += o
            acts += a
            used += 1
    if not acts:
        return np.zeros((0,)), np.zeros((0,), dtype=np.int64), 0
    return np.stack(obs), np.asarray(acts, dtype=np.int64), used


def learn_from_players(model, games: Sequence[Dict], epochs: int = 10) -> Optional[Dict]:
    """Behaviour-clone ``model``'s policy on the player games; returns stats, or None if none fit the model."""
    shape = model.observation_space.shape[1:]
    obs, acts, used = demonstrations(games, shape)
    if not used:
        return None
    policy = model.policy
    x = torch.as_tensor(obs, dtype=torch.float32, device=policy.device)
    y = torch.as_tensor(acts, device=policy.device)
    policy.set_training_mode(True)
    # shortcut: full-batch updates on every recorded game; switch to minibatches past ~10k moves.
    for _ in range(epochs):
        _values, log_prob, _entropy = policy.evaluate_actions(x, y)
        loss = -log_prob.mean()
        policy.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        policy.optimizer.step()
    policy.set_training_mode(False)
    return {"games": used, "moves": int(len(acts)), "loss": loss.item()}


# ---------------------------------------------------------------------- #
# Which model `play` uses, and keeping player fine-tuning from making it worse.

DEFAULT_BASES = (
    "runs/play_agent_gpu/model.zip",             # 7x7 GPU-trained ResGridCNN A*+DAgger+PPO policy
    "runs/play_agent_mix2/model.zip",            # + 6M steps weighted towards mixed crates (--focus mix2,mix3)
    "runs/play_agent/model.zip",                 # trained on play's own puzzles (scripts/train_play_agent.py)
    "runs/ued_7x7_refined/model.zip",            # 7x7 1-4 box A*+D4+DAgger GPU-trained PPO policy
    "runs/ued_7x7_payload/ga_seed0/model.zip",   # UED payload experiment, GA condition
    "runs/ued_7x7/ga_seed0/model.zip",           # main UED experiment, GA condition
)


def _stamp(path) -> dict:
    p = Path(path).resolve()
    return {"base": str(p), "base_mtime": p.stat().st_mtime}


def resolve_play_model(learn_dir, ppo: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """(model to load, base it belongs to) for ``play``.

    The base is ``ppo`` or the first existing ``DEFAULT_BASES`` entry.  The player-tuned model in
    ``learn_dir`` is used only if it was fine-tuned from that same base file; a tuned copy of an
    older base is ignored (the next solve re-learns all saved games on top of the new base).
    """
    base = ppo or next((p for p in DEFAULT_BASES if Path(p).exists()), None)
    if base is None or not Path(base).exists():
        return None, None
    tuned, meta = Path(learn_dir) / "model.zip", Path(learn_dir) / "base.json"
    if tuned.exists() and meta.exists():
        try:
            if json.loads(meta.read_text(encoding="utf-8")) == _stamp(base):
                return str(tuned), str(base)
        except (json.JSONDecodeError, OSError):
            pass
    return str(base), str(base)


def save_tuned(model, learn_dir, base) -> Path:
    learn_dir = Path(learn_dir)
    learn_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(learn_dir / "model.zip"))
    (learn_dir / "base.json").write_text(json.dumps(_stamp(base)), encoding="utf-8")
    return learn_dir / "model.zip"


_CHECK_CACHE: Dict[Tuple[int, int], List[Level]] = {}


def check_levels(shape: Tuple[int, int], per_kind: int = 6) -> List[Level]:
    """A fixed set of play puzzles (plain, heavy, glass, two mixed crates) for ``shape`` boards."""
    from .population import generate_play_level

    h, w = shape
    if h != w:
        return []
    key = (h, per_kind)
    if key not in _CHECK_CACHE:
        rng = np.random.default_rng(424242)
        kinds = (dict(), dict(heavy=True), dict(fragile=True), dict(n_boxes=2, mix=True))
        _CHECK_CACHE[key] = [generate_play_level(rng, size=h, **kw) for kw in kinds for _ in range(per_kind)]
    return _CHECK_CACHE[key]


def check_success(model, levels: Sequence[Level], max_steps: int = 300) -> float:
    """Success of the play-time agent (``RLPlayer``) on ``levels``, with fixed sampling seeds."""
    from .rl_player import RLPlayer

    solved = 0
    for i, level in enumerate(levels):
        player = RLPlayer(model, seed=i)
        env = SokobanEnv(level, max_steps=max_steps)
        while not env.done:
            env.step(player.act(env))
        solved += env.failure is None
    return solved / max(1, len(levels))


def learn_with_check(model, games: Sequence[Dict], tolerance: int = 1) -> Optional[Dict]:
    """Behaviour-clone on the player games, but keep the update only if the agent stays as good.

    Success on ``check_levels`` is measured before and after; if the tuned agent solves more than
    ``tolerance`` fewer check puzzles, the policy (and optimiser state) is restored.  Copying a
    handful of games can otherwise overfit and make the agent worse at everything else.
    """
    import copy

    levels = check_levels(tuple(model.observation_space.shape[1:]))
    before = check_success(model, levels) if levels else None
    saved = copy.deepcopy(model.policy.state_dict())
    saved_opt = copy.deepcopy(model.policy.optimizer.state_dict())
    info = learn_from_players(model, games)
    if info is None:
        return None
    after = check_success(model, levels) if levels else None
    kept = before is None or after * len(levels) >= before * len(levels) - tolerance
    if not kept:
        model.policy.load_state_dict(saved)
        model.policy.optimizer.load_state_dict(saved_opt)
    info.update(before=before, after=after, kept=kept, check_puzzles=len(levels))
    return info
