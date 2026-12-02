"""How the RL agent plays in ``play`` (browser game and Tk window).

The PPO network decides every move; this module only changes how its outputs are turned into a
move.  ``RLPlayer(shield=False, revisit_penalty=0, value_weight=0, temperature=1)`` is the raw
sampled policy used in all experiments.  The play-time aids:

* **Action masking + safety shield.**  Each of the four actions is simulated one step ahead.
  Moves that change nothing (walking into a wall, a blocked push) and moves that lose at once
  (deadlock, a shattered glass crate, running out of energy) are masked out, unless every move is.
  This is invalid-action masking (Huang & Ontanon, 2020) plus a one-step shield (Alshiekh et al.,
  2018); it never plans towards the goal.
* **One-step lookahead with the agent's own critic.**  PPO trains a value network V(s) alongside
  the policy.  Each candidate move is scored ``log pi(a|s) + value_weight * (r + gamma * V(s'))``,
  with r the training reward (-0.1 per step, +1 per crate placed, +10 for solving).  This is one
  step of policy improvement with the learned model of the game; it favours moves that the critic
  expects to lead to a solve sooner, which cuts pointless pushes (each costs energy) and detours.
* **Revisit penalty.**  A policy without memory can pace, or shove a crate back and forth, until
  the move limit.  Scores drop by ``revisit_penalty`` per earlier visit to the resulting position
  (player square + crate squares; energy is deliberately left out, or crate shuffling would always
  look new).
* **Temperature.**  Moves are sampled from ``softmax(score / temperature)``; 0 (the default) takes
  the best-scoring move, so the agent does not wander off on a lucky draw.

Evaluation numbers in the experiments always come from the raw policy (``rollout_batch``).
"""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import torch

from .environment import FAILURE_TIMEOUT, SokobanEnv
from .gym_env import encode_obs

GAMMA = 0.99


def _key(env: SokobanEnv):
    lv = env.level
    return lv.agent, tuple(lv.boxes)


class RLPlayer:
    # Defaults chosen on 30 puzzles per type (plain / heavy / glass / mixed) against the A* plan:
    # greedy + critic lookahead + revisit penalty 2 solved most and wasted fewest moves and energy.
    # An explicit per-push energy cost did not reduce energy use further, so there is none.
    def __init__(self, model, shield: bool = True, revisit_penalty: float = 2.0, value_weight: float = 1.0,
                 temperature: float = 0.0, deterministic: bool = False, seed: int = 0):
        self.model = model
        self.shield = shield
        self.revisit_penalty = revisit_penalty
        self.value_weight = value_weight
        self.temperature = 0.0 if deterministic else temperature
        self.rng = np.random.default_rng(seed)
        self.visits: Counter = Counter()

    @property
    def raw(self) -> bool:
        return not (self.shield or self.revisit_penalty or self.value_weight)

    def reset(self) -> None:
        self.visits.clear()

    def _forward(self, envs):
        policy = self.model.policy
        obs = torch.as_tensor(np.stack([encode_obs(e.level) for e in envs]), device=policy.device)
        with torch.no_grad():
            probs = policy.get_distribution(obs[:1]).distribution.probs[0].cpu().numpy().astype(np.float64)
            values = (policy.predict_values(obs[1:]).cpu().numpy().ravel() if len(envs) > 1 and self.value_weight
                      else np.zeros(len(envs) - 1))
        return probs / probs.sum(), values

    def probs(self, env: SokobanEnv) -> np.ndarray:
        return self._forward([env])[0]

    def act(self, env: SokobanEnv) -> int:
        """Choose an action for ``env``'s current state (does not step ``env``)."""
        self.visits[_key(env)] += 1
        if self.raw:
            p = self.probs(env)
            return self._pick(np.log(p + 1e-12))

        here = _key(env)
        sims, ok, safe, reward, terminal = [], np.ones(4, bool), np.ones(4, bool), np.zeros(4), np.zeros(4, bool)
        for a in range(4):
            sim = copy.deepcopy(env)
            placed = sim.level.boxes_on_goals()
            sim.step(a)
            if sim.done and sim.failure is None:        # this move solves the puzzle
                return a
            lost = sim.done and sim.failure not in (None, FAILURE_TIMEOUT)
            safe[a] = not lost
            ok[a] = not lost and _key(sim) != here
            reward[a] = -0.1 + (sim.level.boxes_on_goals() - placed) - (1.0 if lost else 0.0)
            terminal[a] = sim.done
            sims.append(sim)

        p, values = self._forward([env] + sims)
        score = np.log(p + 1e-12)
        if self.value_weight:
            score = score + self.value_weight * (reward + np.where(terminal, 0.0, GAMMA * values))
        if self.revisit_penalty:
            score = score - self.revisit_penalty * np.array([self.visits[_key(s)] for s in sims])
        if self.shield:
            mask = ok if ok.any() else safe if safe.any() else np.ones(4, bool)
            score = np.where(mask, score, -np.inf)
        return self._pick(score)

    def _pick(self, score: np.ndarray) -> int:
        if self.temperature <= 0:
            return int(np.argmax(score))
        z = (score - score[np.isfinite(score)].max()) / self.temperature
        p = np.where(np.isfinite(z), np.exp(z), 0.0)
        return int(self.rng.choice(len(p), p=p / p.sum()))
