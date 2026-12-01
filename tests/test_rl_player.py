import json

import numpy as np

from levelforge.environment import SokobanEnv
from levelforge.grid import Level
from levelforge.rl_player import RLPlayer, _key


def player(probs, values=None, **kw):
    """An RLPlayer whose network is replaced by fixed action probabilities and critic values."""
    pl = RLPlayer(model=None, **kw)
    p = np.asarray(probs, dtype=np.float64) / sum(probs)
    pl._forward = lambda envs: (p, np.zeros(len(envs) - 1) if values is None else np.asarray(values))
    return pl


def test_shield_masks_wall_bumps_and_losing_pushes():
    # glass crate right of the player, gravel right of it: pushing right shatters it
    env = SokobanEnv(Level.from_ascii("######\n#@f~.#\n#    #\n######"), max_steps=50)
    pl = player([0.97, 0.01, 0.01, 0.01], value_weight=0)   # policy wants "up" (a wall)
    assert pl.act(env) == 1             # up is a no-op, right shatters: down is the only good move
    raw = player([0.01, 0.01, 0.01, 0.97], shield=False, revisit_penalty=0, value_weight=0)
    assert raw.act(env) == 3            # the raw policy walks into the loss


def test_revisit_penalty_breaks_back_and_forth_pacing():
    env = SokobanEnv(Level.from_ascii("#######\n#@    #\n#  n .#\n#######"), max_steps=50)
    pl = player([0.25, 0.25, 0.25, 0.25], revisit_penalty=5.0, value_weight=0)
    seen = set()
    for _ in range(6):
        env.step(pl.act(env))
        seen.add(env.level.agent)
    assert len(seen) >= 4               # keeps exploring instead of oscillating between two squares


def test_critic_lookahead_overrides_a_slightly_preferred_detour():
    env = SokobanEnv(Level.from_ascii("#######\n#     #\n# @n .#\n#     #\n#######"), max_steps=50)
    # the policy slightly prefers "up"; the critic rates the position after pushing right far higher
    pl = player([0.4, 0.2, 0.1, 0.3], values=[0.0, 0.0, 0.0, 5.0])
    assert pl.act(env) == 3


def test_crate_shuffling_is_a_revisit_even_though_energy_was_spent():
    # pushing a crate away and back returns to the same squares with less energy: that must count
    # as a revisit, or crate shuffling would never be penalised
    level = Level.from_ascii("#######\n#     #\n# @n  #\n#    .#\n#######")
    fresh, spent = SokobanEnv(level, max_steps=50), SokobanEnv(level, max_steps=50)
    spent.level.energy -= 4
    assert _key(fresh) == _key(spent)


def test_winning_move_is_taken():
    env = SokobanEnv(Level.from_ascii("#####\n#@n.#\n#####"), max_steps=10)
    assert player([0.97, 0.01, 0.01, 0.01]).act(env) == 3


def test_tuned_model_is_used_only_with_its_own_base(tmp_path):
    from levelforge.player_learning import resolve_play_model, save_tuned

    base, other = tmp_path / "base.zip", tmp_path / "other.zip"
    base.write_bytes(b"x")
    other.write_bytes(b"y")

    class Model:
        def save(self, path):
            open(path, "wb").write(b"tuned")

    learn = tmp_path / "learn"
    assert resolve_play_model(learn, str(base)) == (str(base), str(base))
    save_tuned(Model(), learn, str(base))
    assert resolve_play_model(learn, str(base))[0] == str(learn / "model.zip")
    assert resolve_play_model(learn, str(other)) == (str(other), str(other))   # tuned on another base
    assert json.loads((learn / "base.json").read_text())["base"].endswith("base.zip")
