"""Browser game for ``play``: a local HTTP server plus an animated canvas client (``web/``).

The Python side stays authoritative: every move runs through ``SokobanEnv``, so the browser only
animates what the engine reports.  Each step returns an *event* (who moved where, which box was
pushed, whether it landed on a goal, broke or jammed) that the client turns into motion, particles
and sound.  The RL agent, the A* solver and learning from player solves work as in the Tk viewer.

Launch:  python -m levelforge play            (opens the browser)
         python -m levelforge play --tk       (the old Tkinter window)
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from .environment import FAILURE_TYPES, SokobanEnv
from .grid import BOX_HEAVY, BOX_KIND_NAMES, PUSH_COST, Level

WEB_DIR = Path(__file__).with_name("web")
_DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]
_CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                  ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".ico": "image/x-icon"}
assert set(FAILURE_TYPES) == {"deadlock", "fragile_break", "energy_exhaustion", "timeout"}


class GameSession:
    """One player's game: the current puzzle, its move history and who is playing."""

    def __init__(self, level: Level, level_factory: Optional[Callable[[], Level]] = None,
                 ppo_model: Optional[str] = None, learn_dir: str = "runs/player_learning",
                 max_steps: int = 500, learn: bool = True, base_model: Optional[str] = None,
                 raw_policy: bool = False):
        self.level_factory = level_factory
        self.ppo_model = ppo_model
        self.base_model = base_model or ppo_model     # the model the player-tuned copy derives from
        self.raw_policy = raw_policy                  # True: no masking / revisit penalty (as in experiments)
        self.rl_player = None
        self.learn_dir = Path(learn_dir)
        self.max_steps = max_steps
        self.learn = learn
        self.lock = threading.RLock()
        self.model = None
        self.learning = False          # behaviour cloning on player games runs in a thread
        self.notice = ""
        self.puzzle = 0
        if self.level_factory is not None:
            from .solver import next_solvable_level, verify_level

            if level.validate() or verify_level(level, max_steps=self.max_steps, fix_energy=False) is None:
                level = next_solvable_level(self.level_factory, max_steps=self.max_steps)
        self._load(level)

    # ------------------------------------------------------------------ #
    def _load(self, level: Level) -> None:
        self.level = level.copy()
        self.puzzle += 1
        self._reset_attempt()

    def _reset_attempt(self) -> None:
        self.env = SokobanEnv(self.level, max_steps=self.max_steps)
        self.moves: list[int] = []      # effective actions since the attempt started (undo replays them)
        self.pushes = 0
        self.assisted = False           # an agent moved during this attempt -> the solve is not recorded
        self.mode = "player"
        self.plan: list[int] = []

    def _replay(self, moves: list[int]) -> None:
        self.env = SokobanEnv(self.level, max_steps=self.max_steps)
        self.pushes = 0
        for a in moves:
            ev = self._step(a)
            self.pushes += ev["push"] is not None
        self.moves = list(moves)

    # ------------------------------------------------------------------ #
    def state(self) -> dict:
        env, lv = self.env, self.env.level
        return {
            "puzzle": self.puzzle,
            "width": lv.width,
            "height": lv.height,
            "walls": lv.walls.astype(int).tolist(),
            "goals": [list(g) for g in lv.goals],
            "rough": [list(r) for r in lv.rough],
            "boxes": [[x, y, k] for x, y, k in lv.boxes],
            "kinds": {str(k): BOX_KIND_NAMES[k] for k in BOX_KIND_NAMES},
            "push_cost": {str(k): c for k, c in PUSH_COST.items()},
            "agent": list(lv.agent),
            "energy": lv.energy,
            "energy_start": self.level.energy,
            "on_goal": lv.boxes_on_goals(),
            "box_total": env.box_total,
            "moves": len(self.moves),
            "pushes": self.pushes,
            "steps": env.steps,
            "max_steps": env.max_steps,
            "done": env.done,
            "failure": env.failure,
            "solved": env.done and env.failure is None,
            "mode": self.mode,
            "assisted": self.assisted,
            "can_undo": bool(self.moves) and self.mode == "player",
            "has_model": bool(self.ppo_model and Path(self.ppo_model).exists()),
            "rl_aids": not self.raw_policy,
            "learning": self.learning,
            "notice": self.notice,
            "random": self.level_factory is not None,
        }

    def _step(self, action: int) -> dict:
        """Apply one action and describe what happened, for the client's animation."""
        env, lv = self.env, self.env.level
        ax, ay = lv.agent
        dx, dy = _DELTAS[action]
        _i, box = lv.box_at(ax + dx, ay + dy)
        goals = lv.goal_set()
        energy_before = lv.energy
        _obs, _r, _done, info = env.step(action)
        moved = env.level.agent != (ax, ay)
        push = None
        if moved and box is not None:
            bx, by, kind = box
            to = (bx + dx, by + dy)
            push = {"from": [bx, by], "to": list(to), "kind": kind,
                    "placed": to in goals and (bx, by) not in goals,
                    "removed": (bx, by) in goals and to not in goals,
                    "broken": env.failure == "fragile_break"}
        return {
            "action": int(action),
            "from": [ax, ay],
            "to": list(env.level.agent),
            "moved": moved,
            "push": push,
            "blocked": not moved,
            "invalid_push": bool(info.get("invalid_push")),
            "heavy_blocked": bool(info.get("invalid_push") and box is not None and box[2] == BOX_HEAVY
                                  and energy_before < PUSH_COST[BOX_HEAVY]),
            "energy_cost": energy_before - env.level.energy,
            "done": env.done,
            "failure": env.failure,
            "solved": env.done and env.failure is None,
        }

    # ------------------------------------------------------------------ #
    def move(self, action: int) -> dict:
        with self.lock:
            if self.env.done:
                return {"event": None}
            if self.mode != "player":
                self._stop_agent()
            self.notice = ""
            ev = self._step(int(action))
            if ev["moved"]:
                self.moves.append(int(action))
                self.pushes += ev["push"] is not None
            if ev["solved"] and not self.assisted:
                self._on_player_solved()
            return {"event": ev}

    def undo(self) -> dict:
        with self.lock:
            self._stop_agent()
            if not self.moves:
                return {"undone": None}
            last = self.moves[-1]
            self._replay(self.moves[:-1])
            self.notice = ""
            return {"undone": last}

    def restart(self) -> dict:
        with self.lock:
            self._reset_attempt()
            self.notice = ""
            return {}

    def new_puzzle(self) -> dict:
        with self.lock:
            if self.level_factory is None:
                self._reset_attempt()
                self.notice = "This puzzle was loaded from a file: restarted it"
                return {}
            from .solver import next_solvable_level

            try:
                nxt = next_solvable_level(self.level_factory, max_steps=self.max_steps)
            except RuntimeError:
                self.notice = "Could not generate a solvable puzzle; try again"
                return {}
            self._load(nxt)
            self.notice = ""
            return {}

    # ------------------------------------------------------------------ #
    def _stop_agent(self) -> None:
        self.mode, self.plan = "player", []

    def set_mode(self, mode: str) -> dict:
        with self.lock:
            self._stop_agent()
            if mode == "player":
                self.notice = "Your turn"
                return {}
            if self.env.done:
                self.notice = "This attempt is over: restart or undo first"
                return {}
            if mode == "astar":
                return self._start_solver()
            if mode == "rl":
                return self._start_rl()
            raise ValueError(f"unknown mode {mode!r}")

    def _start_solver(self) -> dict:
        from .solver import plan_energy, solve

        lv = self.env.level.copy()
        moves, _nodes, _elapsed = solve(lv, max_nodes=500_000, time_limit_s=10.0)
        if moves is None:
            self.notice = "A* found no solution from here. Undo a few moves"
        elif plan_energy(lv, moves) > lv.energy:
            self.notice = "Not enough energy left for any solution"
        elif len(moves) + self.env.steps > self.env.max_steps:
            self.notice = "The solution would run past the move limit"
        else:
            self.mode, self.plan = "astar", list(moves)
            self.notice = f"A* found a {len(moves)}-move solution"
        return {}

    def _get_model(self):
        if self.model is None and self.ppo_model and Path(self.ppo_model).exists():
            from .player_learning import load_model
            self.model = load_model(self.ppo_model)
        return self.model

    def _model_fits(self, model) -> bool:
        return tuple(model.observation_space.shape[1:]) == self.env.level.walls.shape

    def _start_rl(self) -> dict:
        if self.learning:
            self.notice = "The RL agent is still learning from your last solve"
            return {}
        model = self._get_model()
        if model is None:
            self.notice = "No RL model found: start play with --ppo <model.zip>"
        elif not self._model_fits(model):
            h, w = model.observation_space.shape[1:]
            self.notice = f"The RL agent only knows {w}x{h} boards"
        else:
            from .rl_player import RLPlayer

            self.mode = "rl"
            self.rl_player = (RLPlayer(model, shield=False, revisit_penalty=0.0) if self.raw_policy
                              else RLPlayer(model))
            self.notice = "RL agent playing"
        return {}

    def agent_step(self) -> dict:
        with self.lock:
            if self.mode == "player" or self.env.done:
                return {"event": None}
            if self.mode == "astar":
                if not self.plan:
                    self._stop_agent()
                    return {"event": None}
                action = self.plan.pop(0)
            else:
                action = self.rl_player.act(self.env)
            self.assisted = True
            ev = self._step(action)
            if ev["moved"]:
                self.moves.append(action)
                self.pushes += ev["push"] is not None
            if self.env.done:
                self.mode, self.plan = "player", []
            return {"event": ev}

    # ------------------------------------------------------------------ #
    def _on_player_solved(self) -> None:
        if not self.learn:
            return
        from .player_learning import record_game

        games_path = self.learn_dir / "games.jsonl"
        record_game(games_path, self.level, self.moves)
        if not (self.ppo_model and Path(self.ppo_model).exists()):
            self.notice = "Solve saved. No RL model is loaded to learn from it"
            return
        self.learning = True
        self.notice = "Solve saved. The RL agent is learning from it"
        threading.Thread(target=self._learn, args=(games_path,), daemon=True).start()

    def _learn(self, games_path: Path) -> None:
        from .player_learning import learn_with_check, load_games, save_tuned

        try:
            with self.lock:
                model = self._get_model()
            if model is None:
                return
            info = learn_with_check(model, load_games(games_path))   # slow part: outside the lock
            with self.lock:
                if info is None:
                    self.notice = "Solve saved. The RL agent only learns from boards of its own size"
                elif not info["kept"]:
                    self.notice = ("Solve saved. Copying it made the RL agent worse on its check puzzles, "
                                   "so it kept its previous skills")
                else:
                    self.ppo_model = str(save_tuned(model, self.learn_dir, self.base_model))
                    self.notice = f"RL agent learned from {info['games']} of your solves"
        except Exception as e:  # pragma: no cover - surfaced in the HUD instead of killing the thread
            with self.lock:
                self.notice = f"Learning failed: {e}"
        finally:
            self.learning = False


# ---------------------------------------------------------------------- #
def make_handler(session: GameSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):   # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, code: int = 200) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                with session.lock:
                    return self._json({"state": session.state()})
            name = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (WEB_DIR / name).resolve()
            if WEB_DIR.resolve() not in target.parents or not target.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, target.read_bytes(), _CONTENT_TYPES.get(target.suffix, "application/octet-stream"))

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            routes = {
                "/api/move": lambda: session.move(int(data["action"])),
                "/api/undo": session.undo,
                "/api/restart": session.restart,
                "/api/new": session.new_puzzle,
                "/api/mode": lambda: session.set_mode(str(data["mode"])),
                "/api/agent_step": session.agent_step,
            }
            route = routes.get(self.path)
            if route is None:
                return self._json({"error": "unknown route"}, 404)
            try:
                result = route()
            except (KeyError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            with session.lock:
                result["state"] = session.state()
            self._json(result)

    return Handler


def serve(session: GameSession, port: int = 8765, open_browser: bool = True) -> None:
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))   # port taken: any free one
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"[levelforge] game running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[levelforge] stopped")
    finally:
        server.server_close()


def run_game(level: Level, generate_next: Optional[Callable[[], Level]], ppo_model: Optional[str] = None,
             learn_dir: str = "runs/player_learning", port: int = 8765, open_browser: bool = True,
             base_model: Optional[str] = None, raw_policy: bool = False) -> None:
    serve(GameSession(level, generate_next, ppo_model=ppo_model, learn_dir=learn_dir, base_model=base_model,
                      raw_policy=raw_policy),
          port=port, open_browser=open_browser)
