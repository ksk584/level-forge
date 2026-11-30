"""Interactive LevelForge 7x7 Studio GUI.

Generates brand-new solvable 7x7 levels with 3 or 4 boxes (including heavy and
fragile boxes + distant goal slots), runs 4-layer solvability checks, and lets
the user either solve it themselves (Play Myself) or watch the trained GPU PPO
agent / A* optimal solver replay it live.

Usage:
    python scripts/level_studio.py
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import List, Optional, Tuple

import numpy as np

from levelforge.environment import SokobanEnv
from levelforge.grid import BOX_FRAGILE, BOX_HEAVY, BOX_NORMAL, Level
from levelforge.gym_env import encode_obs
from levelforge.population import scramble_level
from levelforge.ppo_agent import PPOAgent
from levelforge.solvability import box_is_deadlocked, crush_cells, is_solvable
from levelforge.solver import solve

MODEL_PATH = Path("runs/ued_7x7_refined/model.zip")
CELL = 58
_COLORS = {
    "wall": "#111827",
    "floor": "#f8fafc",
    "goal": "#16a34a",
    "agent": "#2563eb",
    f"box_{BOX_NORMAL}": "#c08457",
    f"box_{BOX_HEAVY}": "#6b7280",
    f"box_{BOX_FRAGILE}": "#93c5fd",
}
_LABEL = {BOX_HEAVY: "H", BOX_FRAGILE: "F"}
_DIR = {"Up": 0, "w": 0, "W": 0, "Down": 1, "s": 1, "S": 1, "Left": 2, "a": 2, "A": 2, "Right": 3, "d": 3, "D": 3}


def _min_goal_dist(goals: List[Tuple[int, int]]) -> int:
    if len(goals) < 2:
        return 0
    return min(
        abs(goals[i][0] - goals[j][0]) + abs(goals[i][1] - goals[j][1])
        for i in range(len(goals))
        for j in range(i + 1, len(goals))
    )


class LevelStudioApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("LevelForge 7x7 Studio — Random Solvable Generator & Agent/Human Mode")
        self.root.configure(bg="#0f172a")
        self.root.resizable(False, False)

        self.rng = np.random.default_rng(int(time.time_ns() % 1_000_000_000))
        self.agent: Optional[PPOAgent] = None
        self.current_level: Optional[Level] = None
        self.optimal_moves: List[int] = []
        self.env: Optional[SokobanEnv] = None
        self.mode: str = "human"  # "human", "agent", "solver"
        self.solver_queue: List[int] = []
        self.paused: bool = False
        self.delay_ms: int = 240
        self.after_id: Optional[str] = None

        self._build_ui()
        self._load_agent()
        self.generate_new_level()

    def _load_agent(self):
        if MODEL_PATH.exists():
            # Load once with a minimal dummy level; inference uses encode_obs directly
            dummy = Level.from_ascii("#######\n#     #\n# n . #\n#  @  #\n#     #\n#     #\n#######", energy=20)
            self.agent = PPOAgent.load(str(MODEL_PATH), [dummy], device="cpu", n_envs=1)
        else:
            self.agent = None

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#0f172a", padx=12, pady=10)
        top.pack(fill="x")

        tk.Label(top, text="Boxes (7x7):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.box_choice = tk.StringVar(value="Random (3-4)")
        box_menu = ttk.Combobox(
            top,
            textvariable=self.box_choice,
            values=["Random (3-4)", "3 Boxes", "4 Boxes"],
            state="readonly",
            width=13,
        )
        box_menu.pack(side="left", padx=(6, 10))

        self.ensure_agent_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top,
            text="Verify Agent Solves",
            variable=self.ensure_agent_var,
            bg="#0f172a",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            activeforeground="#ffffff",
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(0, 10))

        tk.Button(
            top,
            text="Generate New Level",
            command=self.generate_new_level,
            bg="#2563eb",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="left")

        controls = tk.Frame(self.root, bg="#1e293b", padx=12, pady=8)
        controls.pack(fill="x")

        tk.Button(
            controls,
            text="Play Myself (Human)",
            command=self.start_human_mode,
            bg="#16a34a",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            controls,
            text="Watch Trained Agent",
            command=self.start_agent_mode,
            bg="#7c3aed",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            controls,
            text="Watch A* Optimal",
            command=self.start_solver_mode,
            bg="#475569",
            fg="white",
            font=("Segoe UI", 10),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            controls,
            text="Restart (R)",
            command=self.restart_current,
            bg="#334155",
            fg="#e2e8f0",
            font=("Segoe UI", 10),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        self.solv_label = tk.Label(
            self.root,
            text="Generating...",
            bg="#0f172a",
            fg="#38bdf8",
            font=("Consolas", 9),
            anchor="w",
            padx=12,
            pady=4,
        )
        self.solv_label.pack(fill="x")

        self.canvas = tk.Canvas(
            self.root,
            width=7 * CELL,
            height=7 * CELL,
            bg="#111827",
            highlightthickness=0,
        )
        self.canvas.pack(padx=12, pady=6)

        self.status_label = tk.Label(
            self.root,
            text="",
            bg="#0f172a",
            fg="#f8fafc",
            font=("Segoe UI", 11, "bold"),
            anchor="w",
            padx=12,
            pady=6,
        )
        self.status_label.pack(fill="x")

        legend = tk.Label(
            self.root,
            text="Legend: Brown=Normal (0 energy) | Gray H=Heavy (3 energy) | Blue F=Fragile (breaks in corners) | Keys: WASD/Arrows, Space=Pause, +/-=Speed, R=Restart",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Segoe UI", 8),
            anchor="w",
            padx=12,
        )
        legend.pack(fill="x", pady=(0, 8))

        self.root.bind("<Key>", self.on_key)

    def _cancel_timer(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _agent_solves(self, level: Level) -> Tuple[bool, int]:
        if self.agent is None:
            return False, 0
        env = SokobanEnv(level, max_steps=120)
        env.reset()
        while not env.done:
            obs = encode_obs(env.level)
            action = int(self.agent.act(obs[None], deterministic=True)[0])
            env.step(action)
        return (env.failure is None and env.done), env.steps

    def generate_new_level(self):
        self._cancel_timer()
        choice = self.box_choice.get()
        if choice == "3 Boxes":
            n_boxes = 3
        elif choice == "4 Boxes":
            n_boxes = 4
        else:
            n_boxes = int(self.rng.choice([3, 4]))

        ensure_agent = self.ensure_agent_var.get() and (self.agent is not None)
        wall_frac = 0.08 if n_boxes == 4 else 0.11
        min_dist = 2 if n_boxes == 4 else 3

        best_lvl = None
        best_moves: List[int] = []
        agent_ok = False
        agent_steps = 0

        for _ in range(250):
            try:
                lvl = scramble_level(
                    self.rng,
                    size=7,
                    n_boxes=n_boxes,
                    wall_frac=wall_frac,
                    heavy_prob=0.35,
                    fragile_prob=0.30,
                    min_pulls=4,
                    energy_slack=2,
                )
            except ValueError:
                continue
            if lvl.validate():
                continue
            if _min_goal_dist(lvl.goals) < min_dist:
                continue
            crush = crush_cells(lvl)
            if any(box_is_deadlocked(lvl, b[:2], crush) for b in lvl.boxes):
                continue
            if not is_solvable(lvl, max_nodes=30_000):
                continue
            moves, _, _ = solve(lvl, max_nodes=80_000, time_limit_s=1.5)
            if not moves or len(moves) < 6:
                continue

            if not ensure_agent:
                best_lvl, best_moves = lvl, moves
                agent_ok, agent_steps = self._agent_solves(lvl)
                break

            ok, st = self._agent_solves(lvl)
            if ok:
                best_lvl, best_moves = lvl, moves
                agent_ok, agent_steps = True, st
                break
            if best_lvl is None:
                best_lvl, best_moves = lvl, moves

        if best_lvl is None:
            return

        self.current_level = best_lvl
        self.optimal_moves = best_moves
        gd = _min_goal_dist(best_lvl.goals)
        has_h = any(k == BOX_HEAVY for _, _, k in best_lvl.boxes)
        has_f = any(k == BOX_FRAGILE for _, _, k in best_lvl.boxes)
        tags = []
        if has_h:
            tags.append("Heavy")
        if has_f:
            tags.append("Fragile")
        tag_str = "+".join(tags) if tags else "Normal"
        ag_str = f"Agent Verified ({agent_steps} steps)" if agent_ok else "Agent Unverified"
        self.solv_label.config(
            text=f"SOLVABLE (A* Optimal: {len(best_moves)} moves | {len(best_lvl.boxes)} boxes [{tag_str}] | Min Goal Dist: {gd} | {ag_str})"
        )
        self.start_human_mode()

    def start_human_mode(self):
        if self.current_level is None:
            return
        self._cancel_timer()
        self.mode = "human"
        self.paused = False
        self.env = SokobanEnv(self.current_level, max_steps=10**9)
        self.env.reset()
        self.draw()

    def start_agent_mode(self):
        if self.current_level is None:
            return
        if self.agent is None:
            self.solv_label.config(text="Trained PPO model not found; falling back to A* optimal solver.")
            self.start_solver_mode()
            return
        self._cancel_timer()
        self.mode = "agent"
        self.paused = False
        self.env = SokobanEnv(self.current_level, max_steps=120)
        self.env.reset()
        self.draw()
        self.after_id = self.root.after(self.delay_ms, self._tick)

    def start_solver_mode(self):
        if self.current_level is None:
            return
        self._cancel_timer()
        self.mode = "solver"
        self.paused = False
        self.solver_queue = list(self.optimal_moves)
        self.env = SokobanEnv(self.current_level, max_steps=max(120, len(self.optimal_moves) + 5))
        self.env.reset()
        self.draw()
        self.after_id = self.root.after(self.delay_ms, self._tick)

    def restart_current(self):
        if self.mode == "agent":
            self.start_agent_mode()
        elif self.mode == "solver":
            self.start_solver_mode()
        else:
            self.start_human_mode()

    def _tick(self):
        if self.env is None or self.env.done:
            self.draw()
            return
        if self.paused:
            self.after_id = self.root.after(self.delay_ms, self._tick)
            return

        if self.mode == "agent" and self.agent is not None:
            obs = encode_obs(self.env.level)
            action = int(self.agent.act(obs[None], deterministic=True)[0])
            self.env.step(action)
        elif self.mode == "solver":
            if self.solver_queue:
                self.env.step(self.solver_queue.pop(0))
            else:
                self.draw()
                return

        self.draw()
        if not self.env.done:
            self.after_id = self.root.after(self.delay_ms, self._tick)

    def draw(self):
        if self.env is None:
            return
        lv = self.env.level
        self.canvas.delete("all")
        goals = set(lv.goals)
        box_map = {(x, y): k for x, y, k in lv.boxes}

        for y in range(lv.height):
            for x in range(lv.width):
                x0, y0, x1, y1 = x * CELL, y * CELL, (x + 1) * CELL, (y + 1) * CELL
                if lv.walls[y, x]:
                    self.canvas.create_rectangle(x0, y0, x1, y1, fill=_COLORS["wall"], outline="#374151")
                    continue
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=_COLORS["floor"], outline="#e2e8f0")
                if (x, y) in goals:
                    r = CELL // 5
                    cx, cy = x * CELL + CELL // 2, y * CELL + CELL // 2
                    self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=_COLORS["goal"], outline="")
                if (x, y) in box_map:
                    kind = box_map[(x, y)]
                    pad = 7
                    self.canvas.create_rectangle(
                        x0 + pad, y0 + pad, x1 - pad, y1 - pad,
                        fill=_COLORS[f"box_{kind}"], outline="#1f2937", width=2,
                    )
                    lbl = _LABEL.get(kind)
                    if lbl:
                        self.canvas.create_text(
                            x * CELL + CELL // 2, y * CELL + CELL // 2,
                            text=lbl, fill="white", font=("Segoe UI", 18, "bold"),
                        )

        ax, ay = lv.agent
        pad = 5
        self.canvas.create_oval(
            ax * CELL + pad, ay * CELL + pad, (ax + 1) * CELL - pad, (ay + 1) * CELL - pad,
            fill=_COLORS["agent"], outline="#1e3a8a", width=2,
        )

        mode_name = {"human": "HUMAN MODE (WASD / Arrows)", "agent": "AGENT MODE (Trained PPO)", "solver": "A* OPTIMAL SOLVER"}[self.mode]
        if self.env.done:
            outcome = "SOLVED!" if self.env.failure is None else f"FAILED ({self.env.failure})"
            self.status_label.config(
                text=f"[{mode_name}] {outcome} in {self.env.steps} steps  |  Energy={lv.energy}  |  Boxes={lv.boxes_on_goals()}/{self.env.box_total}",
                fg="#4ade80" if self.env.failure is None else "#f87171",
            )
        else:
            pause_txt = " [PAUSED]" if self.paused else ""
            self.status_label.config(
                text=f"[{mode_name}{pause_txt}] Step={self.env.steps}  |  Energy={lv.energy}  |  Boxes={lv.boxes_on_goals()}/{self.env.box_total}  |  Speed={self.delay_ms}ms",
                fg="#f8fafc",
            )

    def on_key(self, event):
        key = event.keysym
        if key == "Escape":
            self.root.destroy()
            return
        if key in ("r", "R"):
            self.restart_current()
            return
        if self.mode in ("agent", "solver"):
            if key == "space":
                self.paused = not self.paused
                self.draw()
            elif key in ("plus", "equal", "KP_Add"):
                self.delay_ms = max(30, int(self.delay_ms / 1.5))
                self.draw()
            elif key in ("minus", "underscore", "KP_Subtract"):
                self.delay_ms = min(2000, int(self.delay_ms * 1.5))
                self.draw()
            return
        if self.mode == "human" and self.env is not None and not self.env.done and key in _DIR:
            self.env.step(_DIR[key])
            self.draw()


def main():
    root = tk.Tk()
    LevelStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
