"""Walk a reduced-order biped with constrained linear model predictive control."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import osqp
from scipy import sparse


GRAVITY = 9.81
MASS = 32.0
HEIGHT = 0.69
OMEGA = np.sqrt(GRAVITY / HEIGHT)


@dataclass(frozen=True)
class Gait:
    speed: float
    start: float = 0.65
    step_time: float = 0.56
    double_support: float = 0.13
    hip_width: float = 0.19

    def foot(self, step):
        side = 1 if step % 2 == 0 else -1
        return np.array([max(step, 0) * self.speed * self.step_time, side * self.hip_width / 2])

    def phase(self, t):
        since = (t - self.start) / self.step_time
        return int(np.floor(since)), (since % 1) * self.step_time

    def support(self, t):
        if t < self.start or self.speed == 0:
            return np.zeros(2)
        step, elapsed = self.phase(t)
        if elapsed >= self.double_support:
            return self.foot(step)
        blend = elapsed / self.double_support
        if step == 0:
            blend = (1 + blend) / 2
        # Both feet are on the ground during load transfer. This interpolated
        # center and its foot-sized rectangle stay inside the support hull.
        return (1 - blend) * self.foot(step - 1) + blend * self.foot(step)

    def feet(self, t):
        if t < self.start or self.speed == 0:
            return np.stack((np.r_[self.foot(0), 0], np.r_[self.foot(-1), 0]))
        step, elapsed = self.phase(t)
        stance = np.r_[self.foot(step), 0]
        s = np.clip((elapsed - self.double_support) / (self.step_time - self.double_support), 0, 1)
        smooth = s**3 * (10 - 15 * s + 6 * s**2)
        swing = np.r_[(1 - smooth) * self.foot(step - 1) + smooth * self.foot(step + 1),
                      0.07 * np.sin(np.pi * s)**2]
        return np.stack((stance, swing) if step % 2 == 0 else (swing, stance))

    def reference(self, time):
        moving = time >= self.start
        # Center the desired body travel about each stance instead of placing
        # it a half-step ahead of the supporting foot.
        progress = max(time - self.start - self.step_time / 2, 0)
        return np.array([[self.speed * progress, self.speed if moving else 0],
                         [0.0, 0.0]])


def discrete_model(dt):
    c, s = np.cosh(OMEGA * dt), np.sinh(OMEGA * dt)
    a = np.array([[c, s / OMEGA], [OMEGA * s, c]])
    b = np.array([1 - c, -OMEGA * s])
    return a, b


def prediction(a, b, horizon):
    """Stack future state pairs as F @ x0 + G @ zmp_sequence."""
    f = np.zeros((2 * horizon, 2))
    g = np.zeros((2 * horizon, horizon))
    for k in range(horizon):
        destination = slice(2*k, 2*k + 2)
        f[destination] = np.linalg.matrix_power(a, k + 1)
        for j in range(k + 1):
            g[destination, j] = np.linalg.matrix_power(a, k - j) @ b
    return f, g


class AxisMPC:
    def __init__(self, transition, input_vector, horizon, half_foot, friction):
        self.horizon = horizon
        self.half_foot = half_foot
        self.friction_radius = friction * HEIGHT / np.sqrt(2)
        self.f, self.g = prediction(transition, input_vector, horizon)
        self.current_positions = np.vstack(([1, 0], self.f[::2][:-1]))
        current_input_map = np.vstack((np.zeros(horizon), self.g[::2][:-1]))
        self.weights = np.tile([20.0, 2.8], horizon)
        self.weights[-2:] *= 3
        self.diff = np.eye(horizon) - np.eye(horizon, k=-1)
        self.center_penalty, self.change_penalty = 2.5, 0.65
        quadratic = self.g.T @ (self.weights[:, None] * self.g)
        quadratic += np.eye(horizon) * self.center_penalty + self.change_penalty * (self.diff.T @ self.diff)
        constraints = np.vstack((np.eye(horizon), current_input_map - np.eye(horizon)))
        self.problem = osqp.OSQP()
        self.problem.setup(
            P=sparse.csc_matrix(np.triu(2 * quadratic)), A=sparse.csc_matrix(constraints),
            q=np.zeros(horizon), l=np.full(2 * horizon, -1.0), u=np.ones(2 * horizon),
            verbose=False, warm_starting=True, eps_abs=2e-6, eps_rel=2e-6, max_iter=6000,
        )
        self.last_control = 0.0
        self.plan = np.zeros(horizon)

    def solve(self, state, targets, support):
        deltas = np.zeros(self.horizon)
        deltas[0] = self.last_control
        q = self.g.T @ (self.weights * (self.f @ state - targets))
        q -= self.center_penalty * support + self.change_penalty * (self.diff.T @ deltas)
        free_position = self.current_positions @ state
        lower = np.r_[support - self.half_foot, -self.friction_radius - free_position]
        upper = np.r_[support + self.half_foot, self.friction_radius - free_position]
        self.problem.update(q=2 * q, l=lower, u=upper)
        self.problem.warm_start(x=np.r_[self.plan[1:], self.plan[-1]])
        result = self.problem.solve(raise_error=False)
        if result.info.status_val not in (1, 2):
            return None
        self.plan = result.x.copy()
        self.last_control = float(self.plan[0])
        return self.last_control


def roll_out(gait, duration, dt, horizon, friction, push, push_time):
    a, b = discrete_model(dt)
    controllers = [AxisMPC(a, b, horizon, width, friction) for width in (0.086, 0.029)]
    state = np.zeros((2, 2))
    records = []
    pushed = False
    for step in range(round(duration / dt) + 1):
        t = step * dt
        if not pushed and t >= push_time:
            state[1, 1] += push / MASS
            pushed = True
        control_times = t + dt * np.arange(horizon)
        centers = np.array([gait.support(s) for s in control_times])
        target_states = np.array([gait.reference(s + dt) for s in control_times])
        reference = gait.reference(t)
        before = perf_counter()
        actions = [planner.solve(state[i], target_states[:, i].flatten(), centers[:, i])
                   for i, planner in enumerate(controllers)]
        solve_ms = (perf_counter() - before) * 1000
        if any(action is None for action in actions):
            print(f"MPC became infeasible at {t:.2f} s. The log ends at the last feasible step.")
            break
        zmp = np.asarray(actions)
        force = np.r_[MASS * OMEGA**2 * (state[:, 0] - zmp), MASS * GRAVITY]
        left, right = gait.feet(t)
        records.append([t, state[0, 0], state[1, 0], state[0, 1], state[1, 1], *zmp,
                        *centers[0], *left, *right, *force, reference[0, 1], solve_ms])
        state = state @ a.T + zmp[:, None] * b
    return np.asarray(records)


def plot_results(records, destination):
    fig, (track, speed) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    track.plot(records[:, 1], records[:, 2], color="#087f79", label="CoM")
    track.plot(records[:, 5], records[:, 6], "--", color="#818b96", label="ZMP")
    for foot, label, color in [(9, "Left foot", "#3467ad"), (12, "Right foot", "#b74c29")]:
        stance = records[:, foot + 2] < 1e-4
        track.scatter(records[stance, foot], records[stance, foot + 1], s=7, color=color, label=label)
    track.set(xlabel="Forward position (m)", ylabel="Lateral position (m)", title="Gait and support plan")
    track.legend(fontsize=8)
    speed.plot(records[:, 0], records[:, 3], label="Forward velocity")
    speed.plot(records[:, 0], records[:, 4], label="Lateral velocity")
    speed.plot(records[:, 0], records[:, 18], "--", color="0.35", label="Command")
    speed.set(xlabel="Time (s)", ylabel="Center-of-mass velocity (m/s)", title="Velocity tracking")
    speed.legend(fontsize=8)
    for ax in (track, speed):
        ax.grid(alpha=0.2)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def animate(records, dt, destination):
    fig, ax = plt.subplots(figsize=(8.6, 3.4), layout="constrained")
    com, = ax.plot([], [], "o", color="#087f79", label="Center of mass")
    feet = [ax.plot([], [], "s", color=c, label=label)[0]
            for c, label in [("#3467ad", "Left foot"), ("#b74c29", "Right foot")]]
    legs = [ax.plot([], [], lw=2, color=c)[0] for c in ("#3467ad", "#b74c29")]
    ax.set(xlim=(records[:, 9].min() - 0.2, max(records[:, 1].max(), records[:, 9].max(), records[:, 12].max()) + 0.22),
           ylim=(-0.1, HEIGHT + 0.12), xlabel="Forward position (m)", ylabel="Height (m)")
    ax.axhline(0, color="0.45")
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    def frame(row):
        com.set_data([row[1]], [HEIGHT])
        for i, column in enumerate((9, 12)):
            feet[i].set_data([row[column]], [row[column + 2]])
            legs[i].set_data([row[1], row[column]], [HEIGHT, row[column + 2]])
        ax.set_title(f"Reduced-order gait model · t = {row[0]:.2f} s")

    anim = FuncAnimation(fig, frame, frames=records)
    anim.save(destination, writer=PillowWriter(fps=max(1, round(1 / dt))))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=0.33)
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--dt", type=float, default=0.04)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--friction", type=float, default=0.65)
    parser.add_argument("--push", type=float, default=0.0, help="lateral impulse in N·s")
    parser.add_argument("--push-time", type=float, default=3.1)
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/walking-mpc"))
    args = parser.parse_args()
    if not (0 <= args.speed <= 0.75 and 0 < args.dt <= 0.1 and args.duration >= args.dt
            and args.horizon >= 6 and args.friction > 0 and args.push_time >= 0):
        parser.error("Use speed 0–0.75 m/s, dt 0–0.1 s, duration ≥ dt, horizon ≥ 6, positive friction and nonnegative push time")
    args.output.mkdir(parents=True, exist_ok=True)
    gait = Gait(args.speed)
    values = roll_out(gait, args.duration, args.dt, args.horizon, args.friction, args.push, args.push_time)
    if not len(values):
        raise RuntimeError("MPC found no feasible first action")
    with (args.output / "gait.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["time_s", "com_x_m", "com_y_m", "vx_m_s", "vy_m_s", "zmp_x_m", "zmp_y_m",
                      "support_x_m", "support_y_m", "left_x_m", "left_y_m", "left_z_m", "right_x_m",
                      "right_y_m", "right_z_m", "fx_n", "fy_n", "fz_n", "command_vx_m_s", "solve_ms"])
        out.writerows(values)
    steady = values[values[:, 0] > gait.start + 1.1]
    if len(steady):
        print(f"Mean forward speed after startup: {steady[:, 3].mean():.3f} m/s")
    print(f"Simulated {values[-1, 0]:.2f} s and {values[-1, 1]:.2f} m, "
          f"median two-axis solve time {np.median(values[:, -1]):.2f} ms")
    plot_results(values, args.output / "tracking.png")
    if args.animate:
        animate(values, args.dt, args.output / "walk.gif")


if __name__ == "__main__":
    main()
