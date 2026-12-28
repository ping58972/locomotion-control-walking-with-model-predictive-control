# Locomotion Control: Walking with Model Predictive Control

I implemented the model, force planning and gait logic for a simulated 40 kg Dash humanoid. The robot completed a **10 s** walking test at a **0.4 m/s** command and averaged **0.393 m/s** after the startup transient, with a median MPC solve time of **8.6 ms** in that run.

[![Dash humanoid walking forward in MuJoCo with alternating foot support](media/preview.gif)](media/forward-walk.mp4)

## Run the standalone demo

The runnable walking demo is a reduced-order biped with a linear inverted pendulum, a heel-to-toe support region, a scheduled swing trajectory, and an OSQP solver with support and friction constraints. The nonlinear Dash humanoid study below used a full MuJoCo model.

From the repository root, create and activate a Python virtual environment, then install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python walking_mpc.py --animate
python walking_mpc.py --push 1.0 --output runs/lateral-push
python walking_mpc.py --speed 0 --duration 4 --output runs/standing
```

The [walking MPC CLI](walking_mpc.py) writes center-of-mass motion, swing-foot positions, the zero-moment point, ground reaction force estimates and solve time to CSV. It plots tracking and can render a side-view gait GIF. The push is specified as a lateral impulse in newton-seconds. The CSV ends at the last feasible step when the selected gait and disturbance exceed the controller's constraints.

## What I built

- Implemented a single-rigid-body approximation for torso orientation and center-of-mass motion. Compared the predicted rate of change of momentum with the full MuJoCo model.
- Implemented condensed prediction matrices and tracking costs for one real-time iteration of nonlinear MPC. Linearized along the nominal trajectory, used a warm-started force sequence, and solved a constrained quadratic program for heel and toe forces over a 0.4 s prediction horizon.
- Enforced normal-force limits and friction pyramids. Set planned forces to zero at inactive contacts and mapped stance forces to joint torques through contact Jacobians.
- Implemented swing-foot tracking and foot placement with velocity feedback. Used a smooth cubic horizontal path, a vertical clearance profile and analytic velocity and acceleration references. Coordinated the stance and swing controllers with the gait schedule.
- Evaluated quiet standing, commanded height changes, disturbance recovery, swing-foot tracking, stepping in place and forward walking.

I used the supplied Dash model, MuJoCo control loop, and OSQP solver interface. My implementation covered the rigid-body update, prediction and cost construction, force constraints, leg-control methods, and walking references.

![MPC locomotion diagram from reference and contact schedule to force planning, leg control and simulated feedback](media/method.png)

## Results

| Test | Observation |
| --- | --- |
| Quiet standing | Held for 3 s with roll and pitch under 0.02 rad and height within 1 cm of the reference. |
| Squat tracking | Peak absolute center-of-mass height error was **1.4 mm** after 2 s. |
| Standing push recovery | Recovered from 20, 40 and 60 N pushes from behind without stepping. The robot fell in the 80 N test. Each push lasted 0.2 s. |
| Swing-foot tracking on a stand | Median position error **1.38 mm**, maximum **4.51 mm**, maximum orientation error **0.0034 rad**. |
| Stepping in place | Completed 5 s. Mean post-transient planar drift velocity stayed under 0.05 m/s per axis. |
| Forward walking | Traveled 3.39 m in 10 s. After 4 s, forward speed averaged **0.393 m/s** and ranged from 0.36 to 0.44 m/s. |
| Body motion while walking | After 4 s, lateral velocity SD was 0.121 m/s, mean height was 0.672 m, and peak absolute roll and pitch were 0.018 and 0.033 rad. |
| MPC timing | Median solve time was **8.6 ms** in the recorded run with a 20 ms controller update interval. |

Alternating support introduced lateral sway and shifted vertical load between the feet during double support. The saved run recorded 62 passing numerical and behavioral checks. The tested push outcomes apply to the specific force duration, direction, model and stance used in the rollout. MPC timing depends on the machine, model and solver settings.

![Measured and commanded walking speeds, plus center-of-mass displacement and measured standing-push outcomes](media/benchmark.png)

[Locomotion measurements (CSV)](locomotion-metrics.csv) · [Disturbance results (CSV)](push-recovery.csv)

## Simulation gallery

![Dash walking and responding to two standing pushes](media/simulation-frames.png)

| Replay | What to look for |
| --- | --- |
| [Forward walking](media/forward-walk.mp4) | Alternating foot support and velocity tracking. |
| [Squat tracking](media/squat.mp4) | Body height follows a periodic reference with both feet planted. |
| [60 N push](media/standing-push-60-newtons.mp4) · [80 N push](media/standing-push-80-newtons.mp4) | Recovery and fall outcomes in the two higher-force trials. |
| [Swing-foot tracking](media/swing-foot.mp4) | An isolated foot trajectory while the body is fixed on a stand. |

## Skills and tools

| Area | Demonstrated |
| --- | --- |
| Programming and simulation | Python, NumPy, SciPy sparse matrices, OSQP, MuJoCo, MJCF/XML model integration, Jupyter/IPython, Matplotlib |
| Robotics dynamics | Floating-base humanoid, single rigid body dynamics, SO(3), center-of-mass and centroidal momentum, ground reaction forces |
| Optimization and control | Nonlinear MPC, real-time iteration, trajectory linearization, condensed prediction, quadratic programming, warm starts, friction pyramids, force limits |
| Locomotion | Gait phase scheduling, heel–toe contact modelling, stance force-to-torque mapping, swing-foot task-space control, foot placement feedback, load transfer |
| Verification | Prediction and constraint checks, analytic derivative checks, disturbance tests, contact and velocity analysis, timing measurements, simulation replays |

## Résumé summary

Implemented contact-aware nonlinear MPC and swing-foot control for a simulated 40 kg humanoid. Tracked a **0.4 m/s** command at **0.393 m/s** steady average, with a median **8.6 ms** solve time during the recorded walk.

## Related robotics projects

[2D Walking Robot with Reinforcement Learning](https://github.com/ping58972/2d-walking-robot-with-reinforcement-learning) · [Dynamics Simulator](https://github.com/ping58972/dynamics-simulator)
