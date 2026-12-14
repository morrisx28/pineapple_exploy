# pineapple_exploy (branch `rpo`)

Real-robot deployment of Roboparty RPO policies through
[exploy](https://github.com/rai-opensource/exploy). The RPO here is the 13-DoF
`rpo_csl` biped: two 6-DoF legs plus torso yaw. Branch `main` holds the
Pineapple V3 version.

The policy trained in `rpo_rl_mjlab` is exported as **one ONNX graph**. The graph
contains the whole mjlab control step:
- observation terms and their 3-frame history;
- normalization;
- the actor;
- action processing.

Its metadata carries the joint order, PD gains, control rate, command ranges and
default pose. On the robot, exploy's C++ runtime feeds the graph raw state and
applies its joint targets. No observation is rebuilt by hand, so there are no
hand-copied scales or rounded default angles to drift out of sync.

```
rpo_rl_mjlab checkpoint
   │  export/export_policy.py  (workstation)
   ▼
models/<name>/policy.onnx  +  golden.json  +  export_report.json
   │  tools/sync_to_pi.sh, tools/pi_build.sh
   ▼
controller/  pineapple_exploy_controller  (Raspberry Pi 5)
   │  unitree_sdk2 DDS: rt/lowstate in, rt/lowcmd out (domain 1)
   ▼
pineapple_hardware_interface with an RPO config  (or tools/run_sim_remote.py for sim)
```

The policy reads these inputs:
- `cmd.se2_velocity.twist`;
- the base orientation `obj.robot.base_link.w_Q_b`, for projected gravity;
- the IMU gyro `sensor.imu.robot_imu_ang_vel.ang_vel_b_rt_w_in_b`;
- joint positions and velocities.

The RPO has no height command.

## Layout

| Path | What |
|---|---|
| `export/` | Exporter (Python, workstation): exploy export, `evaluate` against mjlab, headless sim2sim check, golden data |
| `export/pineapple_exploy_export/exporter.py` | A byte-for-byte copy of rpo_rl_mjlab's `scripts/sim2real/exploy_export.py`; keep them identical |
| `models/<name>/` | Exported policies; `golden.json` is the per-step reference the C++ replay test must reproduce |
| `models/rpo_amp_untrained/` | Test fixture: RPO-AMP with a randomly initialized actor. It is **not** a walking policy |
| `controller/` | C++ runtime: exploy `OnnxRLController`, DDS link, modes, safety, teleop |
| `controller/config/rpo.yaml` | Motor map, IMU mounting, STAND, teleop, safety limits |
| `tools/` | Pi setup, sync, build; DDS sim launcher |

## 1. Export (workstation)

```sh
export/setup_env.sh   # once: export/.venv-rpo from rpo_rl_mjlab's uv.lock + exploy
export/.venv-rpo/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Flat-Roboparty-RPO-AMP \
  --checkpoint /home/csl/test/rpo_rl_mjlab/logs/rsl_rl/rpo_amp/<run>/model_<n>.pt \
  --name rpo_amp_v10
```

The export fails unless both checks pass:
- **exploy `evaluate`:** the ONNX and the mjlab environment agree step by step.
- **Headless sim2sim:** in rpo_rl_mjlab's vanilla-MuJoCo scene, the robot tracks
  0.5 m/s without falling. The scene uses the solver options and contact
  overrides of `scripts/sim2sim/config/rpo_csl_amp.yaml`.

Without `--checkpoint`, a randomly initialized actor is exported. That is how
`models/rpo_amp_untrained` was made:
- `evaluate` still runs;
- the walking check is skipped, because a random actor falls;
- `export_report.json` records `"trained": false`.

Its `deploy.checkpoint` is empty, and the controller refuses such a policy unless
it is started with `--allow-untrained`. Use that flag in sim, never on the robot.

The exporter extends exploy's mjlab exporter:
- **Observation history:** a shift register exposed as graph memory.
- **IMU input:** the builtin gyro becomes `sensor.imu.<name>.ang_vel_b_rt_w_in_b`.
- **Actor model:** RPO's `TimeMajorMLPModel` reorders the history inside the
  network, and that reorder is traced with the actor.
- **Command ranges:** taken from the training config, not play mode.
- **Deploy metadata:** `deploy.default_joint_pos` (the exact default pose),
  `deploy.action_terms`, `deploy.task` and `deploy.checkpoint`.

## 2. Build and test on the Raspberry Pi 5

The Pi runs Ubuntu 24.04 (aarch64). gcc 13, cmake, Eigen, fmt, yaml-cpp and
unitree_sdk2 (`/opt/unitree_robotics`) are already installed. The only extra is
onnxruntime, which goes into `~/opt/onnxruntime` without sudo. nlohmann_json and
googletest are fetched by CMake. The controller needs C++20 (`<span>`, `<ranges>`),
so gcc 9 workstations (Ubuntu 20.04) cannot build it; build and test on the Pi.

```sh
# Set up key login first (ssh-copy-id); never commit a password.
# PI (default pineapple@10.100.4.194) and PI_DIR (default ~/rpo_exploy) override
# the target. rpo_exploy keeps this branch apart from a Pineapple checkout in
# ~/pineapple_exploy on a shared Pi.
tools/setup_pi.sh       # once: onnxruntime 1.32.0 aarch64
tools/sync_to_pi.sh     # controller/, models/, tools/ -> ~/rpo_exploy
tools/pi_build.sh       # cmake + build + ctest (golden replay, modes, safety)
ssh pineapple@10.100.4.194 '~/rpo_exploy/controller/build/pineapple_exploy_controller --bench 500'
```

`replay_test` checks the C++ runtime against the Python reference:
- It takes every recorded policy step from `golden.json`.
- It pushes the step through the robot's own `RobotState` and `Teleop` as
  rt/lowstate-shaped data.
- It compares the exploy targets with the Python reference.

CTest runs it once for every `models/*/golden.json`. Each golden file stores
`strict_steps`: the steps before a 1e-6 perturbation grows past 1e-4 through the
graph's own memory. Targets are compared strictly only up to there.

Verified on the Pi with `rpo_amp_untrained`:
- **Golden replay:** all 501 steps are strict, and the worst target gap is 3.0e-8.
- **Inference time:** `update()` p50 is 0.24 ms and p99 is 0.61 ms, against a 20 ms
  budget.

## 3. Sim in the loop (sim on workstation, controller on Pi)

```sh
# workstation: robot hangs at 0.85 m, released 6 s after the joints are first held
~/anaconda3/envs/mujoco-learning/bin/python tools/run_sim_remote.py \
  --interface wlp0s20f3 --hang 0.85 --release-after 6
# Pi: STAND while hung, touch down, then the policy
~/rpo_exploy/controller/build/pineapple_exploy_controller --interface wlan0 \
  --stale-ms 250 --no-terminal --command 0.3,0,0 --sequence stand:5,policy:15,damp:1 \
  --policy ../models/<name>/policy.onnx --log /tmp/run.csv
```

`run_sim_remote.py` runs pineapple_mujoco's DDS bridge on rpo_rl_mjlab's sim2sim
scene. It edits neither repository:
- **Sensor layout:** it rebuilds the scene's sensors into the bridge's layout:
  per motor position, velocity and torque, then the IMU and frame sensors.
- **Training physics:** it applies the training solver options and contact
  overrides from `rpo_csl_amp.yaml`.
- **Start pose:** the robot starts in the keyframe (the training default pose).
- **Per-step motor PD:** the MIT law runs at every physics step, as the Damiao
  firmware does. `--callback-pd` restores pineapple_mujoco's PD on message
  arrival.
- **`--hang H --release-after S`:** hangs base_link on a stiff band. The band
  lets go S seconds after the first rt/lowcmd with a nonzero kp, i.e. after
  STAND starts.

Over Wi-Fi, rt/lowstate gaps exceed 50 ms, so pass `--stale-ms 250`. On the robot
the daemon and the controller share the Pi, and the default 50 ms stands. If
discovery fails, use `tools/cyclonedds_peers.xml` through `CYCLONEDDS_URI` on both
machines.

Verified with the untrained fixture (`--allow-untrained --command 0,0,0
--sequence stand:5,policy:3,damp:1`):
- rt/lowstate arrives over Wi-Fi.
- STAND blends to the default pose with the training gains. At the end of STAND
  the left knee is at 0.299 rad for a 0.3 target, with kp 150.
- POLICY publishes finite targets, at 0.7–1.0 ms per update.
- When the random actor tips over, the tilt check forces DAMP.

A trained policy has not been run here yet.

## 4. Real robot

Before the first run:
1. **Motor map.** `controller/config/rpo.yaml` maps the joints to rt/lowcmd slots
   0–12 in training order (left leg yaw, roll, pitch, knee, ankle pitch, roll; right
   leg; torso). Make the RPO config of `pineapple_hardware_interface` publish the
   motors in that order, or change `motors:`.
2. **IMU mounting.** In training the IMU sits at the base_link origin, unrotated.
   If the real IMU is mounted otherwise, set `imu_to_base_rpy`.
3. **Trained policy.** Export it with `--checkpoint` and pass `--policy
   models/<name>/policy.onnx`. The untrained fixture is refused.

Then:
1. Hang the robot. Start the hardware interface.
2. Start the controller: `pineapple_exploy_controller --interface eth0 --policy
   ../models/<name>/policy.onnx --log run.csv`. It starts in **PASSIVE** (no
   torque). Check the status line: `up_z` ≈ 1 and a state age of a few ms.
3. Use the gamepad:
   - **Y** stands: the joints blend to the exported default pose with the
     training gains.
   - **A+RT** runs the policy.
   - **A** zeroes the twist.
   - **LB+RB+B** is the e-stop (damping).

   Terminal keys: `1` damp, `3` stand, `4` policy, `w/s` vx, `z/c` vy, `a/d` yaw,
   space zero, `q` quit.
4. **STAND does not balance.** A biped holding a pose falls over. Hang the
   robot, STAND, lower it until the feet carry the weight, and press A+RT as they
   touch down.
5. Run the policy at zero command while barely touching, then on the ground. Then
   try small vx, vy and yaw commands.

In POLICY, any of these forces DAMP:
- rt/lowstate older than 50 ms;
- base tilt above 1 rad;
- a joint more than 0.15 rad past its `rpo.xml` range;
- a non-finite target;
- a failed policy update.

STAND never damps on its own. It is used while the robot hangs or is lowered,
where a trip would drop the legs, so only the gamepad e-stop stops it. Each
condition has an `*_enabled` switch under `safety:` in `controller/config/rpo.yaml`.

Ctrl-C damps for 1 s before exiting. **The hardware interface has no command
watchdog.** If the controller is killed hard (SIGKILL, crash), the motors hold
the last command.

## Latency (command to torque)

`pineapple_exploy_latency_probe` measures how long a motor takes to act on a
command through the same path the controller uses:

rt/lowcmd over DDS → `pineapple_hardware_interface` → CAN → motor → feedback →
rt/lowstate (500 Hz) over DDS.

Each joint in turn gets a small MIT position step (0.1 rad, kp 20, kd 1) while
every joint holds its start position. Times are taken from publishing the step
to receiving rt/lowstate:

| Column | Meaning |
|---|---|
| `reply` | first rt/lowstate after the step (feedback rate quantization) |
| `torque` | `tau_est` starts changing toward the step: **command → torque latency** |
| `move` | the joint starts moving |
| `t50` / `t90` | 50% / 90% of the step |

```sh
# Pi, robot hung, hardware interface running
~/rpo_exploy/controller/build/pineapple_exploy_latency_probe --interface eth0 --csv ~/latency.csv
#   --joint left_knee_joint   one joint (repeatable); --trials N; --step / --kp / --kd
```

The probe aborts and damps all motors if any of these happens:
- the tested joint leaves its hold position by more than 3 steps;
- a motor reports a fault;
- rt/lowstate stops for more than 50 ms (`--stale-ms`).

Compare the total with training. The RPO policies randomized actuator delay over
0–10 ms (0–2 physics steps of 5 ms), on top of the 20 ms control period. The
probe warns when the worst case exceeds that.

## Controller modes

| Mode | Joints |
|---|---|
| PASSIVE | kp = kd = 0 |
| DAMP | kd = `damp_kd` |
| STAND | blend to `deploy.default_joint_pos` with the training gains × `stand_gain_scale` (hips 100/3.3, knees and torso 150/5, ankles 40/2); per-joint `stand_kp`/`stand_kd` override |
| POLICY | exploy targets with the training gains |

Entering POLICY resets the graph memory (observation history and last action)
as an episode reset does. Inference runs every 20 ms. rt/lowcmd is republished
at 500 Hz.
