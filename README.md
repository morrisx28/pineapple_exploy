# pineapple_exploy

Real-robot deployment of Pineapple V3 policies through
[exploy](https://github.com/rai-opensource/exploy).

The policy trained in `pineapple_rl_mjlab` is exported as **one ONNX graph** that
contains the whole mjlab control step: observation terms and their history,
normalization, the actor, and action processing. Its metadata carries the joint
order, PD gains, control rate, command ranges and default pose. On the robot,
exploy's C++ runtime feeds the graph raw state and applies its joint targets. No
observation is rebuilt by hand, so there are no hand-copied scales or rounded
default angles to drift out of sync.

```
pineapple_rl_mjlab checkpoint
   │  export/export_policy.py  (workstation, GPU)
   ▼
models/<name>/policy.onnx  +  golden.json  +  export_report.json
   │  tools/sync_to_pi.sh, tools/pi_build.sh
   ▼
controller/  pineapple_exploy_controller  (Raspberry Pi 5)
   │  unitree_sdk2 DDS: rt/lowstate in, rt/lowcmd out (domain 1)
   ▼
pineapple_hardware_interface  (or pineapple_mujoco for sim)
```

## Layout

| Path | What |
|---|---|
| `export/` | Exporter (Python, workstation): exploy export, `evaluate` against mjlab, headless sim2sim check, golden data |
| `models/<name>/` | Exported policies; `golden.json` is the per-step reference the C++ replay test must reproduce |
| `controller/` | C++ runtime: exploy `OnnxRLController`, DDS link, modes, safety, teleop |
| `controller/config/pineapple_v3.yaml` | Motor map, IMU mounting, sit/stand/damp, teleop, safety limits |
| `tools/` | Pi setup, sync, build; remote sim launcher |

## 1. Export (workstation)

```sh
export/setup_env.sh   # once: export/.venv from pineapple_rl_mjlab's uv.lock + exploy
export/.venv/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Flat-Pineapple-V3-1 \
  --checkpoint /home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/pineapple_v3_1_velocity_flat/2026-10-22_11-44-50/model_4999.pt \
  --name pineapple_v3_flat
```

The command fails unless both of these pass:
- exploy `evaluate`: the ONNX and the mjlab environment agree step by step.
- Headless sim2sim in vanilla MuJoCo: the robot tracks 0.5 m/s without falling.

The standup distillation (stands up from sitting, then walks) exports the same
way; `--start-sit` makes the sim2sim check start sitting, with a zero twist for
`--standup-time` seconds:

```sh
export/.venv/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Flat-Pineapple-V3-1-Standup-Distill \
  --checkpoint /home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/pineapple_v3_1_standup_distill/2026-11-25_15-20-22_standup_slosh/model_1999.pt \
  --name pineapple_v3_distill --start-sit
```

Its network is identical to the deployed `pineapple_rl_deploy/model/v3_distill/v3_distill.onnx`
(0 difference on the same observations), and its inputs match the flat policy's,
so the C++ runtime runs either one.

### Terrain CTS (pineapple_v3_terrain branch)

The V3 terrain CTS tasks live on pineapple_rl_mjlab's `pineapple_v3_terrain`
branch, which is checked out as a separate worktree. Each venv installs mjlab
from one checkout, so the terrain export has its own:

```sh
git -C /home/csl/test/pineapple_rl_mjlab worktree add \
  /home/csl/test/pineapple_rl_mjlab_terrain pineapple_v3_terrain
MJLAB=/home/csl/test/pineapple_rl_mjlab_terrain VENV=$PWD/export/.venv-terrain \
  export/setup_env.sh
export/.venv-terrain/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTS-Step-Calf40 \
  --checkpoint /home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/pineapple_v3_1_velocity_terrain_cts/2026-12-09_20-20-44_delay20_bptt_orig/model_20968.pt \
  --name pineapple_v3_terrain_cts --allow-evaluate-drift
```

The policy is blind: the deployed student reads the same inputs as the flat
policy (joints, IMU, twist, base height), so the C++ runtime needs no changes.
The height scan, foot and contact sensors feed only the critic and teacher, and
are not graph inputs.

`--allow-evaluate-drift` is needed because exploy `evaluate` runs the graph
closed-loop on its own memory. This policy amplifies its wheel-action history by
about 1.5x per step, so float32 rounding (2.7e-4 on a ~1 rad/s wheel target at
step 38) fails that check. The report records `"passed": false`. Check the
graph against the mjlab ONNX of the same checkpoint instead, with
pineapple_rl_mjlab's `scripts/sim2sim/exploy_rl.py --reference`. That
comparison re-syncs the action every step.

The mjlab ONNX metadata rounds the default angles to three decimals, which
gives the reference a 5e-4 offset. With that metadata replaced by the exact
values, the two agree over 501 steps at 0.5 m/s on the terrain scene: action
1.3e-6, obs 1.8e-7, velocity target 6.4e-6.

The model was trained with a 0-20 ms command delay, which covers the measured
leg latency (see Latency). Its calf gains are kp 40 / kd 1, higher than the
flat policy's 25 / 0.5. Check that the daemon's calf limits allow this before
the first run on the robot.

#### Runs without a `.pt`: step_bptt (model_13002)

The `2026-11-25_08-24-24_step_bptt` run keeps only mjlab's ONNX, so
`export/checkpoint_from_mjlab_onnx.py` rebuilds a checkpoint from it. It builds
the task's runner, copies the student weights (history encoder, MLP and
normalizer) into the CTS actor, and checks the rebuilt student against the ONNX
on rollout observations (2.9e-6). The run's `params/env.yaml` matches the
Legacy10k environment: calf PD 25 / 0.5, 0-15 ms delay, a fixed 0.40 m height,
and no default-pose, PD-gain or torque randomization. Step's riser rewards
don't change the export.

```sh
RUN=/home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/pineapple_v3_1_velocity_terrain_cts/2026-11-25_08-24-24_step_bptt
export/.venv-terrain/bin/python export/checkpoint_from_mjlab_onnx.py \
  --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTS-Legacy10k \
  --onnx $RUN/2026-11-25_08-24-24_step_bptt_model_13002.onnx \
  --out $RUN/model_13002_from_onnx.pt
export/.venv-terrain/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTS-Legacy10k \
  --checkpoint $RUN/model_13002_from_onnx.pt \
  --name pineapple_v3_terrain_cts_step_bptt --allow-evaluate-drift
```

Compared with the run's original mjlab ONNX (exact default angles), the export
agrees over 501 steps for +0.5 m/s, a 0.8 rad/s turn and -0.3 m/s: action
≤ 1.3e-6, velocity target ≤ 6.7e-6. exploy `evaluate` drifts at step 97. In
sim2sim the policy tracks 0.48 m/s forward. Backward it reaches only -0.09 m/s
for -0.3. Both graphs do the same, so that comes from the policy, not the export.

### CTBC (contact-triggered blind climbing)

The three CTBC policies in `pineapple_rl_deploy/model/v3_ctbc/` exist only as
mjlab ONNX: `2026-08-05_04-45-33`, `2026-08-08_23-07-35` and
`2026-08-11_05-56-29`. Each one is rebuilt into a checkpoint with the same tool,
which also handles plain MLP actors. The rebuilt checkpoints match their ONNX to
2-6e-6. Each one is then exported as `Mjlab-Velocity-Terrain-Pineapple-V3-1-CTBC`
to `models/pineapple_v3_ctbc_<date>/`:

```sh
RUN=2026-08-11_05-56-29
CKPT=/home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/pineapple_v3_1_velocity_terrain_ctbc/$RUN/model_from_onnx.pt
export/.venv-terrain/bin/python export/checkpoint_from_mjlab_onnx.py \
  --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTBC \
  --onnx /home/csl/pineapple/pineapple_rl_deploy/model/v3_ctbc/$RUN.onnx --out $CKPT
export/.venv-terrain/bin/python export/export_policy.py \
  --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTBC --checkpoint $CKPT \
  --name pineapple_v3_ctbc_20260811 --allow-evaluate-drift
```

CTBC's leg action term adds a feedforward lift when a wheel's contact sensor
reports a riser. The robot has no contact force sensor, and the deployed
configuration (play) runs with that feedforward at zero. The exporter checks
that it is zero and then processes the term as a plain joint position action.
Without this, the trigger's contact sensing would appear as graph inputs the
robot cannot provide. The observation splits the last action into
`actions_leg` and `actions_wheel`, which the graph handles itself. Gains are
40 / 25 / 25 (kd 1 / 0.5 / 0.5) on hip / thigh / calf, and the height is fixed
at 0.40 m.

Each export agrees with its original ONNX (exact default angles) over 501 steps
for +0.5 m/s, a 0.8 rad/s turn and -0.3 m/s: action ≤ 3.3e-6. All three track
0.46-0.50 m/s forward. Backward they reach only -0.12 to -0.14 m/s for -0.3.

### Exporter extensions

The exporter extends exploy's mjlab exporter (`export/pineapple_exploy_export/exporter.py`):
- **Observation history:** a shift register exposed as graph memory.
- **Height command:** `cmd.float.base_height`, the name the C++ runtime matches.
- **Command ranges:** taken from the training config, not play mode. Play mode pins vx to 1.5.
- **Deploy metadata:** `deploy.default_joint_pos` (exact stand pose), `deploy.action_terms`, `deploy.task` and `deploy.checkpoint`.
- **Distillation runners:** the student is exported. The teacher, whose ONNX
  files may no longer exist, is replaced by a stub, since export never runs it.
- **CTS actors:** only the deployable student branch (`as_onnx`: normalizer,
  history encoder, MLP) is exported.
- **Zero contact-triggered feedforward:** CTBC's leg term is processed as a
  plain joint position action once its feedforward is provably zero, and the
  export fails otherwise.
- **Simulation-only randomization:** encoder bias, default-pose, PD-gain and
  torque randomization are removed before export, so the graph carries nominal
  values.

## 2. Build and test on the Raspberry Pi 5

The Pi runs Ubuntu 24.04 (aarch64). gcc 13, cmake, Eigen, fmt, yaml-cpp and
unitree_sdk2 (`/opt/unitree_robotics`) are already installed. The only extra is
onnxruntime, which goes into `~/opt/onnxruntime` without sudo. nlohmann_json and
googletest are fetched by CMake. Nothing MuJoCo-related is installed on the Pi.

```sh
# Set up key login first (ssh-copy-id pineapple@10.100.4.194); never commit a password.
tools/setup_pi.sh       # once: onnxruntime 1.32.0 aarch64
tools/sync_to_pi.sh     # controller/, models/, tools/ -> ~/pineapple_exploy
tools/pi_build.sh       # cmake + build + ctest (golden replay, modes, safety)
ssh pineapple@10.100.4.194 '~/pineapple_exploy/controller/build/pineapple_exploy_controller --bench 500'
```

`replay_test` takes every recorded policy step from `golden.json`, pushes it
through the robot's own `RobotState` and `Teleop` as rt/lowstate-shaped data,
and compares the exploy targets with the Python reference. CTest runs it once
for every `models/*/golden.json`.

The replay feeds recorded states, but the graph's memory (last action, history)
is its own. Some policies amplify a tiny numeric difference through that
feedback: in Python, a 1e-6 perturbation makes the standup distillation drift by
more than 10 while getting up. So each golden file stores `strict_steps`, the
steps before a 1e-6 perturbation grows past 1e-4. Targets are compared strictly
only up to there (flat: 231 of 501; distill: 82 of 701; terrain CTS: 25 of
501; step_bptt: 55 of 501; CTBC: all 501), and checked for sanity after. At least 20 strict steps are required.

Verified results:
- **Golden replay:** within the strict steps, the worst target gap is 2.1e-5
  (flat), 2.8e-4 (distill, in a wheel velocity target), 1.1e-5 (terrain CTS)
  2.3e-5 (step_bptt) and at most 1.1e-5 (CTBC).
- **Inference time:** `update()` p50 is 0.31 ms and p99 is 0.76 ms (flat), and
  0.43 / 0.97 ms (terrain CTS), 0.92 / 0.98 ms (step_bptt) and 0.76 / 0.83 ms
  (CTBC), against a 20 ms budget.

## 3. Sim in the loop (sim on workstation, controller on Pi)

```sh
# workstation: robot hangs at 0.45 m until the policy's first wheel command
~/anaconda3/envs/mujoco-learning/bin/python tools/run_sim_remote.py --interface wlp0s20f3 --hang 0.45
# Pi: lower in STAND, policy at 0.5 m/s, then sit
~/pineapple_exploy/controller/build/pineapple_exploy_controller --interface wlan0 \
  --stale-ms 250 --no-terminal --command 0.5,0,0 --sequence stand:5,policy:15,sit:4 --log /tmp/run.csv
```

Verified result: after the policy takes over from the hang (pitched -21°), the
robot is upright within about 2 s and tracks 0.5 m/s for the full 15 s at about
-1.3° pitch. It then sits.

`run_sim_remote.py` adapts pineapple_mujoco without editing it:
- **Per-step motor PD.** pineapple_mujoco evaluates kp/kd only when a LowCmd
  arrives and holds the torque in between, so Wi-Fi delays freeze the PD and the
  policy diverges. The launcher applies the MIT law at every physics step, as
  the Damiao firmware does. `--callback-pd` restores the original behaviour.
- **`--hang H`** hangs base_link on a stiff band, released by the first nonzero
  wheel velocity command (the first POLICY tick). It also clears the leftover
  band force, which pineapple_mujoco never resets.

Over Wi-Fi, rt/lowstate gaps exceed 50 ms, so pass `--stale-ms 250`. On the
robot the daemon and the controller share the Pi, and the default 50 ms stands.
If discovery fails, use `tools/cyclonedds_peers.xml` through `CYCLONEDDS_URI`
on both machines.

Known differences in pineapple_mujoco's V3 model from the trained one:
- The hip joint ranges are mirrored left/right.
- Armature and joint damping are much smaller.

With per-step PD the policy still walks there.

Standup distillation (no hang; the sim starts crouched):

```sh
~/anaconda3/envs/mujoco-learning/bin/python tools/run_sim_remote.py --interface wlp0s20f3
~/pineapple_exploy/controller/build/pineapple_exploy_controller --interface wlan0 \
  --policy ../models/pineapple_v3_distill/policy.onnx --stale-ms 250 --no-terminal \
  --command 0,0,0 --sequence sit:3,policy:12,sit:3
```

Verified result: it stands up from sitting within about 4 s (a +33° transient)
and holds the default pose at about 0° pitch. It then sits again.

## 4. Real robot

1. Fill `dev_sn` in `config_v3.yaml` with the output of `scan_canfd_sn`. If the
   IMU is not aligned with `base_link`, set `imu_to_base_rpy` in
   `controller/config/pineapple_v3.yaml`.
2. Hang the robot. Start the hardware interface:
   `sudo ./pineapple_hardware_interface ../config/config_v3.yaml`.
3. Start the controller: `pineapple_exploy_controller --interface eth0 --log run.csv`.
   It starts in **PASSIVE** (no torque). Check the status line: `up_z` ≈ 1 and a
   state age of a few ms.
   Each log row ends with the motors' own feedback for every joint: `<joint>_tau_est`
   (joint torque from motor current, N·m), `<joint>_temp` (driver MOSFET °C) and
   `<joint>_err` (Damiao error code).
4. Use the gamepad:
   - **X** sits.
   - **Y** stands (blends to the exported default pose).
   - **A+RT** runs the policy.
   - **LB+RB+B** is the e-stop (damping).

   Terminal keys: `1` damp, `2` sit, `3` stand, `4` policy, `w/s` vx, `a/d` yaw,
   `r/f` height, space zero, `q` quit.
5. **STAND does not balance.** A wheel-legged robot standing on its wheels tips
   over in about 2 s. The flat policy was trained from the standing pose
   (±0.2 rad), not from sitting. So hang the robot, STAND, lower it to the
   ground, and press A+RT as the wheels touch down.
6. Run the policy at zero command while hung, then on the ground. Then try small
   vx, yaw and height commands.

With the standup distillation (`--policy models/pineapple_v3_distill/policy.onnx`),
no hang is needed. Sit the robot on the ground (**X**), then press **A+RT**:
the policy stands it up. Keep the twist at zero and the height at 0.40 until it
stands still. In training, the phase command zeroed the twist while getting up.
Then drive.

In POLICY, any of these forces DAMP:
- rt/lowstate older than 50 ms;
- base tilt above 1 rad;
- a leg joint more than 0.15 rad past its limit;
- a non-finite target;
- a failed policy update.

SIT and STAND never damp on its own. They are used while the robot hangs or is
lowered, where a trip would drop the legs, so only the gamepad e-stop stops
them. Each
condition has an `*_enabled` switch under `safety:` in
`controller/config/pineapple_v3.yaml`.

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
~/pineapple_exploy/controller/build/pineapple_exploy_latency_probe --interface eth0 --csv ~/latency.csv
#   --joint thigh_l_joint   one joint (repeatable); --trials N; --step / --kp / --kd
```

The probe aborts and damps all motors if any of these happens:
- the tested joint leaves its hold position by more than 3 steps;
- a motor reports a fault;
- rt/lowstate stops for more than 50 ms (`--stale-ms`).

To split the latency into its parts, stop the hardware interface and run its
`motor_step_probe`, which times the CAN + motor part alone with the same step,
gains and thresholds:

```sh
cd ~/pineapple_hardware_interface/build && sudo ./motor_step_probe ../config/config_v3.yaml
```

`latency_probe torque` minus `motor_step_probe torque` is the cost of DDS, the
daemon and its 500 Hz publishing. Compare the total with training: the V3
policies randomized actuator delay over 0–15 ms (0–3 physics steps of 5 ms),
on top of the 20 ms control period. The probe warns when the worst case
exceeds that.

### Standalone version: `cmd_torque_latency`

`controller/standalone/cmd_torque_latency.cpp` makes the same measurement in
one file that needs only unitree_sdk2: no exploy, onnxruntime, yaml-cpp or
controller config. Motors are addressed by rt/lowcmd slot (0 hip_l, 1 thigh_l,
2 calf_l, 3 wheel_l, 4-7 the right side). Every slot below `--num-motors`
(default 8) holds its start position, because the daemon sends an MIT command
to every slot on each rt/lowcmd. The tested slot gets the step. Before each
step it waits a random 0-2 ms, so the step's phase against rt/lowstate
averages out over the trials. Besides `torque` it reports `tau50`: the time
for tau_est to reach half of the ideal MIT jump `kp * step`.

```sh
# Build on its own (also built by the controller project / pi_build.sh)
cmake -S controller/standalone -B controller/standalone/build && cmake --build controller/standalone/build
# Pi, robot hung, hardware interface running
controller/standalone/build/cmd_torque_latency --interface eth0 --motor 1 --motor 5 --csv ~/cmd_torque.csv
#   --trials N; --step / --kp / --kd; --hold-kp / --hold-kd; --direction auto|+1|-1;
#   --rt for SCHED_FIFO; --yes skips the "is the robot hung?" prompt
```

The first step goes toward q = 0 unless `--direction` says otherwise. It
aborts and damps under the same conditions as `latency_probe`. In the MuJoCo sim
(`--interface lo`) the numbers are not meaningful: the sim publishes at 200 Hz
and steps physics every 5 ms. Use it only to check that the tool runs.

## Controller modes

| Mode | Legs | Wheels |
|---|---|---|
| PASSIVE | kp = kd = 0 | kp = kd = 0 |
| DAMP | kd = `damp_kd` | kd = `damp_kd` |
| SIT | blend to `sit_angles`, `stand_kp/kd` | free |
| STAND | blend to `deploy.default_joint_pos`, `stand_kp/kd` | kd = `wheel_hold_kd` |
| POLICY | exploy targets with the training gains (kp 40/25/25, kd 1/0.5/0.5) | velocity target, kd 0.3 |

Entering POLICY resets the graph memory (observation history and last action)
as an episode reset does. Inference runs every 20 ms. rt/lowcmd is republished
at 500 Hz.
