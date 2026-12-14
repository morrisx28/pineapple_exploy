"""Headless sim2sim of an exploy policy in vanilla MuJoCo, and golden data.

This is the Python reference for the C++ runtime in ``controller/``. It feeds
the graph the same raw quantities the robot provides (joint positions and
velocities, base orientation, the IMU gyro, the twist command), carries the
``memory.*`` tensors between inferences, and applies the exported joint
targets with the exported PD gains.

The scene and MuJoCo options are rpo_rl_mjlab's sim2sim harness: the scene
``roboparty_rpo/xmls/sim2sim/scene.xml`` and the solver options and contact
overrides of ``scripts/sim2sim/config/rpo_csl_amp.yaml``, loaded through the
harness's own ``mjlab.robogauge.native.core`` so they cannot drift.

``write_golden`` writes every policy step's inputs and joint targets to JSON;
the C++ replay test feeds the inputs through the runtime and must reproduce
the targets.
"""

# mujoco 3.10 exposes its bindings from a compiled module pyright cannot see.
# pyright: reportAttributeAccessIssue=false

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, cast

import mujoco
import numpy as np
import onnxruntime as ort

from mjlab.robogauge.native.core import REPO_ROOT, configure_model, load_config

MJLAB_ROOT = REPO_ROOT
SIM2SIM_CONFIG = MJLAB_ROOT / "scripts/sim2sim/config/rpo_csl_amp.yaml"
# RPO training terminates once the base tilts past 60 degrees.
UPRIGHT_Z = float(np.cos(np.radians(60.0)))

_DTYPES = {
  "tensor(float)": np.float32,
  "tensor(double)": np.float64,
  "tensor(int64)": np.int64,
  "tensor(int32)": np.int32,
  "tensor(bool)": np.bool_,
}


def _json(value: str) -> Any:
  try:
    return json.loads(value)
  except json.JSONDecodeError:
    return value


class ExployPolicy:
  """An exploy ONNX graph plus the memory it carries between inferences."""

  def __init__(self, path: str | pathlib.Path):
    self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = self.session.get_modelmeta().custom_metadata_map
    self.metadata: dict[str, Any] = {k: _json(v) for k, v in meta.items()}
    self.inputs = {
      i.name: (tuple(i.shape), _DTYPES[i.type]) for i in self.session.get_inputs()
    }
    self.output_names = [o.name for o in self.session.get_outputs()]
    self.memory = [
      n.removesuffix(".in")
      for n in self.inputs
      if n.startswith("memory.") and n.endswith(".in")
    ]
    self.state_inputs = [n for n in self.inputs if not n.startswith("memory.")]
    self.sim_dt = float(self.metadata["sim_dt"])
    self.decimation = int(self.metadata["decimation"])
    self.joint_names: list[str] = list(self.metadata["obj.robot.joints"]["joint_names"])
    groups = sorted(k for k in self.metadata if k.startswith("output.joint_targets."))
    self.target_group = groups[0]
    targets = self.metadata[self.target_group]
    self.stiffness = np.array(targets["stiffness"], dtype=np.float32)
    self.damping = np.array(targets["damping"], dtype=np.float32)
    self.memory_state: dict[str, np.ndarray] = {}
    self.reset()

  def reset(self) -> None:
    for name in self.memory:
      shape, dtype = self.inputs[f"{name}.in"]
      value = np.zeros(shape, dtype=dtype)
      meta = self.metadata.get(name)
      if isinstance(meta, dict) and "reset_value" in meta:
        value[...] = np.asarray(meta["reset_value"], dtype=dtype).reshape(shape)
      self.memory_state[name] = value

  def __call__(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    feeds = {}
    for name in self.state_inputs:
      shape, dtype = self.inputs[name]
      feeds[name] = np.asarray(state[name], dtype=dtype).reshape(shape)
    for name, value in self.memory_state.items():
      feeds[f"{name}.in"] = value
    values = cast(list[np.ndarray], self.session.run(self.output_names, feeds))
    results = dict(zip(self.output_names, values, strict=True))
    for name in self.memory:
      self.memory_state[name] = results[f"{name}.out"]
    return {k: v[0] if v.ndim else v for k, v in results.items()}

  def targets(self, out: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    return tuple(out[f"{self.target_group}.{k}"] for k in ("pos", "vel", "effort"))


def build_model(sim_dt: float) -> mujoco.MjModel:
  """rpo_rl_mjlab's sim2sim scene with its training solver and contact options."""
  config = load_config(str(SIM2SIM_CONFIG))
  model = mujoco.MjModel.from_xml_path(config.xml_path)
  configure_model(model, config)
  model.opt.timestep = sim_dt
  return model


class RawInputs:
  """The raw robot quantities an RPO exploy graph reads.

  The C++ runtime provides the same ones: the base orientation and angular
  velocity from the IMU, which sits at the base_link origin without rotation
  (so ``sensor.imu.*.ang_vel_b_rt_w_in_b`` is the base angular velocity), the
  joint state, the twist command and, for policies that have one, a base
  height command.
  """

  def __init__(self, model: mujoco.MjModel, policy: ExployPolicy):
    ids = [model.joint(n).id for n in policy.joint_names]
    self.qpos_adr = model.jnt_qposadr[ids]
    self.dof_adr = model.jnt_dofadr[ids]
    base = policy.metadata["base_names"]["robot"]
    self.base = model.body(base).id
    self.model = model
    known = {
      "cmd.se2_velocity.twist": "twist",
      "cmd.float.base_height": "height",
      f"obj.robot.{base}.w_Q_b": "quat",
      f"obj.robot.{base}.ang_vel_b_rt_w_in_b": "ang_vel",
      "obj.robot.joints.pos": "joint_pos",
      "obj.robot.joints.vel": "joint_vel",
    }
    self.names: dict[str, str] = {}
    unknown = []
    for name in policy.state_inputs:
      if name in known:
        self.names[name] = known[name]
      elif name.startswith("sensor.imu.") and name.endswith(".ang_vel_b_rt_w_in_b"):
        self.names[name] = "ang_vel"
      else:
        unknown.append(name)
    if unknown:
      raise ValueError(f"inputs this RPO runtime does not provide: {sorted(unknown)}")

  def __call__(
    self, data: mujoco.MjData, twist: np.ndarray, height: float = 0.0
  ) -> dict[str, np.ndarray]:
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(
      self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.base, vel, 0
    )
    rot = data.xmat[self.base].reshape(3, 3)
    values = {
      "twist": np.asarray(twist, dtype=np.float32),
      "height": np.array([height], dtype=np.float32),
      "quat": data.xquat[self.base].astype(np.float32),
      "ang_vel": (rot.T @ vel[:3]).astype(np.float32),
      "joint_pos": data.qpos[self.qpos_adr].astype(np.float32),
      "joint_vel": data.qvel[self.dof_adr].astype(np.float32),
    }
    return {name: values[key] for name, key in self.names.items()}


@dataclass
class Result:
  lin_vel_b: list[np.ndarray] = field(default_factory=list)
  yaw_rate: list[float] = field(default_factory=list)
  up_z: list[float] = field(default_factory=list)
  base_z: list[float] = field(default_factory=list)
  golden: list[dict] = field(default_factory=list)

  def summary(self) -> dict[str, float | bool]:
    lin = np.array(self.lin_vel_b)
    settled = slice(len(lin) // 5, None)
    min_up = float(min(self.up_z))
    return {
      "mean_vx": float(lin[settled, 0].mean()),
      "mean_vy": float(lin[settled, 1].mean()),
      "mean_yaw_rate": float(np.mean(self.yaw_rate[settled])),
      "min_up_z": min_up,
      "min_base_z": float(min(self.base_z)),
      "fell": min_up < UPRIGHT_Z,
    }


def run(
  policy_path: str | pathlib.Path,
  twist: tuple[float, float, float],
  duration: float,
  record: bool = False,
) -> Result:
  """Drive the scene with the exploy graph, as the C++ runtime does.

  The robot starts in the scene's keyframe, the training default pose.
  """
  policy = ExployPolicy(policy_path)
  model = build_model(policy.sim_dt)
  data = mujoco.MjData(model)
  inputs = RawInputs(model, policy)
  command = np.asarray(twist, dtype=np.float32)
  result = Result()

  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  policy.reset()

  def infer() -> tuple[np.ndarray, ...]:
    state = inputs(data, command)
    out = policy(state)
    targets = policy.targets(out)
    if record:
      result.golden.append(
        {
          "inputs": {k: np.asarray(v).ravel().tolist() for k, v in state.items()},
          "pos": targets[0].tolist(),
          "vel": targets[1].tolist(),
          "effort": targets[2].tolist(),
        }
      )
    return targets

  ids = [model.joint(n).id for n in policy.joint_names]
  qpos_adr = model.jnt_qposadr[ids]
  dof_adr = model.jnt_dofadr[ids]
  joint_of_actuator = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
  act = np.array([joint_of_actuator[i] for i in ids])

  targets = infer()
  for step in range(1, int(round(duration / policy.sim_dt)) + 1):
    pos, vel, effort = targets
    q = data.qpos[qpos_adr]
    qd = data.qvel[dof_adr]
    # The scene's motor ctrlrange applies the training effort limits.
    data.ctrl[act] = policy.stiffness * (pos - q) + policy.damping * (vel - qd) + effort
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    if step % policy.decimation == 0:
      targets = infer()
      vel6 = np.zeros(6)
      mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, inputs.base, vel6, 0
      )
      rot = data.xmat[inputs.base].reshape(3, 3)
      result.lin_vel_b.append(rot.T @ vel6[3:])
      result.yaw_rate.append(float((rot.T @ vel6[:3])[2]))
      result.up_z.append(float(rot[2, 2]))
      result.base_z.append(float(data.xpos[inputs.base][2]))
  return result


def divergence_horizon(
  policy_path: pathlib.Path, steps: list[dict], eps: float = 1e-6, tol: float = 1e-4
) -> int:
  """Policy steps a replay of `steps` stays within `tol` of the recording after
  a single `eps` perturbation at the first step.

  A replay feeds the recorded robot state, but the graph's memory (last
  action, observation history) is its own output, so a tiny numeric difference
  feeds back. Some policies amplify it until the replay drifts far from the
  recording. Comparisons are only meaningful before that; x86/ARM float
  differences (~1e-7) are smaller than `eps`, so this horizon is conservative.
  """
  policy = ExployPolicy(policy_path)
  for index, step in enumerate(steps):
    state = {k: np.asarray(v, dtype=np.float32) for k, v in step["inputs"].items()}
    if index == 0:
      state["obj.robot.joints.vel"] = state["obj.robot.joints.vel"] + eps
    pos, vel, _ = policy.targets(policy(state))
    gap = max(np.abs(pos - step["pos"]).max(), np.abs(vel - step["vel"]).max())
    if gap > tol:
      return index
  return len(steps)


def write_golden(
  path: pathlib.Path, policy_path: pathlib.Path, result: Result, twist
) -> None:
  policy = ExployPolicy(policy_path)
  path.write_text(
    json.dumps(
      {
        "policy": policy_path.name,
        "joint_names": policy.joint_names,
        "stiffness": policy.stiffness.tolist(),
        "damping": policy.damping.tolist(),
        "twist": list(twist),
        "steps": result.golden,
        # Steps the replay test compares strictly; see divergence_horizon.
        "strict_steps": divergence_horizon(policy_path, result.golden),
      }
    )
  )
