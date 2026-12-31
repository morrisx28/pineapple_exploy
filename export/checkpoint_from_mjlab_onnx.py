"""Rebuild an rsl_rl checkpoint from a policy's mjlab ONNX export.

Some policies survive only as mjlab's ONNX, not the ``model_*.pt``. This builds
the task's runner, copies the deployed weights from the ONNX into its actor and
saves a checkpoint that ``export_policy.py`` takes like any other. Two actor
kinds are supported:

* ``MLPModel``: observation normalizer and MLP, or the MLP alone when the task
  trains without observation normalization (the V3 flat stepping task).
* CTS actors: the deployable student (normalizer, history encoder, MLP). The
  teacher and critic stay randomly initialized; export never runs them.

  export/.venv-terrain/bin/python export/checkpoint_from_mjlab_onnx.py \\
      --task Mjlab-Velocity-Terrain-Pineapple-V3-1-CTS-Legacy10k \\
      --onnx <run>/<run>_model_13002.onnx --out <run>/model_13002_from_onnx.pt

The ONNX exporter folds the normalizer's ``_std + eps`` into one constant, so
``_std`` is recovered as that constant minus ``eps``. The rebuilt student is
checked against the ONNX with onnxruntime before saving, on observations from a
short rollout of the task (random ones are meaningless here: terms with zero
spread, such as a fixed height command, are divided by ``eps`` alone).
"""

from __future__ import annotations

import argparse
import pathlib
from dataclasses import asdict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.cts.model import CTSActorModel  # pyright: ignore[reportMissingImports]
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from onnx import numpy_helper
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization


def onnx_layout(actor: torch.nn.Module) -> tuple[tuple[str, ...], str, str]:
  """Weight prefixes, the ONNX normalizer name and the actor's normalizer."""
  if isinstance(actor, CTSActorModel):
    return ("proprioceptive_encoder.", "mlp."), "normalizer", "proprio_normalizer"
  if isinstance(actor, MLPModel):
    return ("mlp.",), "obs_normalizer", "obs_normalizer"
  raise TypeError(f"unsupported actor {type(actor).__name__}")


def load_student(actor: torch.nn.Module, onnx_path: pathlib.Path) -> None:
  prefixes, onnx_norm, actor_norm = onnx_layout(actor)
  weights = {
    init.name: numpy_helper.to_array(init)
    for init in onnx.load(str(onnx_path)).graph.initializer
  }
  params = dict(actor.named_parameters())
  rest = dict(weights)
  with torch.no_grad():
    for name, value in weights.items():
      if not name.startswith(prefixes):
        continue
      target = params[name]
      if tuple(target.shape) != value.shape:
        raise ValueError(f"{name}: ONNX {value.shape}, model {tuple(target.shape)}")
      target.copy_(torch.from_numpy(value))
      del rest[name]
    norm = getattr(actor, actor_norm)
    if not isinstance(norm, EmpiricalNormalization):
      # obs_normalization=False: the ONNX must hold nothing but the MLP.
      if rest:
        raise ValueError(
          f"the actor has no normalizer, but the ONNX has more weights: {list(rest)}"
        )
      return
    if f"{onnx_norm}._mean" not in rest:
      raise ValueError(
        "the actor normalizes observations, but the ONNX has no normalizer"
      )
    mean = rest.pop(f"{onnx_norm}._mean")
    if len(rest) != 1:
      raise ValueError(f"expected one folded normalizer constant, got {list(rest)}")
    std = next(iter(rest.values())) - np.float32(norm.eps)
    stats = dict(norm.named_buffers())
    stats["_mean"].copy_(torch.from_numpy(mean))
    stats["_std"].copy_(torch.from_numpy(std))
    stats["_var"].copy_(torch.from_numpy(std) ** 2)


def rollout_obs(env: RslRlVecEnvWrapper, actor, steps: int = 100) -> np.ndarray:
  """Actor observations while the rebuilt student drives the robot."""
  student = actor.as_onnx(verbose=False).eval()
  frames = []
  obs = env.get_observations()
  with torch.no_grad():
    for _ in range(steps):
      frames.append(obs["actor"].clone())
      obs, *_ = env.step(student(obs["actor"]))
  return torch.cat(frames).numpy().astype(np.float32)


def check_student(
  actor, onnx_path: pathlib.Path, obs: np.ndarray, tol: float = 1e-5
) -> float:
  session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  student = actor.as_onnx(verbose=False).eval()
  want = np.concatenate(
    [np.asarray(session.run(None, {"obs": row[None]})[0]) for row in obs]
  )
  with torch.no_grad():
    got = student(torch.from_numpy(obs)).numpy()
  gap = float(np.abs(got - want).max())
  if gap > tol:
    raise SystemExit(f"rebuilt student differs from the ONNX by {gap:.3g}")
  return gap


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Rebuild an rsl_rl checkpoint from a policy's mjlab ONNX."
  )
  parser.add_argument("--task", required=True)
  parser.add_argument("--onnx", type=pathlib.Path, required=True)
  parser.add_argument("--out", type=pathlib.Path, required=True)
  args = parser.parse_args()

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu", render_mode=None)
  agent_cfg = load_rl_cfg(args.task)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), log_dir=None, device="cpu")
  actor = runner.alg.actor
  load_student(actor, args.onnx)
  gap = check_student(actor, args.onnx, rollout_obs(wrapped, actor))
  runner.cfg["upload_model"] = False
  runner.save(str(args.out))
  wrapped.close()
  print(f"student matches {args.onnx.name} to {gap:.3g}; wrote {args.out}")


if __name__ == "__main__":
  main()
