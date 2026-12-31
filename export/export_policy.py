"""Export a Pineapple policy with exploy, check it, and write models/<name>/.

    export/.venv/bin/python export/export_policy.py \\
      --task Mjlab-Velocity-Flat-Pineapple-V3-1 \\
      --checkpoint /home/csl/test/pineapple_rl_mjlab/logs/rsl_rl/\\
pineapple_v3_1_velocity_flat/2026-10-22_11-44-50/model_4999.pt \\
      --name pineapple_v3_flat

Steps, each of which must pass:

1. Export the graph and compare it with the mjlab environment step by step
   (exploy ``evaluate``).
2. Run it headless in the vanilla-MuJoCo sim2sim scene: the robot must track a
   forward command without falling.
3. Record that run's per-step inputs and joint targets as ``golden.json`` for
   the C++ replay test.

``--default-joint-pos NAME=RAD`` (repeatable) exports a policy trained with a
different default pose than the task has now; the sim2sim check then starts
from that pose too.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess

from pineapple_exploy_export import exporter, sim2sim

ROOT = pathlib.Path(__file__).resolve().parents[1]

# The standup distillation's sit reset (pineapple_v3_distill/env_cfgs.py).
SIT_JOINT_POS = {
  "hip_l_joint": -0.1,
  "thigh_l_joint": 1.59,
  "calf_l_joint": -3.14,
  "wheel_l_joint": 0.0,
  "hip_r_joint": 0.1,
  "thigh_r_joint": 1.59,
  "calf_r_joint": -3.14,
  "wheel_r_joint": 0.0,
}
SIT_BASE_HEIGHT = 0.06
# Base height that counts as standing; it rests near 0.03 m sitting.
STOOD_UP_HEIGHT = 0.25


def _git_rev(path: pathlib.Path) -> str:
  try:
    out = subprocess.run(
      ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
      capture_output=True,
      text=True,
      check=True,
    )
    dirty = subprocess.run(
      ["git", "-C", str(path), "status", "--porcelain"],
      capture_output=True,
      text=True,
      check=True,
    )
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
  except (OSError, subprocess.CalledProcessError):
    return "unknown"


def _joint_value(text: str) -> tuple[str, float]:
  name, sep, value = text.partition("=")
  if not sep or not name:
    raise argparse.ArgumentTypeError(f"expected NAME=RAD, got {text!r}")
  return name, float(value)


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Export a Pineapple policy with exploy and check it."
  )
  parser.add_argument("--task", required=True)
  parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
  parser.add_argument("--name", required=True, help="models/<name>/")
  parser.add_argument("--num-episodes", type=int, default=2)
  parser.add_argument("--max-episode-steps", type=int, default=500)
  parser.add_argument("--vx", type=float, default=0.5, help="sim2sim check command")
  parser.add_argument("--height", type=float, default=0.4)
  parser.add_argument("--duration", type=float, default=10.0)
  parser.add_argument(
    "--start-sit",
    action="store_true",
    help="start the sim2sim check sitting (standup policies); the robot must get "
    "up during --standup-time with a zero twist, then track --vx",
  )
  parser.add_argument("--standup-time", type=float, default=4.0)
  parser.add_argument(
    "--allow-evaluate-drift",
    action="store_true",
    help="record an exploy evaluate failure instead of stopping. exploy's check "
    "runs the graph closed-loop on its own memory; policies that amplify their "
    "action history (the V3 terrain CTS ones, ~1.5x per step on the wheels) drift "
    "from float32 rounding alone after a few dozen steps. Check those against the "
    "mjlab ONNX with pineapple_rl_mjlab's exploy_rl.py --reference instead",
  )
  parser.add_argument(
    "--default-joint-pos",
    type=_joint_value,
    action="append",
    default=[],
    metavar="NAME=RAD",
    help="override the task's default position of a joint (repeatable), for a "
    "policy trained before the default pose changed",
  )
  args = parser.parse_args()
  default_joint_pos = dict(args.default_joint_pos)

  out_dir = ROOT / "models" / args.name
  policy = out_dir / "policy.onnx"
  ok = exporter.export(
    task=args.task,
    checkpoint=args.checkpoint,
    output_dir=out_dir,
    filename=policy.name,
    num_episodes=args.num_episodes,
    max_episode_steps=args.max_episode_steps,
    default_joint_pos=default_joint_pos,
  )
  if not ok and not args.allow_evaluate_drift:
    raise SystemExit("exploy evaluate: graph and environment disagree.")
  if not ok:
    print("exploy evaluate drifted; continuing (--allow-evaluate-drift).")

  twist = (args.vx, 0.0, 0.0)
  start = {}
  if default_joint_pos:
    start = {"start_joint_pos": default_joint_pos}
  if args.start_sit:
    start = {
      "start_joint_pos": SIT_JOINT_POS,
      "start_height": SIT_BASE_HEIGHT,
      "standup_time": args.standup_time,
    }
  duration = args.duration + (args.standup_time if args.start_sit else 0.0)
  result = sim2sim.run(policy, twist, args.height, duration, record=True, **start)
  summary = result.summary()
  where = "sit" if args.start_sit else "stand"
  print(f"sim2sim {twist}, height {args.height}, start {where}: {summary}")
  if summary["fell"] or summary["mean_vx"] < 0.6 * args.vx:
    raise SystemExit("sim2sim check failed: the robot fell or did not track vx.")
  if args.start_sit and summary["base_z_after_standup"] < STOOD_UP_HEIGHT:
    raise SystemExit("sim2sim check failed: the robot did not stand up.")
  sim2sim.write_golden(out_dir / "golden.json", policy, result, twist, args.height)

  report = {
    "exported": datetime.datetime.now().isoformat(timespec="seconds"),
    "task": args.task,
    "checkpoint": str(args.checkpoint),
    "pineapple_rl_mjlab_rev": _git_rev(sim2sim.MJLAB_ROOT),
    "pineapple_exploy_rev": _git_rev(ROOT),
    "exploy_evaluate": {
      "passed": ok,
      "episodes": args.num_episodes,
      "max_episode_steps": args.max_episode_steps,
    },
    "sim2sim": {
      "twist": twist,
      "height": args.height,
      "start": where,
      **summary,
    },
    "golden_steps": len(result.golden),
  }
  if default_joint_pos:
    report["default_joint_pos_override"] = default_joint_pos
  (out_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
  print(f"Wrote {out_dir}")


if __name__ == "__main__":
  main()
