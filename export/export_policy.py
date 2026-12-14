"""Export an RPO policy with exploy, check it, and write models/<name>/.

    export/.venv-rpo/bin/python export/export_policy.py \\
      --task Mjlab-Velocity-Flat-Roboparty-RPO-AMP \\
      --checkpoint /home/csl/test/rpo_rl_mjlab/logs/rsl_rl/rpo_amp/<run>/model_<n>.pt \\
      --name rpo_amp_v10

Steps, each of which must pass:

1. Export the graph and compare it with the mjlab environment step by step
   (exploy ``evaluate``).
2. Run it headless in rpo_rl_mjlab's vanilla-MuJoCo sim2sim scene: the robot
   must track a forward command without falling.
3. Record that run's per-step inputs and joint targets as ``golden.json`` for
   the C++ replay test.

Without ``--checkpoint`` a randomly initialized actor is exported. Step 2 still
runs and is reported, but cannot pass (a random actor falls), so it is skipped;
the graph, its metadata and the golden data still exercise the whole pipeline.
The empty ``deploy.checkpoint`` makes the controller refuse the policy on the
robot unless it is started with ``--allow-untrained``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess

from pineapple_exploy_export import exporter, sim2sim

ROOT = pathlib.Path(__file__).resolve().parents[1]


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


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Export an RPO policy with exploy and check it."
  )
  parser.add_argument("--task", default="Mjlab-Velocity-Flat-Roboparty-RPO-AMP")
  parser.add_argument(
    "--checkpoint",
    type=pathlib.Path,
    default=None,
    help="rsl_rl checkpoint; without it a randomly initialized actor is exported "
    "and the walking check is skipped",
  )
  parser.add_argument("--name", required=True, help="models/<name>/")
  parser.add_argument("--num-episodes", type=int, default=2)
  parser.add_argument("--max-episode-steps", type=int, default=500)
  parser.add_argument("--vx", type=float, default=0.5, help="sim2sim check command")
  parser.add_argument("--duration", type=float, default=10.0)
  args = parser.parse_args()
  trained = args.checkpoint is not None

  out_dir = ROOT / "models" / args.name
  policy = out_dir / "policy.onnx"
  ok = exporter.export(
    task=args.task,
    checkpoint=args.checkpoint,
    output_dir=out_dir,
    filename=policy.name,
    num_episodes=args.num_episodes,
    max_episode_steps=args.max_episode_steps,
  )
  if not ok:
    raise SystemExit("exploy evaluate: graph and environment disagree.")

  twist = (args.vx, 0.0, 0.0)
  result = sim2sim.run(policy, twist, args.duration, record=True)
  summary = result.summary()
  print(f"sim2sim {twist}: {summary}")
  if trained and (summary["fell"] or summary["mean_vx"] < 0.6 * args.vx):
    raise SystemExit("sim2sim check failed: the robot fell or did not track vx.")
  if not trained:
    print("untrained actor: sim2sim walking check skipped")
  sim2sim.write_golden(out_dir / "golden.json", policy, result, twist)

  report = {
    "exported": datetime.datetime.now().isoformat(timespec="seconds"),
    "task": args.task,
    "checkpoint": "" if args.checkpoint is None else str(args.checkpoint),
    "trained": trained,
    "rpo_rl_mjlab_rev": _git_rev(sim2sim.MJLAB_ROOT),
    "pineapple_exploy_rev": _git_rev(ROOT),
    "exploy_evaluate": {
      "passed": True,
      "episodes": args.num_episodes,
      "max_episode_steps": args.max_episode_steps,
    },
    "sim2sim": {
      "twist": twist,
      "checked": trained,
      **summary,
    },
    "golden_steps": len(result.golden),
  }
  (out_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
  print(f"Wrote {out_dir}")


if __name__ == "__main__":
  main()
