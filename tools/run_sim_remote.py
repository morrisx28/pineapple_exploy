"""Run pineapple_mujoco's Pineapple V3 sim on the workstation for a remote controller.

The controller runs on the Raspberry Pi and reaches this sim over DDS (domain
1) on the shared network. pineapple_mujoco's config.py fixes the interface to
"lo"; this launcher overrides it before the sim imports the config, without
editing pineapple_mujoco.

    ~/anaconda3/envs/mujoco-learning/bin/python tools/run_sim_remote.py \\
      --interface wlp0s20f3

then on the Pi:

    ~/pineapple_exploy/controller/build/pineapple_exploy_controller --interface wlan0

If the two never see each other (multicast blocked on Wi-Fi), export
CYCLONEDDS_URI=file://$PWD/tools/cyclonedds_peers.xml on both machines after
filling in the peer addresses.
"""

import argparse
import os
import pathlib
import runpy
import sys

SIM_DIR = (
  pathlib.Path(
    os.environ.get("PINEAPPLE_MUJOCO", "/home/csl/pineapple/pineapple_mujoco")
  )
  / "simulate_python"
)


WHEEL_MOTORS = (3, 7)


def install_motor_pd() -> None:
  """Run the MIT PD law every physics step, as the Damiao motors do.

  pineapple_mujoco evaluates kp/kd only when a LowCmd arrives and holds that
  torque until the next one. Over a network, late or bunched messages then
  freeze the torque for tens of milliseconds. Here the DDS callback only stores
  the newest command and MuJoCo's control callback applies it at every step.
  """
  import mujoco
  import numpy as np
  import unitree_sdk2py_bridge as bridge  # pyright: ignore[reportMissingImports]

  latest: dict[str, np.ndarray] = {}

  def store(self, msg):
    n = self.num_motor
    latest["cmd"] = np.array(
      [[c.q, c.dq, c.kp, c.kd, c.tau] for c in msg.motor_cmd[:n]], dtype=np.float64
    )
    if "installed" not in latest:
      # Not before the model is compiled: the callback breaks compilation.
      latest["installed"] = np.ones(1)
      mujoco.set_mjcb_control(control)  # pyright: ignore[reportAttributeAccessIssue]

  def control(model, data):
    cmd = latest.get("cmd")
    if cmd is None:
      return
    n = len(cmd)
    q, dq = data.sensordata[:n], data.sensordata[n : 2 * n]
    data.ctrl[:n] = (
      cmd[:, 4] + cmd[:, 2] * (cmd[:, 0] - q) + cmd[:, 3] * (cmd[:, 1] - dq)
    )

  bridge.UnitreeSdk2Bridge.LowCmdHandler = store


def install_hang(config, height: float) -> None:
  """Hang the robot on pineapple_mujoco's elastic band, released by the policy.

  The band becomes a stiff spring to a point at `height` above the origin. It
  lets go the first time rt/lowcmd asks a wheel for a velocity, which only
  POLICY does: the robot is lowered in STAND and the policy takes over as it
  touches down, as on the real robot.
  """
  import unitree_sdk2py_bridge as bridge  # pyright: ignore[reportMissingImports]

  class HangingBand(bridge.ElasticBand):
    instance = None

    def __init__(self):
      super().__init__()
      self.stiffness = 5000.0
      self.damping = 500.0
      self.point = [0.0, 0.0, height]
      self.length = 0.0
      HangingBand.instance = self

  original = bridge.UnitreeSdk2Bridge.LowCmdHandler

  def handler(self, msg):
    band = HangingBand.instance
    if band is not None and band.enable:
      if any(abs(msg.motor_cmd[i].dq) > 1e-6 for i in WHEEL_MOTORS):
        band.enable = False
        # unitree_mujoco stops updating the band force but never clears it.
        self.mj_data.xfrc_applied[:] = 0.0
        print("hang released: the policy is driving the wheels", flush=True)
    original(self, msg)

  bridge.ElasticBand = HangingBand
  bridge.UnitreeSdk2Bridge.LowCmdHandler = handler
  config.ENABLE_ELASTIC_BAND = True


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run the pineapple_mujoco sim for a remote controller."
  )
  parser.add_argument("--interface", required=True, help="e.g. wlp0s20f3 or lo")
  parser.add_argument("--robot", default="pineapple_v3")
  parser.add_argument("--domain", type=int, default=1)
  parser.add_argument(
    "--hang",
    type=float,
    default=None,
    metavar="HEIGHT",
    help="hold base_link at this height (m), like a hanging rope, until the "
    "first nonzero wheel velocity command (the policy's first step)",
  )
  parser.add_argument(
    "--callback-pd",
    action="store_true",
    help="keep pineapple_mujoco's PD-on-message-arrival instead of per-step PD",
  )
  args = parser.parse_args()

  os.chdir(SIM_DIR)  # The scene path in config.py is relative to it.
  sys.path.insert(0, str(SIM_DIR))
  import config  # pyright: ignore[reportMissingImports]  # pineapple_mujoco's

  config.INTERFACE = args.interface
  config.DOMAIN_ID = args.domain
  config.ROBOT = args.robot
  config.ROBOT_SCENE = f"../pineapple_robots/{args.robot}/scene.xml"
  if not args.callback_pd:
    install_motor_pd()
  if args.hang is not None:
    install_hang(config, args.hang)
  print(
    f"pineapple_mujoco: {config.ROBOT_SCENE}, DDS domain {config.DOMAIN_ID} "
    f"on {config.INTERFACE}"
  )
  runpy.run_path(str(SIM_DIR / "unitree_mujoco.py"), run_name="__main__")


if __name__ == "__main__":
  main()
