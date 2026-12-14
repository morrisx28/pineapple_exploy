"""Run the RPO in pineapple_mujoco's DDS sim, for the exploy controller.

The controller (on the Raspberry Pi, or on this machine over ``lo``) reaches
this sim over unitree_sdk2 DDS (domain 1), as it reaches the hardware
interface on the robot:

    ~/anaconda3/envs/mujoco-learning/bin/python tools/run_sim_remote.py \\
      --interface wlp0s20f3 --hang 0.85 --release-after 6

then on the Pi:

    ~/rpo_exploy/controller/build/pineapple_exploy_controller --interface wlan0 \\
      --stale-ms 250 --no-terminal --command 0.3,0,0 --sequence stand:5,policy:15,damp:1

The scene is rpo_rl_mjlab's sim2sim scene (``$MJLAB``, default
/home/csl/test/rpo_rl_mjlab). pineapple_mujoco's bridge expects a different
sensor layout, so the launcher rebuilds the scene's sensors on load, without
editing either repository:

* Per motor, in actuator order: joint position, velocity and actuator torque,
  then ``imu_quat``, ``imu_gyro``, ``imu_acc`` and the ``frame_*`` sensors at
  the ``imu`` site, as in pineapple_mujoco's own scenes. That is what the
  bridge publishes as rt/lowstate.
* The MuJoCo options and contact overrides come from the harness config
  ``scripts/sim2sim/config/rpo_csl_amp.yaml``, i.e. training's.
* The robot starts in the scene's keyframe (the training default pose), not
  at the all-zero joint pose.

If the two machines never see each other (multicast blocked on Wi-Fi), export
CYCLONEDDS_URI=file://$PWD/tools/cyclonedds_peers.xml on both after filling in
the peer addresses.
"""

# mujoco 3.10 exposes its bindings from a compiled module pyright cannot see.
# pyright: reportAttributeAccessIssue=false

import argparse
import os
import pathlib
import re
import runpy
import sys
import time

SIM_DIR = (
  pathlib.Path(
    os.environ.get("PINEAPPLE_MUJOCO", "/home/csl/pineapple/pineapple_mujoco")
  )
  / "simulate_python"
)
MJLAB = pathlib.Path(os.environ.get("MJLAB", "/home/csl/test/rpo_rl_mjlab"))
RPO_SCENE = MJLAB / "src/mjlab/asset_zoo/robots/roboparty_rpo/xmls/sim2sim/scene.xml"
RPO_SIM_CONFIG = MJLAB / "scripts/sim2sim/config/rpo_csl_amp.yaml"


def install_rpo_scene(hang_height: float | None) -> None:
  """Load the RPO scene in the bridge's layout, with training's options."""
  import mujoco
  import numpy as np
  import yaml

  sim = yaml.safe_load(RPO_SIM_CONFIG.read_text())

  def from_xml_path(path: str) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(path))
    for sensor in list(spec.sensors):
      spec.delete(sensor)
    joints = [a.target for a in spec.actuators]
    for kind, suffix in (
      (mujoco.mjtSensor.mjSENS_JOINTPOS, "pos"),
      (mujoco.mjtSensor.mjSENS_JOINTVEL, "vel"),
      (mujoco.mjtSensor.mjSENS_JOINTACTFRC, "tau"),
    ):
      for joint in joints:
        spec.add_sensor(
          name=f"{joint}_{suffix}",
          type=kind,
          objtype=mujoco.mjtObj.mjOBJ_JOINT,
          objname=joint,
        )
    # The bridge publishes the IMU only if frame_pos exists, and reads the
    # frame sensors for its high state.
    for name, kind in (
      ("imu_quat", mujoco.mjtSensor.mjSENS_FRAMEQUAT),
      ("imu_gyro", mujoco.mjtSensor.mjSENS_GYRO),
      ("imu_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
      ("frame_pos", mujoco.mjtSensor.mjSENS_FRAMEPOS),
      ("frame_lin_vel", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
      ("frame_ang_vel", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
    ):
      spec.add_sensor(
        name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
      )
    model = spec.compile()

    options = sim["mujoco"]
    model.opt.integrator = getattr(
      mujoco.mjtIntegrator, f"mjINT_{options['integrator'].upper()}"
    )
    model.opt.iterations = options["iterations"]
    model.opt.ls_iterations = options["ls_iterations"]
    model.opt.ccd_iterations = options["ccd_iterations"]
    model.opt.impratio = options["impratio"]
    model.opt.cone = getattr(mujoco.mjtCone, f"mjCONE_{options['cone'].upper()}")
    for override in sim.get("contact_overrides") or []:
      pattern = re.compile(override["geom_names_expr"])
      for i in range(model.ngeom):
        if not pattern.match(model.geom(i).name):
          continue
        for key in ("condim", "priority", "contype", "conaffinity"):
          if key in override:
            getattr(model, f"geom_{key}")[i] = int(override[key])
        if "friction" in override:
          model.geom_friction[i] = np.asarray(override["friction"])

    # Start in the keyframe (MjData starts at qpos0), hung if asked.
    model.qpos0[:] = model.key_qpos[0]
    if hang_height is not None:
      # Just below the hang point: the band's direction is undefined (NaN) at
      # zero distance.
      model.qpos0[2] = hang_height - 0.005
    return model

  mujoco.MjModel.from_xml_path = staticmethod(from_xml_path)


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
      mujoco.set_mjcb_control(control)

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


def install_hang(config, height: float, release_after: float) -> None:
  """Hang the robot on pineapple_mujoco's elastic band, then let it go.

  The band becomes a stiff spring to a point at `height` above the origin. It
  lets go `release_after` seconds after the first rt/lowcmd with a nonzero kp,
  i.e. after STAND starts, so a run can stand while hung, then touch down.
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
  first_hold: list[float] = []

  def handler(self, msg):
    band = HangingBand.instance
    if band is not None and band.enable:
      if not first_hold and any(c.kp > 0.0 for c in msg.motor_cmd[: self.num_motor]):
        first_hold.append(time.monotonic())
        print(f"joints held; hang releases in {release_after:g} s", flush=True)
      if first_hold and time.monotonic() - first_hold[0] >= release_after:
        band.enable = False
        # unitree_mujoco stops updating the band force but never clears it.
        self.mj_data.xfrc_applied[:] = 0.0
        print("hang released", flush=True)
    original(self, msg)

  bridge.ElasticBand = HangingBand
  bridge.UnitreeSdk2Bridge.LowCmdHandler = handler
  config.ENABLE_ELASTIC_BAND = True


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run the RPO in pineapple_mujoco's DDS sim for the controller."
  )
  parser.add_argument("--interface", required=True, help="e.g. wlp0s20f3 or lo")
  parser.add_argument("--domain", type=int, default=1)
  parser.add_argument(
    "--hang",
    type=float,
    default=None,
    metavar="HEIGHT",
    help="hold base_link at this height (m), like a hanging rope; the standing "
    "base is at about 0.75 m",
  )
  parser.add_argument(
    "--release-after",
    type=float,
    default=6.0,
    metavar="S",
    help="with --hang: release S seconds after the joints are first held",
  )
  parser.add_argument(
    "--callback-pd",
    action="store_true",
    help="keep pineapple_mujoco's PD-on-message-arrival instead of per-step PD",
  )
  args = parser.parse_args()

  os.chdir(SIM_DIR)
  sys.path.insert(0, str(SIM_DIR))
  import config  # pyright: ignore[reportMissingImports]  # pineapple_mujoco's

  config.INTERFACE = args.interface
  config.DOMAIN_ID = args.domain
  config.ROBOT = "rpo"
  config.ROBOT_SCENE = str(RPO_SCENE)
  install_rpo_scene(args.hang)
  if not args.callback_pd:
    install_motor_pd()
  if args.hang is not None:
    install_hang(config, args.hang, args.release_after)
  print(
    f"pineapple_mujoco: {config.ROBOT_SCENE}, DDS domain {config.DOMAIN_ID} "
    f"on {config.INTERFACE}"
  )
  runpy.run_path(str(SIM_DIR / "unitree_mujoco.py"), run_name="__main__")


if __name__ == "__main__":
  main()
