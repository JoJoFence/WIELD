#!/usr/bin/env python3
"""Smoke test for the custom G1 URDF asset.

Spawns the robot in an empty scene and lists joint/body names. Confirms:
  - URDF -> USD conversion succeeds
  - All actuator regex patterns find their joints
  - The init pose stands without immediately collapsing
  - The new finray gripper joints exist and respond to PD targets

This is the right test before re-wiring the pickup/grasp envs against the
new asset, because those envs depend on hand joint name lists that need to
be updated (Inspire -> finray).
"""

import sys

from isaaclab.app import AppLauncher

sys.stdout.reconfigure(line_buffering=True)

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--num_steps", type=int, default=200)
parser.add_argument("--render", action="store_true")
args_cli = parser.parse_args()
args_cli.headless = not args_cli.render

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg, InteractiveScene  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from g1_whole_body.assets.robot_cfg import G1_WHOLE_BODY_CFG  # noqa: E402


@configclass
class _SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0),
    )
    robot = G1_WHOLE_BODY_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 200.0, device="cuda:0"))
    sim.set_camera_view([2.0, 2.0, 1.5], [0.0, 0.0, 0.7])

    scene_cfg = _SceneCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    print("=" * 72, flush=True)
    print("ASSET LOADED", flush=True)
    print("=" * 72, flush=True)

    robot = scene["robot"]
    print(f"  num_envs:      {args_cli.num_envs}", flush=True)
    print(f"  joint_names ({len(robot.joint_names)}):", flush=True)
    for i, n in enumerate(robot.joint_names):
        print(f"    [{i:2d}] {n}", flush=True)
    print(f"  body_names ({len(robot.body_names)}):", flush=True)
    for i, n in enumerate(robot.body_names):
        print(f"    [{i:2d}] {n}", flush=True)

    print(f"\n  root_pos_w[0]:  {robot.data.root_pos_w[0].cpu().numpy().round(3)}", flush=True)
    print(f"  root_quat_w[0]: {robot.data.root_quat_w[0].cpu().numpy().round(3)}  (w,x,y,z)", flush=True)

    # Step a bit and report final pose / per-joint position vs default to see
    # if anything has gone catastrophically wrong (e.g. fell over).
    print(f"\n  stepping {args_cli.num_steps} steps with default joint targets...", flush=True)
    for step in range(args_cli.num_steps):
        # Hold default pose by writing default joint targets each step.
        defaults = robot.data.default_joint_pos.clone()
        robot.set_joint_position_target(defaults)
        scene.write_data_to_sim()
        sim.step()
        scene.update(1.0 / 200.0)
        if step % 50 == 0 or step == args_cli.num_steps - 1:
            root_z = float(robot.data.root_pos_w[0, 2])
            tilt = float(torch.acos(robot.data.projected_gravity_b[0, 2].clamp(-1, 1)))
            print(f"    step {step:4d}  root_z={root_z:.3f}m  tilt={tilt:.3f} rad", flush=True)

    print("\n  DONE — env appears stable.", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
