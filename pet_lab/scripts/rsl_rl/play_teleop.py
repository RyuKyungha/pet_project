# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive keyboard (W/A/S/D) and fixed CLI (cmd_vx, cmd_wz) teleop tester for PetLab."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Test a trained RSL-RL PetLab policy with keyboard (W/A/S/D) or fixed CLI (cmd_vx, cmd_wz)."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate (default: 1).")
parser.add_argument("--task", type=str, default="Template-Pet-Lab-Direct-v0", help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--real-time", action="store_true", default=True, help="Run in real-time (default: True).")
parser.add_argument("--no-real-time", dest="real_time", action="store_false", help="Run as fast as possible.")

# Teleop / CLI velocity command arguments
parser.add_argument(
    "--cmd_vx",
    type=float,
    default=None,
    help="Fixed forward/backward velocity command in m/s (range: -0.06 ~ +0.07). Setting this enables fixed CLI mode.",
)
parser.add_argument(
    "--cmd_wz",
    type=float,
    default=None,
    help="Fixed yaw rate command in rad/s (range: -0.60 ~ +0.60). Setting this enables fixed CLI mode.",
)
parser.add_argument(
    "--vx_speed",
    type=float,
    default=0.05,
    help="Initial W/S speed magnitude in keyboard mode (m/s, default: 0.05).",
)
parser.add_argument(
    "--wz_speed",
    type=float,
    default=0.45,
    help="Initial A/D turn rate magnitude in keyboard mode (rad/s, default: 0.45).",
)
parser.add_argument(
    "--export",
    action="store_true",
    default=False,
    help="Also export policy.pt and policy.onnx to the run's exported/ directory.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch
import weakref

import carb
import omni.appwindow
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import pet_lab.tasks  # noqa: F401


class PetKeyboardTeleop:
    """Viewport keyboard listener for W/A/S/D (and Arrow keys) velocity teleop."""

    def __init__(
        self,
        vx_speed: float,
        wz_speed: float,
        vx_min: float,
        vx_max: float,
        wz_max: float,
        fixed_mode: bool,
        fixed_vx: float,
        fixed_wz: float,
    ):
        self.vx_speed = max(0.02, min(vx_max, abs(vx_speed)))
        self.wz_speed = max(0.20, min(wz_max, abs(wz_speed)))
        self.vx_min = vx_min
        self.vx_max = vx_max
        self.wz_max = wz_max
        self.fixed_mode = fixed_mode
        self.fixed_vx = max(vx_min, min(vx_max, fixed_vx))
        self.fixed_wz = max(-wz_max, min(wz_max, fixed_wz))

        self.pressed_keys: set[str] = set()
        self.reset_requested = False

        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

    def close(self):
        if self._keyboard_sub is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
            self._keyboard_sub = None

    def _on_keyboard_event(self, event, *args, **kwargs):
        key = event.input.name
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if key == "R":
                self.reset_requested = True
            elif key == "SPACE":
                self.pressed_keys.clear()
                if self.fixed_mode:
                    self.fixed_vx = 0.0
                    self.fixed_wz = 0.0
            elif key == "E" and not self.fixed_mode:
                self.vx_speed = min(self.vx_max, round(self.vx_speed + 0.01, 3))
                self.wz_speed = min(self.wz_max, round(self.wz_speed + 0.08, 3))
                print(f"\n[TELEOP] Speed UP   -> vx_step={self.vx_speed:.2f} m/s, wz_step={self.wz_speed:.2f} rad/s")
            elif key == "Q" and not self.fixed_mode:
                self.vx_speed = max(0.02, round(self.vx_speed - 0.01, 3))
                self.wz_speed = max(0.20, round(self.wz_speed - 0.08, 3))
                print(f"\n[TELEOP] Speed DOWN -> vx_step={self.vx_speed:.2f} m/s, wz_step={self.wz_speed:.2f} rad/s")
            else:
                self.pressed_keys.add(key)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self.pressed_keys.discard(key)
        return True

    def get_command(self) -> tuple[float, float]:
        if self.fixed_mode:
            return self.fixed_vx, self.fixed_wz

        vx = 0.0
        wz = 0.0
        if "W" in self.pressed_keys or "UP" in self.pressed_keys:
            vx += self.vx_speed
        if "S" in self.pressed_keys or "DOWN" in self.pressed_keys:
            vx -= min(self.vx_speed, abs(self.vx_min))
        if "A" in self.pressed_keys or "LEFT" in self.pressed_keys:
            wz += self.wz_speed
        if "D" in self.pressed_keys or "RIGHT" in self.pressed_keys:
            wz -= self.wz_speed

        vx = max(self.vx_min, min(self.vx_max, vx))
        wz = max(-self.wz_max, min(self.wz_max, wz))
        return vx, wz


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Run interactive teleop or fixed CLI command evaluation."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    # Prevent automatic 8-second episode timeouts while teleoperating
    env_cfg.episode_length_s = 3600.0
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint and os.path.exists(args_cli.checkpoint):
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    env_cfg.log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    if args_cli.export:
        policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
        normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
        export_dir = os.path.join(os.path.dirname(resume_path), "exported")
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")
        print(f"[INFO] Exported policy.pt and policy.onnx to: {export_dir}")

    unwrapped = env.unwrapped
    fixed_mode = (args_cli.cmd_vx is not None) or (args_cli.cmd_wz is not None)
    fixed_vx = 0.0 if args_cli.cmd_vx is None else args_cli.cmd_vx
    fixed_wz = 0.0 if args_cli.cmd_wz is None else args_cli.cmd_wz

    teleop = None
    if not args_cli.headless:
        teleop = PetKeyboardTeleop(
            vx_speed=args_cli.vx_speed,
            wz_speed=args_cli.wz_speed,
            vx_min=env_cfg.cmd_vx_min,
            vx_max=env_cfg.cmd_vx_max,
            wz_max=env_cfg.cmd_wz_max,
            fixed_mode=fixed_mode,
            fixed_vx=fixed_vx,
            fixed_wz=fixed_wz,
        )

    print("\n" + "=" * 68)
    if fixed_mode:
        print(f"[TELEOP] Fixed CLI Mode: cmd_vx={fixed_vx:+.3f} m/s, cmd_wz={fixed_wz:+.3f} rad/s")
        print("         (Viewport keys: SPACE=stop, R=reset)")
    else:
        print("[TELEOP] Interactive Keyboard Mode (focus Isaac Sim Viewport window):")
        print("         W / UP    : Forward   |  S / DOWN  : Backward")
        print("         A / LEFT  : Turn Left |  D / RIGHT : Turn Right")
        print("         W+A / W+D : Curve     |  Q / E     : Speed Down / Up")
        print("         SPACE     : Stop      |  R         : Reset Robot")
        print(f"         Current step speed: vx={args_cli.vx_speed:.2f} m/s, wz={args_cli.wz_speed:.2f} rad/s")
    print("=" * 68 + "\n")

    dt = unwrapped.step_dt
    init_vx, init_wz = teleop.get_command() if teleop is not None else (fixed_vx, fixed_wz)
    unwrapped.set_velocity_command(init_vx, init_wz)
    obs = env.get_observations()

    step_count = 0
    print_interval = max(1, int(round(0.5 / dt)))  # 0.5s 마다 상태 출력

    try:
        while simulation_app.is_running():
            start_time = time.time()

            with torch.no_grad():
                if teleop is not None and teleop.reset_requested:
                    teleop.reset_requested = False
                    env.reset()
                    vx, wz = teleop.get_command()
                    unwrapped.set_velocity_command(vx, wz)
                    obs = env.get_observations()
                    print("\n[TELEOP] Robot reset.")

                vx, wz = teleop.get_command() if teleop is not None else (fixed_vx, fixed_wz)
                unwrapped.set_velocity_command(vx, wz)

                # Sync latest command into the observation right before inference (0-step latency)
                if "policy" in obs:
                    obs["policy"][:, -2] = unwrapped.cmd_vx / env_cfg.cmd_vx_max
                    obs["policy"][:, -1] = unwrapped.cmd_wz / env_cfg.cmd_wz_max

                actions = policy(obs)
                obs, _, _, _ = env.step(actions)

            step_count += 1
            if step_count % print_interval == 0:
                act_vx = unwrapped.avg_vel_x_h[0].item()
                act_wz = unwrapped.avg_yaw_rate[0].item()
                h_z = unwrapped.robot.data.root_pos_w[0, 2].item()
                print(
                    f"\rcmd=(vx:{vx:+.3f}, wz:{wz:+.2f}) | "
                    f"actual=(vx:{act_vx:+.3f} m/s, wz:{act_wz:+.2f} rad/s) | "
                    f"height={h_z:.3f} m   ",
                    end="",
                    flush=True,
                )

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        print()
        if teleop is not None:
            teleop.close()
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
