# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform

from .pet_lab_env_cfg import PetLabEnvCfg


class PetLabEnv(DirectRLEnv):
    cfg: PetLabEnvCfg

    def __init__(
        self,
        cfg: PetLabEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode, **kwargs)

        # =========================================================
        # Controlled joints
        # =========================================================
        self._joint_ids, self._joint_names = self.robot.find_joints(
            self.cfg.controlled_joint_names,
            preserve_order=True,
        )

        if len(self._joint_ids) != self.cfg.action_space:
            raise RuntimeError(
                f"Expected {self.cfg.action_space} controlled joints, "
                f"but found {len(self._joint_ids)}: {self._joint_names}"
            )

        # =========================================================
        # Foot bodies (Articulation & ContactSensor 인덱스 각각 조회)
        # =========================================================
        self._foot_body_ids, self._foot_body_names = self.robot.find_bodies(
            self.cfg.foot_body_names,
            preserve_order=True,
        )
        self._foot_contact_ids, foot_contact_names = self.contact_sensor.find_bodies(
            self.cfg.foot_body_names,
            preserve_order=True,
        )

        if len(self._foot_body_ids) != len(self.cfg.foot_body_names):
            raise RuntimeError(
                f"Expected foot bodies {self.cfg.foot_body_names}, "
                f"but found {self._foot_body_names}"
            )
        if len(self._foot_contact_ids) != len(self.cfg.foot_body_names):
            raise RuntimeError(
                f"Expected foot contact sensors {self.cfg.foot_body_names}, "
                f"but found {foot_contact_names}"
            )

        # =========================================================
        # Real robot mass, inertia & friction randomization (startup)
        # =========================================================
        self._apply_real_mass_randomization()
        self._apply_friction_randomization()

        # =========================================================
        # Actions, servo delay buffer, EMA filter & domain randomization
        # =========================================================
        self._env_indices = torch.arange(
            self.num_envs,
            device=self.device,
        )

        self.actions = torch.zeros(
            self.num_envs,
            self.cfg.action_space,
            device=self.device,
        )

        self.previous_actions = torch.zeros_like(
            self.actions
        )

        self.filtered_actions = torch.zeros_like(
            self.actions
        )

        self.action_history = torch.zeros(
            self.num_envs,
            self.cfg.action_history_len,
            self.cfg.action_space,
            device=self.device,
        )

        self.action_delay_steps = torch.ones(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        self.servo_offsets = torch.zeros(
            self.num_envs,
            self.cfg.action_space,
            device=self.device,
        )

        self.imu_gyro_bias = torch.zeros(
            self.num_envs,
            3,
            device=self.device,
        )

        # 헤딩 기준 변위(Δx_h, Δyaw), 이동평균 속도 및 2축 명령(cmd_vx, cmd_wz) 버퍼
        self.prev_root_pos_xy = self.scene.env_origins[:, :2].clone()
        self.prev_heading_w = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self.target_yaw = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self.avg_vel_x_h = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self.avg_yaw_rate = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self.cmd_vx = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self.cmd_wz = torch.zeros(
            self.num_envs,
            device=self.device,
        )
        self._cmd_resample_steps = max(
            1,
            int(round(self.cfg.cmd_resample_interval_s / self.step_dt)),
        )
        self.manual_command_mode = False

        # =========================================================
        # Default joint positions
        # =========================================================
        self.default_joint_pos = (
            self.robot.data.default_joint_pos[
                :, self._joint_ids
            ].clone()
        )

        # =========================================================
        # Gait phase (속도 명령 cmd_vx에 연동된 동적 주파수)
        # =========================================================
        self.phase = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        # =========================================================
        # Gait reference signs (Otto-bot: hip=cos, ankle=sin)
        # =========================================================
        self.gait_hip_signs = torch.tensor(
            self.cfg.gait_hip_signs,
            dtype=torch.float32,
            device=self.device,
        )
        self.gait_ankle_signs = torch.tensor(
            self.cfg.gait_ankle_signs,
            dtype=torch.float32,
            device=self.device,
        )

    def _apply_real_mass_randomization(self) -> None:
        """USD 기본 질량(~8.08 kg)을 실물 총 무게(600~700 g)로 비례 스케일링."""
        all_env_ids_cpu = torch.arange(
            self.num_envs,
            dtype=torch.int,
            device="cpu",
        )
        default_masses = self.robot.data.default_mass.cpu().clone()
        default_inertias = self.robot.data.default_inertia.cpu().clone()

        target_total_mass = sample_uniform(
            self.cfg.target_total_mass_range[0],
            self.cfg.target_total_mass_range[1],
            (self.num_envs, 1),
            device="cpu",
        )
        link_noise = sample_uniform(
            self.cfg.link_mass_noise_range[0],
            self.cfg.link_mass_noise_range[1],
            default_masses.shape,
            device="cpu",
        )
        raw_masses = default_masses * link_noise
        scale_factors = target_total_mass / raw_masses.sum(dim=-1, keepdim=True)
        new_masses = raw_masses * scale_factors

        mass_ratios = new_masses / default_masses.clamp(min=1e-6)
        new_inertias = default_inertias * mass_ratios.unsqueeze(-1)

        self.robot.root_physx_view.set_masses(new_masses, all_env_ids_cpu)
        self.robot.root_physx_view.set_inertias(new_inertias, all_env_ids_cpu)

    def _apply_friction_randomization(self) -> None:
        """환경별 발/링크 마찰력 랜덤화 (실물 바닥 편차 대응)."""
        all_env_ids_cpu = torch.arange(
            self.num_envs,
            dtype=torch.int,
            device="cpu",
        )
        materials = self.robot.root_physx_view.get_material_properties()
        static_friction = sample_uniform(
            self.cfg.robot_friction_range[0],
            self.cfg.robot_friction_range[1],
            (self.num_envs, 1),
            device="cpu",
        )
        dyn_ratio = sample_uniform(
            0.85,
            1.0,
            (self.num_envs, 1),
            device="cpu",
        )
        materials[:, :, 0] = static_friction
        materials[:, :, 1] = static_friction * dyn_ratio
        materials[:, :, 2] = 0.0
        self.robot.root_physx_view.set_material_properties(
            materials,
            all_env_ids_cpu,
        )

    def set_velocity_command(self, vx: float, wz: float) -> None:
        """수동 테스트/텔레옵용 속도 명령 (cmd_vx, cmd_wz)을 직접 지정."""
        self.manual_command_mode = True
        vx_clamped = max(self.cfg.cmd_vx_min, min(self.cfg.cmd_vx_max, float(vx)))
        wz_clamped = max(-self.cfg.cmd_wz_max, min(self.cfg.cmd_wz_max, float(wz)))
        self.cmd_vx = torch.full_like(self.cmd_vx, vx_clamped)
        self.cmd_wz = torch.full_like(self.cmd_wz, wz_clamped)
        if hasattr(self, "robot") and self.robot.is_initialized:
            self.target_yaw = self.robot.data.heading_w.clone()

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        """정지 / 전진 / 후진 / 제자리 회전 / 복합 커브 5가지 모드로 (cmd_vx, cmd_wz) 샘플링."""
        if self.manual_command_mode:
            return
        n = len(env_ids)
        if n == 0:
            return
        u = torch.rand(n, device=self.device)
        p_stand = self.cfg.cmd_prob_stand
        p_fwd = p_stand + self.cfg.cmd_prob_forward
        p_bwd = p_fwd + self.cfg.cmd_prob_backward
        p_turn = p_bwd + self.cfg.cmd_prob_turn

        vx = torch.zeros(n, device=self.device)
        wz = torch.zeros(n, device=self.device)

        # 순수 전진
        m_fwd = (u >= p_stand) & (u < p_fwd)
        vx_fwd = sample_uniform(
            self.cfg.cmd_vx_min_speed,
            self.cfg.cmd_vx_max,
            (n,),
            device=self.device,
        )
        vx = torch.where(m_fwd, vx_fwd, vx)

        # 순수 후진
        m_bwd = (u >= p_fwd) & (u < p_bwd)
        vx_bwd = -sample_uniform(
            self.cfg.cmd_vx_min_speed,
            abs(self.cfg.cmd_vx_min),
            (n,),
            device=self.device,
        )
        vx = torch.where(m_bwd, vx_bwd, vx)

        # 제자리 좌/우 회전
        m_turn = (u >= p_bwd) & (u < p_turn)
        turn_sign = torch.where(
            torch.rand(n, device=self.device) < 0.5,
            torch.ones(n, device=self.device),
            -torch.ones(n, device=self.device),
        )
        wz_turn = turn_sign * sample_uniform(
            self.cfg.cmd_wz_min_speed,
            self.cfg.cmd_wz_max,
            (n,),
            device=self.device,
        )
        wz = torch.where(m_turn, wz_turn, wz)

        # 복합 커브 (전/후진 + 좌/우 회전)
        m_curve = u >= p_turn
        curve_vx_sign = torch.where(
            torch.rand(n, device=self.device) < 0.65,
            torch.ones(n, device=self.device),
            -torch.ones(n, device=self.device),
        )
        vx_curve = curve_vx_sign * sample_uniform(
            self.cfg.cmd_vx_min_speed,
            0.06,
            (n,),
            device=self.device,
        )
        curve_wz_sign = torch.where(
            torch.rand(n, device=self.device) < 0.5,
            torch.ones(n, device=self.device),
            -torch.ones(n, device=self.device),
        )
        wz_curve = curve_wz_sign * sample_uniform(
            self.cfg.cmd_wz_min_speed,
            0.50,
            (n,),
            device=self.device,
        )
        vx = torch.where(m_curve, vx_curve, vx)
        wz = torch.where(m_curve, wz_curve, wz)

        self.cmd_vx[env_ids] = vx
        self.cmd_wz[env_ids] = wz

    def _setup_scene(self):

        # =========================================================
        # Robot & Contact sensor
        # =========================================================
        self.robot = Articulation(
            self.cfg.robot_cfg
        )
        self.scene.articulations["robot"] = self.robot

        self.contact_sensor = ContactSensor(
            self.cfg.contact_sensor
        )
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        self.foot_collision_sensor = ContactSensor(
            self.cfg.foot_collision_sensor
        )
        self.scene.sensors["foot_collision_sensor"] = self.foot_collision_sensor

        # =========================================================
        # Ground (파란색 바닥 + 흰색 격자 무늬)
        # =========================================================
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                color=(0.15, 0.32, 0.60),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    restitution=0.0,
                ),
            ),
        )

        # =========================================================
        # Clone environments
        # =========================================================
        self.scene.clone_environments(
            copy_from_source=False
        )

        if self.device == "cpu":
            self.scene.filter_collisions(
                global_prim_paths=["/World/ground"]
            )

        # =========================================================
        # Lights (강한 DomeLight 반사로 인한 하얀 눈부심 방지)
        # =========================================================
        distant_light_cfg = sim_utils.DistantLightCfg(
            intensity=2500.0,
            color=(0.85, 0.85, 0.85),
        )
        distant_light_cfg.func(
            "/World/Light",
            distant_light_cfg,
        )

        dome_light_cfg = sim_utils.DomeLightCfg(
            intensity=300.0,
            color=(0.55, 0.60, 0.70),
        )
        dome_light_cfg.func(
            "/World/DomeLight",
            dome_light_cfg,
        )

    def _pre_physics_step(
        self,
        actions: torch.Tensor,
    ) -> None:

        # 물리 스텝 직전의 World XY 위치 및 헤딩 각도 기록
        self.prev_root_pos_xy[:] = self.robot.data.root_pos_w[:, :2]
        self.prev_heading_w[:] = self.robot.data.heading_w

        # Previous action 저장
        self.previous_actions[:] = self.actions

        # Policy action 제한
        self.actions = torch.clamp(
            actions,
            -1.0,
            1.0,
        )

        # Action history 갱신 (index 0 = 최신, index k = k 스텝 전)
        self.action_history = torch.roll(
            self.action_history,
            shifts=1,
            dims=1,
        )
        self.action_history[:, 0, :] = self.actions

        # RC 서보 명령 지연(20~40 ms) + 저역통과 필터 적용
        delayed_action = self.action_history[
            self._env_indices,
            self.action_delay_steps,
        ]
        self.filtered_actions = (
            self.cfg.action_ema_alpha * delayed_action
            + (1.0 - self.cfg.action_ema_alpha) * self.filtered_actions
        )

        # 에피소드 도중 주기적으로 (cmd_vx, cmd_wz) 재샘플링 (수동 명령 모드에서는 비활성)
        if not self.manual_command_mode:
            resample_mask = (
                (self.episode_length_buf > 0)
                & (self.episode_length_buf % self._cmd_resample_steps == 0)
            )
            resample_ids = resample_mask.nonzero(as_tuple=False).squeeze(-1)
            if len(resample_ids) > 0:
                self._sample_commands(resample_ids)
                # 명령 전환 순간 target_yaw를 현재 헤딩으로 동기화하여 급격한 오차 점프 방지
                self.target_yaw[resample_ids] = self.robot.data.heading_w[resample_ids]

        # 가상 목표 헤딩 적분 (cmd_wz=0이면 직진 유지, cmd_wz!=0이면 목표 각속도로 회전)
        next_target_yaw = self.target_yaw + self.cmd_wz * self.step_dt
        self.target_yaw[:] = torch.atan2(
            torch.sin(next_target_yaw),
            torch.cos(next_target_yaw),
        )

        # 2축 명령 크기에 연동된 Gait phase update (정지 시 phase 정지)
        is_moving = (
            (torch.abs(self.cmd_vx) > 0.005)
            | (torch.abs(self.cmd_wz) > 0.05)
        ).float()
        cmd_activity = torch.clamp(
            torch.maximum(
                torch.abs(self.cmd_vx) / self.cfg.cmd_vx_max,
                torch.abs(self.cmd_wz) / self.cfg.cmd_wz_max,
            ),
            min=0.0,
            max=1.0,
        )
        gait_freq = (
            self.cfg.gait_freq_min
            + (self.cfg.gait_freq_max - self.cfg.gait_freq_min) * cmd_activity
        )
        self.phase = torch.remainder(
            self.phase + is_moving * gait_freq * self.step_dt,
            1.0,
        )

    def _apply_action(self) -> None:

        # =========================================================
        # Joint position target
        #
        # q_target =
        # q_default + servo_offset + action_scale * filtered_action
        # =========================================================
        joint_pos_target = (
            self.default_joint_pos
            + self.servo_offsets
            + self.cfg.action_scale
            * self.filtered_actions
        )

        self.robot.set_joint_position_target(
            joint_pos_target,
            joint_ids=self._joint_ids,
        )

    def _get_foot_contacts(self) -> torch.Tensor:
        """양발(foot_1_1, foot_2_1)의 지면 접촉 여부를 float(0.0/1.0) 텐서로 반환."""
        net_forces = self.contact_sensor.data.net_forces_w_history[
            :, :, self._foot_contact_ids, :
        ]
        max_contact_force = torch.max(
            torch.norm(net_forces, dim=-1),
            dim=1,
        )[0]
        return (
            max_contact_force > self.cfg.foot_contact_force_threshold
        ).float()

    def _get_observations(self) -> dict:

        joint_pos = (
            self.robot.data.joint_pos[
                :, self._joint_ids
            ]
        )

        joint_vel = (
            self.robot.data.joint_vel[
                :, self._joint_ids
            ]
        )

        joint_pos_rel = (
            joint_pos
            - self.default_joint_pos
        )

        # =========================================================
        # Gait phase observation
        # =========================================================
        phase_angle = (
            2.0
            * torch.pi
            * self.phase
        )

        phase_sin = torch.sin(
            phase_angle
        ).unsqueeze(-1)

        phase_cos = torch.cos(
            phase_angle
        ).unsqueeze(-1)

        # =========================================================
        # Heading error (목표 target_yaw 대비, Critic 전용)
        # =========================================================
        heading_w = self.robot.data.heading_w
        heading_err = torch.atan2(
            torch.sin(heading_w - self.target_yaw),
            torch.cos(heading_w - self.target_yaw),
        )
        heading_err_sin = torch.sin(heading_err).unsqueeze(-1)
        heading_err_cos = torch.cos(heading_err).unsqueeze(-1)

        foot_contacts = self._get_foot_contacts()
        action_history_flat = self.action_history.reshape(self.num_envs, -1)
        cmd_vx_obs = (self.cmd_vx / self.cfg.cmd_vx_max).unsqueeze(-1)
        cmd_wz_obs = (self.cmd_wz / self.cfg.cmd_wz_max).unsqueeze(-1)

        # =========================================================
        # MPU6050 noisy IMU observations (Actor 전용)
        # =========================================================
        imu_ang_vel_b = (
            self.robot.data.root_ang_vel_b
            + self.imu_gyro_bias
            + torch.randn_like(self.robot.data.root_ang_vel_b)
            * self.cfg.imu_ang_vel_noise_std
        )

        imu_gravity_b = (
            self.robot.data.projected_gravity_b
            + torch.randn_like(self.robot.data.projected_gravity_b)
            * self.cfg.imu_gravity_noise_std
        )
        imu_gravity_b = imu_gravity_b / (
            torch.norm(imu_gravity_b, dim=-1, keepdim=True) + 1e-6
        )

        # =========================================================
        # Actor Observation ("policy", 실물 배포용 - 총 22차원)
        #
        # imu_ang_vel_b        3  (MPU6050 자이로)
        # imu_gravity_b        3  (MPU6050 자세 추정)
        # action_history      12  (최근 3스텝 명령 각도)
        # phase_sin            1
        # phase_cos            1
        # cmd_vx_norm          1  (전/후진 속도 명령, -0.86 ~ +1.0)
        # cmd_wz_norm          1  (좌/우 회전 명령, -1.0 ~ +1.0)
        # =========================================================
        actor_obs = torch.cat(
            (
                imu_ang_vel_b,
                imu_gravity_b,
                action_history_flat,
                phase_sin,
                phase_cos,
                cmd_vx_obs,
                cmd_wz_obs,
            ),
            dim=-1,
        )

        # =========================================================
        # Critic Observation ("critic", 학습 전용 특권 정보 - 총 43차원)
        #
        # root_lin_vel_b       3
        # root_ang_vel_b       3
        # projected_gravity_b  3
        # joint_pos_rel        4
        # joint_vel            4
        # action_history      12
        # phase_sin, cos       2
        # heading_err sin/cos  2
        # avg_vel_x_h          1
        # avg_yaw_rate         1
        # foot_contacts        2
        # servo_offsets        4
        # cmd_vx_norm, wz_norm 2
        # =========================================================
        critic_obs = torch.cat(
            (
                self.robot.data.root_lin_vel_b,
                self.robot.data.root_ang_vel_b,
                self.robot.data.projected_gravity_b,

                joint_pos_rel,
                joint_vel,

                action_history_flat,

                phase_sin,
                phase_cos,

                heading_err_sin,
                heading_err_cos,
                self.avg_vel_x_h.unsqueeze(-1),
                self.avg_yaw_rate.unsqueeze(-1),

                foot_contacts,
                self.servo_offsets,
                cmd_vx_obs,
                cmd_wz_obs,
            ),
            dim=-1,
        )

        return {
            "policy": actor_obs,
            "critic": critic_obs,
        }

    def _get_rewards(
        self,
    ) -> torch.Tensor:

        # =========================================================
        # Body-frame velocity (로봇 정면 +X 기준)
        # =========================================================
        root_lin_vel_b = (
            self.robot.data.root_lin_vel_b
        )

        root_ang_vel_b = (
            self.robot.data.root_ang_vel_b
        )

        root_lin_vel_w = (
            self.robot.data.root_lin_vel_w
        )

        root_pos_w = (
            self.robot.data.root_pos_w
        )

        heading_w = (
            self.robot.data.heading_w
        )

        # 로봇 헤딩 프레임 기준 순변위(Δx_h) 및 각변위(Δyaw) 계산
        delta_pos_xy = root_pos_w[:, :2] - self.prev_root_pos_xy
        delta_yaw = torch.atan2(
            torch.sin(heading_w - self.prev_heading_w),
            torch.cos(heading_w - self.prev_heading_w),
        )
        mid_yaw = self.prev_heading_w + 0.5 * delta_yaw
        delta_x_h = (
            delta_pos_xy[:, 0] * torch.cos(mid_yaw)
            + delta_pos_xy[:, 1] * torch.sin(mid_yaw)
        )

        step_vx_h = delta_x_h / self.step_dt
        step_wz = delta_yaw / self.step_dt
        alpha = self.cfg.avg_vel_ema_alpha
        self.avg_vel_x_h = (
            alpha * step_vx_h
            + (1.0 - alpha) * self.avg_vel_x_h
        )
        self.avg_yaw_rate = (
            alpha * step_wz
            + (1.0 - alpha) * self.avg_yaw_rate
        )

        heading_err = torch.atan2(
            torch.sin(heading_w - self.target_yaw),
            torch.cos(heading_w - self.target_yaw),
        )

        projected_gravity_b = (
            self.robot.data.projected_gravity_b
        )

        joint_pos = (
            self.robot.data.joint_pos[
                :, self._joint_ids
            ]
        )

        joint_vel = (
            self.robot.data.joint_vel[
                :, self._joint_ids
            ]
        )

        foot_contacts = self._get_foot_contacts()
        foot_lin_vel_xy = self.robot.data.body_lin_vel_w[
            :, self._foot_body_ids, :2
        ]
        foot_ang_vel_z = self.robot.data.body_ang_vel_w[
            :, self._foot_body_ids, 2
        ]
        foot_quat_w = self.robot.data.body_quat_w[
            :, self._foot_body_ids, :
        ]
        foot_first_contact = self.contact_sensor.compute_first_contact(
            self.step_dt
        )[:, self._foot_contact_ids].float()
        foot_last_air_time = self.contact_sensor.data.last_air_time[
            :, self._foot_contact_ids
        ]

        # 양발 간 직접 접촉/간섭 감지 (force_matrix_w_history shape: (N, T, B, M, 3))
        inter_foot_forces = self.foot_collision_sensor.data.force_matrix_w_history
        max_inter_foot_force = torch.norm(
            inter_foot_forces,
            dim=-1,
        ).amax(dim=(1, 2, 3))
        foot_self_collision = (
            max_inter_foot_force > self.cfg.foot_self_collision_force_threshold
        ).float()

        (
            total_reward,
            rew_alive,
            rew_lin_disp,
            rew_ang_disp,
            rew_lin_vel_ema,
            rew_ang_vel_ema,
            rew_lin_overspeed,
            rew_ang_overspeed,
            rew_pure_turn_drift,
            rew_stand_still,
            rew_lin_vel_y,
            rew_ang_vel_z,
            rew_heading,
            rew_feet_slide,
            rew_flat_foot,
            rew_feet_air_time,
            rew_foot_self_collision,
            rew_gait,
            rew_tiptoe,
            rew_upright,
            rew_height,
            rew_joint_vel,
            rew_action_rate,
            rew_termination,
            foot_slide_speed,
            stance_foot_tilt_deg,
        ) = compute_rewards(

            # -----------------------------------------------------
            # Reward scales
            # -----------------------------------------------------
            self.cfg.rew_scale_alive,

            self.cfg.rew_scale_lin_displacement,
            self.cfg.rew_scale_ang_displacement,
            self.cfg.rew_scale_lin_vel_ema,
            self.cfg.lin_vel_ema_sigma,
            self.cfg.rew_scale_ang_vel_ema,
            self.cfg.ang_vel_ema_sigma,
            self.cfg.rew_scale_lin_overspeed,
            self.cfg.rew_scale_ang_overspeed,
            self.cfg.rew_scale_pure_turn_drift,
            self.cfg.rew_scale_stand_still,
            self.cfg.rew_scale_stand_vel_penalty,
            self.cfg.rew_scale_stand_wz_penalty,
            self.cfg.rew_scale_stand_joint_vel,
            self.cfg.cmd_vx_max,
            self.cfg.cmd_wz_max,
            self.cfg.rew_scale_lin_vel_y,
            self.cfg.rew_scale_ang_vel_z,
            self.cfg.rew_scale_heading,

            self.cfg.rew_scale_feet_slide,
            self.cfg.feet_slide_ang_vel_weight,
            self.cfg.rew_scale_flat_foot,
            self.cfg.rew_scale_feet_air_time,
            self.cfg.feet_air_time_threshold,
            self.cfg.feet_air_time_max,
            self.cfg.feet_air_time_min_forward_vel,
            self.cfg.feet_air_time_full_forward_vel,
            self.cfg.rew_scale_foot_self_collision,

            self.cfg.rew_scale_gait,
            self.cfg.rew_scale_tiptoe,

            self.cfg.rew_scale_upright,
            self.cfg.rew_scale_height,

            self.cfg.rew_scale_joint_vel,
            self.cfg.rew_scale_action_rate,

            self.cfg.rew_scale_terminated,

            # -----------------------------------------------------
            # Gait (Otto-bot 90 deg phase shift)
            # -----------------------------------------------------
            self.cfg.gait_hip_amplitude,
            self.cfg.gait_ankle_amplitude,
            self.cfg.gait_reward_sigma,
            self.cfg.gait_base_gate,

            self.cfg.gait_reward_min_forward_vel,
            self.cfg.gait_reward_full_forward_vel,

            self.gait_hip_signs,
            self.gait_ankle_signs,

            # -----------------------------------------------------
            # Height
            # -----------------------------------------------------
            self.cfg.target_base_height,

            # -----------------------------------------------------
            # Robot state & 2-axis command
            # -----------------------------------------------------
            self.cmd_vx,
            self.cmd_wz,
            delta_x_h,
            delta_yaw,
            self.avg_vel_x_h,
            self.avg_yaw_rate,
            root_lin_vel_b[:, 1],
            root_ang_vel_b[:, 2],
            heading_err,

            root_pos_w[:, 2],

            projected_gravity_b,

            joint_pos,
            joint_vel,

            # -----------------------------------------------------
            # Foot contact state
            # -----------------------------------------------------
            foot_contacts,
            foot_lin_vel_xy,
            foot_ang_vel_z,
            foot_quat_w,
            foot_first_contact,
            foot_last_air_time,
            foot_self_collision,

            # -----------------------------------------------------
            # Actions
            # -----------------------------------------------------
            self.actions,
            self.previous_actions,

            # -----------------------------------------------------
            # Phase
            # -----------------------------------------------------
            self.phase,

            # -----------------------------------------------------
            # Termination
            # -----------------------------------------------------
            self.reset_terminated,
        )

        # =========================================================
        # TensorBoard logging (모드별 추종 성능 포함)
        # =========================================================
        stand_mask_f = (
            (torch.abs(self.cmd_vx) <= 0.005)
            & (torch.abs(self.cmd_wz) <= 0.05)
        ).float()
        fwd_mask_f = (self.cmd_vx > 0.005).float()
        bwd_mask_f = (self.cmd_vx < -0.005).float()
        turn_mask_f = (torch.abs(self.cmd_wz) > 0.05).float()

        stand_still_vel = (
            torch.abs(self.avg_vel_x_h) * stand_mask_f
        ).sum() / torch.clamp(stand_mask_f.sum(), min=1.0)
        fwd_track_err = (
            torch.abs(self.avg_vel_x_h - self.cmd_vx) * fwd_mask_f
        ).sum() / torch.clamp(fwd_mask_f.sum(), min=1.0)
        bwd_track_err = (
            torch.abs(self.avg_vel_x_h - self.cmd_vx) * bwd_mask_f
        ).sum() / torch.clamp(bwd_mask_f.sum(), min=1.0)
        turn_track_err = (
            torch.abs(self.avg_yaw_rate - self.cmd_wz) * turn_mask_f
        ).sum() / torch.clamp(turn_mask_f.sum(), min=1.0)

        self.extras["log"] = {
            "Metrics/cmd_vx_tracking_err":
                torch.abs(self.avg_vel_x_h - self.cmd_vx).mean(),

            "Metrics/cmd_wz_tracking_err":
                torch.abs(self.avg_yaw_rate - self.cmd_wz).mean(),

            "Metrics/fwd_tracking_err":
                fwd_track_err,

            "Metrics/bwd_tracking_err":
                bwd_track_err,

            "Metrics/turn_tracking_err":
                turn_track_err,

            "Metrics/stand_still_vel":
                stand_still_vel,

            "Metrics/abs_heading_err_deg":
                torch.abs(heading_err).mean() * (180.0 / math.pi),

            "Metrics/base_height":
                root_pos_w[:, 2].mean(),

            "Metrics/feet_in_contact":
                foot_contacts.sum(dim=-1).mean(),

            "Metrics/foot_slide_speed":
                foot_slide_speed.mean(),

            "Metrics/stance_foot_tilt_deg":
                stance_foot_tilt_deg.mean(),

            "Metrics/foot_self_collision_rate":
                foot_self_collision.mean(),

            "Metrics/termination_rate":
                self.reset_terminated.float().mean(),

            "Rewards/lin_disp":
                rew_lin_disp.mean(),

            "Rewards/ang_disp":
                rew_ang_disp.mean(),

            "Rewards/lin_vel_ema":
                rew_lin_vel_ema.mean(),

            "Rewards/ang_vel_ema":
                rew_ang_vel_ema.mean(),

            "Rewards/lin_overspeed":
                rew_lin_overspeed.mean(),

            "Rewards/ang_overspeed":
                rew_ang_overspeed.mean(),

            "Rewards/pure_turn_drift":
                rew_pure_turn_drift.mean(),

            "Rewards/stand_still":
                rew_stand_still.mean(),

            "Rewards/lin_vel_y":
                rew_lin_vel_y.mean(),

            "Rewards/ang_vel_z":
                rew_ang_vel_z.mean(),

            "Rewards/heading":
                rew_heading.mean(),

            "Rewards/feet_slide":
                rew_feet_slide.mean(),

            "Rewards/flat_foot":
                rew_flat_foot.mean(),

            "Rewards/feet_air_time":
                rew_feet_air_time.mean(),

            "Rewards/foot_self_collision":
                rew_foot_self_collision.mean(),

            "Rewards/gait":
                rew_gait.mean(),

            "Rewards/tiptoe":
                rew_tiptoe.mean(),

            "Rewards/upright":
                rew_upright.mean(),

            "Rewards/height":
                rew_height.mean(),

            "Rewards/joint_vel":
                rew_joint_vel.mean(),

            "Rewards/action_rate":
                rew_action_rate.mean(),

            "Rewards/termination":
                rew_termination.mean(),
        }

        return total_reward

    def _get_dones(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        root_pos_w = (
            self.robot.data.root_pos_w
        )

        projected_gravity_b = (
            self.robot.data.projected_gravity_b
        )

        # =========================================================
        # Timeout
        # =========================================================
        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )

        # =========================================================
        # Base too low
        # =========================================================
        low_height = (
            root_pos_w[:, 2]
            < self.cfg.min_base_height
        )

        # =========================================================
        # Excessive body tilt
        # =========================================================
        bad_tilt = (
            projected_gravity_b[:, 2]
            > self.cfg.max_body_tilt_gravity_z
        )

        terminated = (
            low_height
            | bad_tilt
        )

        return (
            terminated,
            time_out,
        )

    def _reset_idx(
        self,
        env_ids: Sequence[int] | None,
    ):

        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)

        # =========================================================
        # Joint state reset
        # =========================================================
        joint_pos = (
            self.robot.data.default_joint_pos[
                env_ids
            ].clone()
        )

        joint_vel = (
            self.robot.data.default_joint_vel[
                env_ids
            ].clone()
        )

        # Small initial perturbation
        noise = sample_uniform(
            self.cfg.initial_joint_pos_range[0],
            self.cfg.initial_joint_pos_range[1],
            (
                len(env_ids),
                len(self._joint_ids),
            ),
            self.device,
        )

        joint_pos[
            :, self._joint_ids
        ] += noise

        # =========================================================
        # Root state reset
        # =========================================================
        default_root_state = (
            self.robot.data.default_root_state[
                env_ids
            ].clone()
        )

        default_root_state[:, :3] += (
            self.scene.env_origins[
                env_ids
            ]
        )

        default_root_state[:, 2] = (
            self.cfg.base_init_height
        )

        # =========================================================
        # Actions, delay & sensor randomization reset
        # =========================================================
        self.actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0
        self.filtered_actions[env_ids] = 0.0
        self.action_history[env_ids] = 0.0

        min_delay = self.cfg.action_delay_range[0]
        max_delay = min(
            self.cfg.action_delay_range[1],
            self.cfg.action_history_len - 1,
        )
        self.action_delay_steps[env_ids] = torch.randint(
            min_delay,
            max_delay + 1,
            (len(env_ids),),
            device=self.device,
        )

        self.servo_offsets[env_ids] = sample_uniform(
            self.cfg.servo_offset_range[0],
            self.cfg.servo_offset_range[1],
            (len(env_ids), self.cfg.action_space),
            self.device,
        )

        self.imu_gyro_bias[env_ids] = sample_uniform(
            self.cfg.imu_gyro_bias_range[0],
            self.cfg.imu_gyro_bias_range[1],
            (len(env_ids), 3),
            self.device,
        )

        self.prev_root_pos_xy[env_ids] = default_root_state[:, :2]
        self.prev_heading_w[env_ids] = 0.0
        self.target_yaw[env_ids] = 0.0
        self.avg_vel_x_h[env_ids] = 0.0
        self.avg_yaw_rate[env_ids] = 0.0
        self._sample_commands(env_ids)

        # =========================================================
        # Phase reset
        # =========================================================
        if self.cfg.randomize_initial_phase:

            self.phase[env_ids] = torch.rand(
                len(env_ids),
                device=self.device,
            )

        else:

            self.phase[env_ids] = 0.0

        # =========================================================
        # Write to simulator
        # =========================================================
        self.robot.write_root_pose_to_sim(
            default_root_state[:, :7],
            env_ids,
        )

        self.robot.write_root_velocity_to_sim(
            default_root_state[:, 7:],
            env_ids,
        )

        self.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            None,
            env_ids,
        )


@torch.jit.script
def compute_rewards(
    rew_scale_alive: float,

    rew_scale_lin_displacement: float,
    rew_scale_ang_displacement: float,
    rew_scale_lin_vel_ema: float,
    lin_vel_ema_sigma: float,
    rew_scale_ang_vel_ema: float,
    ang_vel_ema_sigma: float,
    rew_scale_lin_overspeed: float,
    rew_scale_ang_overspeed: float,
    rew_scale_pure_turn_drift: float,
    rew_scale_stand_still: float,
    rew_scale_stand_vel_penalty: float,
    rew_scale_stand_wz_penalty: float,
    rew_scale_stand_joint_vel: float,
    cmd_vx_max: float,
    cmd_wz_max: float,
    rew_scale_lin_vel_y: float,
    rew_scale_ang_vel_z: float,
    rew_scale_heading: float,

    rew_scale_feet_slide: float,
    feet_slide_ang_vel_weight: float,
    rew_scale_flat_foot: float,
    rew_scale_feet_air_time: float,
    feet_air_time_threshold: float,
    feet_air_time_max: float,
    feet_air_time_min_forward_vel: float,
    feet_air_time_full_forward_vel: float,
    rew_scale_foot_self_collision: float,

    rew_scale_gait: float,
    rew_scale_tiptoe: float,

    rew_scale_upright: float,
    rew_scale_height: float,

    rew_scale_joint_vel: float,
    rew_scale_action_rate: float,

    rew_scale_terminated: float,

    gait_hip_amplitude: float,
    gait_ankle_amplitude: float,
    gait_reward_sigma: float,
    gait_base_gate: float,

    gait_reward_min_forward_vel: float,
    gait_reward_full_forward_vel: float,

    gait_hip_signs: torch.Tensor,
    gait_ankle_signs: torch.Tensor,

    target_base_height: float,

    cmd_vx: torch.Tensor,
    cmd_wz: torch.Tensor,
    delta_x_h: torch.Tensor,
    delta_yaw: torch.Tensor,
    avg_vel_x_h: torch.Tensor,
    avg_yaw_rate: torch.Tensor,
    lateral_vel_body: torch.Tensor,
    yaw_rate_body: torch.Tensor,
    heading_err: torch.Tensor,
    base_height: torch.Tensor,

    projected_gravity_b: torch.Tensor,

    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,

    foot_contacts: torch.Tensor,
    foot_lin_vel_xy: torch.Tensor,
    foot_ang_vel_z: torch.Tensor,
    foot_quat_w: torch.Tensor,
    foot_first_contact: torch.Tensor,
    foot_last_air_time: torch.Tensor,
    foot_self_collision: torch.Tensor,

    actions: torch.Tensor,
    previous_actions: torch.Tensor,

    phase: torch.Tensor,

    reset_terminated: torch.Tensor,
):
    has_vx_cmd = (torch.abs(cmd_vx) > 0.005).float()
    has_wz_cmd = (torch.abs(cmd_wz) > 0.05).float()
    is_moving_cmd = torch.clamp(has_vx_cmd + has_wz_cmd, max=1.0)
    is_stand_cmd = 1.0 - is_moving_cmd
    pure_turn_mask = (1.0 - has_vx_cmd) * has_wz_cmd

    vx_dir = torch.sign(cmd_vx)
    wz_dir = torch.sign(cmd_wz)
    lin_speed_ratio = torch.clamp(torch.abs(cmd_vx) / cmd_vx_max, min=0.0, max=1.0)
    cmd_activity = torch.clamp(
        torch.maximum(lin_speed_ratio, torch.abs(cmd_wz) / cmd_wz_max),
        min=0.0,
        max=1.0,
    )

    # ============================================================
    # 1. Alive reward
    # ============================================================

    rew_alive = (
        rew_scale_alive
        * (1.0 - reset_terminated.float())
    )

    # ============================================================
    # 2. Unified 2-axis velocity tracking (전진 / 후진 / 회전 / 정지)
    # ============================================================
    # (a) 명령 방향 선형 변위 (전진: +Δx_h, 후진: -Δx_h -> 양쪽 모두 흔들기 망원합=0)
    signed_dx = vx_dir * torch.clamp(delta_x_h, min=-0.02, max=0.02)
    rew_lin_disp = rew_scale_lin_displacement * signed_dx * has_vx_cmd

    # (b) 명령 방향 각변위 (좌회전: +Δyaw, 우회전: -Δyaw -> 요동 망원합=0)
    signed_dyaw = wz_dir * torch.clamp(delta_yaw, min=-0.15, max=0.15)
    rew_ang_disp = rew_scale_ang_displacement * signed_dyaw * has_wz_cmd

    # (c) 이동평균 선속도 추종 보너스 (0 m/s 기준값 차감)
    lin_sig_sq = lin_vel_ema_sigma * lin_vel_ema_sigma
    raw_lin_ema = torch.exp(-torch.square(avg_vel_x_h - cmd_vx) / lin_sig_sq)
    zero_lin_ema = torch.exp(-torch.square(cmd_vx) / lin_sig_sq)
    lin_ema_norm = torch.clamp(
        (raw_lin_ema - zero_lin_ema) / torch.clamp(1.0 - zero_lin_ema, min=1e-4),
        min=0.0,
    )
    lin_dir_vel = vx_dir * avg_vel_x_h
    lin_gate = torch.clamp(lin_dir_vel / 0.01, min=0.0, max=1.0)
    rew_lin_vel_ema = rew_scale_lin_vel_ema * lin_ema_norm * lin_gate * has_vx_cmd

    # (d) 이동평균 각속도 추종 보너스 (0 rad/s 기준값 차감)
    ang_sig_sq = ang_vel_ema_sigma * ang_vel_ema_sigma
    raw_ang_ema = torch.exp(-torch.square(avg_yaw_rate - cmd_wz) / ang_sig_sq)
    zero_ang_ema = torch.exp(-torch.square(cmd_wz) / ang_sig_sq)
    ang_ema_norm = torch.clamp(
        (raw_ang_ema - zero_ang_ema) / torch.clamp(1.0 - zero_ang_ema, min=1e-4),
        min=0.0,
    )
    ang_dir_vel = wz_dir * avg_yaw_rate
    ang_gate = torch.clamp(ang_dir_vel / 0.08, min=0.0, max=1.0)
    rew_ang_vel_ema = rew_scale_ang_vel_ema * ang_ema_norm * ang_gate * has_wz_cmd

    # (e) 과속 억제 페널티 (선속도 & 각속도)
    lin_overspeed = torch.clamp(lin_dir_vel - torch.abs(cmd_vx), min=0.0)
    rew_lin_overspeed = rew_scale_lin_overspeed * lin_overspeed * has_vx_cmd

    ang_overspeed = torch.clamp(ang_dir_vel - torch.abs(cmd_wz), min=0.0)
    rew_ang_overspeed = rew_scale_ang_overspeed * ang_overspeed * has_wz_cmd

    # (f) 제자리 회전 중 원치 않는 전/후진 드리프트 억제
    rew_pure_turn_drift = (
        rew_scale_pure_turn_drift
        * torch.abs(avg_vel_x_h)
        * pure_turn_mask
    )

    # (g) 정지 명령(cmd_vx=0, cmd_wz=0) 시 양발 수평 중립 정지 보상
    stand_vel_match = torch.exp(
        -(torch.square(avg_vel_x_h) + torch.square(lateral_vel_body)) / (0.02 * 0.02)
        - torch.square(avg_yaw_rate) / (0.15 * 0.15)
    )
    stand_pose_match = torch.exp(
        -torch.sum(torch.square(joint_pos), dim=-1) / (0.20 * 0.20)
    )
    stand_motion_pen = (
        rew_scale_stand_vel_penalty * torch.abs(avg_vel_x_h)
        + rew_scale_stand_wz_penalty * torch.abs(avg_yaw_rate)
        + rew_scale_stand_joint_vel * torch.sum(torch.square(joint_vel), dim=-1)
    )
    rew_stand_still = is_stand_cmd * (
        rew_scale_stand_still * stand_vel_match * stand_pose_match
        + stand_motion_pen
    )

    # ============================================================
    # 3. Straightness & target_yaw alignment penalties
    # ============================================================

    rew_lin_vel_y = (
        rew_scale_lin_vel_y
        * torch.square(
            lateral_vel_body
        )
    )

    # 목표 각속도(cmd_wz) 대비 불필요한 회전 요동만 페널티
    rew_ang_vel_z = (
        rew_scale_ang_vel_z
        * torch.square(
            yaw_rate_body - cmd_wz
        )
    )

    # 적분된 목표 헤딩(target_yaw) 정렬 유지
    rew_heading = (
        rew_scale_heading
        * (1.0 - torch.cos(heading_err))
    )

    # ============================================================
    # 3b. Foot slide penalty (접촉 중인 발의 쓸어내기/비틀림 억제)
    # ============================================================

    foot_lin_speed_xy = torch.norm(foot_lin_vel_xy, dim=-1)
    foot_twist_speed = feet_slide_ang_vel_weight * torch.abs(foot_ang_vel_z)
    foot_slide_speed = torch.sum(
        (foot_lin_speed_xy + foot_twist_speed) * foot_contacts,
        dim=-1,
    )
    rew_feet_slide = rew_scale_feet_slide * foot_slide_speed

    # ============================================================
    # 3b-2. Flat-foot stance contact penalty (발바닥 사각형 면 수평 접지 유도)
    # ============================================================
    foot_up_z = 1.0 - 2.0 * (
        torch.square(foot_quat_w[:, :, 1])
        + torch.square(foot_quat_w[:, :, 2])
    )
    foot_up_z_clamped = torch.clamp(foot_up_z, min=-1.0, max=1.0)
    stance_foot_tilt_err = torch.sum(
        (1.0 - foot_up_z_clamped) * foot_contacts,
        dim=-1,
    )
    rew_flat_foot = rew_scale_flat_foot * stance_foot_tilt_err

    foot_tilt_deg = torch.acos(foot_up_z_clamped) * (180.0 / math.pi)
    contact_count = torch.clamp(torch.sum(foot_contacts, dim=-1), min=1.0)
    stance_foot_tilt_deg = (
        torch.sum(foot_tilt_deg * foot_contacts, dim=-1) / contact_count
    )

    # ============================================================
    # 3c. Feet air time reward (전진·후진·회전 모두에서 이동평균 활동도로 게이팅)
    # ============================================================
    actual_lin_prog = torch.clamp(
        (lin_dir_vel - feet_air_time_min_forward_vel)
        / (feet_air_time_full_forward_vel - feet_air_time_min_forward_vel),
        min=0.0,
        max=1.0,
    ) * has_vx_cmd
    actual_ang_prog = torch.clamp(
        (ang_dir_vel - 0.10) / 0.30,
        min=0.0,
        max=1.0,
    ) * has_wz_cmd
    air_time_gate = torch.maximum(actual_lin_prog, actual_ang_prog)

    clamped_air_time = torch.clamp(
        foot_last_air_time,
        max=feet_air_time_max,
    )
    positive_air_time = torch.clamp(
        clamped_air_time - feet_air_time_threshold,
        min=0.0,
    )
    rew_feet_air_time = (
        rew_scale_feet_air_time
        * torch.sum(
            positive_air_time * foot_first_contact,
            dim=-1,
        )
        * air_time_gate
        * is_moving_cmd
    )

    # ============================================================
    # 3d. Inter-foot self-collision penalty (양발 충돌/간섭 억제)
    # ============================================================

    rew_foot_self_collision = (
        rew_scale_foot_self_collision
        * foot_self_collision
    )

    # ============================================================
    # 4. Otto-bot 90-deg gait-phase reward (전/후진 부호 자동 전환, 회전 시 발목 교대 유도)
    # ============================================================

    phase_angle = (
        2.0
        * torch.pi
        * phase
    )

    phase_sin = torch.sin(phase_angle).unsqueeze(-1)
    phase_cos = torch.cos(phase_angle).unsqueeze(-1)

    # 전진(vx_dir=+1): -cos, 후진(vx_dir=-1): +cos
    hip_amp = (
        gait_hip_amplitude
        * (0.40 + 0.60 * lin_speed_ratio)
        * vx_dir
        * has_vx_cmd
    ).unsqueeze(-1)
    ankle_amp = (
        gait_ankle_amplitude
        * (0.75 + 0.25 * cmd_activity)
        * is_moving_cmd
    ).unsqueeze(-1)

    target_hip_actions = (
        hip_amp
        * phase_cos
        * gait_hip_signs.unsqueeze(0)
    )
    target_ankle_actions = (
        ankle_amp
        * phase_sin
        * gait_ankle_signs.unsqueeze(0)
    )

    # 순수 회전/커브 시에는 골반 회전을 자유롭게 두기 위해 회전 명령이 없을 때만 골반 위상 강제
    hip_err = torch.mean(torch.square(actions[:, :2] - target_hip_actions), dim=-1)
    ankle_err = torch.mean(torch.square(actions[:, 2:] - target_ankle_actions), dim=-1)
    hip_gait_weight = is_stand_cmd + has_vx_cmd * (1.0 - has_wz_cmd)
    gait_error = (hip_gait_weight * hip_err + ankle_err) / (hip_gait_weight + 1.0)

    gait_similarity = torch.exp(
        -gait_error
        / (
            gait_reward_sigma
            * gait_reward_sigma
        )
    )

    gait_vel_progress = torch.maximum(
        torch.clamp(
            (lin_dir_vel - gait_reward_min_forward_vel)
            / (gait_reward_full_forward_vel - gait_reward_min_forward_vel),
            min=0.0,
            max=1.0,
        ) * has_vx_cmd,
        actual_ang_prog,
    )
    gait_motion_gate = (
        gait_base_gate
        + (1.0 - gait_base_gate) * gait_vel_progress
    )

    rew_gait = (
        rew_scale_gait
        * gait_similarity
        * (is_moving_cmd * gait_motion_gate + is_stand_cmd * 0.35)
    )

    # 양 발목 반대 부호 꺾임(V/A자 까치발)만 선택적으로 페널티
    # (드는 발을 0°로 두어 양발 간섭을 피하는 비대칭 Roll은 0 페널티)
    rew_tiptoe = (
        rew_scale_tiptoe
        * torch.clamp(
            -joint_pos[:, 2] * joint_pos[:, 3],
            min=0.0,
        )
    )

    # ============================================================
    # 5. Upright penalty
    # ============================================================

    rew_upright = (
        rew_scale_upright
        * torch.sum(
            torch.square(
                projected_gravity_b[:, :2]
            ),
            dim=-1,
        )
    )

    # ============================================================
    # 6. Height penalty
    # ============================================================

    rew_height = (
        rew_scale_height
        * torch.square(
            base_height
            - target_base_height
        )
    )

    # ============================================================
    # 7. Joint velocity penalty
    # ============================================================

    rew_joint_vel = (
        rew_scale_joint_vel
        * torch.sum(
            torch.square(
                joint_vel
            ),
            dim=-1,
        )
    )

    # ============================================================
    # 8. Action-rate penalty
    # ============================================================

    rew_action_rate = (
        rew_scale_action_rate
        * torch.sum(
            torch.square(
                actions
                - previous_actions
            ),
            dim=-1,
        )
    )

    # ============================================================
    # 9. Termination penalty
    # ============================================================

    rew_termination = (
        rew_scale_terminated
        * reset_terminated.float()
    )

    # ============================================================
    # Total
    # ============================================================

    total_reward = (
        rew_alive
        + rew_lin_disp
        + rew_ang_disp
        + rew_lin_vel_ema
        + rew_ang_vel_ema
        + rew_lin_overspeed
        + rew_ang_overspeed
        + rew_pure_turn_drift
        + rew_stand_still
        + rew_lin_vel_y
        + rew_ang_vel_z
        + rew_heading
        + rew_feet_slide
        + rew_flat_foot
        + rew_feet_air_time
        + rew_foot_self_collision
        + rew_gait
        + rew_tiptoe
        + rew_upright
        + rew_height
        + rew_joint_vel
        + rew_action_rate
        + rew_termination
    )

    return (
        total_reward,
        rew_alive,
        rew_lin_disp,
        rew_ang_disp,
        rew_lin_vel_ema,
        rew_ang_vel_ema,
        rew_lin_overspeed,
        rew_ang_overspeed,
        rew_pure_turn_drift,
        rew_stand_still,
        rew_lin_vel_y,
        rew_ang_vel_z,
        rew_heading,
        rew_feet_slide,
        rew_flat_foot,
        rew_feet_air_time,
        rew_foot_self_collision,
        rew_gait,
        rew_tiptoe,
        rew_upright,
        rew_height,
        rew_joint_vel,
        rew_action_rate,
        rew_termination,
        foot_slide_speed,
        stance_foot_tilt_deg,
    )