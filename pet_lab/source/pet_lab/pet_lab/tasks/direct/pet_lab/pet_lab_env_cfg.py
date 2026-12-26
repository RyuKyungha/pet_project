# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


# ================================================================
# Robot USD (조명/바닥이 포함된 씬 pet.usd 대신 로봇 전용 USD 사용)
# ================================================================

PET_USD_PATH = (
    "/home/ryu/Desktop/hobby/"
    "pet_ws/src/pet_description/urdf/pet_isaac/pet_isaac.usd"
)


# ================================================================
# Robot configuration
# ================================================================

PET_CFG = ArticulationCfg(

    spawn=sim_utils.UsdFileCfg(

        usd_path=PET_USD_PATH,

        activate_contact_sensors=True,

        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),

        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),

    # ------------------------------------------------------------
    # Initial state
    # ------------------------------------------------------------

    init_state=ArticulationCfg.InitialStateCfg(

        pos=(0.0, 0.0, 0.125),

        joint_pos={
            "head_leg_1": 0.0,
            "head_leg_2": 0.0,
            "leg_foot_1": 0.0,
            "leg_foot_2": 0.0,
        },

        joint_vel={
            "head_leg_1": 0.0,
            "head_leg_2": 0.0,
            "leg_foot_1": 0.0,
            "leg_foot_2": 0.0,
        },
    ),

    # ------------------------------------------------------------
    # Actuator (실물 서보 스펙 반영: MG92B 골반 Yaw, MG996R 발목 Roll)
    # ------------------------------------------------------------

    actuators={

        # MG92B: ~3.1~3.5 kg·cm (0.30 N·m), 0.13s/60° (부하 고려 ~5.5 rad/s)
        "hip_yaw": ImplicitActuatorCfg(

            joint_names_expr=[
                "head_leg_.*",
            ],

            effort_limit_sim=0.30,

            velocity_limit_sim=5.5,

            stiffness=6.0,

            damping=0.25,

            armature=0.0005,

            friction=0.02,
        ),

        # MG996R: ~9.4~11 kg·cm (0.90 N·m), 0.17s/60° (부하 고려 ~4.5 rad/s)
        "ankle_roll": ImplicitActuatorCfg(

            joint_names_expr=[
                "leg_foot_.*",
            ],

            effort_limit_sim=0.90,

            velocity_limit_sim=4.5,

            stiffness=12.0,

            damping=0.45,

            armature=0.001,

            friction=0.03,
        ),
    },
)


# ================================================================
# Environment
# ================================================================

@configclass
class PetLabEnvCfg(DirectRLEnvCfg):

    # ============================================================
    # Environment (RC 서보 표준 PWM 50 Hz 제어 주기)
    # ============================================================

    decimation = 4

    # 8 seconds
    #
    # 200 Hz physics / decimation 4
    # -> 50 policy Hz (20 ms, RC 서보 표준 주기)
    #
    # maximum episode:
    # 8 * 50 = 400 policy steps
    episode_length_s = 8.0


    # ============================================================
    # Spaces (Asymmetric Actor-Critic + 2-Axis Velocity Command)
    # ============================================================

    action_space = 4

    # Actor ("policy"): MPU6050(6) + action_history(12) + phase(2) + cmd(vx, wz)(2)
    observation_space = 22

    # Critic ("critic"): privileged state (43)
    state_space = 43


    # ============================================================
    # Simulation
    # ============================================================

    sim: SimulationCfg = SimulationCfg(

        dt=1 / 200,

        render_interval=decimation,
    )


    # ============================================================
    # Robot
    # ============================================================

    robot_cfg: ArticulationCfg = PET_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.0,
        track_air_time=True,
        force_threshold=0.5,
    )

    # 양발 간 직접 접촉/간섭 전용 센서 (지면 제외, foot_1_1 <-> foot_2_1/leg_2_1)
    foot_collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/foot_1_1",
        filter_prim_paths_expr=[
            "/World/envs/env_.*/Robot/foot_2_1",
            "/World/envs/env_.*/Robot/leg_2_1",
        ],
        history_length=3,
        update_period=0.0,
        track_air_time=False,
    )

    foot_body_names = [
        "foot_1_1",
        "foot_2_1",
    ]


    # ============================================================
    # Scene
    # ============================================================

    scene: InteractiveSceneCfg = InteractiveSceneCfg(

        num_envs=2048,

        env_spacing=2.0,

        replicate_physics=True,
    )


    # ============================================================
    # Controlled joints
    # ============================================================

    controlled_joint_names = [

        "head_leg_1",
        "head_leg_2",

        "leg_foot_1",
        "leg_foot_2",
    ]


    # ============================================================
    # Action & RC servo modeling (비피드백 서보 지연·스무딩·영점 오차)
    # ============================================================

    # policy [-1, 1]
    #
    # joint target:
    #
    # q_default + servo_offset + action_scale * filtered_action
    action_scale = 0.45  # rad

    # Actor에 넣는 최근 명령 히스토리 길이 (엔코더 부재 보완)
    action_history_len = 3

    # RC 서보 PWM/통신 지연 (50 Hz 기준 1~2 스텝 = 20~40 ms)
    action_delay_range = (1, 2)

    # 출력 저역통과 필터 (기어 보호 및 전류 스파이크 억제)
    action_ema_alpha = 0.70

    # 서보 혼 조립/영점 오프셋 랜덤화 (±2.9 deg)
    servo_offset_range = (-0.05, 0.05)


    # ============================================================
    # 2-Axis Velocity Command: (cmd_vx, cmd_wz)
    # 정지 / 전진 / 후진 / 좌·우 제자리 회전 / 커브 주행 통합 제어
    # ============================================================

    cmd_vx_min_speed = 0.02  # m/s (전·후진 최소 속도 크기)

    cmd_vx_max = 0.07  # m/s (최대 전진 속도)

    cmd_vx_min = -0.06  # m/s (최대 후진 속도)

    cmd_wz_min_speed = 0.20  # rad/s (회전 최소 각속도 크기)

    cmd_wz_max = 0.60  # rad/s (최대 좌/우 회전 각속도, ~34 deg/s)

    # 명령 모드 비율 (합계 1.0): 정지 / 순수전진 / 순수후진 / 제자리회전 / 복합커브
    cmd_prob_stand = 0.15
    cmd_prob_forward = 0.25
    cmd_prob_backward = 0.15
    cmd_prob_turn = 0.20
    # 나머지 0.25 = 복합 커브(전/후진 + 좌/우 회전)

    cmd_resample_interval_s = 4.0  # 에피소드 도중 4초마다 명령 전환 학습


    # ============================================================
    # Real robot mass, friction & MPU6050 sensor noise
    # ============================================================

    # 실물 총 무게 600~700 g 반영 (USD 기본 8.08 kg에서 비례 스케일링)
    target_total_mass_range = (0.60, 0.70)  # kg

    link_mass_noise_range = (0.95, 1.05)

    # 발/링크 마찰력 랜덤화 (지면 friction=1.0과 평균 결합 시 실효 0.7~1.2)
    robot_friction_range = (0.40, 1.40)

    # MPU6050 자이로/자세 추정 노이즈
    imu_ang_vel_noise_std = 0.05  # rad/s

    imu_gyro_bias_range = (-0.02, 0.02)  # rad/s

    imu_gravity_noise_std = 0.02


    # ============================================================
    # Gait phase (Otto-bot 기구학: 속도 명령 연동 주파수·진폭)
    # ============================================================

    # cmd_vx=0.02 -> ~1.1 Hz (0.90s), cmd_vx=0.07 -> ~1.8 Hz (0.55s)
    gait_freq_min = 1.1  # Hz

    gait_freq_max = 1.8  # Hz

    randomize_initial_phase = True

    # head_leg_1, head_leg_2 (둘 다 -Z축): 같은 부호(-cos)로 90° 위상차 전진 스윙
    gait_hip_signs = [
        -1.0,
        -1.0,
    ]

    # leg_foot_1, leg_foot_2 (둘 다 +X축): 같은 부호(+sin)로 좌우 무게이동 및 발 들기
    gait_ankle_signs = [
        1.0,
        1.0,
    ]

    # Reference action amplitudes at max speed (action_scale=0.45 기준, 비충돌 안전 각도)
    # hip:   0.45 * 0.35 ≈ 0.158 rad (9.0 deg, 10 deg 이내 비충돌 영역)
    # ankle: 0.45 * 0.65 ≈ 0.293 rad (16.8 deg)
    gait_hip_amplitude = 0.35

    gait_ankle_amplitude = 0.65

    # Gait reference tolerance
    gait_reward_sigma = 0.50

    # 초기 정지 탈출을 위해 기본 30% 유도 유지, 이동평균 전진 시 100%까지 증가
    gait_base_gate = 0.30

    gait_reward_min_forward_vel = 0.01

    gait_reward_full_forward_vel = 0.05


    # ============================================================
    # Initial state randomization
    # ============================================================
    # base_link 원점에서 발바닥까지 실제 거리 ≈ 0.1184 m

    initial_joint_pos_range = [
        -0.05,
        0.05,
    ]

    base_init_height = 0.125


    # ============================================================
    # Termination
    # ============================================================

    min_base_height = 0.08

    max_body_tilt_gravity_z = -0.50


    # ============================================================
    # Reward: survival
    # ============================================================
    # 가만히 서서 공짜 점수(+8.0)를 타 먹는 현상 방지를 위해 0으로 설정

    rew_scale_alive = 0.0


    # ============================================================
    # Reward: unified 2-axis velocity tracking & stopping
    # ============================================================
    # 1) 선형 변위 보상 (로봇 정면 헤딩 기준, 전진=+Δx_h / 후진=-Δx_h)
    rew_scale_lin_displacement = 300.0

    # 2) 각변위 보상 (좌회전=+Δyaw / 우회전=-Δyaw)
    rew_scale_ang_displacement = 35.0

    # 3) 이동평균(0.5s EMA) 선속도·각속도 추종 보상
    rew_scale_lin_vel_ema = 0.50
    lin_vel_ema_sigma = 0.025  # m/s

    rew_scale_ang_vel_ema = 0.50
    ang_vel_ema_sigma = 0.20  # rad/s

    # 4) 과속 억제 페널티 (선속도 / 각속도)
    rew_scale_lin_overspeed = -15.0
    rew_scale_ang_overspeed = -1.5

    # 5) 제자리 회전 시 원치 않는 전/후진 드리프트 억제
    rew_scale_pure_turn_drift = -4.0

    # 6) 정지 명령(cmd_vx=0, cmd_wz=0) 시 안정적 중립 정지 보상 & 완화된 감속 페널티
    rew_scale_stand_still = 0.50
    rew_scale_stand_vel_penalty = -0.50
    rew_scale_stand_wz_penalty = -0.10
    rew_scale_stand_joint_vel = -0.005

    # 이동평균 속도 필터 계수 (50 Hz 기준 alpha=0.04 -> 약 0.5초 윈도우)
    avg_vel_ema_alpha = 0.04

    # Lateral velocity, yaw rate error & integrated target_yaw alignment
    rew_scale_lin_vel_y = -0.50

    rew_scale_ang_vel_z = -0.02

    rew_scale_heading = -0.50


    # ============================================================
    # Reward: foot contact / anti-slide / air time / self-collision
    # ============================================================

    foot_contact_force_threshold = 0.5  # N (650 g 로봇 총 중량 ~6.4 N 기준)

    # 양발 간 접촉·간섭 판정 임계값 및 페널티
    foot_self_collision_force_threshold = 0.1  # N

    rew_scale_foot_self_collision = -1.0

    # 바닥에 닿은 발의 수평 미끄러짐(v_xy) + 바닥면 비틀림(|w_z|) 억제
    rew_scale_feet_slide = -0.20

    # 발 반경(~5cm) 기준 각속도(rad/s)를 수평 접선 속도(m/s) 스케일로 환산
    feet_slide_ang_vel_weight = 0.05

    # 바닥에 닿은 발의 발바닥 수평 접지 유지 (모서리 딛기 방지: contact * (1 - foot_up_z))
    # 0° -> 0, 5° -> -0.015, 15° -> -0.136, 25° -> -0.375 / step
    rew_scale_flat_foot = -4.0

    # 발을 실제로 떼었다가 착지할 때 순수 양의 보상 부여 (이동평균 전진 속도 게이팅)
    rew_scale_feet_air_time = 6.0

    feet_air_time_threshold = 0.05  # sec (이 이상 체공 후 착지 시 보상)

    feet_air_time_max = 0.40  # sec (과도한 점프/한발 버티기 상한)

    feet_air_time_min_forward_vel = 0.02  # m/s

    feet_air_time_full_forward_vel = 0.08  # m/s


    # ============================================================
    # Reward: gait & selective anti-tiptoe
    # ============================================================

    rew_scale_gait = 0.30

    # 양 발목이 반대 부호로 꺾이는 V/A자 까치발만 선택 억제: clamp(-q_foot1 * q_foot2, min=0)
    # (드는 발을 0° 수평으로 유지해 양발 간섭을 피하는 동작은 페널티 0)
    rew_scale_tiptoe = -4.0


    # ============================================================
    # Reward: posture
    # ============================================================

    # 한 발을 들기 위한 좌우 15~20° Roll 기울기를 허용하도록 완화
    rew_scale_upright = -0.05

    rew_scale_height = -2.0

    target_base_height = 0.118


    # ============================================================
    # Motion regularization (초기 탐색 붕괴를 막는 적정 수준)
    # ============================================================

    rew_scale_joint_vel = -0.0015

    rew_scale_action_rate = -0.008


    # ============================================================
    # Termination
    # ============================================================

    rew_scale_terminated = -5.0