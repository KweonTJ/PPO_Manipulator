"""Host yaw + IMU alignment, wheel odometry approach and contact pick/place.

No depth camera or additional markers. Onboard yaw measures rotation, not the
shelf direction: the goal heading is an explicit host input in the odom frame.
"""
import importlib.util
import math
import sys

import gymnasium as gym
import mujoco
import numpy as np

from .omx_turtlebot3_shelf_env import ROOT
from .omx_turtlebot3_v2_env import OmxTurtlebot3V2Env, MissionStage


class OmxTurtlebot3V3Env(OmxTurtlebot3V2Env):
    OBS_FIELDS = OmxTurtlebot3V2Env.OBS_FIELDS + [
        ('base_lateral_position_velocity', 2), ('imu_yaw_and_gyro', 2),
        ('host_heading_error_valid_stability', 3), ('alignment_active', 1)]

    def __init__(self, config_path=None, render_mode=None):
        super().__init__(config_path or ROOT/'configs/omx_turtlebot3_v3.yaml', render_mode)
        self.action_space = gym.spaces.Box(-1., 1., shape=(6,), dtype=np.float32)
        self.lateral_q = int(self.model.joint('base_lateral').qposadr[0])
        self.lateral_v = int(self.model.joint('base_lateral').dofadr[0])
        self.yaw_q = int(self.model.joint('base_yaw').qposadr[0])
        self.yaw_v = int(self.model.joint('base_yaw').dofadr[0])
        # Sensor rays must hit the rendered shelf ribs, not alpha-zero contact
        # envelopes (mj_ray excludes invisible geoms). This also keeps holes real.
        self.ray_groups = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
        path = ROOT/'assets/mjcf/omx_turtlebot3_v3/source/alignment_core.py'
        spec = importlib.util.spec_from_file_location('_omx_v3_alignment', path)
        core = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = core
        spec.loader.exec_module(core)
        self.core = core
        cfg = self.cfg['alignment']
        if cfg['heading_source'] != 'host_yaw_imu_odom' or not math.isfinite(cfg['target_yaw_odom']):
            raise ValueError('An explicit finite host yaw in the odometry frame is required')
        self.gate = core.AlignmentGate(tolerance=math.radians(cfg['tolerance_degrees']),
                                      stable_frames=cfg['stable_frames'], max_omega=cfg['max_omega'],
                                      max_frame_age=cfg['imu_max_age_seconds'])

    @property
    def imu_yaw(self):
        return self.core.wrap(float(self.data.qpos[self.yaw_q])+self.imu_bias)

    def reset(self, *, seed=None, options=None):
        self.aligning = self.aligned = False
        self.heading = self.core.HeadingObservation(False)
        self.heading_stamp = -math.inf
        self.target_yaw_odom = float(self.cfg['alignment']['target_yaw_odom'])
        self.target_imu_reference = None
        self.imu_bias = 0.
        self.yaw_reference = 0.
        self.yaw_hold_world = None
        self.drive_initial_y = 0.
        self.alignment_finish_yaw = None
        self.initial_yaw = 0.
        self.planning_xy, self.planning_yaw = np.zeros(2), 0.
        self.scan_pose = np.asarray(self.cfg['motion']['scan_pose']).copy()
        self.gate.reset()
        super().reset(seed=seed, options=options)
        options = options or {}
        limits = self.cfg['alignment']['initial_yaw_degrees']
        degrees = options.get('initial_yaw_degrees', self.np_random.uniform(*limits))
        if not np.isfinite(degrees) or not -25 <= degrees <= 25:
            raise ValueError('Initial yaw must be finite and within 25 degrees')
        self.initial_yaw = math.radians(degrees)
        self.data.qpos[self.yaw_q] = self.initial_yaw
        self.imu_bias = math.radians(self.np_random.uniform(-1, 1)*self.cfg['alignment']['imu_bias_degrees'])
        self.yaw_reference = self.imu_yaw
        # Simulation odometry is the integrated base pose. Transfer the host
        # heading once, accounting for the IMU's unknown yaw-zero offset.
        self.target_imu_reference = self.core.imu_reference(
            self.target_yaw_odom, float(self.data.qpos[self.yaw_q]), self.imu_yaw)
        mujoco.mj_forward(self.model, self.data)
        self._heading_sample()
        return self._observation(), self._info()

    def _plan(self, perceived_target=None):
        if self.stage == MissionStage.MANIPULATE:
            self.planning_xy = self.data.qpos[[self.base_q, self.lateral_q]].copy()
            self.planning_yaw = float(self.data.qpos[self.yaw_q])
        super()._plan(perceived_target)

    def ik(self, target, pitch=0.):
        target = np.asarray(target, dtype=float).copy()
        c, s = math.cos(self.planning_yaw), math.sin(self.planning_yaw)
        target[:2] = np.array([[c, s], [-s, c]]) @ (target[:2]-self.planning_xy)
        return super().ik(target, pitch)

    def configuration_collisions(self, q, *, finger_open=True):
        mujoco.mj_resetDataKeyframe(self.model, self.scratch, 0)
        self.scratch.qpos[[self.base_q, self.lateral_q]] = self.planning_xy
        self.scratch.qpos[self.yaw_q] = self.planning_yaw
        self.scratch.qpos[self.arm_q] = q
        self.scratch.qpos[self.finger_q] = self.cfg['gripper_open'] if finger_open else .0035
        mujoco.mj_forward(self.model, self.scratch)
        return [(self.model.geom(c.geom1).name, self.model.geom(c.geom2).name, float(c.dist))
                for c in self.scratch.contact if c.dist < -.001 and
                ((int(c.geom1) in self._arm_geom_ids and int(c.geom2) in self._static_geom_ids) or
                 (int(c.geom2) in self._arm_geom_ids and int(c.geom1) in self._static_geom_ids))]

    def _sense(self):
        super()._sense()
        self._heading_sample()

    def _heading_sample(self):
        valid = self.target_imu_reference is not None
        error = self.core.wrap(self.target_imu_reference-self.imu_yaw) if valid else 0.
        self.heading = self.core.HeadingObservation(valid, error, 'HOST_YAW_IMU_ODOM')
        self.heading_stamp = self.data.time
        if valid and self.stage == MissionStage.SCAN_ALL:
            # Keep the RGB camera pointed towards the host-provided approach
            # heading while the chassis is being rotated into alignment.
            self.scan_pose[0] = np.clip(error, -.4, .4)

    def _base_force(self, moving, residual):
        super()._base_force(moving, residual)
        base, cfg = self.cfg['base'], self.cfg['alignment']
        y_goal = self.drive_initial_y
        if self.yaw_hold_world is not None:
            y_goal += (self.base_target-self.initial_base_x)*math.tan(self.yaw_hold_world)
        lateral = base['kp']*(y_goal-self.data.qpos[self.lateral_q])-base['kd']*self.data.qvel[self.lateral_v]
        self.data.qfrc_applied[self.lateral_v] = np.clip(lateral, -base['force_limit'], base['force_limit'])
        torque = cfg['kp']*self.core.wrap(self.yaw_reference-self.imu_yaw)-cfg['kd']*self.data.qvel[self.yaw_v]
        self.data.qfrc_applied[self.yaw_v] = np.clip(torque, -cfg['torque_limit'], cfg['torque_limit'])

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('Expected six finite arm/forward/yaw residual actions')
        action = np.clip(action, -1, 1)
        if self.stage != MissionStage.SCAN_ALL:
            return super().step(action[:5])
        self.steps += 1
        self.stage_steps += 1
        self._base_force(False, 0.)
        ready, reference = False, None
        if self.aligning:
            command, ready, reference = self.gate.update(self.heading, self.heading_stamp, self.data.time,
                                                        self.imu_yaw, float(self.data.qvel[self.yaw_v]))
            torque = self.cfg['alignment']['kd']*(command*(1+.12*action[5])-self.data.qvel[self.yaw_v])
            limit = self.cfg['alignment']['torque_limit']
            self.data.qfrc_applied[self.yaw_v] = np.clip(torque, -limit, limit)
        scale = self.cfg['joint_step']
        diff = self.scan_pose-self.arm_target
        self.arm_target = np.clip(self.arm_target+scale*np.clip(diff/max(scale, float(np.max(abs(diff))))+
                                                               self.cfg['residual_scale']*action[:4], -1, 1), self.low, self.high)
        self.data.ctrl[:] = np.r_[self.arm_target, 0.]
        mujoco.mj_step(self.model, self.data, nstep=self.cfg['frame_skip'])
        mujoco.mj_forward(self.model, self.data)
        self._sense()
        self.prev_action = action[:4].copy()
        reward, done, truncated, changed = -.005-.003*float(np.square(action).sum()), False, False, False
        _, _, collision, wrong = self._contacts()
        if collision > .004 or wrong or self._base_collision():
            self.failure_reason, done = 'alignment_collision', True
        elif not self.aligning:
            arrived = np.linalg.norm(self.data.qpos[self.arm_q]-self.scan_pose) < self.cfg['joint_tolerance']
            good = arrived and self.visible.all() and self.heading.valid
            self.stage_stable = self.stage_stable+1 if good else 0
            if self.stage_stable >= self.cfg['perception']['stable_frames']:
                self.scan_confirmed = self.aligning = True
                self.scan_positions = self.perceived.copy()
                self.scan_confirmation_base_x = float(self.data.qpos[self.base_q])
                self.scan_confirmation_steps = self.steps
                self.mission_history.append('ALIGN_PARALLEL')
                self.stage_stable = self.stage_steps = 0
                self.gate.reset()
                reward, changed = reward+15, True
            elif self.stage_steps >= self.cfg['base']['scan_timeout_steps']:
                self.failure_reason, truncated = 'camera_or_host_heading_timeout', True
        elif ready:
            self.yaw_reference = reference
            self.yaw_hold_world = self.target_yaw_odom
            self.drive_initial_y = float(self.data.qpos[self.lateral_q])
            self.alignment_finish_yaw = float(self.data.qpos[self.yaw_q])
            self.aligned, self.aligning = True, False
            self.stage = MissionStage.DRIVE_STRAIGHT
            self.stage_stable = self.stage_steps = 0
            self.mission_history.append(self.stage.name)
            reward, changed = reward+15, True
        elif self.stage_steps >= self.cfg['alignment']['timeout_steps']:
            self.failure_reason, truncated = 'parallel_alignment_timeout', True
        info = self._info()
        info.update(phase_changed=changed, waypoint_changed=False)
        return self._observation(), float(reward), done, truncated, info

    def _observation(self):
        return np.r_[super()._observation(), self.data.qpos[self.lateral_q], self.data.qvel[self.lateral_v],
                     self.imu_yaw, self.data.qvel[self.yaw_v], self.heading.error,
                     float(self.heading.valid), min(1., self.gate.count/self.gate.stable_frames),
                     float(self.aligning)].astype(np.float32)

    def _info(self):
        info = super()._info()
        info.update(model_version='omx_turtlebot3_v3', aligned=self.aligned,
                    mission_stage='ALIGN_PARALLEL' if self.aligning else self.stage.name,
                    base_yaw=float(self.data.qpos[self.yaw_q]), base_y=float(self.data.qpos[self.lateral_q]),
                    imu_yaw=self.imu_yaw, heading_source='host_yaw_imu_odom', depth_used=False,
                    target_yaw_odom=self.target_yaw_odom, heading_reference_valid=self.heading.valid,
                    heading_error=self.heading.error, alignment_stable_frames=self.gate.count,
                    alignment_finish_yaw=self.alignment_finish_yaw, initial_base_yaw=self.initial_yaw)
        return info
