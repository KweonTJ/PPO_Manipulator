"""50 cm camera survey, straight approach, then v1 contact pick/place skill.

The camera uses the robot's rectified intrinsics. It reports noisy simulated
poses only for front markers whose corners fit the image and clear visibility
rays. A world-frame pose cache survives temporary loss of view during approach.
This is a visibility-constrained perception surrogate, not an image detector.
"""
from enum import IntEnum

import gymnasium as gym
import mujoco
import numpy as np

from .omx_turtlebot3_shelf_env import Phase, ROOT
from .omx_turtlebot3_v1_env import OmxTurtlebot3V1Env


class MissionStage(IntEnum):
    SCAN_ALL = 0
    DRIVE_STRAIGHT = 1
    MANIPULATE = 2


class OmxTurtlebot3V2Env(OmxTurtlebot3V1Env):
    OBS_FIELDS = OmxTurtlebot3V1Env.OBS_FIELDS + [
        ('base_position_velocity_goal', 3), ('mission_stage_onehot', 3),
        ('currently_visible', 4), ('pose_cache_age', 4)]

    def __init__(self, config_path=None, render_mode=None):
        super().__init__(config_path or ROOT/'configs/omx_turtlebot3_v2.yaml', render_mode)
        if self.cfg['base']['parked_x'] != 0.:
            raise ValueError('v2 arm waypoints are defined in the parked-base world frame (x=0)')
        self.action_space = gym.spaces.Box(-1., 1., shape=(5,), dtype=np.float32)
        self.base_q = int(self.model.joint('base_forward').qposadr[0])
        self.base_v = int(self.model.joint('base_forward').dofadr[0])
        self.camera_id = self.model.camera('eef_usb_camera').id
        self.camera_body = self.model.body('eef_usb_camera_link').id
        self.base_geoms = set(np.flatnonzero(self.model.geom_contype == 8))
        self.obstacle_geoms = self._static_geom_ids.copy()-{self.model.geom('ground').id}
        self._static_geom_ids |= self.base_geoms
        self.initial_base_x = float(self.model.key_qpos[0, self.base_q])
        self.scan_pose = np.asarray(self.cfg['motion']['scan_pose'])
        self.ray_groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        size = self.cfg['perception']['marker_size']/2
        x = -self.cfg['scene_layout']['object_size'][0]/2-.00011
        self.marker_local = np.array([[x, -size, -size], [x, size, -size],
                                      [x, size, size], [x, -size, size], [x, 0, 0]])

    @property
    def goal(self):
        return self.scan_pose if self.stage != MissionStage.MANIPULATE else super().goal

    def configuration_collisions(self, q, *, finger_open=True):
        # Plan the manipulator only at the parked base. qpos updates here are
        # exclusively in scratch data, never in the live simulator.
        mujoco.mj_resetDataKeyframe(self.model, self.scratch, 0)
        self.scratch.qpos[self.base_q] = self.cfg['base']['parked_x']
        self.scratch.qpos[self.arm_q] = q
        self.scratch.qpos[self.finger_q] = self.cfg['gripper_open'] if finger_open else .0035
        mujoco.mj_forward(self.model, self.scratch)
        return [(self.model.geom(c.geom1).name, self.model.geom(c.geom2).name, float(c.dist))
                for c in self.scratch.contact if c.dist < -.001 and
                ((int(c.geom1) in self._arm_geom_ids and int(c.geom2) in self._static_geom_ids) or
                 (int(c.geom2) in self._arm_geom_ids and int(c.geom1) in self._static_geom_ids))]

    def _plan(self, perceived_target=None):
        super()._plan(perceived_target)
        self.plans[Phase.RECOGNIZE] = [self.scan_pose.copy()]
        self.plans[Phase.OPEN] = [self.scan_pose.copy()]

    def reset(self, *, seed=None, options=None):
        self.stage = MissionStage.SCAN_ALL
        self.stage_steps = self.stage_stable = 0
        self.mission_history = [self.stage.name]
        self.scan_confirmed = False
        self.scan_positions = np.zeros((4, 3))
        self.visible = np.zeros(4, dtype=bool)
        self.cache = np.zeros((4, 3))
        self.cache_time = np.full(4, -np.inf)
        self.base_target = self.initial_base_x
        self.max_base_speed = 0.
        self.approach_stop_x = None
        self.scan_confirmation_base_x = None
        self.scan_confirmation_steps = None
        return super().reset(seed=seed, options=options)

    def marker_visibility(self):
        sensor = self.cfg['perception']
        fx, fy, cx, cy = sensor['intrinsics']
        width, height = sensor['image_size']
        camera = self.data.cam_xpos[self.camera_id]
        rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        result = np.zeros(4, dtype=bool)
        for index, body in enumerate(self.obj_b):
            world = self.marker_local @ self.data.xmat[body].reshape(3, 3).T+self.data.xpos[body]
            # Camera local +X = image right, +Y = up, -Z = forward.
            local = (world-camera) @ rotation
            depth = -local[:, 2]
            if np.any(depth < sensor['depth_range'][0]) or np.any(depth > sensor['depth_range'][1]):
                continue
            uv = np.c_[fx*local[:, 0]/depth+cx, -fy*local[:, 1]/depth+cy]
            margin = sensor['frame_margin_px']
            if np.any(uv < margin) or np.any(uv[:, 0] >= width-margin) or np.any(uv[:, 1] >= height-margin):
                continue
            if min(np.linalg.norm(uv[j]-uv[(j+1) % 4]) for j in range(4)) < sensor['min_marker_side_px']:
                continue
            # A marker facing away cannot be detected from the back of its box.
            if np.dot(self.data.xmat[body].reshape(3, 3)[:, 0]*-1, camera-world[-1]) <= 0:
                continue
            clear = True
            for point in world:
                delta = point-camera
                distance = np.linalg.norm(delta)
                hit = np.array([-1], dtype=np.int32)
                first = mujoco.mj_ray(self.model, self.data, camera, delta/distance,
                                     self.ray_groups, True, self.camera_body, hit)
                if first >= 0 and first < distance-.0005 and hit[0] != self.obj_g[index]:
                    clear = False
                    break
            result[index] = clear
        return result

    def _sense(self):
        sensor = self.cfg['perception']
        self.visible = self.marker_visibility() & (self.np_random.random(4) >= sensor['dropout_probability'])
        indices = np.flatnonzero(self.visible)
        self.cache[indices] = self.object_positions[indices]+self.np_random.normal(
            0, sensor['position_noise_std'], (len(indices), 3))
        self.cache_time[indices] = self.data.time
        self.vis_valid = self.data.time-self.cache_time <= sensor['cache_max_age_seconds']
        self.perceived = np.where(self.vis_valid[:, None], self.cache, 0.)
        self.vision_stable = self.vision_stable+1 if np.all(self.vis_valid) else 0

    def _base_force(self, moving, residual):
        base = self.cfg['base']
        if moving:
            velocity = np.clip(base['cruise_speed']*(1+base['residual_scale']*residual), 0., base['max_speed'])
            step = velocity*self.cfg['physics_timestep']*self.cfg['frame_skip']
            self.base_target = min(base['parked_x'], self.base_target+step)
        force = base['kp']*(self.base_target-self.data.qpos[self.base_q])-base['kd']*self.data.qvel[self.base_v]
        self.data.qfrc_applied[self.base_v] = np.clip(force, -base['force_limit'], base['force_limit'])

    def _base_collision(self):
        return any(c.dist < -.002 and
                   ((int(c.geom1) in self.base_geoms and int(c.geom2) in self.obstacle_geoms) or
                    (int(c.geom2) in self.base_geoms and int(c.geom1) in self.obstacle_geoms))
                   for c in self.data.contact)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (5,) or not np.all(np.isfinite(action)):
            raise ValueError('Expected five finite actions: four arm residuals and forward-speed residual')
        action = np.clip(action, -1, 1)
        self._base_force(self.stage == MissionStage.DRIVE_STRAIGHT, action[4])
        self.max_base_speed = max(self.max_base_speed, abs(float(self.data.qvel[self.base_v])))
        if self.stage == MissionStage.MANIPULATE:
            obs, reward, done, truncated, info = super().step(action[:4])
            if self._base_collision():
                self.failure_reason = 'base_obstacle_collision'
                return self._observation(), reward-20, True, False, self._info()
            if abs(self.data.qpos[self.base_q]-self.cfg['base']['parked_x']) > .006:
                self.failure_reason = 'parked_base_drift'
                return self._observation(), reward-20, True, False, self._info()
            return obs, reward, done, truncated, info

        self.steps += 1
        self.stage_steps += 1
        old_stage = self.stage
        old_error = np.linalg.norm(self.data.qpos[self.arm_q]-self.scan_pose)
        scale = self.cfg['joint_step']
        diff = self.scan_pose-self.arm_target
        delta = scale*np.clip(diff/max(scale, float(np.max(np.abs(diff))))+
                              self.cfg['residual_scale']*action[:4], -1, 1)
        self.arm_target = np.clip(self.arm_target+delta, self.low, self.high)
        self.data.ctrl[:] = np.r_[self.arm_target, 0.]
        mujoco.mj_step(self.model, self.data, nstep=self.cfg['frame_skip'])
        mujoco.mj_forward(self.model, self.data)
        self._sense()
        error = np.linalg.norm(self.data.qpos[self.arm_q]-self.scan_pose)
        reward = 5*(old_error-error)-.005-.003*float(np.square(action).sum())
        if self.stage == MissionStage.DRIVE_STRAIGHT:
            reward += .02*max(0., float(self.data.qvel[self.base_v]))
        self.prev_action = action[:4].copy()
        done = truncated = False
        _, _, collision, wrong = self._contacts()
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            self.failure_reason, done = 'nonfinite_physics', True
        elif self._base_collision():
            self.failure_reason, done = 'base_obstacle_collision', True
        elif collision > .004 or wrong:
            self.failure_reason, done = 'arm_collision', True
        elif self.stage == MissionStage.SCAN_ALL:
            ready = error < self.cfg['joint_tolerance'] and np.all(self.visible)
            self.stage_stable = self.stage_stable+1 if ready else 0
            if self.stage_stable >= self.cfg['perception']['stable_frames']:
                self.scan_confirmed = True
                self.scan_positions = self.perceived.copy()
                self.scan_confirmation_base_x = float(self.data.qpos[self.base_q])
                self.scan_confirmation_steps = self.steps
                self.stage = MissionStage.DRIVE_STRAIGHT
                self.stage_stable = self.stage_steps = 0
                self.mission_history.append(self.stage.name)
                reward += 15
            elif self.stage_steps >= self.cfg['base']['scan_timeout_steps']:
                self.failure_reason, truncated = 'camera_full_scan_timeout', True
        else:
            base = self.cfg['base']
            ready = abs(self.data.qpos[self.base_q]-base['parked_x']) < base['position_tolerance']
            ready &= abs(self.data.qvel[self.base_v]) < base['velocity_tolerance']
            self.stage_stable = self.stage_stable+1 if ready else 0
            if self.stage_stable >= base['stable_steps']:
                self.approach_stop_x = float(self.data.qpos[self.base_q])
                self.stage = MissionStage.MANIPULATE
                self.stage_stable = self.stage_steps = 0
                self.mission_history.append(self.stage.name)
                reward += 15
            elif self.stage_steps >= base['approach_timeout_steps']:
                self.failure_reason, truncated = 'straight_approach_timeout', True
        if done or truncated:
            reward -= 20
        info = self._info()
        info.update(phase_changed=self.stage != old_stage, waypoint_changed=False)
        return self._observation(), float(reward), done, truncated, info

    def _observation(self):
        age = np.minimum(self.data.time-self.cache_time, self.cfg['perception']['cache_max_age_seconds'])
        return np.r_[super()._observation(),
                     self.data.qpos[self.base_q], self.data.qvel[self.base_v], self.cfg['base']['parked_x'],
                     np.eye(3)[self.stage], self.visible.astype(float),
                     age/self.cfg['perception']['cache_max_age_seconds']].astype(np.float32)

    def _info(self):
        info = super()._info()
        x = float(self.data.qpos[self.base_q])
        front = self.cfg['scene_layout']['shelf_position'][0]-.285/2
        info.update(model_version='omx_turtlebot3_v2', mission_stage=self.stage.name,
                    mission_history=self.mission_history.copy(), base_x=x,
                    base_velocity=float(self.data.qvel[self.base_v]),
                    initial_front_gap=self.cfg['base']['initial_front_gap'],
                    current_front_gap=front-x-self.cfg['base']['chassis_front_x'],
                    approach_distance=x-self.initial_base_x, scan_confirmed=self.scan_confirmed,
                    scan_confirmation_base_x=self.scan_confirmation_base_x,
                    scan_confirmation_steps=self.scan_confirmation_steps,
                    approach_stop_x=self.approach_stop_x, visible_ids=(np.flatnonzero(self.visible)+1).tolist(),
                    max_base_speed=self.max_base_speed)
        return info
