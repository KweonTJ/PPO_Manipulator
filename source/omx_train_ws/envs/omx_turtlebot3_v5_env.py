"""Fixed-base, two upper-shelf cubes, height-held rotation then place/Stay.

Older environment sources remain frozen. Only RGB/kinematics helpers are
reused; the two-object observation, reset and stationary mission are explicit.
"""
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml

from .omx_turtlebot3_shelf_env import OmxTurtlebot3ShelfEnv, Phase, ROOT
from .omx_turtlebot3_v4_env import OmxTurtlebot3V4Env


class OmxTurtlebot3V5Env(OmxTurtlebot3ShelfEnv):
    object_count = 2
    OBS_FIELDS = [
        ('joint_position', 4), ('joint_velocity', 4), ('finger_position', 2),
        ('eef_position', 3), ('joint_goal', 4), ('phase_onehot', 9),
        ('waypoint_fraction', 1), ('perceived_object_positions', 6),
        ('perception_valid', 2), ('requested_id_onehot', 2),
        ('selected_position', 3), ('selected_minus_eef', 3), ('place_position', 3),
        ('bilateral_and_deck_contact', 2), ('previous_action', 4),
        ('perceived_object_quaternions_xyzw', 8), ('pnp_reprojection_error_px', 2),
        ('time_since_live_target_plan', 1), ('recognition_stage_onehot', 2),
        ('currently_visible', 2), ('pose_cache_age', 2)]

    _find_observation_pose = OmxTurtlebot3V4Env._find_observation_pose
    _check_paths = OmxTurtlebot3V4Env._check_paths
    estimate_marker_pose = OmxTurtlebot3V4Env.estimate_marker_pose
    _refresh_validity = OmxTurtlebot3V4Env._refresh_validity

    def __init__(self, config_path=None, render_mode=None):
        gym.Env.__init__(self)
        self.config_path = Path(config_path or ROOT/'configs/omx_turtlebot3_v5.yaml')
        self.cfg = yaml.safe_load(self.config_path.read_text())
        if self.cfg['perception']['marker_ids'] != [1, 2] or self.cfg['curriculum']['target_levels'] != [2]:
            raise ValueError('v5 requires exactly IDs 1,2 on the upper shelf')
        self.model = mujoco.MjModel.from_xml_path(str(ROOT/self.cfg['scene']))
        self.data, self.scratch = mujoco.MjData(self.model), mujoco.MjData(self.model)
        self.stay = np.array(self.cfg['stay'], dtype=float)
        self.arm_q = np.array([self.model.joint(f'joint{i}').qposadr[0] for i in range(1, 5)])
        self.arm_v = np.array([self.model.joint(f'joint{i}').dofadr[0] for i in range(1, 5)])
        self.finger_q = np.array([self.model.joint(f'gripper_{s}_joint').qposadr[0] for s in ('left', 'right')])
        self.obj_q = np.array([self.model.joint(f'object_{i}_free').qposadr[0] for i in (1, 2)])
        self.obj_v = np.array([self.model.joint(f'object_{i}_free').dofadr[0] for i in (1, 2)])
        self.obj_b = np.array([self.model.body(f'object_{i}').id for i in (1, 2)])
        self.obj_g = np.array([self.model.geom(f'object_{i}_geom').id for i in (1, 2)])
        self.pedestals = np.array([self.model.geom(f'object_{i}_pedestal').id for i in (1, 2)])
        self.pedestal_mocap = np.array([self.model.body(f'pedestal_{i}').mocapid[0] for i in (1, 2)])
        self.pad_g = np.array([self.model.geom(f'{s}_finger_pad').id for s in ('left', 'right')])
        self.eef = self.model.site('end_effector').id
        self.low = self.model.actuator_ctrlrange[:4, 0]+self.cfg['joint_margin']
        self.high = self.model.actuator_ctrlrange[:4, 1]-self.cfg['joint_margin']
        self.origin = self.model.body('link2').pos.copy()
        self.shoulder_z = self.origin[2]+.0595
        self.deck_geom = self.model.geom('follower_follower_base_link_collision_0').id
        self._ik_cache = {}
        self._arm_geom_ids = set(np.flatnonzero(self.model.geom_contype == 2))
        self._static_geom_ids = set(np.flatnonzero(np.isin(self.model.geom_contype, [1, 8])))
        self.camera_id = self.model.camera('eef_usb_camera').id
        self.camera_body = self.model.body('eef_usb_camera_link').id
        self.ray_groups = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
        s = self.cfg['perception']['marker_size']/2
        x = -self.cfg['scene_layout']['object_size'][0]/2-.0004
        self.marker_local = np.array([[x, -s, -s], [x, s, -s], [x, s, s], [x, -s, s], [x, 0, 0]])
        self.pnp_points = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
        self.object_to_marker_rotation = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
        self.object_to_marker_translation = np.array([x, 0., 0.])
        fx, fy, cx, cy = self.cfg['perception']['intrinsics']
        self.intrinsics = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        self.scan_pose = np.asarray(self.cfg['motion']['scan_pose'])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(sum(n for _, n in self.OBS_FIELDS),), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(4,), dtype=np.float32)
        self.render_mode, self.renderer = render_mode, None

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = options or {}
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.phase, self.waypoint = Phase.RECOGNIZE, 0
        self.steps = self.phase_steps = self.stable = self.vision_stable = 0
        self.max_phase, self.phase_history = 0, [self.phase.name]
        self.success, self.failure_reason = False, ''
        self.had_grasp = self.placed = False
        self.lost_grasp_steps = 0
        self.prev_action, self.arm_target = np.zeros(4), self.stay.copy()
        self.vis_valid = np.zeros(2, dtype=bool)
        self.perceived, self.cache = np.zeros((2, 3)), np.zeros((2, 3))
        self.visible, self.cache_time = np.zeros(2, dtype=bool), np.full(2, -np.inf)
        self.pose_quaternions, self.pnp_errors = np.zeros((2, 4)), np.full(2, self.cfg['perception']['reprojection_limit_px'])
        self.last_rgb_step, self.last_live_plan_time = -100, 0.
        self.live_replans = self.layout_attempts = self.target_rgb_updates = 0
        self.fresh_overview_frames = self.target_view_frames = 0
        self.overview_confirmed, self.recognition_stage = False, 0
        self.mission_history = ['RECOGNIZE_BOTH']
        self.object_yaws, self.support_heights = np.zeros(2), np.zeros(2)
        self.layout_rejections, self.last_plan_target = {}, None
        self.rotation_complete = False
        self.rotation_object_height = self.rotation_eef_height = None
        self.max_rotation_object_height_error = self.max_rotation_eef_height_error = 0.
        self.rotation_start_height = self.rotation_end_height = None
        target_id = options.get('target_id', int(self.np_random.integers(1, 3)))
        if isinstance(target_id, bool) or not isinstance(target_id, (int, np.integer)) or target_id not in (1, 2):
            raise ValueError('v5 target_id must be 1 or 2')
        self.selected, self.levels = int(target_id)-1, np.full(2, 2, dtype=int)
        layout = self.cfg['scene_layout']
        floor = layout['shelf_position'][2]+.028+layout['shelf_stack_pitch']
        sides = self.np_random.permutation(layout['object_y'])
        self.initial_positions = np.array([[layout['object_x'], y, floor+layout['object_size'][2]/2+.0003] for y in sides])
        cfg, layout = self.cfg['randomization'], self.cfg['scene_layout']
        selected = self.selected
        accepted = np.zeros(self.object_count, dtype=bool)
        for attempt in range(cfg['reset_attempts']):
            self.layout_attempts = attempt+1
            positions, angles, heights = self.initial_positions.copy(), self.object_yaws.copy(), self.support_heights.copy()
            # IDs are already shuffled across the two levels and two sides.
            for i, level in enumerate(self.levels):
                if accepted[i]:
                    continue
                side = 'negative_y' if self.initial_positions[i, 1] < 0 else 'positive_y'
                x = self.np_random.uniform(*cfg['lower_x' if level == 1 else 'upper_x'])
                y = self.np_random.uniform(*cfg[side])
                h = self.np_random.uniform(*cfg['lower_support_height' if level == 1 else 'upper_support_height'])
                floor = layout['shelf_position'][2]+.028+(level-1)*layout['shelf_stack_pitch']
                z = floor+h+layout['object_size'][2]/2+.0003
                angle = math.radians(self.np_random.uniform(*cfg['object_yaw_degrees']))
                positions[i], angles[i], heights[i] = [x, y, z], angle, h
                self.data.qpos[self.obj_q[i]:self.obj_q[i]+7] = [x, y, z, math.cos(angle/2), 0., 0., math.sin(angle/2)]
                g = self.pedestals[i]
                self.model.geom_size[g] = [cfg['pedestal_half_width'], cfg['pedestal_half_width'], max(h/2, .0001)]
                self.data.mocap_pos[self.pedestal_mocap[i]] = [x, y, floor+h/2-.0001]
            self.initial_positions = np.asarray(positions)
            self.object_yaws, self.support_heights = np.asarray(angles), np.asarray(heights)
            mujoco.mj_forward(self.model, self.data)
            for i in range(self.object_count):
                try:
                    self.selected = i
                    self._plan()
                    self._check_paths()
                    if any(self.configuration_collisions(self.stay+(self.scan_pose-self.stay)*f) for f in np.linspace(0, 1, 9)):
                        raise ValueError('stay_to_overview_collision')
                    accepted[i] = True
                except ValueError as exc:
                    reason = 'unreachable' if str(exc).startswith('Unreachable') else str(exc).split(':')[0]
                    self.layout_rejections[reason] = self.layout_rejections.get(reason, 0)+1
                    accepted[i] = False
            self.selected = selected
            if not accepted.all():
                continue
            # Conservative yaw-dependent XY footprints; never sample boxes
            # through each other or hide one immediately behind its neighbour.
            extents = layout['object_size'][0]/2*(np.abs(np.cos(self.object_yaws))+np.abs(np.sin(self.object_yaws)))
            for i in range(self.object_count):
                for j in range(i):
                    gap = np.abs(self.initial_positions[i, :2]-self.initial_positions[j, :2])-extents[i]-extents[j]
                    if self.levels[i] == self.levels[j] and np.all(gap < cfg['minimum_object_gap']):
                        accepted[i] = False
                        self.layout_rejections['object_spacing'] = self.layout_rejections.get('object_spacing', 0)+1
            if not accepted.all():
                continue
            try:
                self.selected = selected
                self._plan()
                # Check the real snapshot geometry with the camera at survey
                # posture, without advancing or altering the returned Stay state.
                self.scratch.qpos[:] = self.data.qpos
                self.scratch.mocap_pos[:] = self.data.mocap_pos
                self.scratch.mocap_quat[:] = self.data.mocap_quat
                self.scratch.qpos[self.arm_q] = self.scan_pose
                mujoco.mj_forward(self.model, self.scratch)
                live = self.data
                self.data = self.scratch
                margin = self.cfg['perception']['frame_margin_px']
                try:
                    self.cfg['perception']['frame_margin_px'] = cfg['reset_frame_margin_px']
                    visible = self.marker_visibility()
                finally:
                    self.cfg['perception']['frame_margin_px'] = margin
                    self.data = live
                if not visible.all():
                    accepted[~visible] = False
                    raise ValueError('overview_occlusion_or_fov')
                break
            except ValueError as exc:
                reason = str(exc).split(':')[0]
                self.layout_rejections[reason] = self.layout_rejections.get(reason, 0)+1
                self.selected = selected
        else:
            raise RuntimeError(f'No safe randomized layout in {cfg["reset_attempts"]} attempts: {self.layout_rejections}')
        self.data.qpos[self.arm_q] = self.stay
        self.data.qvel[:] = 0.
        self.data.ctrl[:] = np.r_[self.stay, 0.]
        mujoco.mj_forward(self.model, self.data)
        self.previous_error = np.linalg.norm(self.goal-self.arm_target)
        return self._observation(), self._info()

    def configuration_collisions(self, q, *, finger_open=True):
        mujoco.mj_resetDataKeyframe(self.model, self.scratch, 0)
        self.scratch.mocap_pos[:] = self.data.mocap_pos
        self.scratch.mocap_quat[:] = self.data.mocap_quat
        self.scratch.qpos[self.arm_q] = q
        self.scratch.qpos[self.finger_q] = self.cfg['gripper_open'] if finger_open else .0035
        mujoco.mj_forward(self.model, self.scratch)
        return [(self.model.geom(c.geom1).name, self.model.geom(c.geom2).name, float(c.dist))
                for c in self.scratch.contact if c.dist < -.001 and
                ((int(c.geom1) in self._arm_geom_ids and int(c.geom2) in self._static_geom_ids) or
                 (int(c.geom2) in self._arm_geom_ids and int(c.geom1) in self._static_geom_ids))]

    def _plan(self, perceived_target=None):
        target = (self.initial_positions[self.selected] if perceived_target is None else perceived_target).copy()
        target[2] += self.cfg['grasp_offset_z']
        pitch = self.cfg['motion']['upper_pick_pitch']
        grasp = self.ik(target, pitch)
        if self.configuration_collisions(grasp):
            raise ValueError('grasp_collision')
        height = target[2]+self.cfg['motion']['upper_lift']
        self.planned_transport_height = float(height)
        lift = self.ik([target[0], target[1], height], pitch)
        pre = self.ik([target[0]-.045, target[1], height], pitch)
        outside = self.ik([.095, target[1], height], pitch)
        bearing = grasp[0]
        carry = self.ik([self.origin[0]+.155*np.cos(bearing), .155*np.sin(bearing), height], pitch)
        right = carry.copy()
        right[0] = -math.pi/2  # Only joint1 changes; all pitch/height joints hold.
        self.place_position, release = self._place_plan()
        self.model.site_pos[self.model.site('place_target').id] = self.place_position
        radius = abs(self.place_position[1])
        over = self.ik([self.origin[0], -radius, height], pitch)
        raised = self.ik([self.origin[0], -radius, self.place_position[2]+.080], .45)
        observe = np.asarray(self.cfg['motion']['scan_pose']).copy()
        if perceived_target is not None:
            observe = self._find_observation_pose(perceived_target)
        self.plans = {
            Phase.RECOGNIZE: [observe], Phase.OPEN: [observe],
            Phase.REACH: [outside, pre, lift, grasp], Phase.GRIP: [grasp],
            Phase.RETRACT: [lift, pre, outside, carry], Phase.ROTATE_RIGHT: [right],
            Phase.EXTEND_LOWER: [over, raised, release], Phase.PLACE: [release],
            Phase.RETURN_STAY: [raised, over, right, np.array([self.stay[0], *carry[1:]]), self.stay.copy()]}
        if perceived_target is not None:
            self.last_plan_target = perceived_target.copy()
            self.last_live_plan_time = self.data.time

    def _advance(self):
        previous = self.phase
        super()._advance()
        if self.phase == Phase.ROTATE_RIGHT:
            self.rotation_object_height = float(self.object_positions[self.selected, 2])
            self.rotation_eef_height = float(self.data.site_xpos[self.eef, 2])
            self.rotation_start_height = self.rotation_object_height
        if previous == Phase.ROTATE_RIGHT:
            self.rotation_complete = True
            self.rotation_end_height = float(self.object_positions[self.selected, 2])
        if self.phase == Phase.OPEN:
            self.mission_history.append('MANIPULATE')

    def _recognition_frame(self, fresh):
        if self.phase != Phase.RECOGNIZE or not fresh:
            return
        arrived = np.linalg.norm(self.data.qpos[self.arm_q]-self.goal) < self.cfg['joint_tolerance']
        if self.recognition_stage == 0:
            self.fresh_overview_frames = self.fresh_overview_frames+1 if arrived and self.visible.all() else 0
            self.overview_confirmed = self.fresh_overview_frames >= self.cfg['perception']['stable_frames']
        else:
            self.target_view_frames = self.target_view_frames+1 if arrived and self.visible[self.selected] else 0

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('Expected four finite manipulator actions; base is fixed')
        action = np.clip(action, -1, 1)
        if self.phase == Phase.ROTATE_RIGHT:
            action = action.copy()
            action[1:] = 0.  # The learned residual may not lower the held payload.
            if abs(self.data.qpos[self.arm_q[0]]+math.pi/2) < .03:
                action[0] = 0.  # Deterministic settle before the descent gate.
        if self.phase >= Phase.EXTEND_LOWER and not self.rotation_complete:
            self.failure_reason = 'descent_before_rotation'
            return self._observation(), -20., True, False, self._info()
        if self.phase == Phase.REACH:
            sensor = self.cfg['perception']
            age = self.data.time-self.cache_time[self.selected]
            if not self.vis_valid[self.selected] or age > sensor['pose_max_age_before_reach_s']:
                self.failure_reason = 'stale_rgb_target'
                return self._observation(), -20., True, False, self._info()
            changed = self.last_plan_target is not None and np.linalg.norm(self.perceived[self.selected]-self.last_plan_target) > sensor['replan_position_change_m']
            if changed and self.visible[self.selected] and self.data.time-self.last_live_plan_time > sensor['replan_min_interval_s']:
                try:
                    self._plan(self.perceived[self.selected])
                    self._check_paths()
                    self.live_replans += 1
                except ValueError:
                    self.failure_reason = 'unsafe_rgb_replan'
                    return self._observation(), -20., True, False, self._info()
        observation, reward, done, truncated, info = self._arm_step(action)
        if not done and not truncated and self.phase == Phase.RECOGNIZE and self.recognition_stage == 0 and self.overview_confirmed:
            try:
                observe = self._find_observation_pose(self.perceived[self.selected])
                self.plans[Phase.RECOGNIZE] = [observe]
                self.plans[Phase.OPEN] = [observe]
                self.recognition_stage = 1
                self.stable = self.vision_stable = 0
                self.mission_history.append('REOBSERVE_TARGET')
                observation, info = self._observation(), self._info()
            except ValueError:
                self.failure_reason = 'no_safe_rgb_observation_pose'
                return self._observation(), reward-20, True, False, self._info()
        return observation, reward, done, truncated, info

    def _observation(self):
        bilateral, deck, _, _ = self._contacts()
        selected = self.perceived[self.selected]
        eef = self.data.site_xpos[self.eef]
        sensor = self.cfg['perception']
        age = np.minimum(self.data.time-self.cache_time, sensor['cache_max_age_seconds'])
        values = [self.data.qpos[self.arm_q], self.data.qvel[self.arm_v]*.1,
                  self.data.qpos[self.finger_q], eef, self.goal, np.eye(9)[self.phase],
                  [self.waypoint/max(1, len(self.plans[self.phase])-1)],
                  self.perceived.ravel(), self.vis_valid.astype(float), np.eye(self.object_count)[self.selected],
                  selected, selected-eef if self.vis_valid[self.selected] else np.zeros(3),
                  self.place_position, [bilateral, deck], self.prev_action,
                  np.where(self.vis_valid[:, None], self.pose_quaternions, 0.).ravel(),
                  self.pnp_errors, [min(40., self.data.time-self.last_live_plan_time)],
                  np.eye(2)[self.recognition_stage], self.visible.astype(float), age/sensor['cache_max_age_seconds']]
        return np.concatenate(values).astype(np.float32)

    def _info(self):
        info = super()._info()
        target = self.initial_positions[self.selected]
        info.update(model_version='omx_turtlebot3_v5', base_fixed=True, object_count=2,
                    active_shelf_level=2, marker_ids=[1, 2], base_position=self.data.body('mobile_base').xpos.tolist(),
                    layout_attempts=self.layout_attempts, initial_object_positions=self.initial_positions.tolist(),
                    object_yaws=self.object_yaws.tolist(), support_heights=self.support_heights.tolist(),
                    target_x=float(target[0]), target_y=float(target[1]), target_z=float(target[2]),
                    overview_confirmed=self.overview_confirmed, distinct_overview_frames=self.fresh_overview_frames,
                    target_view_frames=self.target_view_frames, recognition_stage='BOTH' if self.recognition_stage == 0 else 'TARGET',
                    close_range_target_rgb_updates=self.target_rgb_updates, live_rgb_replans=self.live_replans,
                    layout_rejections=self.layout_rejections.copy(), mission_history=self.mission_history.copy(),
                    rotation_complete=self.rotation_complete, rotation_start_height=self.rotation_start_height,
                    rotation_end_height=self.rotation_end_height, planned_transport_height=self.planned_transport_height,
                    max_rotation_object_height_error=self.max_rotation_object_height_error,
                    max_rotation_eef_height_error=self.max_rotation_eef_height_error)
        return info

    def marker_visibility(self):
        sensor = self.cfg['perception']
        fx, fy, cx, cy = sensor['intrinsics']
        width, height = sensor['image_size']
        camera = self.data.cam_xpos[self.camera_id]
        rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        result = np.zeros(self.object_count, dtype=bool)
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
        if self.steps-self.last_rgb_step < self.cfg['perception']['sample_every_steps']:
            self._recognition_frame(False)
            self._refresh_validity()
            return
        self.last_rgb_step = self.steps
        sensor = self.cfg['perception']
        geometric = self.marker_visibility()
        self.visible = np.zeros(self.object_count, dtype=bool)
        camera = self.data.cam_xpos[self.camera_id]
        rotation = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        optical_to_world = rotation @ np.diag([1., -1., -1.])
        for i in np.flatnonzero(geometric):
            if self.np_random.random() < sensor['dropout_probability']:
                continue
            world = self.marker_local[:4] @ self.data.xmat[self.obj_b[i]].reshape(3, 3).T+self.data.xpos[self.obj_b[i]]
            local = (world-camera) @ optical_to_world
            projected = local @ self.intrinsics.T
            corners = projected[:, :2]/projected[:, 2:]
            corners += self.np_random.normal(0, sensor['corner_noise_px'], corners.shape)
            estimate = self.estimate_marker_pose(corners)
            if estimate is None:
                continue
            r, t, error = estimate
            cube_rotation = optical_to_world @ r @ self.object_to_marker_rotation.T
            centre = camera+optical_to_world @ t-cube_rotation @ self.object_to_marker_translation
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, cube_rotation.ravel())
            self.cache[i] = centre
            self.pose_quaternions[i] = quaternion[[1, 2, 3, 0]]
            self.pnp_errors[i] = error
            self.cache_time[i] = self.data.time
            self.visible[i] = True
            if i == self.selected and self.recognition_stage == 1:
                self.target_rgb_updates += 1
        self._recognition_frame(True)
        self._refresh_validity()

    def _arm_step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError('Expected four finite residual joint actions')
        action = np.clip(action, -1, 1)
        self.steps += 1
        self.phase_steps += 1
        self._sense()
        old_phase, old_waypoint = self.phase, self.waypoint
        old_error = np.linalg.norm(self.data.qpos[self.arm_q]-self.goal)
        scale = self.cfg['joint_step']
        difference = self.goal-self.arm_target
        reference = difference/max(scale, float(np.max(np.abs(difference))))
        # Joint-space reference provides a collision-aware staged skill scaffold;
        # PPO learns bounded corrections, not the discrete safety/mission order.
        delta = scale*np.clip(reference+self.cfg['residual_scale']*action, -1, 1)
        if self.phase in (Phase.REACH, Phase.GRIP) and not self.vis_valid[self.selected]:
            delta[:] = 0.  # Hold on invalid target; no fallback ID.
        self.arm_target = np.clip(self.arm_target+delta, self.low, self.high)
        if self.phase == Phase.RECOGNIZE:
            gripper = 0.
        elif Phase.GRIP <= self.phase <= Phase.EXTEND_LOWER:
            gripper = self.cfg['gripper_close']
        else:
            gripper = self.cfg['gripper_open']
        if self.phase == Phase.RETURN_STAY and self.waypoint == len(self.plans[self.phase])-1:
            gripper = 0.
        self.data.ctrl[:] = np.r_[self.arm_target, gripper]
        # Only the simulator integrates positions after reset; NO software object attachment.
        mujoco.mj_step(self.model, self.data, nstep=self.cfg['frame_skip'])
        mujoco.mj_forward(self.model, self.data)
        bilateral, deck, collision, wrong = self._contacts()
        rotation_height_error = 0.
        if self.phase == Phase.ROTATE_RIGHT:
            object_error = abs(float(self.object_positions[self.selected, 2])-self.rotation_object_height)
            eef_error = abs(float(self.data.site_xpos[self.eef, 2])-self.rotation_eef_height)
            self.max_rotation_object_height_error = max(self.max_rotation_object_height_error, object_error)
            self.max_rotation_eef_height_error = max(self.max_rotation_eef_height_error, eef_error)
            rotation_height_error = max(object_error, eef_error)
        error = np.linalg.norm(self.data.qpos[self.arm_q]-self.goal)
        arrived = error < self.cfg['joint_tolerance']
        reward = 5*(old_error-error)-.005-.003*float(np.square(action).sum())
        reward -= .002*float(np.square(action-self.prev_action).sum())
        self.prev_action = action.copy()
        terminated = truncated = False

        if collision > .004:
            self.failure_reason, terminated, reward = 'arm_collision', True, reward-15
        elif rotation_height_error > self.cfg['motion']['rotation_height_tolerance']:
            self.failure_reason, terminated, reward = 'rotation_height_drift', True, reward-15
        elif wrong:
            self.failure_reason, terminated, reward = 'wrong_object_contact', True, reward-15
        elif not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            self.failure_reason, terminated, reward = 'nonfinite_physics', True, reward-20
        elif self.had_grasp and self.phase <= Phase.EXTEND_LOWER:
            self.lost_grasp_steps = 0 if bilateral else self.lost_grasp_steps+1
            if self.lost_grasp_steps > 15:
                self.failure_reason, terminated, reward = 'object_dropped', True, reward-15

        # Disturbing a non-requested object is always a failure.
        other = np.arange(self.object_count) != self.selected
        if np.any(np.linalg.norm((self.object_positions-self.initial_positions)[other], axis=1) > .020):
            self.failure_reason, terminated, reward = 'non_target_displaced', True, reward-10

        if not terminated:
            last = self.waypoint == len(self.plans[self.phase])-1
            if arrived and not last:
                self.waypoint += 1
                reward += 1.
            elif last:
                ready = arrived
                if self.phase == Phase.RECOGNIZE:
                    ready &= self.recognition_stage == 1 and self.target_view_frames >= self.cfg['perception']['stable_frames'] and self.vision_stable >= self.cfg['perception']['stable_frames']
                elif self.phase == Phase.OPEN:
                    ready &= bool(np.all(self.data.qpos[self.finger_q] > .017))
                elif self.phase == Phase.REACH:
                    ready &= np.linalg.norm(self.data.site_xpos[self.eef]-(self.object_positions[self.selected]+[0, 0, self.cfg['grasp_offset_z']])) < self.cfg['position_tolerance']
                elif self.phase == Phase.GRIP:
                    ready &= bilateral
                elif self.phase == Phase.RETRACT:
                    ready &= bilateral and self.object_positions[self.selected, 0] < self.cfg['scene_layout']['shelf_position'][0]-.285/2-.025
                elif self.phase == Phase.ROTATE_RIGHT:
                    ready &= bilateral and abs(self.data.qpos[self.arm_q[0]]+math.pi/2) < self.cfg['motion']['rotation_yaw_tolerance']
                    ready &= abs(self.data.qvel[self.arm_v[0]]) < self.cfg['motion']['rotation_velocity_tolerance']
                elif self.phase == Phase.EXTEND_LOWER:
                    ready &= bilateral
                elif self.phase == Phase.PLACE:
                    v = self.data.qvel[self.obj_v[self.selected]:self.obj_v[self.selected]+6]
                    ready &= deck and not bilateral and np.linalg.norm(v[:3]) < .012 and np.linalg.norm(v[3:]) < .12
                    ready &= np.all(self.data.qpos[self.finger_q] > .017)
                elif self.phase == Phase.RETURN_STAY:
                    ready &= self.placed and deck and np.max(np.abs(self.data.qpos[self.arm_q]-self.stay)) < .04
                self.stable = self.stable+1 if ready else 0
                if self.stable >= self.cfg['stable_steps']:
                    if self.phase == Phase.RECOGNIZE:
                        try:
                            # Use the valid/noisy recognition result for the live
                            # mission plan, not the simulator's hidden box pose.
                            self._plan(self.perceived[self.selected])
                        except ValueError:
                            self.failure_reason, terminated, reward = 'unreachable_perception_target', True, reward-5
                    if self.phase == Phase.GRIP:
                        self.had_grasp = True
                    if self.phase == Phase.PLACE:
                        self.placed = True
                    if self.phase == Phase.RETURN_STAY:
                        self.success, terminated, reward = True, True, reward+50
                    elif not terminated:
                        self._advance()
                        reward += 8.
            if self.phase_steps >= self.cfg['phase_timeout_steps']:
                self.failure_reason, truncated, reward = 'phase_timeout', True, reward-5
            elif self.steps >= self.cfg['max_episode_steps']:
                self.failure_reason, truncated, reward = 'episode_timeout', True, reward-5
        info = self._info()
        info.update(collision_depth=collision, phase_changed=self.phase != old_phase,
                    waypoint_changed=self.waypoint != old_waypoint)
        return self._observation(), float(reward), terminated, truncated, info
