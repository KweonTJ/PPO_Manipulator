"""Random xyz/upright yaw with physical supports and RGB-corner PnP feedback.

The synthetic RGB sensor projects marker corners, adds pixel noise and solves
PnP. Neither cube centre nor orientation is copied into the policy's pose cache.
Training is conditioned on camera visibility and sampled joint-path clearance.
"""
import math

import cv2
import mujoco
import numpy as np

from .omx_turtlebot3_shelf_env import Phase, ROOT
from .omx_turtlebot3_v2_env import MissionStage
from .omx_turtlebot3_v3_env import OmxTurtlebot3V3Env


class OmxTurtlebot3V4Env(OmxTurtlebot3V3Env):
    OBS_FIELDS = OmxTurtlebot3V3Env.OBS_FIELDS + [
        ('perceived_object_quaternions_xyzw', 16), ('pnp_reprojection_error_px', 4),
        ('time_since_live_target_plan', 1)]

    def __init__(self, config_path=None, render_mode=None):
        super().__init__(config_path or ROOT/'configs/omx_turtlebot3_v4.yaml', render_mode)
        self.pedestals = np.array([self.model.geom(f'object_{i}_pedestal').id for i in range(1, 5)])
        self.pedestal_mocap = np.array([self.model.body(f'pedestal_{i}').mocapid[0] for i in range(1, 5)])
        s = self.cfg['perception']['marker_size']/2
        self.pnp_points = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
        # Verified against the logical corners decoded from the rendered IDs.
        self.object_to_marker_rotation = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
        self.object_to_marker_translation = np.array([-self.cfg['scene_layout']['object_size'][0]/2-.0004, 0., 0.])
        self.marker_local[:, 0] = self.object_to_marker_translation[0]
        fx, fy, cx, cy = self.cfg['perception']['intrinsics']
        self.intrinsics = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])

    def reset(self, *, seed=None, options=None):
        self.pose_quaternions = np.zeros((4, 4))
        self.pnp_errors = np.full(4, self.cfg['perception']['reprojection_limit_px'])
        self.last_rgb_step = -100
        self.last_live_plan_time = 0.
        self.live_replans = self.layout_attempts = 0
        self.target_rgb_updates = 0
        self.fresh_overview_frames = 0
        self.object_yaws = np.zeros(4)
        self.support_heights = np.zeros(4)
        self.layout_rejections = {}
        self.last_plan_target = None
        super().reset(seed=seed, options=options)
        cfg, layout = self.cfg['randomization'], self.cfg['scene_layout']
        selected = self.selected
        accepted = np.zeros(4, dtype=bool)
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
            for i in range(4):
                try:
                    self.selected = i
                    self._plan()
                    self._check_paths()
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
            for i in range(4):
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
        # mocap fixtures must match the randomized layout in every path check.
        mujoco.mj_resetDataKeyframe(self.model, self.scratch, 0)
        self.scratch.mocap_pos[:] = self.data.mocap_pos
        self.scratch.mocap_quat[:] = self.data.mocap_quat
        self.scratch.qpos[[self.base_q, self.lateral_q]] = self.planning_xy
        self.scratch.qpos[self.yaw_q] = self.planning_yaw
        self.scratch.qpos[self.arm_q] = q
        self.scratch.qpos[self.finger_q] = self.cfg['gripper_open'] if finger_open else .0035
        mujoco.mj_forward(self.model, self.scratch)
        return [(self.model.geom(c.geom1).name, self.model.geom(c.geom2).name, float(c.dist))
                for c in self.scratch.contact if c.dist < -.001 and
                ((int(c.geom1) in self._arm_geom_ids and int(c.geom2) in self._static_geom_ids) or
                 (int(c.geom2) in self._arm_geom_ids and int(c.geom1) in self._static_geom_ids))]

    def _plan(self, perceived_target=None):
        if self.stage == MissionStage.MANIPULATE:
            self.planning_xy = self.data.qpos[[self.base_q, self.lateral_q]].copy()
            self.planning_yaw = float(self.data.qpos[self.yaw_q])
        target = (self.initial_positions[self.selected] if perceived_target is None else perceived_target).copy()
        target[2] += self.cfg['grasp_offset_z']
        upper_floor = self.cfg['scene_layout']['shelf_position'][2]+.028+self.cfg['scene_layout']['shelf_stack_pitch']
        lower = target[2] < upper_floor
        motion = self.cfg['motion']
        pitch = motion['lower_pick_pitch'] if lower else motion['upper_pick_pitch']
        grasp = self.ik(target, pitch)
        if self.configuration_collisions(grasp):
            raise ValueError('grasp_collision')
        bearing = grasp[0]
        carry = self.ik([self.origin[0]+.155*np.cos(bearing), .155*np.sin(bearing), .350], 0.)
        right = carry.copy(); right[0] = -math.pi/2
        if lower:
            lift = self.ik(target+[0, 0, motion['lower_lift']], pitch)
            outside = self.ik([.095, target[1], .285], 0.)
            lift_z = target[2]+motion['lower_lift']
            corridor = [self.ik([x, target[1], max(z, lift_z)], angle)
                        for x, z, angle in motion['lower_exit_corridor']]
            reach = [outside, *reversed(corridor), lift, grasp]
            retract = [lift, *corridor, outside, carry]
        else:
            outside = self.ik([.095, target[1], .350], 0.)
            lift = self.ik(target+[0, 0, motion['upper_lift']], pitch)
            pre = self.ik([target[0]-.045, target[1], target[2]+motion['upper_lift']], pitch)
            reach, retract = [outside, pre, lift, grasp], [lift, pre, outside, carry]
        self.place_position, release = self._place_plan()
        self.model.site_pos[self.model.site('place_target').id] = self.place_position
        radius = abs(self.place_position[1])
        over = self.ik([self.origin[0], -radius, .290], 0.)
        raised = self.ik([self.origin[0], -radius, self.place_position[2]+.080], .45)
        observe = self.scan_pose.copy(); observe[0] = 0.
        if perceived_target is not None:
            observe = self._find_observation_pose(perceived_target)
        self.plans = {
            Phase.RECOGNIZE: [observe], Phase.OPEN: [observe], Phase.REACH: reach,
            Phase.GRIP: [grasp], Phase.RETRACT: retract, Phase.ROTATE_RIGHT: [right],
            Phase.EXTEND_LOWER: [over, raised, release], Phase.PLACE: [release],
            Phase.RETURN_STAY: [raised, over, right, np.array([self.stay[0], *carry[1:]]), self.stay.copy()]}
        if perceived_target is not None:
            self.last_plan_target = perceived_target.copy()
            self.last_live_plan_time = self.data.time

    def _find_observation_pose(self, target):
        """Look at the perceived target after driving, before opening/reaching.

        Uses only the estimated marker/cube pose and known robot/shelf geometry.
        This reacquisition avoids trusting the noisy 50 cm survey for the grasp.
        """
        target = np.asarray(target)
        quaternion = self.pose_quaternions[self.selected]
        object_rotation = np.eye(3)
        if np.linalg.norm(quaternion) > .9:
            mujoco.mju_quat2Mat(object_rotation.ravel(), quaternion[[3, 0, 1, 2]])
        marker = self.marker_local[:4] @ object_rotation.T+target
        yaw = math.atan2(target[1]-self.origin[1], target[0]-self.origin[0])
        start = np.asarray(self.cfg['motion']['scan_pose'])
        best = None
        width, height = self.cfg['perception']['image_size']
        for a in (-.3, 0., .3, .55, .8):
            for b in (.3, .6, .9, 1.1):
                for pitch in (-.1, .1, .3, .5, .7, .9, 1.1):
                    q = np.array([yaw, a, b, pitch-a-b])
                    if np.any(q < self.low) or np.any(q > self.high) or self.configuration_collisions(q):
                        continue
                    camera = self.scratch.cam_xpos[self.camera_id]
                    rotation = self.scratch.cam_xmat[self.camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
                    local = (marker-camera) @ rotation
                    if np.any(local[:, 2] < .07):
                        continue
                    uv = local @ self.intrinsics.T; uv = uv[:, :2]/uv[:, 2:]
                    if np.any(uv < 5) or np.any(uv[:, 0] > width-5) or np.any(uv[:, 1] > height-5):
                        continue
                    score = np.linalg.norm(uv.mean(axis=0)-self.intrinsics[:2, 2])+.5*np.linalg.norm(q-start)
                    if best is not None and score >= best[0]:
                        continue
                    if any(self.configuration_collisions(start+(q-start)*f) for f in np.linspace(0, 1, 7)):
                        continue
                    best = score, q
        if best is None:
            raise ValueError('no_safe_rgb_observation_pose')
        return best[1]

    def _check_paths(self):
        previous = self.plans[Phase.OPEN][0]
        samples = self.cfg['randomization']['path_check_samples']
        for phase in list(Phase)[2:]:
            opened = not Phase.GRIP <= phase <= Phase.EXTEND_LOWER
            for target in self.plans[phase]:
                for fraction in np.linspace(0, 1, samples):
                    if self.configuration_collisions(previous+(target-previous)*fraction, finger_open=opened):
                        raise ValueError('joint_path_collision')
                previous = target

    def _sense(self):
        self._heading_sample()
        if self.steps-self.last_rgb_step < self.cfg['perception']['sample_every_steps']:
            self._survey_gate(False)
            self._refresh_validity()
            return
        self.last_rgb_step = self.steps
        sensor = self.cfg['perception']
        geometric = self.marker_visibility()
        self.visible = np.zeros(4, dtype=bool)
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
            if i == self.selected and self.stage == MissionStage.MANIPULATE:
                self.target_rgb_updates += 1
        self._survey_gate(True)
        self._refresh_validity()

    def _survey_gate(self, fresh):
        if self.stage == MissionStage.SCAN_ALL and not self.aligning:
            if fresh:
                arrived = np.linalg.norm(self.data.qpos[self.arm_q]-self.scan_pose) < self.cfg['joint_tolerance']
                self.fresh_overview_frames = self.fresh_overview_frames+1 if self.visible.all() and arrived else 0
            # The inherited gate runs at 50 Hz; never count a reused 10 Hz image
            # as a distinct survey frame.
            self.stage_stable = max(0, self.fresh_overview_frames-1)

    def estimate_marker_pose(self, corners):
        corners = np.asarray(corners, dtype=np.float64)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return None
        try:
            result = cv2.solvePnPGeneric(self.pnp_points, corners, self.intrinsics,
                                         np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error:
            return None
        if not result[0]:
            return None
        best = None
        for rvec, tvec in zip(result[1], result[2]):
            rotation, _ = cv2.Rodrigues(rvec)
            t = tvec.ravel()
            if not np.isfinite(t).all() or t[2] <= 0 or rotation[:, 2] @ t >= 0:
                continue
            prediction, _ = cv2.projectPoints(self.pnp_points, rvec, tvec, self.intrinsics, np.zeros(5))
            error = float(np.sqrt(np.mean(np.square(prediction.reshape(4, 2)-corners))))
            if error <= self.cfg['perception']['reprojection_limit_px'] and (best is None or error < best[2]):
                best = rotation, t, error
        return best

    def _refresh_validity(self):
        self.vis_valid = self.data.time-self.cache_time <= self.cfg['perception']['cache_max_age_seconds']
        self.perceived = np.where(self.vis_valid[:, None], self.cache, 0.)
        recent = self.data.time-self.cache_time[self.selected] <= .2
        self.vision_stable = self.vision_stable+1 if self.vis_valid.all() and recent else 0

    def step(self, action):
        if self.stage == MissionStage.MANIPULATE and self.phase == Phase.REACH:
            sensor = self.cfg['perception']
            age = self.data.time-self.cache_time[self.selected]
            if not self.vis_valid[self.selected] or age > sensor['pose_max_age_before_reach_s']:
                self.failure_reason = 'stale_rgb_target'
                return self._observation(), -20., True, False, self._info()
            changed = self.last_plan_target is not None and np.linalg.norm(self.perceived[self.selected]-self.last_plan_target) > sensor['replan_position_change_m']
            if changed and self.visible[self.selected] and self.data.time-self.last_live_plan_time > sensor['replan_min_interval_s']:
                old = self.plans
                try:
                    self._plan(self.perceived[self.selected])
                    self._check_paths()
                    self.live_replans += 1
                except ValueError:
                    self.plans = old
                    self.failure_reason = 'unsafe_rgb_replan'
                    return self._observation(), -20., True, False, self._info()
        old_stage = self.stage
        observation, reward, done, truncated, info = super().step(action)
        if old_stage != MissionStage.MANIPULATE and self.stage == MissionStage.MANIPULATE:
            self.planning_xy = self.data.qpos[[self.base_q, self.lateral_q]].copy()
            self.planning_yaw = float(self.data.qpos[self.yaw_q])
            try:
                observe = self._find_observation_pose(self.perceived[self.selected])
                self.plans[Phase.RECOGNIZE] = [observe]
                self.plans[Phase.OPEN] = [observe]
                observation = self._observation()
            except ValueError:
                self.failure_reason = 'no_safe_rgb_observation_pose'
                return self._observation(), reward-20, True, False, self._info()
        return observation, reward, done, truncated, info

    def _observation(self):
        return np.r_[super()._observation(), np.where(self.vis_valid[:, None], self.pose_quaternions, 0.).ravel(),
                     self.pnp_errors, min(40., self.data.time-self.last_live_plan_time)].astype(np.float32)

    def _info(self):
        info = super()._info()
        target = self.initial_positions[self.selected]
        info.update(model_version='omx_turtlebot3_v4', layout_attempts=self.layout_attempts,
                    target_x=float(target[0]), target_y=float(target[1]), target_z=float(target[2]),
                    initial_object_positions=self.initial_positions.tolist(), object_yaws=self.object_yaws.tolist(),
                    support_heights=self.support_heights.tolist(), layout_rejections=self.layout_rejections.copy(),
                    close_range_target_rgb_updates=self.target_rgb_updates,
                    distinct_overview_frames=self.fresh_overview_frames,
                    live_rgb_replans=self.live_replans, pnp_reprojection_errors=self.pnp_errors.tolist())
        return info
