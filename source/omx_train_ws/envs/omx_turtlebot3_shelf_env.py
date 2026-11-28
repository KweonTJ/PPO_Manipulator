"""Contact-only, stationary-base, nine-phase shelf-to-follower residual PPO task.

Independent of ArmRandomizedGraspEnv and its checkpoints. Perception is explicitly
a pose-sensor surrogate; it does not claim to train/validate an ArUco detector.
"""
from __future__ import annotations

from enum import IntEnum
from pathlib import Path
import math

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from scipy.optimize import least_squares
import yaml

ROOT = Path(__file__).resolve().parents[1]


class Phase(IntEnum):
    RECOGNIZE = 0
    OPEN = 1
    REACH = 2
    GRIP = 3
    RETRACT = 4
    ROTATE_RIGHT = 5
    EXTEND_LOWER = 6
    PLACE = 7
    RETURN_STAY = 8


class OmxTurtlebot3ShelfEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}
    OBS_FIELDS = [('joint_position', 4), ('joint_velocity', 4), ('finger_position', 2),
                  ('eef_position', 3), ('joint_goal', 4), ('phase_onehot', 9),
                  ('waypoint_fraction', 1), ('perceived_object_positions', 12),
                  ('perception_valid', 4), ('requested_id_onehot', 4),
                  ('selected_position', 3), ('selected_minus_eef', 3),
                  ('place_position', 3), ('bilateral_and_deck_contact', 2),
                  ('previous_action', 4)]

    def __init__(self, config_path=None, render_mode=None):
        super().__init__()
        self.config_path = Path(config_path or ROOT/'configs/omx_turtlebot3.yaml')
        self.cfg = yaml.safe_load(self.config_path.read_text())
        self.model = mujoco.MjModel.from_xml_path(str(ROOT/self.cfg['scene']))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.stay = np.array(self.cfg['stay'], dtype=float)
        self.arm_q = np.array([self.model.joint(f'joint{i}').qposadr[0] for i in range(1, 5)])
        self.arm_v = np.array([self.model.joint(f'joint{i}').dofadr[0] for i in range(1, 5)])
        self.finger_q = np.array([self.model.joint(f'gripper_{s}_joint').qposadr[0] for s in ('left', 'right')])
        self.obj_q = np.array([self.model.joint(f'object_{i}_free').qposadr[0] for i in range(1, 5)])
        self.obj_v = np.array([self.model.joint(f'object_{i}_free').dofadr[0] for i in range(1, 5)])
        self.obj_b = np.array([self.model.body(f'object_{i}').id for i in range(1, 5)])
        self.obj_g = np.array([self.model.geom(f'object_{i}_geom').id for i in range(1, 5)])
        self.pad_g = np.array([self.model.geom(f'{s}_finger_pad').id for s in ('left', 'right')])
        self.eef = self.model.site('end_effector').id
        self.low = self.model.actuator_ctrlrange[:4, 0]+self.cfg['joint_margin']
        self.high = self.model.actuator_ctrlrange[:4, 1]-self.cfg['joint_margin']
        self.origin = self.model.body('link2').pos.copy()
        self.shoulder_z = self.origin[2]+.0595
        self.deck_geom = self.model.geom('follower_follower_base_link_collision_0').id
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(sum(n for _, n in self.OBS_FIELDS),), dtype=np.float32)
        self.action_space = spaces.Box(-1., 1., shape=(4,), dtype=np.float32)
        self.render_mode, self.renderer = render_mode, None
        self._ik_cache = {}
        self._arm_geom_ids = set(np.flatnonzero(self.model.geom_contype == 2))
        self._static_geom_ids = set(np.flatnonzero(self.model.geom_contype == 1))

    def fk(self, q):
        yaw, a, b, c = q
        t, p = a+b, a+b+c
        radius = .024*np.cos(a)+.128*np.sin(a)+.124*np.cos(t)+.126*np.cos(p)
        z = self.shoulder_z+.128*np.cos(a)-.024*np.sin(a)-.124*np.sin(t)-.126*np.sin(p)
        return np.array([self.origin[0]+radius*np.cos(yaw), self.origin[1]+radius*np.sin(yaw), z])

    def ik(self, target, pitch=0.):
        target = np.asarray(target, dtype=float)
        key = (*np.round(target, 6), round(pitch, 6))
        if key in self._ik_cache:
            return self._ik_cache[key].copy()
        yaw = math.atan2(target[1]-self.origin[1], target[0]-self.origin[0])
        if not self.low[0] <= yaw <= self.high[0]:
            raise ValueError('Target bearing outside joint1 limits')
        best = None
        for seed in ([.8, .4, -1.2], [1.3, -.3, -.5], [-.3, .8, -.5]):
            solution = least_squares(lambda v: np.r_[20*(self.fk([yaw, *v])-target), sum(v)-pitch],
                                     np.clip(seed, self.low[1:], self.high[1:]),
                                     bounds=(self.low[1:], self.high[1:]), max_nfev=80)
            q = np.r_[yaw, solution.x]
            error = np.linalg.norm(self.fk(q)-target)
            score = error+abs(sum(q[1:])-pitch)*.1
            if best is None or score < best[0]:
                best = score, error, q
            if error < .0002 and abs(sum(q[1:])-pitch) < .005:
                break
        _, error, q = best
        if error > .001 or abs(sum(q[1:])-pitch) > .01:
            raise ValueError(f'Unreachable target {target.tolist()}, pitch={pitch}, error={error:.4f}')
        self._ik_cache[key] = q
        return q.copy()

    def configuration_collisions(self, q, *, finger_open=True):
        """Endpoint preflight against actual static geometry, no object teleport."""
        mujoco.mj_resetDataKeyframe(self.model, self.scratch, 0)
        self.scratch.qpos[self.arm_q] = q
        self.scratch.qpos[self.finger_q] = self.cfg['gripper_open'] if finger_open else .0035
        mujoco.mj_forward(self.model, self.scratch)
        contacts = []
        for c in self.scratch.contact:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist < -.001 and ((a in self._arm_geom_ids and b in self._static_geom_ids) or
                                  (b in self._arm_geom_ids and a in self._static_geom_ids)):
                contacts.append((self.model.geom(a).name, self.model.geom(b).name, float(c.dist)))
        return contacts

    def _place_plan(self):
        """Largest collision-free radius at release height within a safe deck inset.

        Not an impossible demand to stay at the arm's straight-line maximum while
        also changing height. Joint and deck margins constrain maximum extension.
        """
        layout = self.cfg['scene_layout']
        pitch = .45
        sx, _, sz = layout['object_size']
        z = layout['follower_deck_z']+(sz*np.cos(pitch)+sx*np.sin(pitch))/2+.002+self.cfg['grasp_offset_z']*np.cos(pitch)
        centre_y = layout['follower_position'][1]
        # Keep the box well inside the support footprint. Search outermost first.
        for radius in np.arange(min(.34, -centre_y+.065), max(.23, -centre_y-.065)-.0001, -.002):
            position = np.array([self.origin[0], -radius, z])
            try:
                q = self.ik(position, pitch)
            except ValueError:
                continue
            if not self.configuration_collisions(q, finger_open=False):
                return position, q
        raise ValueError('No collision-free follower release pose; fix placement before training')

    def _plan(self, perceived_target=None):
        target = (self.initial_positions[self.selected] if perceived_target is None else perceived_target).copy()
        target[2] += self.cfg['grasp_offset_z']
        # Lower-level pitch is experimental; endpoint collision check rejects it
        # when the camera or forearm cannot clear the upper floor.
        pitch = 0. if self.levels[self.selected] == 2 else .8
        grasp = self.ik(target, pitch)
        if self.configuration_collisions(grasp):
            raise ValueError('Pick pose collides with shelf/chassis/camera envelope')
        bearing = grasp[0]
        observe = np.array([0., -.35, .65, -.30])
        clear = self.ik([.075, target[1], .320], 0.)
        pre = self.ik([target[0]-.045, target[1], target[2]+.045], pitch)
        lift = self.ik(target+[0, 0, .065], pitch)
        retract = self.ik([.065, target[1], .315], 0.)
        carry = self.ik([self.origin[0]+.155*np.cos(bearing), .155*np.sin(bearing), .350], 0.)
        right = carry.copy()
        right[0] = -math.pi/2
        self.place_position, release = self._place_plan()
        self.model.site_pos[self.model.site('place_target').id] = self.place_position
        radius = abs(self.place_position[1])
        over = self.ik([self.origin[0], -radius, .290], 0.)
        raised = self.ik([self.origin[0], -radius, self.place_position[2]+.080], .45)
        # Additional gates prevent a diagonal cut through the shelf or a low sweep
        # across the follower. Every waypoint is tracked dynamically, not set in qpos.
        self.plans = {
            Phase.RECOGNIZE: [observe], Phase.OPEN: [observe],
            Phase.REACH: [clear, pre, grasp], Phase.GRIP: [grasp],
            Phase.RETRACT: [lift, retract, carry], Phase.ROTATE_RIGHT: [right],
            Phase.EXTEND_LOWER: [over, raised, release], Phase.PLACE: [release],
            Phase.RETURN_STAY: [raised, over, right, np.array([self.stay[0], *carry[1:]]), self.stay.copy()],
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.phase, self.waypoint = Phase.RECOGNIZE, 0
        self.steps = self.phase_steps = self.stable = self.vision_stable = 0
        self.max_phase = 0
        self.phase_history = [self.phase.name]
        self.success = False
        self.failure_reason = ''
        self.had_grasp = self.placed = False
        self.lost_grasp_steps = 0
        self.prev_action = np.zeros(4)
        self.arm_target = self.stay.copy()
        self.vis_valid = np.zeros(4, dtype=bool)
        self.perceived = np.zeros((4, 3))
        layout = self.cfg['scene_layout']
        # IDs are shuffled across shelf levels/left-right positions every episode.
        slots = [(level, y) for level in (1, 2) for y in layout['object_y']]
        order = self.np_random.permutation(4)
        self.levels = np.array([slots[i][0] for i in order])
        positions = []
        for i, slot in enumerate(order):
            level, y = slots[slot]
            x = layout['lower_object_x'] if level == 1 else layout['object_x']
            xy = np.array([x, y])+self.np_random.uniform(-layout['position_jitter'], layout['position_jitter'], 2)
            pos = np.r_[xy, layout['shelf_position'][2]+.028+(level-1)*layout['shelf_stack_pitch']+layout['object_size'][2]/2+.0003]
            positions.append(pos)
            self.data.qpos[self.obj_q[i]:self.obj_q[i]+7] = np.r_[pos, 1, 0, 0, 0]
        self.initial_positions = np.array(positions)
        allowed = np.flatnonzero(np.isin(self.levels, self.cfg['curriculum']['target_levels']))
        if 'target_id' in options:
            value = options['target_id']
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value not in (1, 2, 3, 4):
                raise ValueError('target_id must be an integer ArUco ID 1..4')
            self.selected = int(value)-1
        else:
            self.selected = int(self.np_random.choice(allowed))
        self._plan()
        # No settling steps here: returned reset state is EXACTLY the real Stay.
        self.data.qpos[self.arm_q] = self.stay
        self.data.ctrl[:] = np.r_[self.stay, 0.]
        mujoco.mj_forward(self.model, self.data)
        self.previous_error = np.linalg.norm(self.goal-self.arm_target)
        return self._observation(), self._info()

    @property
    def goal(self):
        return self.plans[self.phase][self.waypoint]

    @property
    def object_positions(self):
        return self.data.xpos[self.obj_b].copy()

    def _contacts(self):
        selected_geom = self.obj_g[self.selected]
        finger_forces = {int(g): 0. for g in self.pad_g}
        deck = False
        collision_depth = 0.
        wrong_grasp = False
        for contact_index, c in enumerate(self.data.contact):
            if c.dist > .0005:
                continue
            a, b = int(c.geom1), int(c.geom2)
            pair = {a, b}
            if selected_geom in pair:
                for finger in pair.intersection(self.pad_g):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, contact_index, force)
                    finger_forces[int(finger)] += max(0., float(force[0]))
                deck |= self.deck_geom in pair
            if pair.intersection(self.pad_g) and (pair.intersection(self.obj_g)-{selected_geom}):
                wrong_grasp = True
            arm_world = ((a in self._arm_geom_ids and b in self._static_geom_ids) or
                         (b in self._arm_geom_ids and a in self._static_geom_ids))
            arm_self = a in self._arm_geom_ids and b in self._arm_geom_ids
            if arm_world or arm_self:
                collision_depth = max(collision_depth, -float(c.dist))
        return all(force > .03 for force in finger_forces.values()), deck, collision_depth, wrong_grasp

    def _sense(self):
        sensor = self.cfg['perception']
        self.vis_valid = self.np_random.random(4) >= sensor['dropout_probability']
        self.perceived = self.object_positions+self.np_random.normal(0, sensor['position_noise_std'], (4, 3))
        # Invalid observations are zero, never silently reused as current poses.
        self.perceived[~self.vis_valid] = 0
        if np.all(self.vis_valid):
            self.vision_stable += 1
        else:
            self.vision_stable = 0

    def _advance(self):
        self.phase = Phase(int(self.phase)+1)
        self.max_phase = max(self.max_phase, int(self.phase))
        self.phase_history.append(self.phase.name)
        self.waypoint = self.phase_steps = self.stable = 0

    def step(self, action):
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
        error = np.linalg.norm(self.data.qpos[self.arm_q]-self.goal)
        arrived = error < self.cfg['joint_tolerance']
        reward = 5*(old_error-error)-.005-.003*float(np.square(action).sum())
        reward -= .002*float(np.square(action-self.prev_action).sum())
        self.prev_action = action.copy()
        terminated = truncated = False

        if collision > .004:
            self.failure_reason, terminated, reward = 'arm_collision', True, reward-15
        elif wrong:
            self.failure_reason, terminated, reward = 'wrong_object_contact', True, reward-15
        elif not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            self.failure_reason, terminated, reward = 'nonfinite_physics', True, reward-20
        elif self.had_grasp and self.phase <= Phase.EXTEND_LOWER:
            self.lost_grasp_steps = 0 if bilateral else self.lost_grasp_steps+1
            if self.lost_grasp_steps > 15:
                self.failure_reason, terminated, reward = 'object_dropped', True, reward-15

        # Disturbing a non-requested object is always a failure.
        other = np.arange(4) != self.selected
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
                    ready &= self.vision_stable >= self.cfg['perception']['stable_frames']
                elif self.phase == Phase.OPEN:
                    ready &= bool(np.all(self.data.qpos[self.finger_q] > .017))
                elif self.phase == Phase.REACH:
                    ready &= np.linalg.norm(self.data.site_xpos[self.eef]-(self.object_positions[self.selected]+[0, 0, self.cfg['grasp_offset_z']])) < self.cfg['position_tolerance']
                elif self.phase == Phase.GRIP:
                    ready &= bilateral
                elif self.phase == Phase.RETRACT:
                    ready &= bilateral and self.object_positions[self.selected, 0] < self.cfg['scene_layout']['shelf_position'][0]-.285/2-.025
                elif self.phase == Phase.ROTATE_RIGHT:
                    ready &= bilateral and abs(self.data.qpos[self.arm_q[0]]+math.pi/2) < .04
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

    def _observation(self):
        bilateral, deck, _, _ = self._contacts()
        selected = self.perceived[self.selected]
        eef = self.data.site_xpos[self.eef]
        values = [self.data.qpos[self.arm_q], self.data.qvel[self.arm_v]*.1,
                  self.data.qpos[self.finger_q], eef, self.goal,
                  np.eye(9)[self.phase], [self.waypoint/max(1, len(self.plans[self.phase])-1)],
                  self.perceived.ravel(), self.vis_valid.astype(float), np.eye(4)[self.selected],
                  selected, selected-eef if self.vis_valid[self.selected] else np.zeros(3),
                  self.place_position, [bilateral, deck], self.prev_action]
        return np.concatenate(values).astype(np.float32)

    def _info(self):
        bilateral, deck, collision, _ = self._contacts()
        return dict(is_success=self.success, phase=self.phase.name, phase_index=int(self.phase),
                    max_phase=self.max_phase, waypoint=self.waypoint, target_id=self.selected+1,
                    target_level=int(self.levels[self.selected]), steps=self.steps,
                    failure_reason=self.failure_reason, bilateral_contact=bilateral, deck_contact=deck,
                    collision_depth=collision, grasped=self.had_grasp, placed=self.placed,
                    stay_error=float(np.linalg.norm(self.data.qpos[self.arm_q]-self.stay)),
                    phase_history=self.phase_history.copy(), perception_mode=self.cfg['perception']['mode'])

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=720, width=960)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [.02, -.08, .22]
        camera.distance, camera.azimuth, camera.elevation = 1.2, 130, -26
        self.renderer.update_scene(self.data, camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
