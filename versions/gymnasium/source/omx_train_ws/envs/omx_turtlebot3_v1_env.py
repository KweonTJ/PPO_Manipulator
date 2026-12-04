"""Raised 400 x 400 x 100 mm support, long-reach picks from BOTH shelf levels.

The v0 implementation and weights remain intact. This version replaces only
the shelf-specific waypoints; contact physics, Stay resets and safety gates
are shared with the frozen v0 environment.
"""
import math
import numpy as np

from .omx_turtlebot3_shelf_env import OmxTurtlebot3ShelfEnv, Phase, ROOT


class OmxTurtlebot3V1Env(OmxTurtlebot3ShelfEnv):
    def __init__(self, config_path=None, render_mode=None):
        super().__init__(config_path or ROOT/'configs/omx_turtlebot3_v1.yaml', render_mode)

    def _plan(self, perceived_target=None):
        target = (self.initial_positions[self.selected] if perceived_target is None else perceived_target).copy()
        target[2] += self.cfg['grasp_offset_z']
        lower = self.levels[self.selected] == 1
        motion = self.cfg['motion']
        pitch = motion['lower_pick_pitch'] if lower else motion['upper_pick_pitch']
        grasp = self.ik(target, pitch)
        if self.configuration_collisions(grasp):
            raise ValueError('Raised-shelf grasp intersects an obstacle')
        bearing = grasp[0]
        observe = np.array([0., -.35, .65, -.30])
        carry = self.ik([self.origin[0]+.155*np.cos(bearing), .155*np.sin(bearing), .350], 0.)
        right = carry.copy()
        right[0] = -math.pi/2
        if lower:
            # Below the upper shelf: lift only enough to clear the front lip,
            # pull the camera out, THEN rise and fold back towards the leader.
            lift_target = target+[0, 0, motion['lower_lift']]
            outside = self.ik([.095, target[1], .285], 0.)
            lift = self.ik(lift_target, pitch)
            corridor = [self.ik([x, target[1], z], angle)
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
        self.plans = {
            Phase.RECOGNIZE: [observe], Phase.OPEN: [observe],
            Phase.REACH: reach, Phase.GRIP: [grasp],
            Phase.RETRACT: retract, Phase.ROTATE_RIGHT: [right],
            Phase.EXTEND_LOWER: [over, raised, release], Phase.PLACE: [release],
            Phase.RETURN_STAY: [raised, over, right, np.array([self.stay[0], *carry[1:]]), self.stay.copy()],
        }

    def _info(self):
        info = super()._info()
        info.update(model_version='omx_turtlebot3_v1',
                    pick_radius=float(np.linalg.norm(self.initial_positions[self.selected, :2]-self.origin[:2])),
                    support_top_z=self.cfg['scene_layout']['shelf_position'][2])
        return info
