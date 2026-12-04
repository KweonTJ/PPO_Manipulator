"""Slightly faster travel with unchanged contact, placement and height gates."""
import math

from .omx_turtlebot3_shelf_env import Phase, ROOT
from .omx_turtlebot3_v5_env import OmxTurtlebot3V5Env


class OmxTurtlebot3V6Env(OmxTurtlebot3V5Env):
    def __init__(self, config_path=None, render_mode=None):
        super().__init__(config_path or ROOT/'configs/omx_turtlebot3_v6.yaml', render_mode)
        profile = self.cfg['control_speed']
        if not math.isfinite(profile['travel_multiplier']) or not 1. <= profile['travel_multiplier'] <= 1.3:
            raise ValueError('Travel speed increase must be finite and within 0..30%')
        if profile['precision_multiplier'] != 1. or profile['reach_precision_waypoints'] < 1:
            raise ValueError('Contact/placement precision speed must remain unchanged')
        self.base_joint_step = float(self.cfg['joint_step'])
        self.base_residual_scale = float(self.cfg['residual_scale'])

    def reset(self, *, seed=None, options=None):
        self.last_speed_multiplier = 1.
        self.accelerated_steps = self.precision_steps = 0
        return super().reset(seed=seed, options=options)

    def speed_multiplier(self):
        profile = self.cfg['control_speed']
        fast = profile['travel_multiplier']
        if self.phase in (Phase.RECOGNIZE, Phase.ROTATE_RIGHT):
            return fast
        if self.phase == Phase.REACH:
            precise = profile['reach_precision_waypoints']
            return fast if self.waypoint < len(self.plans[self.phase])-precise else 1.
        if self.phase == Phase.RETRACT:
            return 1. if self.waypoint == 0 else fast
        if self.phase == Phase.EXTEND_LOWER:
            return fast if self.waypoint == 0 else 1.
        if self.phase == Phase.RETURN_STAY:
            return 1. if self.waypoint == 0 else fast
        return 1.

    def step(self, action):
        multiplier = self.speed_multiplier()
        self.last_speed_multiplier = multiplier
        before = self.steps
        old_step, old_residual = self.cfg['joint_step'], self.cfg['residual_scale']
        self.cfg['joint_step'] = self.base_joint_step*multiplier
        if self.cfg['control_speed']['preserve_absolute_residual_step']:
            self.cfg['residual_scale'] = self.base_residual_scale/multiplier
        try:
            observation, reward, done, truncated, info = super().step(action)
        finally:
            self.cfg['joint_step'], self.cfg['residual_scale'] = old_step, old_residual
        if self.steps > before:
            if multiplier > 1.:
                self.accelerated_steps += 1
            else:
                self.precision_steps += 1
        info.update(self._speed_info())
        return observation, reward, done, truncated, info

    def _speed_info(self):
        return dict(model_version='omx_turtlebot3_v6', speed_multiplier=self.last_speed_multiplier,
                    commanded_joint_step=self.base_joint_step*self.last_speed_multiplier,
                    accelerated_steps=self.accelerated_steps, precision_steps=self.precision_steps,
                    simulated_seconds=float(self.data.time))

    def _info(self):
        info = super()._info()
        info.update(self._speed_info())
        return info
