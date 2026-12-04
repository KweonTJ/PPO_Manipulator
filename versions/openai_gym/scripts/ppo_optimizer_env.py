"""Translate Box descriptors for the SB3 optimizer; physics stays in OpenAI Gym."""
import gymnasium


class OptimizerEnv(gymnasium.Env):
    """Expose the existing native simulator's spaces to the SB3 2.x optimizer."""
    def __init__(self, native):
        self.native = native
        self.observation_space = self._box(native.observation_space)
        self.action_space = self._box(native.action_space)
        self.render_mode = native.unwrapped.render_mode

    @staticmethod
    def _box(space):
        return gymnasium.spaces.Box(low=space.low.copy(), high=space.high.copy(), dtype=space.dtype)

    def reset(self, *, seed=None, options=None):
        return self.native.reset(seed=seed, options=options)

    def step(self, action):
        return self.native.step(action)

    def close(self):
        self.native.close()
