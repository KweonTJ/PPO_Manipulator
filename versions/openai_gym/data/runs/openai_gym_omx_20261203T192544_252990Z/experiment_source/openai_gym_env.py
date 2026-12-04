"""Run the project's existing MuJoCo shelf task through original OpenAI Gym."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = ROOT / ".venv/openai_gym_pkgs"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import gym
import gymnasium

OMX_ID = "OMXShelf-v0"
OMX_SOURCE = ROOT / "source/omx_train_ws"
CONFIG = OMX_SOURCE / "configs/omx_turtlebot3_v6.yaml"
_port = None


def register_omx():
    """Compile the frozen task under its own package with original Gym imports."""
    global _port
    if _port is not None:
        return
    if gym.__version__ != "0.26.2":
        raise RuntimeError(f"This experiment uses OpenAI Gym 0.26.2, found {gym.__version__}")
    _port = TemporaryDirectory(prefix="omx-openai-gym-")
    root = Path(_port.name)
    package = root / "omx_gym_envs"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for name in ("assets", "configs"):
        (root / name).symlink_to(OMX_SOURCE / name, target_is_directory=True)
    # Relative imports within this seven-module class hierarchy stay intact.
    # The original configs, contact dynamics, reward and observations are shared.
    for name in ("shelf", "v1", "v2", "v3", "v4", "v5", "v6"):
        source = OMX_SOURCE / "envs" / f"omx_turtlebot3_{name}_env.py"
        contents = source.read_text()
        contents = contents.replace("import gymnasium as gym\n", "import gym\n")
        contents = contents.replace("from gymnasium import spaces\n", "from gym import spaces\n")
        (package / source.name).write_text(contents)
    sys.path.insert(0, str(root))
    gym.register(id=OMX_ID, entry_point="omx_gym_envs.omx_turtlebot3_v6_env:OmxTurtlebot3V6Env")


def make_omx(config_path=CONFIG, render_mode=None):
    register_omx()
    # Original Gym's passive checker references np.bool8, removed in NumPy 2.
    # Contract, bounds, native types and terminal flags are checked separately.
    env = gym.make(OMX_ID, disable_env_checker=True, config_path=config_path, render_mode=render_mode)
    if not isinstance(env.unwrapped, gym.Env) or isinstance(env.unwrapped, gymnasium.Env):
        raise TypeError(f"Expected an OpenAI Gym environment for {OMX_ID}")
    if not all(isinstance(space, gym.spaces.Box) for space in (env.observation_space, env.action_space)):
        raise TypeError("Expected native OpenAI Gym Box spaces")
    return env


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
