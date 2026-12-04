"""Run the project's existing MuJoCo shelf task through original OpenAI Gym."""
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = ROOT / ".venv/openai_gym_pkgs"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import gym

OMX_ID = "OMXShelf-v0"
OMX_SOURCE = ROOT / "source/omx_train_ws"
CONFIG = OMX_SOURCE / "configs/omx_turtlebot3_v6.yaml"
NATIVE_SOURCE = OMX_SOURCE if (OMX_SOURCE / "OPENAI_GYM_VERSION").is_file() else (
    ROOT / "versions/openai_gym/source/omx_train_ws")


def register_omx():
    """Register the native on-disk implementation in the original Gym registry."""
    name = "omx_gym_envs"
    entry = name + ".omx_turtlebot3_v6_env:OmxTurtlebot3V6Env"
    if OMX_ID in gym.envs.registry:
        if gym.spec(OMX_ID).entry_point != entry:
            raise RuntimeError(f"Another environment already owns {OMX_ID}")
        return
    if gym.__version__ != "0.26.2" or (NATIVE_SOURCE / "OPENAI_GYM_VERSION").read_text().strip() != gym.__version__:
        raise RuntimeError("This release requires the preserved OpenAI Gym 0.26.2 environment")
    package = NATIVE_SOURCE / "envs"
    spec = spec_from_file_location(name, package / "__init__.py", submodule_search_locations=[str(package)])
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    gym.register(id=OMX_ID, entry_point=entry)


def make_omx(config_path=CONFIG, render_mode=None):
    register_omx()
    # Original Gym's passive checker references np.bool8, removed in NumPy 2.
    # Contract, bounds, native types and terminal flags are checked separately.
    env = gym.make(OMX_ID, disable_env_checker=True, config_path=config_path, render_mode=render_mode)
    if not isinstance(env.unwrapped, gym.Env):
        raise TypeError(f"Expected an OpenAI Gym environment for {OMX_ID}")
    if not all(isinstance(space, gym.spaces.Box) for space in (env.observation_space, env.action_space)):
        raise TypeError("Expected native OpenAI Gym Box spaces")
    return env
