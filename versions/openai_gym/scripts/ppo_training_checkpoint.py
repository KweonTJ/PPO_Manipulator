"""Save a completed PPO update together with exact rollout position, RNGs, and simulator state."""
import io
import pickle
import random

import mujoco
import numpy as np
import torch

INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


def pack_environment(env):
    attributes = {k:v for k,v in vars(env).items() if k not in ('model','data','scratch','renderer')}
    states = []
    for data in (env.data, env.scratch):
        state = np.empty(mujoco.mj_stateSize(env.model, INTEGRATION))
        mujoco.mj_getState(env.model, data, state, INTEGRATION)
        states.append(state)
    return dict(attributes=attributes, geometry=env.model.geom_size.copy(), states=states)


def restore_environment(env, saved):
    vars(env).update(saved['attributes'])
    env.model.geom_size[:] = saved['geometry']
    for data, state in zip((env.data,env.scratch), saved['states'], strict=True):
        mujoco.mj_setState(env.model,data,state,INTEGRATION)
        mujoco.mj_forward(env.model,data)
        mujoco.mj_setState(env.model,data,state,INTEGRATION)


def write_checkpoint(directory, model, vector):
    file = io.BytesIO()
    model.save(file)
    log_output = model.logger.output_formats[0]
    log_output.file.flush()
    envs = []
    for monitor in vector.envs:
        monitor.results_writer.file_handler.flush()
        simulator = monitor.env.native.unwrapped if hasattr(monitor.env, 'native') else monitor.env
        envs.append(dict(sim=pack_environment(simulator), monitor={k:v for k,v in vars(monitor).items() if k not in ('env','results_writer')},
                         log=open(monitor.results_writer.file_handler.name).read()))
    state = dict(steps=model.num_timesteps, model=file.getvalue(), envs=envs,
                 vector={k:getattr(vector,k) for k in ('buf_obs','buf_dones','buf_rews','buf_infos','reset_infos','_seeds','_options')},
                 last_obs=model._last_obs, last_starts=model._last_episode_starts,
                 metrics=(directory/'metrics/progress.csv').read_text(), metric_keys=log_output.keys,
                 logger={k:getattr(model.logger,k) for k in ('name_to_value','name_to_count','name_to_excluded')},
                 rng=(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    tmp=directory/'checkpoint.tmp'; path=directory/'checkpoint.pkl'
    with tmp.open('wb') as dest:pickle.dump(state,dest,protocol=5)
    tmp.replace(path)


def restore_training(checkpoint, model, vector):
    for monitor,saved in zip(vector.envs,checkpoint['envs'],strict=True):
        simulator = monitor.env.native.unwrapped if hasattr(monitor.env, 'native') else monitor.env
        restore_environment(simulator,saved['sim']);vars(monitor).update(saved['monitor'])
        log=monitor.results_writer.file_handler;log.seek(0);log.truncate();log.write(saved['log']);log.flush()
    vars(vector).update(checkpoint['vector']);model._last_obs=checkpoint['last_obs'];model._last_episode_starts=checkpoint['last_starts']
    output=model.logger.output_formats[0];output.file.seek(0);output.file.truncate();output.file.write(checkpoint['metrics']);output.file.flush();output.keys=checkpoint['metric_keys']
    vars(model.logger).update(checkpoint['logger'])
    py_state,np_state,torch_state=checkpoint['rng'];random.setstate(py_state);np.random.set_state(np_state);torch.set_rng_state(torch_state)
