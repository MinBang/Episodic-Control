"""Build env + agent + trainer for one experiment (used by the CLI and the GUI)."""
import dataclasses
import logging
from pathlib import Path

from common import params
from envs import AtariConfig, RewardConfig, make_env
from rl import get_algorithm

from .config import TrainerConfig
from . import runs
from .logger import RunLogger, make_run_dir
from .trainer import Trainer, load_checkpoint
from .vae import prepare_vae

log = logging.getLogger(__name__)


@dataclasses.dataclass
class Experiment:
    game_id: str                      # gymnasium name, e.g. 'MsPacman'
    algorithm: str = 'mfec'
    algo_config: object = None        # None = algorithm defaults
    env_config: AtariConfig = dataclasses.field(default_factory=AtariConfig)
    trainer_config: TrainerConfig = dataclasses.field(default_factory=TrainerConfig)
    reward_config: RewardConfig = dataclasses.field(default_factory=RewardConfig)

    def to_dict(self):
        return {'game': self.game_id, 'algorithm': self.algorithm,
                'algo_config': params.to_dict(self.algo_config) if self.algo_config else None,
                'env_config': params.to_dict(self.env_config),
                'reward_config': params.to_dict(self.reward_config),
                'trainer_config': params.to_dict(self.trainer_config)}


def build_trainer(exp, callbacks=(), stop_event=None, test_only=False):
    """Create the environment, the agent (new or from a checkpoint), the run
    folder and the trainer. Returns the Trainer (``trainer.logger.run_dir``).

    With ``trainer_config.resume`` the stored agent continues in the folder of
    its checkpoint (the CSV files are appended to). The settings must be the
    ones it was trained with, except the ``continue_ok`` ones such as epochs;
    otherwise :class:`runs.ContinueConflict` lists the differences.
    ``test_only``: only for Trainer.run_test (the agent keeps its own
    parameters); config.json is left as it is."""
    spec = get_algorithm(exp.algorithm)
    algo_given = exp.algo_config is not None
    if exp.algo_config is None:
        exp.algo_config = spec.config_cls()
    tc = exp.trainer_config
    for cfg in (exp.algo_config, exp.env_config, exp.reward_config, tc):
        params.validate(cfg)

    if test_only and not tc.resume:
        raise ValueError('test only needs a checkpoint (trainer_config.resume)')
    state = None
    if tc.resume:
        state = load_checkpoint(tc.resume)
        if state.get('algorithm') and state['algorithm'] != exp.algorithm:
            raise ValueError('checkpoint is for algorithm %r, not %r' % (state['algorithm'], exp.algorithm))
        if not test_only:   # a run continues only with the settings it was trained with
            _check_same_settings(exp, tc.resume, state['agent'], state, compare_algo=algo_given)
    else:
        prepare_vae(exp)   # projection=VAE: the trained VAE of this game (its weights go into the agent)

    env = make_env(exp.game_id, exp.env_config, seed=tc.seed, reward_config=exp.reward_config)
    try:
        start_epoch, total_steps, episodes = 1, 0, 0
        best = (None, None)
        run_dir = None
        if state is not None:
            agent = state['agent']
            if (tuple(agent.observation_shape) != tuple(env.observation_shape)
                    or agent.num_actions != env.num_actions):
                raise ValueError('checkpoint does not fit %s (observation %s / %d actions)'
                                 % (exp.game_id, env.observation_shape, env.num_actions))
            exp.algo_config = agent.config
            start_epoch = state['epoch'] + 1
            total_steps = state['total_steps']
            episodes = state['train_episodes']
            best = (state.get('best_episode_reward'), state.get('best_game_score'))
            run_dir = Path(tc.resume).resolve().parent   # continue in the same run folder
            log.info('resuming from %s (epoch %d, %d steps)', tc.resume, state['epoch'], total_steps)
        else:
            agent = spec.make_agent(env.observation_shape, env.num_actions, exp.algo_config, seed=tc.seed)
        if run_dir is None:
            run_dir = make_run_dir(tc.output_dir, exp.game_id, exp.algorithm)
        logger = RunLogger(run_dir, None if test_only else exp.to_dict())
    except BaseException:
        env.close()
        raise
    log.info('run folder: %s', run_dir)
    agent.set_reward_shaping(exp.reward_config)   # e.g. the fading death penalty (current settings)
    trainer = Trainer(env, agent, tc, run_logger=logger, callbacks=callbacks, stop_event=stop_event,
                      start_epoch=start_epoch, total_steps=total_steps, train_episodes=episodes)
    trainer.best_episode_reward, trainer.best_game_score = best
    return trainer


def _check_same_settings(exp, checkpoint, agent, state, compare_algo):
    """Raise runs.ContinueConflict if ``exp`` differs from the settings the
    checkpoint's run was trained with (its config.json; without one, at least
    the game and the agent's own parameters are compared)."""
    run = runs.read_run(Path(checkpoint).resolve().parent)
    if run is not None:
        conflicts = runs.continue_conflicts(run, exp, compare_algo=compare_algo)
        name = run.name
    else:
        conflicts = []
        if state.get('game') and state['game'] != exp.game_id:
            conflicts.append(runs.Conflict('game', 'game', state['game'], exp.game_id))
        if compare_algo and type(exp.algo_config) is type(agent.config):
            conflicts += runs.config_conflicts('algo_config', agent.config, exp.algo_config)
        name = str(checkpoint)
    if conflicts:
        raise runs.ContinueConflict(name, conflicts, runs.changeable_fields(exp))
