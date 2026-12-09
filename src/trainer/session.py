"""Build env + agent + trainer for one experiment (used by the CLI and the GUI)."""
import dataclasses
import logging
from pathlib import Path

from common import params
from envs import AtariConfig, RewardConfig, make_env
from rl import get_algorithm

from .config import TrainerConfig
from .logger import RunLogger, make_run_dir
from .trainer import Trainer, load_checkpoint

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
    its checkpoint (the CSV files are appended to). Changed algorithm
    parameters are applied to it if the agent allows (see Agent.update_config).
    ``test_only``: only for Trainer.run_test; config.json is left as it is."""
    spec = get_algorithm(exp.algorithm)
    algo_given = exp.algo_config is not None
    if exp.algo_config is None:
        exp.algo_config = spec.config_cls()
    tc = exp.trainer_config
    for cfg in (exp.algo_config, exp.env_config, exp.reward_config, tc):
        params.validate(cfg)

    env = make_env(exp.game_id, exp.env_config, seed=tc.seed, reward_config=exp.reward_config)
    start_epoch, total_steps, episodes = 1, 0, 0
    best = (None, None)
    run_dir = None
    if test_only and not tc.resume:
        raise ValueError('test only needs a checkpoint (trainer_config.resume)')
    if tc.resume:
        state = load_checkpoint(tc.resume)
        agent = state['agent']
        if state.get('algorithm') and state['algorithm'] != exp.algorithm:
            raise ValueError('checkpoint is for algorithm %r, not %r' % (state['algorithm'], exp.algorithm))
        if (tuple(agent.observation_shape) != tuple(env.observation_shape)
                or agent.num_actions != env.num_actions):
            raise ValueError('checkpoint does not fit %s (observation %s / %d actions)'
                             % (exp.game_id, env.observation_shape, env.num_actions))
        if state.get('game') and state['game'] != exp.game_id:
            log.warning('checkpoint was trained on %s, continuing on %s', state['game'], exp.game_id)
        if algo_given and exp.algo_config != agent.config:
            agent.update_config(exp.algo_config)   # e.g. another epsilon; raises for impossible changes
            log.info('continuing with changed parameters: %s', exp.algo_config)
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
    log.info('run folder: %s', run_dir)
    agent.set_reward_shaping(exp.reward_config)   # e.g. the fading death penalty (current settings)
    trainer = Trainer(env, agent, tc, run_logger=logger, callbacks=callbacks, stop_event=stop_event,
                      start_epoch=start_epoch, total_steps=total_steps, train_episodes=episodes)
    trainer.best_episode_reward, trainer.best_game_score = best
    return trainer
