"""Training loop (replaces the old ale_experiment.run / launcher).

The trainer only uses the ``rl.Agent`` interface and a gymnasium-style env
(``reset() -> (obs, info)``, ``step(a) -> (obs, r, terminated, truncated, info)``),
so it works for any algorithm in ``rl``. The GUI hooks in through
:class:`TrainerCallback`.
"""
import dataclasses
import logging
import pickle
import time
from pathlib import Path

log = logging.getLogger(__name__)

CHECKPOINT_NAME = 'checkpoint_latest.pkl'
CHECKPOINT_VERSION = 1


@dataclasses.dataclass
class StepInfo:
    phase: str            # 'train' or 'test'
    epoch: int
    episode: int          # episode number within the phase (train: counts across epochs)
    episode_step: int
    total_steps: int      # training steps so far
    action: int
    reward: float         # unclipped game reward of this step
    episode_reward: float
    game_score: float     # score of the current game (a game can span several episodes)
    game: int = 0         # number of the current game (games started so far)


@dataclasses.dataclass
class EpisodeResult:
    phase: str
    epoch: int
    episode: int
    steps: int
    reward: float         # unclipped
    game_over: bool
    game_score: float
    total_steps: int
    duration: float
    agent_stats: dict

    @property
    def steps_per_sec(self):
        return self.steps / self.duration if self.duration > 0 else 0.0


@dataclasses.dataclass
class EpochResult:
    phase: str
    epoch: int
    episodes: int
    total_reward: float
    games: int            # games finished in this epoch
    total_game_score: float
    steps: int
    total_steps: int
    duration: float

    @property
    def avg_reward(self):
        return self.total_reward / self.episodes if self.episodes else 0.0

    @property
    def avg_game_score(self):
        return self.total_game_score / self.games if self.games else float('nan')


class TrainerCallback(object):
    """Override what you need. Called from the training thread."""

    def on_run_start(self, trainer):
        pass

    def on_step(self, trainer, info):
        pass

    def on_episode_end(self, trainer, result):
        pass

    def on_epoch_end(self, trainer, result):
        pass

    def on_run_end(self, trainer, reason):
        pass


class Trainer(object):
    def __init__(self, env, agent, config, run_logger=None, callbacks=(),
                 stop_event=None, start_epoch=1, total_steps=0, train_episodes=0):
        self.env = env
        self.agent = agent
        self.config = config
        self.logger = run_logger
        self.callbacks = list(callbacks)
        self.stop_event = stop_event
        self.start_epoch = start_epoch
        self.epoch = start_epoch
        self.epochs_done = start_epoch - 1     # training epochs completed (and logged)
        self.total_steps = total_steps
        self.train_episodes = train_episodes
        self.test_episodes = 0
        self.phase = 'train'
        self.best_episode_reward = None
        self.best_game_score = None
        self.last_epoch = None                 # EpochResult of the last training epoch
        self.status = 'new'
        self.test_epsilon = None               # epsilon of run_test (None = the agent's eval epsilon)

    # ----------------------------------------------------------------- helpers
    def _stopped(self):
        return self.stop_event is not None and self.stop_event.is_set()

    def _emit(self, name, *args):
        for cb in self.callbacks:
            getattr(cb, name)(self, *args)

    def _set_phase(self, phase):
        changed = phase != self.phase
        self.phase = phase
        env = self.env
        if hasattr(env, 'terminal_on_life_loss'):
            # life loss ends episodes only while training (as the original did)
            env.terminal_on_life_loss = phase == 'train' and env.config.terminal_on_life_loss
        if hasattr(env, 'restart_on_life_loss'):
            # one-life games only while training; tests play the whole game (comparable with the paper)
            env.restart_on_life_loss = phase == 'train' and env.config.restart_on_life_loss
        if changed and hasattr(env, 'request_new_game'):
            # train and test treat lost lives differently, so a phase starts a fresh game
            env.request_new_game()

    # ---------------------------------------------------------------- the loop
    @property
    def finished(self):
        """True when all epochs are done (run() would do nothing)."""
        return self.start_epoch > self.config.epochs

    def run(self):
        """Run the remaining epochs. Returns 'finished' or 'stopped'.

        After a stop, calling run() again continues with the next epoch
        (the stopped epoch was already closed and logged)."""
        cfg = self.config
        if self.stop_event is not None:
            self.stop_event.clear()
        self.status = 'running'
        self._emit('on_run_start')
        reason = 'finished'
        try:
            for epoch in range(self.start_epoch, cfg.epochs + 1):
                self.epoch = epoch
                result = self._run_phase('train', cfg.steps_per_epoch)
                self._end_epoch(result)
                self.epochs_done = epoch
                self.last_epoch = result
                self._write_summary()
                if self._stopped():
                    reason = 'stopped'
                    break
                if cfg.checkpoint_every and epoch % cfg.checkpoint_every == 0:
                    self.save_checkpoint()

                if cfg.test_steps > 0:
                    self.test_epsilon = None
                    result = self._run_phase('test', cfg.test_steps)
                    self._end_epoch(result)
                    if self._stopped():
                        reason = 'stopped'
                        break
        finally:
            self.start_epoch = self.epochs_done + 1
            self.status = 'finished' if self.finished else 'stopped'
            self.save_checkpoint()
            self._write_summary()
            self._emit('on_run_end', reason)
        return reason

    def run_test(self, num_steps, epsilon=0.0):
        """Only test (no learning, no checkpoint): ``num_steps`` steps with the
        current agent, e.g. a trained one loaded from a checkpoint.
        ``epsilon`` 0 = always the action with the highest value (a demo of
        what was learned); None = the agent's eval epsilon.
        Returns 'finished' or 'stopped'."""
        if self.stop_event is not None:
            self.stop_event.clear()
        self.test_epsilon = epsilon
        self.epoch = self.epochs_done
        self._emit('on_run_start')
        reason = 'finished'
        try:
            result = self._run_phase('test', num_steps)
            self._end_epoch(result)
            if self._stopped():
                reason = 'stopped'
        finally:
            self._emit('on_run_end', reason)
        return reason

    def summary(self):
        """Small dict describing the run (written to summary.json)."""
        last = self.last_epoch
        return {'game': getattr(self.env, 'game_id', None),
                'algorithm': getattr(self.agent, 'algorithm_name', None),
                'status': self.status, 'epochs_done': self.epochs_done, 'epochs': self.config.epochs,
                'steps_per_epoch': self.config.steps_per_epoch, 'total_steps': self.total_steps,
                'train_episodes': self.train_episodes,
                'best_episode_reward': self.best_episode_reward, 'best_game_score': self.best_game_score,
                'last_epoch_avg_reward': last.avg_reward if last else None,
                'last_epoch_avg_score': (None if last is None or not last.games else last.avg_game_score),
                'updated_at': time.strftime('%Y-%m-%dT%H:%M:%S')}

    def _write_summary(self):
        if self.logger is not None:
            self.logger.write_summary(self.summary())

    def _end_epoch(self, result):
        if result.episodes == 0:
            return
        if self.logger:
            self.logger.log_epoch(result)
        log.info('%s epoch %d: %d episodes, avg reward %.2f, %d games, avg score %.1f, %.0fs',
                 result.phase, result.epoch, result.episodes, result.avg_reward,
                 result.games, result.avg_game_score, result.duration)
        self._emit('on_epoch_end', result)

    def _run_phase(self, phase, num_steps):
        self._set_phase(phase)
        start = time.time()
        steps = episodes = games = 0
        total_reward = total_score = 0.0
        while steps < num_steps and not self._stopped():
            ep = self._run_episode(training=phase == 'train')
            steps += ep.steps
            episodes += 1
            total_reward += ep.reward
            if ep.game_over:
                games += 1
                total_score += ep.game_score
        return EpochResult(phase, self.epoch, episodes, total_reward, games, total_score,
                           steps, self.total_steps, time.time() - start)

    def _run_episode(self, training):
        env, agent = self.env, self.agent
        if training:
            self.train_episodes += 1
            episode = self.train_episodes
        else:
            self.test_episodes += 1
            episode = self.test_episodes
        phase = 'train' if training else 'test'

        start = time.time()
        obs, info = env.reset()
        episode_reward = 0.0
        step = 0
        game_over = False
        game_score = info.get('game_score', 0.0)
        while True:
            action = agent.act(obs, training, None if training else self.test_epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.observe(obs, action, reward, next_obs, terminated, truncated, training, info)
            raw = info.get('raw_reward', reward)
            episode_reward += raw
            step += 1
            if training:
                self.total_steps += 1
            game_over = info.get('game_over', terminated or truncated)
            game_score = info.get('game_score', episode_reward)
            if self.callbacks:
                self._emit('on_step', StepInfo(phase, self.epoch, episode, step, self.total_steps,
                                               action, raw, episode_reward, game_score,
                                               info.get('games_played', 0)))
            if terminated or truncated or self._stopped():
                break
            obs = next_obs

        agent.end_episode(training)
        result = EpisodeResult(phase, self.epoch, episode, step, episode_reward, bool(game_over),
                               game_score, self.total_steps, time.time() - start, agent.stats())
        if training:
            if self.best_episode_reward is None or episode_reward > self.best_episode_reward:
                self.best_episode_reward = episode_reward
            if game_over and (self.best_game_score is None or game_score > self.best_game_score):
                self.best_game_score = game_score
        if self.logger:
            self.logger.log_episode(result)
        log.debug('%s episode %d: reward %.1f, %d steps, %.0f steps/s', phase, episode,
                  episode_reward, step, result.steps_per_sec)
        self._emit('on_episode_end', result)
        return result

    # ------------------------------------------------------------ checkpoints
    def checkpoint_state(self):
        return {'version': CHECKPOINT_VERSION, 'agent': self.agent, 'epoch': self.epochs_done,
                'total_steps': self.total_steps, 'train_episodes': self.train_episodes,
                'best_episode_reward': self.best_episode_reward, 'best_game_score': self.best_game_score,
                'algorithm': getattr(self.agent, 'algorithm_name', None),
                'game': getattr(self.env, 'game_id', None)}

    def save_checkpoint(self, path=None):
        if path is None:
            if self.logger is None:
                return None
            path = self.logger.run_dir / CHECKPOINT_NAME
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(self.checkpoint_state(), f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)  # never leave a half-written checkpoint
        log.info('checkpoint saved: %s', path)
        return path


def load_checkpoint(path):
    with open(path, 'rb') as f:
        state = pickle.load(f)
    if not isinstance(state, dict) or 'agent' not in state:
        raise ValueError('%s is not a trainer checkpoint' % path)
    return state
