import csv
import json
import threading

from envs import AtariConfig
from rl.episodic import MFECAgent, MFECConfig
from trainer import Trainer, TrainerCallback, TrainerConfig, load_checkpoint
from trainer.logger import RunLogger
from trainer.session import Experiment, build_trainer

from .toy_env import ChainEnv


class Recorder(TrainerCallback):
    def __init__(self):
        self.steps, self.episodes, self.epochs, self.end = 0, [], [], None

    def on_step(self, trainer, info):
        self.steps += 1

    def on_episode_end(self, trainer, result):
        self.episodes.append(result)

    def on_epoch_end(self, trainer, result):
        self.epochs.append(result)

    def on_run_end(self, trainer, reason):
        self.end = reason


def make_toy_trainer(tmp_path, **cfg):
    env = ChainEnv()
    agent = MFECAgent(env.observation_shape, env.num_actions, MFECConfig(buffer_size=1000), seed=0)
    rec = Recorder()
    config = TrainerConfig(**dict(dict(epochs=3, steps_per_epoch=50, test_steps=20), **cfg))
    trainer = Trainer(env, agent, config, RunLogger(tmp_path / 'run'), callbacks=[rec])
    return trainer, rec


def test_epochs_episodes_and_files(tmp_path):
    trainer, rec = make_toy_trainer(tmp_path)
    assert trainer.run() == 'finished'
    assert rec.end == 'finished'
    train = [e for e in rec.epochs if e.phase == 'train']
    test = [e for e in rec.epochs if e.phase == 'test']
    assert [e.epoch for e in train] == [1, 2, 3] and len(test) == 3
    assert all(e.steps >= 50 for e in train)                 # episodes are not cut
    assert trainer.total_steps == sum(e.steps for e in train)
    assert rec.steps == sum(e.steps for e in rec.epochs)
    trainer.logger.close()
    run = tmp_path / 'run'
    assert (run / 'checkpoint_latest.pkl').exists()
    with open(run / 'results.csv') as f:
        assert len(list(csv.DictReader(f))) == 3
    with open(run / 'episodes.csv') as f:
        assert len(list(csv.DictReader(f))) == len(rec.episodes)


def test_stop_event(tmp_path):
    trainer, rec = make_toy_trainer(tmp_path, epochs=1000)
    stop = threading.Event()
    trainer.stop_event = stop

    class StopAfter(TrainerCallback):
        def on_episode_end(self, t, r):
            if r.episode >= 3:
                stop.set()
    trainer.callbacks.append(StopAfter())
    assert trainer.run() == 'stopped'
    assert trainer.train_episodes == 3
    assert (tmp_path / 'run' / 'checkpoint_latest.pkl').exists()

    # continue after the stop: same agent, next epoch, same files
    trainer.callbacks.pop()
    trainer.config.epochs = 3
    steps_before = trainer.total_steps
    assert not trainer.finished
    assert trainer.run() == 'finished'
    assert trainer.finished and trainer.total_steps > steps_before
    assert [e.epoch for e in rec.epochs if e.phase == 'train'] == [1, 2, 3]
    trainer.logger.close()
    with open(tmp_path / 'run' / 'results.csv') as f:
        assert [r['epoch'] for r in csv.DictReader(f)] == ['1', '2', '3']


def test_build_trainer_and_resume_on_atari(tmp_path):
    tc = TrainerConfig(epochs=1, steps_per_epoch=100, output_dir=str(tmp_path))
    exp = Experiment('Pong', 'mfec', MFECConfig(buffer_size=10_000), AtariConfig(), tc)
    trainer = build_trainer(exp)
    assert trainer.run() == 'finished'
    run_dir = trainer.logger.run_dir
    trainer.logger.close()
    trainer.env.close()
    config = json.loads((run_dir / 'config.json').read_text())
    assert config['game'] == 'Pong' and config['algo_config']['buffer_size'] == 10_000
    state = load_checkpoint(run_dir / 'checkpoint_latest.pkl')
    assert state['epoch'] == 1 and state['total_steps'] >= 100

    tc2 = TrainerConfig(epochs=2, steps_per_epoch=100, output_dir=str(tmp_path),
                        resume=str(run_dir / 'checkpoint_latest.pkl'))
    resumed = build_trainer(Experiment('Pong', 'mfec', None, AtariConfig(), tc2))
    assert resumed.start_epoch == 2 and resumed.total_steps == state['total_steps']
    memory_before = resumed.agent.stats()['memory']
    assert memory_before > 0
    resumed.run()
    assert resumed.agent.stats()['memory'] >= memory_before
    resumed.logger.close()
    resumed.env.close()


def test_one_life_games_only_while_training(tmp_path):
    trainer, _ = make_toy_trainer(tmp_path)

    class Env(object):   # stands in for AtariEnv: only the switches the trainer sets
        config = AtariConfig(restart_on_life_loss=True)
        terminal_on_life_loss = restart_on_life_loss = True
        new_game = False

        def request_new_game(self):
            self.new_game = True

    trainer.env = env = Env()
    trainer._set_phase('test')        # tests play the whole game
    assert not env.restart_on_life_loss and not env.terminal_on_life_loss and env.new_game
    trainer._set_phase('train')
    assert env.restart_on_life_loss and env.terminal_on_life_loss
