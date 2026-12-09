"""Continue a stored run / test it only."""
import json
import pickle

import pytest

from envs import AtariConfig
from rl.episodic import MFECAgent, MFECConfig
from trainer import runs
from trainer.config import TrainerConfig
from trainer.session import Experiment, build_trainer


def train_pong(tmp_path, epochs=1):
    tc = TrainerConfig(epochs=epochs, steps_per_epoch=100, output_dir=str(tmp_path))
    t = build_trainer(Experiment('Pong', 'mfec', MFECConfig(buffer_size=10_000, epsilon_start=0.5), AtariConfig(), tc))
    t.run()
    t.logger.close()
    t.env.close()
    return t.logger.run_dir


def test_summary_and_run_list(tmp_path):
    run_dir = train_pong(tmp_path)
    s = json.loads((run_dir / 'summary.json').read_text())
    assert s['status'] == 'finished' and s['epochs_done'] == 1 and s['total_steps'] >= 100
    found = runs.list_runs('Pong', output_dirs=(str(tmp_path),))
    assert [r.path for r in found] == [run_dir]
    r = found[0]
    assert r.checkpoint is not None and r.finished and r.epochs_done == 1
    assert runs.list_runs('MsPacman', output_dirs=(str(tmp_path),)) == []
    exp = r.experiment()
    assert exp.algo_config.buffer_size == 10_000 and exp.algo_config.epsilon_start == 0.5
    assert exp.trainer_config.resume == str(r.checkpoint)
    # an old run without summary.json is summarised from results.csv
    (run_dir / 'summary.json').unlink()
    assert runs.read_run(run_dir).epochs_done == 1


def test_continue_in_the_same_folder_with_changed_epsilon(tmp_path):
    run_dir = train_pong(tmp_path)
    exp = runs.read_run(run_dir).experiment()
    exp.trainer_config.epochs = 2
    exp.algo_config.epsilon_start = 0.01                      # may change
    t = build_trainer(exp)
    assert t.logger.run_dir == run_dir and t.start_epoch == 2 and t.agent.epsilon == 0.01
    t.run()
    t.logger.close()
    t.env.close()
    assert len(list(tmp_path.iterdir())) == 1                # no new folder
    lines = (run_dir / 'results.csv').read_text().splitlines()
    assert [l.split(',')[0] for l in lines[1:]] == ['1', '2']
    assert json.loads((run_dir / 'summary.json').read_text())['epochs_done'] == 2

    exp = runs.read_run(run_dir).experiment()
    exp.algo_config.buffer_size = 5                           # the memory cannot change
    with pytest.raises(ValueError, match='buffer_size'):
        build_trainer(exp)


def test_test_only_does_not_touch_the_checkpoint(tmp_path):
    run_dir = train_pong(tmp_path)
    ckpt = run_dir / 'checkpoint_latest.pkl'
    before = ckpt.read_bytes()
    config_before = (run_dir / 'config.json').read_text()
    exp = runs.read_run(run_dir).experiment()
    exp.algo_config = None
    t = build_trainer(exp, test_only=True)
    steps = t.total_steps
    assert t.run_test(50) == 'finished'
    t.logger.close()
    t.env.close()
    assert ckpt.read_bytes() == before and (run_dir / 'config.json').read_text() == config_before
    assert t.total_steps == steps                             # test steps are not training steps
    assert t.agent.stats()['acting_epsilon'] == 0.0           # a demo: always the best action
    assert (run_dir / 'test_results.csv').read_text().splitlines()[1].startswith('1,')
    with pytest.raises(ValueError):
        build_trainer(Experiment('Pong'), test_only=True)     # needs a checkpoint


def test_running_a_finished_trainer_adds_no_epoch(tmp_path):
    run_dir = train_pong(tmp_path)
    t = build_trainer(runs.read_run(run_dir).experiment())   # epochs=1, already done
    assert t.finished
    t.run()
    t.logger.close()
    t.env.close()
    with open(run_dir / 'checkpoint_latest.pkl', 'rb') as f:
        assert pickle.load(f)['epoch'] == 1


def test_agent_update_config():
    agent = MFECAgent((4,), 2, MFECConfig(buffer_size=10, knn=3), seed=0)
    agent.update_config(MFECConfig(buffer_size=10, knn=7, epsilon_start=0.3))
    assert agent.qec_table.knn == 7 and agent.epsilon == 0.3
    with pytest.raises(ValueError, match='state_dim'):
        agent.update_config(MFECConfig(buffer_size=10, state_dim=32))


def test_test_phase_during_training_uses_eval_epsilon(tmp_path):
    tc = TrainerConfig(epochs=1, steps_per_epoch=50, test_steps=50, output_dir=str(tmp_path))
    t = build_trainer(Experiment('Pong', 'mfec', MFECConfig(buffer_size=10_000, eval_epsilon=0.25), AtariConfig(), tc))
    t.run()
    t.logger.close()
    t.env.close()
    assert t.agent.stats()['acting_epsilon'] == 0.25


def test_death_penalty_reaches_the_agent_and_changes_decisions(tmp_path):
    from envs import RewardConfig
    from trainer.config import TrainerConfig as TC

    def run(penalty):
        t = build_trainer(Experiment('MsPacman', 'mfec', MFECConfig(epsilon_start=1.0, epsilon_decay_steps=2000,
                                                                    knn_index='exact'),
                                     AtariConfig(), TC(epochs=1, steps_per_epoch=3000, seed=3, output_dir=str(tmp_path)),
                                     RewardConfig(death_penalty=penalty)))
        assert t.agent.death_penalty == penalty
        t.run()
        t.logger.close()
        t.env.close()
        return t.total_steps, t.agent.stats()['memory']
    # unlike life_loss_reward (a constant shift with discount 1), the fading penalty changes what the agent does
    assert run(0.0) != run(20.0)


def test_delete_run(tmp_path):
    run_dir = train_pong(tmp_path)
    run = runs.read_run(run_dir)
    assert not run.is_active()                          # finished
    assert runs.delete_run(run) > 0 and not run_dir.exists()
    # a folder a training is still writing to is refused
    busy = tmp_path / 'busy'
    busy.mkdir()
    (busy / 'config.json').write_text(json.dumps({'game': 'Pong', 'algorithm': 'mfec'}))
    (busy / 'summary.json').write_text(json.dumps({'status': 'running'}))
    with pytest.raises(RuntimeError):
        runs.delete_run(runs.read_run(busy))
    other = tmp_path / 'not_a_run'
    other.mkdir()
    with pytest.raises(ValueError):
        runs.delete_run(runs.RunInfo(other, {}, {}))
    assert other.exists() and busy.exists()
