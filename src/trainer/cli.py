"""Train without the GUI:  python main.py train --game MsPacman [--knn 11 ...]"""
import argparse
import logging
import signal
import sys
import threading

from common import params
from envs import AtariConfig, RewardConfig
from envs.catalog import get_game
from rl import get_algorithm, list_algorithms

from pathlib import Path

from . import presets, runs
from .config import TrainerConfig
from .session import Experiment, build_trainer
from .trainer import TrainerCallback


def build_parser(algorithm='mfec'):
    parser = argparse.ArgumentParser(
        prog='main.py train',
        description='Train an agent on an Atari game without the GUI. '
                    'Defaults are the paper values (see --help for the source of each value).')
    parser.add_argument('--game', required=True, help='Atari game, e.g. MsPacman, Pong, ms_pacman')
    parser.add_argument('--algo', default=algorithm, choices=[a.name for a in list_algorithms()],
                        help='algorithm (default: %(default)s)')
    parser.add_argument('-v', '--verbose', action='store_true', help='log every episode')
    parser.add_argument('--test-only', action='store_true',
                        help='only test the agent of --resume (no learning, checkpoint unchanged) for '
                             '--test-steps steps (default: one epoch = --steps-per-epoch)')
    parser.add_argument('--test-epsilon', type=float, default=0.0,
                        help='epsilon for --test-only (default 0: always the best action)')
    parser.add_argument('--use-saved', action='store_true',
                        help='start from the settings saved for this game in the GUI '
                             '(options given here still win)')
    spec = get_algorithm(algorithm)
    params.add_arguments(parser, spec.config_cls, 'algorithm: %s' % spec.title)
    params.add_arguments(parser, AtariConfig, 'environment: Atari')
    params.add_arguments(parser, RewardConfig, 'reward (what the agent learns from)')
    params.add_arguments(parser, TrainerConfig, 'training')
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--algo', default='mfec')
    known, _ = pre.parse_known_args(argv)
    parser = build_parser(known.algo)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S')
    try:
        game = get_game(args.game)
        spec = get_algorithm(args.algo)
        preset = presets.load(game.env_id) if args.use_saved else None
        if args.use_saved:
            logging.info('saved settings for %s: %s', game.env_id,
                         presets.path_for(game.env_id) if preset else 'none, using the defaults')

        # continuing a run: its config.json is the base (then the options given here)
        resume = params.given_args(TrainerConfig, args).get('resume')
        run = runs.read_run(Path(resume).resolve().parent) if resume else None
        run_values = {}
        if run is not None:
            run_values = {spec.config_cls: run.config.get('algo_config') if run.algorithm == args.algo else None,
                          AtariConfig: run.config.get('env_config'), RewardConfig: run.config.get('reward_config'),
                          TrainerConfig: run.config.get('trainer_config')}

        def config(cls):
            base = presets.values_for(preset, cls)
            known = {f.name for f in params.fields_of(cls)}
            if cls in run_values:   # continuing: the run's settings (old runs: their old behaviour)
                base.update({k: v for k, v in runs.legacy_filled(cls, run_values.get(cls)).items() if k in known})
            return params.config_from_args(cls, args, base=base)
        exp = Experiment(game.env_id, args.algo, config(spec.config_cls), config(AtariConfig),
                         config(TrainerConfig), config(RewardConfig))
    except (KeyError, argparse.ArgumentTypeError) as e:
        parser.error(str(e).strip('"\''))

    stop = threading.Event()

    def on_signal(signum, frame):
        logging.info('stopping after the current episode (Ctrl+C again to abort)')
        stop.set()
        signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGINT, on_signal)

    if args.test_only and not exp.trainer_config.resume:
        parser.error('--test-only needs --resume <checkpoint>')
    try:
        trainer = build_trainer(exp, callbacks=[_EpisodeLog()], stop_event=stop, test_only=args.test_only)
    except ValueError as e:   # e.g. an action the game does not have
        parser.error(str(e))
    try:
        if args.test_only:
            tc = exp.trainer_config
            reason = trainer.run_test(tc.test_steps or tc.steps_per_epoch, args.test_epsilon)
        else:
            reason = trainer.run()
    finally:
        trainer.logger.close()
        trainer.env.close()
    logging.info('%s. results: %s', reason, trainer.logger.run_dir)
    return 0


class _EpisodeLog(TrainerCallback):
    def on_episode_end(self, trainer, r):
        logging.info('%s episode %d (epoch %d): reward %.0f, %d steps, %.0f steps/s, memory %s',
                     r.phase, r.episode, r.epoch, r.reward, r.steps, r.steps_per_sec,
                     r.agent_stats.get('memory', '-'))


if __name__ == '__main__':
    sys.exit(main())
