"""Train the VAE state embedding of MFEC for one game, and find it for a run.

    python main.py vae --game MsPacman [--frames 50000] [--epochs 10] [--latent 64] [--threads 4]

The VAE learns from frames of random play with the environment settings of
training: the screen size and the crop must be those of the runs that use it
(``--use-saved`` takes the game's saved settings; other environment options are
given like for ``train``). It is saved as models/vae/<Game>.npz (next to runs/),
where an MFEC run with projection=VAE finds it. Training runs on the CPU.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from common import params
from envs import AtariConfig, make_env
from envs.catalog import get_game

from . import presets
from .logger import PROJECT_DIR

log = logging.getLogger(__name__)

# environment settings that change what the screens look like
PREPROCESSING = ('screen_size', 'crop_top', 'crop_bottom')


def models_root():
    """models/ next to runs/, or $EPISODIC_MODELS_ROOT (the tests use it)."""
    root = os.environ.get('EPISODIC_MODELS_ROOT')
    return Path(root) if root else PROJECT_DIR / 'models'


def default_vae_path(game_id):
    return models_root() / 'vae' / ('%s.npz' % game_id)


def resolve_vae_path(value, game_id):
    """The file of a vae_file setting: empty = the game's default; relative = in the project folder."""
    if not value:
        return default_vae_path(game_id)
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def prepare_vae(exp):
    """For a new MFEC run with projection=VAE: find the VAE file and check that
    it was trained on the screens of this run (game, screen size, crop). Fills in
    ``algo_config.vae_file``, so the run's config.json names the file."""
    cfg = exp.algo_config
    if getattr(cfg, 'projection', None) != 'VAE':
        return None
    path = resolve_vae_path(cfg.vae_file, exp.game_id)
    if not path.is_file():
        raise ValueError('no VAE for %s (%s). Train it first: ./run.sh vae --game %s (with the screen size and crop '
                         'of this run, e.g. --use-saved)' % (exp.game_id, path, exp.game_id))
    from rl.episodic.vae import read_vae_file
    _, meta = read_vae_file(path, weights=False)
    if meta.get('game') != exp.game_id:
        raise ValueError('the VAE %s was trained on %s, not %s' % (path, meta.get('game'), exp.game_id))
    trained = meta.get('env', {})
    diff = ['%s %r (VAE) / %r (now)' % (k, trained.get(k), getattr(exp.env_config, k))
            for k in PREPROCESSING if trained.get(k) != getattr(exp.env_config, k)]
    if diff:
        raise ValueError('the VAE %s was trained on other screens: %s. Train it again with the settings of this run '
                         '(./run.sh vae --game %s with the same options) or change them back'
                         % (path, ', '.join(diff), exp.game_id))
    cfg.vae_file = str(path)
    return path


def collect_frames(game_id, env_config, n, seed=0, report=None):
    """``n`` observations of random play (uniform over the run's actions)."""
    env = make_env(game_id, env_config, seed=seed)
    rng = np.random.RandomState(seed)
    frames = np.empty((n,) + tuple(env.observation_shape), dtype=np.uint8)
    try:
        obs, _ = env.reset()
        for i in range(n):
            frames[i] = obs
            obs, _, done, truncated, _ = env.step(int(rng.randint(env.num_actions)))
            if done or truncated:
                obs, _ = env.reset()
            if report is not None and (i + 1) % 10_000 == 0:
                report(i + 1)
        games = env.games_played
    finally:
        env.close()
    return frames, games


def build_parser():
    parser = argparse.ArgumentParser(
        prog='main.py vae',
        description='Train the VAE state embedding of MFEC for one game on frames of random play (CPU). '
                    'Saved as models/vae/<Game>.npz unless --out is given; an MFEC run with projection=VAE uses it.')
    parser.add_argument('--game', required=True, help='Atari game, e.g. MsPacman')
    parser.add_argument('--frames', type=int, default=50_000,
                        help='observations of random play to learn from (default %(default)s; 50,000 of 84x84 '
                             'take 350 MB)')
    parser.add_argument('--epochs', type=int, default=10, help='passes over the frames (default %(default)s)')
    parser.add_argument('--latent', type=int, default=64,
                        help='latent size = key size of MFEC (default %(default)s, as the random projection)')
    parser.add_argument('--batch', type=int, default=128, help='batch size (default %(default)s)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Adam learning rate (default %(default)s)')
    parser.add_argument('--beta', type=float, default=1.0, help='weight of the KL term (default %(default)s)')
    parser.add_argument('--seed', type=int, default=0, help='random play and initial weights (default %(default)s)')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for PyTorch (default %(default)s)')
    parser.add_argument('--out', help='file (.npz); default models/vae/<Game>.npz')
    parser.add_argument('--use-saved', action='store_true',
                        help="start from the game's saved settings (screen size, crop) as the GUI uses them")
    params.add_arguments(parser, AtariConfig,
                         'environment: Atari (screen size and crop must be those of the runs that use the VAE)')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S')
    try:
        game = get_game(args.game)
        preset = presets.load(game.env_id) if args.use_saved else None
        env_config = params.config_from_args(AtariConfig, args, base=presets.values_for(preset, AtariConfig))
    except (KeyError, argparse.ArgumentTypeError) as e:
        parser.error(str(e).strip('"\''))
    if args.frames < 2 or args.epochs < 1 or args.latent < 1 or args.batch < 1:
        parser.error('--frames >= 2, --epochs, --latent and --batch >= 1')
    out = Path(args.out).expanduser() if args.out else default_vae_path(game.env_id)
    if out.suffix != '.npz':
        parser.error('--out must end with .npz')

    from rl.episodic.vae import import_torch, save_vae_file, train_vae
    torch = import_torch()
    torch.set_num_threads(max(1, args.threads))

    t0 = time.time()
    log.info('collecting %d frames of random play in %s', args.frames, game.env_id)
    frames, games = collect_frames(game.env_id, env_config, args.frames, args.seed,
                                   report=lambda n: log.info('  %d frames', n))
    distinct = len({f.tobytes() for f in frames})
    log.info('%d frames (%d distinct) from %d games in %.0f s', len(frames), distinct, games, time.time() - t0)

    def report(entry):
        text = 'epoch %d/%d: train loss %.1f' % (entry['epoch'], args.epochs, entry['train_loss'])
        if 'valid_loss' in entry:
            text += ', validation loss %.1f (reconstruction %.1f, KL %.1f)' % (
                entry['valid_loss'], entry['valid_reconstruction'], entry['valid_kl'])
        log.info('%s  [%.0f s]', text, time.time() - t0)

    model, history = train_vae(frames, latent_dim=args.latent, epochs=args.epochs, batch_size=args.batch,
                               lr=args.lr, beta=args.beta, seed=args.seed, log=report)
    meta = dict(game=game.env_id, observation_shape=list(frames.shape[1:]), latent_dim=args.latent,
                env={k: getattr(env_config, k) for k in PREPROCESSING}, env_config=params.to_dict(env_config),
                frames=len(frames), distinct_frames=distinct, games=games, epochs=len(history), batch=args.batch,
                lr=args.lr, beta=args.beta, seed=args.seed, history=history,
                created=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=round(time.time() - t0, 1))
    save_vae_file(out, model, meta)
    log.info('saved %s (%.0f s)', out, time.time() - t0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
