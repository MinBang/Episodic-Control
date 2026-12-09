"""List of Atari games and their screenshot thumbnails for the GUI.

Thumbnails are captured by playing each game with random actions and are
cached as PNG files in ``src/.cache/thumbnails`` (override with the
``EPISODIC_CACHE_DIR`` environment variable).
"""
import argparse
import concurrent.futures
import dataclasses
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent


@dataclasses.dataclass(frozen=True)
class GameInfo:
    rom: str     # ale-py ROM id, e.g. 'ms_pacman'
    env_id: str  # gymnasium name, e.g. 'MsPacman' (ALE/MsPacman-v5)
    title: str   # display name, e.g. 'Ms Pacman'


def _quiet_ale():
    from ale_py import ALEInterface, LoggerMode
    ALEInterface.setLoggerMode(LoggerMode.Error)


def list_games():
    """All Atari games that have a gymnasium ``ALE/<Name>-v5`` environment."""
    import gymnasium as gym
    import ale_py
    from ale_py import roms
    gym.register_envs(ale_py)
    games = []
    for rom in roms.get_all_rom_ids():
        env_id = rom.title().replace('_', '')  # same rule as ale_py's registration
        if 'ALE/%s-v5' % env_id in gym.envs.registry:
            games.append(GameInfo(rom, env_id, rom.replace('_', ' ').title()))
    return sorted(games, key=lambda g: g.title)


def get_game(name):
    """Find a game by env id ('MsPacman'), ROM id ('ms_pacman') or title."""
    key = name.lower().replace(' ', '').replace('_', '').replace('-', '')
    for g in list_games():
        if key in (g.env_id.lower(), g.rom.replace('_', ''), g.title.lower().replace(' ', '')):
            return g
    raise KeyError('unknown Atari game %r (see: python main.py games)' % name)


_ACTION_CACHE = {}


def action_names(rom):
    """Names of the game's ALE minimal action set, e.g. ['NOOP', 'UP', ...]."""
    if rom not in _ACTION_CACHE:
        _quiet_ale()
        from ale_py import ALEInterface, roms
        ale = ALEInterface()
        ale.loadROM(roms.get_rom_path(rom))
        _ACTION_CACHE[rom] = [a.name for a in ale.getMinimalActionSet()]
    return list(_ACTION_CACHE[rom])


# ------------------------------------------------------------------ thumbnails
def cache_dir():
    base = os.environ.get('EPISODIC_CACHE_DIR')
    return Path(base) if base else SRC_DIR / '.cache'


def thumbnail_path(rom):
    return cache_dir() / 'thumbnails' / ('%s.png' % rom)


def _colourfulness(rgb):
    flat = rgb.reshape(-1, 3).astype(np.uint32)
    codes = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    return len(np.unique(codes)) + rgb.std() / 10.0


def capture_screenshot(rom, frames=2400, every=120, seed=0):
    """Play ``rom`` with random actions and return the most colourful screen
    (title screens and black frames have few colours)."""
    _quiet_ale()
    from ale_py import ALEInterface, roms
    ale = ALEInterface()
    ale.setInt('random_seed', seed)
    ale.setFloat('repeat_action_probability', 0.0)
    ale.loadROM(roms.get_rom_path(rom))
    actions = ale.getMinimalActionSet()
    rng = np.random.RandomState(seed)
    best, best_score = ale.getScreenRGB(), -1.0
    action = actions[0]
    for t in range(1, frames + 1):
        if t % 8 == 0:
            action = actions[rng.randint(len(actions))]
        ale.act(action)
        if ale.game_over():
            ale.reset_game()
        if t % every == 0:
            screen = ale.getScreenRGB()
            score = _colourfulness(screen) * (1.0 + 0.1 * t / frames)  # prefer later frames
            if score > best_score:
                best, best_score = screen.copy(), score
    return best


def _make_thumbnail(rom, path):
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.png')
    Image.fromarray(capture_screenshot(rom)).save(tmp)
    os.replace(tmp, path)  # atomic: a reader never sees half a file
    return rom


def missing_thumbnails(games=None):
    games = list_games() if games is None else games
    return [g for g in games if not thumbnail_path(g.rom).exists()]


def build_thumbnails(games=None, force=False, workers=None, progress=None):
    """Create missing thumbnails in parallel. ``progress(done, total, rom)``
    is called after each one. Returns the number created."""
    games = list_games() if games is None else games
    todo = games if force else missing_thumbnails(games)
    if not todo:
        return 0
    workers = workers or max(1, min(len(todo), (os.cpu_count() or 2) - 1, 16))
    ctx = multiprocessing.get_context('spawn')  # safe next to a running Tk GUI
    done = 0
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        futures = [pool.submit(_make_thumbnail, g.rom, str(thumbnail_path(g.rom))) for g in todo]
        for fut in concurrent.futures.as_completed(futures):
            try:
                rom = fut.result()
            except Exception as e:  # one broken ROM must not stop the rest
                print('thumbnail failed: %s' % e, file=sys.stderr)
                rom = None
            done += 1
            if progress:
                progress(done, len(todo), rom)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description='Create the Atari thumbnails used by the GUI')
    parser.add_argument('--force', action='store_true', help='recreate existing thumbnails')
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args(argv)

    def progress(done, total, rom):
        print('\r  thumbnails %d/%d %-24s' % (done, total, rom or ''), end='', flush=True)
    n = build_thumbnails(force=args.force, workers=args.workers, progress=progress)
    print('\n  %d thumbnails created in %s' % (n, cache_dir() / 'thumbnails') if n else '  all thumbnails exist (%s)' % (cache_dir() / 'thumbnails'))


if __name__ == '__main__':
    main()
