#!/usr/bin/env python3
"""Episodic control experiments on Atari.

    python main.py                  GUI: pick a game, set parameters, watch training
    python main.py gui [--lang en]  same
    python main.py train --game MsPacman [options]   train without GUI (--help for options)
    python main.py games            list the Atari games
    python main.py thumbnails       create the game screenshots used by the GUI
    python main.py presets [--list | --recommended GAME... | --recommended-all | --delete GAME... | --delete-all]
                                    saved settings per game (the GUI opens a game with them)
    python main.py vae --game MsPacman [--frames 50000] [--epochs 10]
                                    train the VAE state embedding of MFEC (projection=VAE) on random play
    python main.py backtest [--quick] [--run RUN] [--setting SPEC]
                                    score reward settings on scripted Ms. Pac-Man choices, without the game
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def presets_command(argv):
    import argparse
    from envs import list_games
    from trainer import presets
    parser = argparse.ArgumentParser(prog='main.py presets', description='saved settings per game')
    parser.add_argument('--list', action='store_true', help='list the games with saved settings')
    parser.add_argument('--recommended', nargs='+', metavar='GAME', help='save the recommended settings for these games')
    parser.add_argument('--recommended-all', action='store_true', help='save the recommended settings for every game')
    parser.add_argument('--delete', nargs='+', metavar='GAME', help='delete the saved settings of these games')
    parser.add_argument('--delete-all', action='store_true', help='delete all saved settings')
    args = parser.parse_args(argv)
    all_ids = [g.env_id for g in list_games()]
    if args.recommended_all or args.recommended:
        ids = all_ids if args.recommended_all else args.recommended
        unknown = [g for g in ids if g not in all_ids]
        if unknown:
            parser.error('unknown game(s): %s' % ', '.join(unknown))
        folder = presets.save_recommended(ids)
        print('recommended settings saved for %d games in %s' % (len(ids), presets.settings_dir()))
        if folder:
            print('previous settings backed up to %s' % folder)
    if args.delete_all or args.delete:
        ids = presets.list_saved() if args.delete_all else args.delete
        presets.delete_many(ids)
        print('deleted saved settings of %d games' % len(ids))
    if args.list or not (args.recommended or args.recommended_all or args.delete or args.delete_all):
        for g in presets.list_saved():
            p = presets.load(g) or {}
            n = sum(len(v) for v in p.get('values', {}).values())
            print('%-18s %2d changed values  %s' % (g, n, p.get('saved_at', '')))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv and not argv[0].startswith('-') else 'gui'
    rest = argv[1:] if argv and argv[0] == command else argv

    if command == 'gui':
        from gui.app import main as gui_main
        return gui_main(rest)
    if command == 'train':
        from trainer.cli import main as train_main
        return train_main(rest)
    if command == 'games':
        from envs.catalog import list_games
        for g in list_games():
            print('%-18s %-20s %s' % (g.env_id, g.rom, g.title))
        return 0
    if command == 'presets':
        return presets_command(rest)
    if command == 'vae':
        from trainer.vae import main as vae_main
        return vae_main(rest)
    if command == 'backtest':
        from tools.reward_backtest import main as backtest_main
        return backtest_main(rest)
    if command == 'thumbnails':
        from envs.catalog import main as thumbs_main
        return thumbs_main(rest)
    if command in ('help', '-h', '--help'):
        print(__doc__)
        return 0
    print('unknown command %r\n%s' % (command, __doc__), file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main() or 0)
