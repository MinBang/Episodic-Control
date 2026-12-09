"""Tk application: game selection -> parameters -> training."""
import argparse
import logging
import os
import sys

MOBAXTERM_HELP = {
    'ko': ('GUI 를 띄울 X 디스플레이가 없습니다 (DISPLAY 가 비어 있음).\n'
           'MobaXterm 에서: 세션 설정 > SSH > Advanced SSH settings > "X11-Forwarding" 을 켜고 다시 접속한 뒤\n'
           '  echo $DISPLAY   # 예: localhost:10.0\n'
           '를 확인하세요. MobaXterm 오른쪽 위의 "X server" 아이콘이 켜져 있어야 합니다.\n'
           'GUI 없이 학습하려면: ./run.sh train --game MsPacman'),
    'en': ('No X display to open the GUI on (DISPLAY is empty).\n'
           'In MobaXterm: Session settings > SSH > Advanced SSH settings > enable "X11-Forwarding", reconnect and\n'
           '  echo $DISPLAY   # e.g. localhost:10.0\n'
           'The "X server" icon (top right in MobaXterm) must be on.\n'
           'To train without the GUI: ./run.sh train --game MsPacman'),
}


class App(object):
    def __init__(self, root, lang='auto', theme_name='light'):
        from envs import list_games
        from . import keyfix, theme
        from .i18n import Translator

        self.root = root
        self.lang = theme.detect_language(root) if lang == 'auto' else lang
        self.tr = Translator(self.lang)
        self.fonts = theme.apply(root, self.lang, theme_name)
        keyfix.install(root)   # typing works even if the X server gives Tk no keyboard map
        self.games = list_games()
        self.saved_params = {}     # game id -> last values entered on its parameter page (this run)
        self.game_filter = 'all'   # filter of the game page (this run)
        self.page = None
        root.title(self.tr('app_title'))
        root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.show_game_select()

    def _show(self, page):
        if self.page is not None:
            self.page.destroy()
        self.page = page
        page.pack(fill='both', expand=True)

    def show_game_select(self):
        from .game_select import GameSelectPage
        self._show(GameSelectPage(self.root, self))

    def select_game(self, game):
        from .param_page import ParamPage
        self.selected_game = game
        self._show(ParamPage(self.root, self, game))

    def start_training(self, game, experiment, display, test_steps=None, test_epsilon=0.0):
        """Train (or with ``test_steps``: only test the checkpoint of the experiment)."""
        from .train_page import TrainPage
        self._show(TrainPage(self.root, self, game, experiment, display, test_steps=test_steps,
                             test_epsilon=test_epsilon))

    def on_close(self):
        from tkinter import messagebox
        from .train_page import TrainPage
        page = self.page
        if isinstance(page, TrainPage) and page.bridge.is_running():
            if not messagebox.askyesno(self.tr('quit_title'), self.tr('quit_confirm'), parent=self.root):
                return
            page.stop_and_wait(self.root.destroy)
            return
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='main.py gui', description='Episodic control GUI')
    parser.add_argument('--lang', default='auto', choices=['auto', 'ko', 'en'],
                        help='UI language (auto: Korean if a Korean font is installed)')
    parser.add_argument('--theme', default='light', choices=['light', 'dark'], help='colour theme (default: light)')
    parser.add_argument('--geometry', default=None, help='window size, e.g. 1360x900 (default: fits the screen)')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', datefmt='%H:%M:%S')

    lang_hint = 'en' if args.lang == 'en' else 'ko'
    if not os.environ.get('DISPLAY'):
        print(MOBAXTERM_HELP[lang_hint], file=sys.stderr)
        return 1
    try:
        import tkinter as tk
    except ImportError:
        print('tkinter is missing: sudo apt-get install python3-tk  (or run install.sh)', file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print('cannot open display %s: %s\n\n%s' % (os.environ.get('DISPLAY'), e, MOBAXTERM_HELP[lang_hint]),
              file=sys.stderr)
        return 1
    if args.geometry:
        root.geometry(args.geometry)
    else:  # as large as the design wants, but never larger than the screen
        w = min(1400, root.winfo_screenwidth() - 40)
        h = min(940, root.winfo_screenheight() - 90)
        root.geometry('%dx%d+20+20' % (w, h))
    root.minsize(900, 560)
    App(root, args.lang, args.theme)
    root.mainloop()
    return 0
