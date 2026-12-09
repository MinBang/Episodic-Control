"""GUI smoke test. Needs an X display (skipped otherwise), e.g.
    xvfb-run -a python -m pytest tests/test_gui.py"""
import os
import time

import pytest

tk = pytest.importorskip('tkinter')
pytestmark = pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='no X display')


def pump(root, seconds):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.01)


def wait_for(root, condition, timeout=60):
    end = time.time() + timeout
    while not condition() and time.time() < end:
        pump(root, 0.05)
    return condition()


class Event:
    pass


@pytest.fixture(autouse=True)
def settings_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('EPISODIC_SETTINGS_DIR', str(tmp_path / 'settings'))


def test_paper_filter_and_saved_settings(tmp_path):
    from envs import AtariConfig
    from gui.app import App
    from gui.param_page import ParamPage
    from rl.episodic import MFECConfig
    from trainer import presets

    root = tk.Tk()
    root.geometry('1200x800')
    try:
        app = App(root, 'ko')
        pump(root, 0.3)
        page = app.page
        page.filter_var.set('mfec')
        page._filter()
        assert sorted(g.env_id for g in page.visible) == ['Frostbite', 'MsPacman', 'Qbert', 'Riverraid',
                                                          'SpaceInvaders']
        page.filter_var.set('reported')
        page._filter()
        assert len(page.visible) == 57
        game = next(g for g in page.visible if g.env_id == 'MsPacman')
        app.select_game(game)
        params = app.page
        assert isinstance(params, ParamPage)
        assert '3,802.7' in params.paper_scores.cget('text') and '250' in params.paper_scores.cget('text')
        from envs.hud import HUD_CROP
        assert str(HUD_CROP['MsPacman'][1]) in params.crop_info.cget('text')      # per-game crop shown
        params.forms[AtariConfig].rows['crop_bottom'][1].set('0')
        pump(root, 0.1)
        assert '0' in params.crop_info.cget('text') and params.crop_canvas.find_withtag('crop') == ()
        params.forms[AtariConfig].rows['crop_bottom'][1].set('-1')
        assert params.delete_btn.instate(['disabled'])                    # nothing saved yet

        form = params._algo_tab
        form.rows['epsilon_start'][1].set('1.0')
        form.rows['epsilon_decay_steps'][1].set('10000')
        pump(root, 0.1)
        assert form.name_labels['epsilon_start'].cget('text').endswith('•')   # changed from the default
        assert form.name_labels['knn'].cget('text') == '이웃 수 k (knn)'          # readable name (variable name)
        knn_entry = form.rows['knn'][2]
        knn_entry.delete(0, 'end')
        knn_entry.insert(0, 'abc')                                          # numbers only
        assert form.rows['knn'][1].get() == ''
        knn_entry.insert(0, '11')
        # values with a meaning of their own are chosen by name
        from gui.widgets import ValueChoice
        crop = params.forms[AtariConfig].rows['crop_top']
        assert isinstance(crop[2], ValueChoice) and crop[2].combo.get() == '게임별 자동'
        crop[2].combo.current(len(crop[2].special))                         # "enter a number"
        crop[2]._on_choice()
        crop[2].number.set('20')
        assert crop[1].get() == '20' and '20' in params.crop_info.cget('text')
        crop[2].combo.current(1)                                            # no cut
        crop[2]._on_choice()
        assert crop[1].get() == '0'
        crop[1].set('-1')                                                   # set from outside (defaults)
        assert crop[2].combo.get() == '게임별 자동'
        assert not form.name_labels['knn'].cget('text').endswith('•')
        params._save_preset()
        assert presets.load('MsPacman')['values']['MFECConfig'] == {'epsilon_start': 1.0,
                                                                    'epsilon_decay_steps': 10000}

        # a new run of the program opens MsPacman with the saved values
        app.saved_params.clear()
        app.show_game_select()
        pump(root, 0.2)
        assert 'MsPacman' in app.page.saved
        app.select_game(game)
        form = app.page._algo_tab
        assert form.rows['epsilon_start'][1].get() == '1.0'
        assert form.rows['epsilon_decay_steps'][1].get() == '10_000'
        assert not app.page.delete_btn.instate(['disabled'])
        app.page._reset()                                                  # defaults in the form only
        assert form.rows['epsilon_start'][1].get() == str(MFECConfig().epsilon_start)
        assert presets.exists('MsPacman')
        app.page._recommended()                                            # recommended values in the form
        assert form.rows['epsilon_decay_steps'][1].get() == '10_000'

        # deleting the saved settings shows (and keeps) the defaults
        form.rows['knn'][1].set('5')
        app.page._remember()
        import tkinter.messagebox as mb
        ask = mb.askyesno
        mb.askyesno = lambda *a, **k: True
        try:
            app.page._delete_preset()
        finally:
            mb.askyesno = ask
        assert not presets.exists('MsPacman') and form.rows['knn'][1].get() == '11'
        app.show_game_select()
        pump(root, 0.2)
        assert 'MsPacman' not in app.page.saved
        app.select_game(game)
        assert app.page._algo_tab.rows['knn'][1].get() == '11'             # not the value typed before

        # the saved-settings window: recommended for all, select all, delete
        app.show_game_select()
        pump(root, 0.2)
        from gui.preset_manager import PresetManager
        import gui.preset_manager as pm
        ask = pm.messagebox.askyesno
        pm.messagebox.askyesno = lambda *a, **k: True
        try:
            win = PresetManager(app.page)
            win._all_recommended()
            assert len(win.games) == len(app.games) and len(app.page.saved) == len(app.games)
            win._toggle_all()
            assert len(win.checked) == len(app.games)
            win._delete()
            assert presets.list_saved() == [] and not app.page.saved
            win.destroy()
        finally:
            pm.messagebox.askyesno = ask
    finally:
        root.destroy()


@pytest.mark.parametrize('theme_name', ['light', 'dark'])
def test_select_game_set_parameters_and_train(tmp_path, theme_name):
    from gui.app import App
    from gui.param_page import ParamPage
    from gui.train_page import TrainPage
    from trainer.config import TrainerConfig

    root = tk.Tk()
    root.geometry('1200x800')
    try:
        app = App(root, 'ko', theme_name)
        pump(root, 0.5)
        page = app.page
        assert len(page.tiles) == len(app.games) > 100

        x0, y0, rect, name = page.tiles[0]
        e = Event()
        e.x, e.y = x0 + 20, y0 + 20
        page._on_motion(e)                                    # hover highlights
        assert page.hover == 0 and page.canvas.itemcget(rect, 'width') == '3.0'
        page.search_var.set('ㅔㅐㅜㅎ')                         # 'pong' typed in Korean mode
        pump(root, 0.2)
        assert [g.env_id for g in page.visible] == ['Pong']
        page.search_var.set('')
        page.entry.focus_force()
        pump(root, 0.2)
        for keysym in ('Hangul_E', 'Hangul_AE', 'Hangul_U', 'Hangul_Hieuh'):   # X keysyms, no text
            key = Event()
            key.keysym, key.char = keysym, ''
            page._on_key(key)
        pump(root, 0.2)
        assert page.search_var.get() == 'pong'
        assert [g.env_id for g in page.visible] == ['Pong']
        # a key the X server could not translate ('??') shows the Korean-mode hint
        page.entry.event_generate('<KeyPress>', keysym='Hangul_E')
        pump(root, 0.1)
        assert page.search_hint.cget('text') == app.tr('korean_mode_hint')
        assert page.search_var.get() == 'pong'
        x0, y0, _, _ = page.tiles[0]
        e.x, e.y = x0 + 20, y0 + 20
        page._on_click(e)                                     # click selects
        params = app.page
        assert isinstance(params, ParamPage) and params.game.env_id == 'Pong'

        # reward tab: fields that the chosen transform does not use are disabled, the preview follows
        from envs import AtariConfig, RewardConfig
        rform = params.forms[RewardConfig]
        rform.rows['reward_transform'][1].set('scale')
        rform.rows['reward_scale'][1].set('0.01')
        pump(root, 0.1)
        assert str(rform.rows['reward_clip_max'][2].cget('state')) == 'disabled'
        assert str(rform.rows['reward_power'][2].cget('state')) == 'disabled'
        assert '+200 → 2' in params.reward_preview.cget('text')
        rform.rows['reward_transform'][1].set('power')
        rform.rows['reward_power'][1].set('0.5')
        pump(root, 0.1)
        assert str(rform.rows['reward_power'][2].cget('state')) == 'normal'
        assert '+1600 → 40' in params.reward_preview.cget('text')
        rform.rows['reward_transform'][1].set('clip')
        rform.rows['life_loss_reward'][1].set('-1')
        pump(root, 0.1)
        assert str(rform.rows['reward_clip_max'][2].cget('state')) == 'normal'
        assert '+1600 → 1' in params.reward_preview.cget('text')
        # actions: check boxes for this game's actions
        aform = params.forms[AtariConfig]
        picker = aform.rows['actions'][2]
        assert picker.names == ['NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE']
        picker.checks['RIGHTFIRE'].set(False)
        picker._sync()
        assert aform.rows['actions'][1].get() == 'NOOP,FIRE,RIGHT,LEFT,LEFTFIRE'

        form = params.forms[TrainerConfig]
        form.rows['epochs'][1].set('abc')                     # invalid value is rejected
        errors = []
        form.collect(errors)
        assert errors
        form.rows['epochs'][1].set('2')
        form.rows['steps_per_epoch'][1].set('150')
        form.rows['output_dir'][1].set(str(tmp_path))
        assert params.start_run is None and params.start_combo.current() == 0   # default: empty memory
        assert 'resume' not in form.rows                     # not a setting: chosen with the start point
        params.start()
        train = app.page
        assert train.experiment.trainer_config.resume == ''
        assert isinstance(train, TrainPage)

        assert wait_for(root, lambda: train.state == 'running' and train.rewards)
        # the settings of this run, on the second tab of the right panel
        texts = [w.cget('text') for w in train.settings_box.winfo_children()]
        assert '사용할 행동  •' in texts and 'NOOP,FIRE,RIGHT,LEFT,LEFTFIRE' in texts and '게임별 자동' in texts
        # content shorter than the panel does not scroll (no gap above it)
        progress = train.side.nametowidget(train.side.tabs()[0])
        progress.canvas.yview_scroll(5, 'units')
        pump(root, 0.1)
        if progress.inner.winfo_height() <= progress.canvas.winfo_height():
            assert progress.canvas.yview()[0] == 0.0
        train._toggle_pause()                                 # pause / resume
        assert train.state == 'paused' and train.bridge.pause_event.is_set()
        train._toggle_pause()
        train._stop()                                         # stop ...
        assert wait_for(root, lambda: train.state in ('stopped', 'finished'))
        if train.state == 'stopped':
            steps = train.bridge.trainer.total_steps
            train._continue()                                 # ... and continue
            assert wait_for(root, lambda: train.state == 'finished')
            assert train.bridge.trainer.total_steps > steps
        assert train.episode_label.cget('text').startswith('Episode')
        assert train._last_memory['memory'] > 0
        assert len(train._last_memory['memory_per_action']) == 5          # only the chosen actions
        assert train.experiment.reward_config.life_loss_reward == -1.0
        train._back_to_params()                               # back to the parameters
        params = app.page
        assert isinstance(params, ParamPage)

        # results tab: the run just made, load it / test it only
        params._refresh_runs()
        mine = [i for i, r in enumerate(params.runs) if str(r.path).startswith(str(tmp_path))]
        assert len(mine) == 1
        assert params.start_run is None                       # back from training: new again by default
        params.runs_view.selection_set(str(mine[0]))
        pump(root, 0.1)
        run = params._selected_run()
        tform = params.forms[TrainerConfig]
        tform.rows['epochs'][1].set('99')
        params._algo_tab.rows['knn'][1].set('5')
        params._continue_selected_run()                       # start point = this run, its settings loaded
        assert params.start_run.path == run.path and params.start_combo.current() == 1
        assert params._algo_tab.rows['knn'][1].get() == '11'
        assert int(tform.rows['epochs'][1].get().replace('_', '')) > run.epochs_done    # room to continue
        assert params.start_btn.cget('text') == app.tr('start_continue')
        # a changed setting is marked and blocks continuing
        params._algo_tab.rows['knn'][1].set('5')
        params.forms[RewardConfig].rows['reward_transform'][1].set('raw')
        params._update_start_info()
        assert params._algo_tab.conflicts == {'knn': 11}
        assert params._algo_tab.name_labels['knn'].cget('text').endswith('≠')
        assert '11' in params._algo_tab.conflict_labels['knn'].cget('text')
        assert '⚠ 1' in params.notebook.tab(params._algo_tab.tab, 'text')
        assert '2' in params.start_info.cget('text') and '이웃 수 k' in params.start_info.cget('text')
        params.start()
        assert isinstance(app.page, ParamPage)                # did not start
        from gui.param_page import ConflictDialog
        dialogs = [w for w in root.winfo_children() if isinstance(w, ConflictDialog)]
        assert len(dialogs) == 1
        dialogs[0]._revert()                                  # take the trained values (epochs kept)
        pump(root, 0.3)
        assert params._algo_tab.rows['knn'][1].get() == '11' and params._algo_tab.conflicts == {}
        assert params.forms[RewardConfig].rows['reward_transform'][1].get() == 'clip'
        assert params.start_info.cget('text').startswith('✓')
        params.start_combo.current(0)                         # back to a new training
        params._on_start_from()
        assert params.start_run is None and params.start_btn.cget('text') == app.tr('start')
        params._continue_selected_run()
        tform.rows['epochs'][1].set(str(run.epochs_done + 1))
        params._update_start_info()
        assert params.start_info.cget('text').startswith('✓')
        params.start()                                        # continue in the same folder
        cont = app.page
        assert isinstance(cont, TrainPage) and cont.experiment.trainer_config.resume == str(run.checkpoint)
        assert wait_for(root, lambda: cont.state == 'finished')
        assert cont.bridge.trainer.logger.run_dir == run.path
        cont._back_to_params()
        params = app.page
        params._refresh_runs()
        assert len(params.runs) == 1 and params.runs[0].epochs_done == run.epochs_done + 1
        params.runs_view.selection_set('0')
        pump(root, 0.1)
        run = params._selected_run()
        ckpt = run.checkpoint.read_bytes()
        params.test_steps_var.set('60')
        params.test_realtime_var.set(False)
        params._test_selected_run()
        test = app.page
        assert isinstance(test, TrainPage) and test.test_mode
        assert wait_for(root, lambda: test.state == 'finished')
        assert run.checkpoint.read_bytes() == ckpt                       # unchanged
        assert test.stats['stat_epsilon'].cget('text') == '0'            # demo: argmax only
        assert (run.path / 'test_results.csv').exists()
        assert 'retest' in [n for n, b in test.buttons.items() if b.winfo_ismapped()]
        test._back_to_params()
        params = app.page
        params._refresh_runs()
        assert len(params.runs) == 1                      # only the run of this test (EPISODIC_RUNS_ROOT)
        params._toggle_all_runs()
        assert params.checked_runs == {0}
        import tkinter.messagebox as mb2
        ask = mb2.askyesno
        mb2.askyesno = lambda *a, **k: True
        try:
            params._delete_checked_runs()
        finally:
            mb2.askyesno = ask
        assert params.runs == [] and not run.path.exists()
    finally:
        root.destroy()


def test_nec_from_the_parameter_page(tmp_path):
    pytest.importorskip('torch')
    from gui.app import App
    from gui.train_page import TrainPage
    from trainer.config import TrainerConfig

    root = tk.Tk()
    root.geometry('1200x800')
    try:
        app = App(root, 'ko')
        app.select_game(next(g for g in app.games if g.env_id == 'MsPacman'))
        params = app.page
        params.algo_var.set(next(a.title for a in params.algorithms if a.name == 'nec'))
        params._on_algorithm()                               # the algorithm tab follows
        form = params._algo_tab
        assert form.config_cls.__name__ == 'NECConfig' and 'n_step' in form.rows
        assert 'NEC' in params.notebook.tab(form.tab, 'text')
        for name, value in (('dnd_size', '5000'), ('replay_size', '2000'), ('learn_start', '100'),
                            ('key_size', '32'), ('device', 'cpu')):
            form.rows[name][1].set(value)
        tform = params.forms[TrainerConfig]
        tform.rows['epochs'][1].set('1')
        tform.rows['steps_per_epoch'][1].set('300')
        params.start()
        train = app.page
        assert isinstance(train, TrainPage) and train.experiment.algorithm == 'nec'
        assert wait_for(root, lambda: train.state == 'finished', timeout=120)
        assert train.stats['stat_updates'].cget('text').split()[0] not in ('-', '0')
        assert train.stats['stat_paper'].cget('text').startswith('4,143')     # NEC, Ms. Pac-Man, 10M frames
        assert train._last_memory['memory'] > 0
    finally:
        root.destroy()
