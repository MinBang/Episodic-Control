"""Page 3: training view. Game screen with the episode number on top, live
statistics, what is in the episodic memory, and a reward chart.

The screen can be switched on and off while training continues; training can
be paused, stopped, and continued after a stop (same agent, same run folder).
"""
import collections
import copy
import math
import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from common import params
from envs import paper_results

from . import theme
from .bridge import GuiBridge
from .widgets import ScrollableFrame

SCREEN_W, SCREEN_H = 160, 210
CHART_W, CHART_H = 380, 200
MOVING_AVERAGE = 10            # episodes in the line of the reward chart
# how often states repeat in the paper (Blundell et al. 2016, Section 4.1)
PAPER_REPEAT_RATE = {'MsPacman': 50, 'Qbert': 60, 'SpaceInvaders': 45, 'Frostbite': 10, 'Riverraid': 10}


def experiment_trains_network(experiment):
    """True for algorithms with a trained network (their stats have 'updates')."""
    return experiment.algorithm == 'nec'


def _fmt_num(value, digits=0):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '-'
    return '{:,.{d}f}'.format(value, d=digits)


def _fmt_time(seconds):
    seconds = int(seconds)
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


class TrainPage(ttk.Frame):
    def __init__(self, master, app, game, experiment, display, test_steps=None, test_epsilon=0.0):
        super().__init__(master)
        self.test_mode = test_steps is not None   # only test a trained agent (no learning)
        self.test_epsilon = test_epsilon
        self.app = app
        self.tr = app.tr
        self.fonts = app.fonts
        self.game = game
        self.experiment = experiment
        self.display = display
        self.max_scale = display.scale
        self.bridge = GuiBridge(display, experiment.env_config.frame_skip)
        self.rewards = []                       # training episode rewards (chart)
        self.last100 = collections.deque(maxlen=100)
        self.recent_games = collections.deque(maxlen=10)   # scores of finished games
        self.paper_score = paper_results.algorithm_score(game.rom, experiment.algorithm)
        self.start_time = time.time()
        self.state = 'starting'                 # starting | running | paused | stopped | finished | error
        self.action_names = []
        self._photo = None
        self._frame_info = None
        self._screen_size = (SCREEN_W * self.max_scale, SCREEN_H * self.max_scale)
        self._chart_dirty = False
        self._last_chart = 0.0
        self._last_memory = None
        self._polling = False

        self._build()
        self._set_state('starting')
        self.bridge.start(experiment, test_steps=test_steps, test_epsilon=test_epsilon)
        self._start_polling()

    # ------------------------------------------------------------------- build
    def _build(self):
        tr = self.tr
        top = ttk.Frame(self, style='Panel.TFrame', padding=(16, 10))
        top.pack(fill='x')
        ttk.Label(top, text=self.game.title, style='PanelTitle.TLabel').pack(side='left')
        ttk.Label(top, text='  ·  %s' % self.experiment.algorithm.upper(), style='PanelMuted.TLabel').pack(
            side='left', pady=(6, 0))
        if self.test_mode:
            badge, color = self.tr('test_mode_badge', eps='%g' % self.test_epsilon), 'original'
        elif self.experiment.trainer_config.resume:   # continuing a saved run
            badge = self.tr('mode_continue', name=Path(self.experiment.trainer_config.resume).parent.name)
            color = 'paper'
        else:
            badge, color = self.tr('mode_new'), 'option'
        if not self.test_mode and getattr(self.experiment.env_config, 'restart_on_life_loss', False):
            badge = self.tr('mode_one_life', mode=badge)   # training scores are scores of one life
        tk.Label(top, text=badge, bg=theme.SOURCE_COLORS[color], fg=theme.BADGE_TEXT,
                 font=self.fonts.small, padx=8).pack(side='left', padx=12, pady=(6, 0))

        # buttons on the right; which ones are shown depends on the state
        self.controls = ttk.Frame(top, style='Panel.TFrame')
        self.controls.pack(side='right')
        self.buttons = {
            'pause': ttk.Button(self.controls, text=tr('pause'), command=self._toggle_pause),
            'stop': ttk.Button(self.controls, text=tr('stop'), command=self._stop),
            'continue': ttk.Button(self.controls, text=tr('continue'), style='Accent.TButton',
                                   command=self._continue),
            'restart': ttk.Button(self.controls, text=tr('restart'), command=self._restart),
            'retest': ttk.Button(self.controls, text=tr('retest'), style='Accent.TButton', command=self._continue),
            'params': ttk.Button(self.controls, text=tr('back_to_params'), command=self._back_to_params),
            'new': ttk.Button(self.controls, text=tr('new_experiment'), command=self._new_experiment),
        }
        self.realtime_var = tk.BooleanVar(value=self.display.realtime)
        ttk.Checkbutton(top, text=tr('realtime'), variable=self.realtime_var, style='Panel.TCheckbutton',
                        command=self._toggle_realtime).pack(side='right', padx=(8, 16))
        self.show_var = tk.BooleanVar(value=self.display.show_screen)
        ttk.Checkbutton(top, text=tr('show_screen'), variable=self.show_var, style='Panel.TCheckbutton',
                        command=self._toggle_screen).pack(side='right', padx=8)

        # status line first so it is never pushed out of a small window
        self.status = ttk.Label(self, style='Muted.TLabel', padding=(16, 6))
        self.status.pack(fill='x', side='bottom')

        body = ttk.Frame(self, padding=(16, 12))
        body.pack(fill='both', expand=True)
        self._body = body
        body.bind('<Configure>', lambda e: self._fit_screen(), add='+')

        # left: episode number on top of the game screen (screen shrinks to fit)
        left = ttk.Frame(body)
        left.pack(side='left', fill='y')
        self.episode_label = ttk.Label(left, text=tr('preparing'), style='Big.TLabel')
        self.episode_label.pack(anchor='w')
        self.sub_label = ttk.Label(left, text='', style='Muted.TLabel')
        self.sub_label.pack(anchor='w', pady=(0, 6))
        w, h = self._screen_size
        self.screen = tk.Canvas(left, width=w, height=h, bg='#000000', highlightthickness=1,
                                highlightbackground=theme.BORDER)
        self.screen.pack(fill='both', expand=True, anchor='n')
        self.screen_image = self.screen.create_image(w // 2, 0, anchor='n')
        self.screen_text = self.screen.create_text(w // 2, h // 2, text='', fill='#c9d1d9',
                                                   font=self.fonts.bold, justify='center')
        self.screen.bind('<Configure>', lambda e: self._fit_screen())
        self._toggle_screen()

        # right: two tabs - progress (statistics, memory, chart) and the settings of this run;
        # each scrolls when the window is small
        side = ttk.Notebook(body)
        side.pack(side='left', fill='both', expand=True, padx=(16, 0))
        self.side = side
        scroll = ScrollableFrame(side, background=theme.PANEL)
        side.add(scroll, text=tr('side_progress'))
        settings = ScrollableFrame(side, background=theme.PANEL)
        side.add(settings, text=tr('side_settings'))
        self.settings_tab = settings
        self.settings_box = ttk.Frame(settings.inner, style='Panel.TFrame', padding=(16, 12))
        self.settings_box.pack(fill='both', expand=True)
        self._show_settings(self.experiment.algo_config)
        right = ttk.Frame(scroll.inner, style='Panel.TFrame', padding=(16, 12))
        right.pack(fill='both', expand=True)
        grid = ttk.Frame(right, style='Panel.TFrame')
        grid.pack(anchor='nw', fill='x')
        self.stats = {}
        keys = ['stat_phase', 'stat_epoch', 'stat_steps', 'stat_ep_reward', 'stat_last_reward', 'stat_avg100',
                'stat_best_reward', 'stat_best_score', 'stat_recent_games', 'stat_epsilon', 'stat_speed',
                'stat_elapsed']
        if self.paper_score is not None:
            keys.append('stat_paper')
        if experiment_trains_network(self.experiment):
            keys.append('stat_updates')
        rows = (len(keys) + 1) // 2
        for i, key in enumerate(keys):  # two columns of label/value pairs
            r, c = i % rows, (i // rows) * 2
            title = tr(key, name=self.experiment.algorithm.upper()) if key == 'stat_paper' else tr(key)
            ttk.Label(grid, text=title, style='PanelMuted.TLabel').grid(
                row=r, column=c, sticky='w', pady=2, padx=(0 if c == 0 else 40, 0))
            label = ttk.Label(grid, text='-', style='PanelBold.TLabel')
            label.grid(row=r, column=c + 1, sticky='e', padx=(24, 0), pady=2)
            self.stats[key] = label

        # memory: how many screens are stored, repeats, replacements
        ttk.Separator(right).pack(fill='x', pady=10)
        mem_head = ttk.Frame(right, style='Panel.TFrame')
        mem_head.pack(fill='x')
        ttk.Label(mem_head, text=tr('memory_title'), style='PanelBold.TLabel').pack(side='left')
        self.mem_total = ttk.Label(mem_head, text='-', style='PanelBold.TLabel')
        self.mem_total.pack(side='right')
        help_label = ttk.Label(right, text=tr('memory_help_' + self.experiment.algorithm), style='PanelMuted.TLabel',
                               justify='left')
        help_label.pack(anchor='w', fill='x', pady=(2, 6))
        right.bind('<Configure>', lambda e: help_label.configure(wraplength=max(200, e.width - 40)), add='+')
        self.mem_bars = tk.Canvas(right, height=96, bg=theme.PANEL, highlightthickness=0)
        self.mem_bars.pack(fill='x')
        self.mem_bars.bind('<Configure>', lambda e: self._draw_memory())
        self.mem_last = ttk.Label(right, text='', style='Panel.TLabel', justify='left')
        self.mem_last.pack(anchor='w', fill='x', pady=(6, 0))
        right.bind('<Configure>', lambda e: self.mem_last.configure(wraplength=max(200, e.width - 40)), add='+')
        self.mem_rate = ttk.Label(right, text='', style='Panel.TLabel')
        self.mem_rate.pack(anchor='w')

        ttk.Separator(right).pack(fill='x', pady=10)
        ttk.Label(right, text=tr('chart_title'), style='PanelBold.TLabel').pack(anchor='w', pady=(0, 4))
        self.chart = tk.Canvas(right, width=CHART_W, height=CHART_H, bg=theme.CHART_BG, highlightthickness=1,
                               highlightbackground=theme.BORDER)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>', lambda e: self._draw_chart())

    # ---------------------------------------------------------------- controls
    def _set_state(self, state):
        self.state = state
        shown = {'starting': ['stop'], 'running': ['pause', 'stop'], 'paused': ['pause', 'stop'],
                 'stopped': ['continue', 'restart', 'params', 'new'],
                 'finished': ['restart', 'params', 'new'], 'error': ['restart', 'params', 'new']}[state]
        if self.test_mode and state in ('stopped', 'finished'):
            shown = ['retest', 'params', 'new']
        for b in self.buttons.values():
            b.pack_forget()
        for name in shown:
            self.buttons[name].pack(side='left', padx=4)
        self.buttons['pause'].configure(text=self.tr('resume_pause' if state == 'paused' else 'pause'))
        self.buttons['stop'].configure(state='normal', text=self.tr('stop'))

    def _toggle_screen(self):
        show = self.show_var.get()
        self.bridge.show_screen = show
        if show:
            self.screen.itemconfigure(self.screen_text, text='')
        else:
            self.screen.itemconfigure(self.screen_image, image='')
            self._photo = None
            self.screen.itemconfigure(self.screen_text, text=self.tr('screen_off'))

    def _toggle_realtime(self):
        self.bridge.realtime = self.realtime_var.get()

    def _toggle_pause(self):
        paused = self.state != 'paused'
        self.bridge.set_paused(paused)
        self._set_state('paused' if paused else 'running')
        self._set_status(self.tr('paused') if paused else self.tr('running'))

    def _stop(self):
        self.bridge.stop()
        self.buttons['stop'].configure(text=self.tr('stopping'), state='disabled')
        self.buttons['pause'].pack_forget()

    def _continue(self):
        if self.bridge.resume():
            self._set_state('running')
            self._set_status(self.tr('testing' if self.test_mode else 'continued'))
            self._start_polling()

    def _leave(self):
        self.bridge.close()

    def _restart(self):
        self._leave()
        exp = copy.deepcopy(self.experiment)
        exp.trainer_config.resume = ''      # "from the beginning": a new agent
        self.app.start_training(self.game, exp, self.display)

    def _back_to_params(self):
        self._leave()
        self.app.select_game(self.game)

    def _new_experiment(self):
        self._leave()
        self.app.show_game_select()

    def stop_and_wait(self, then):
        """Stop training and call ``then`` once the thread has saved and exited."""
        self._stop()

        def wait():
            if self.bridge.is_running():
                self.after(100, wait)
            else:
                self.bridge.close()
                then()
        wait()

    def destroy(self):
        if not self.bridge.is_running():
            self.bridge.close()
        super().destroy()

    # ------------------------------------------------------------- the screen
    def _fit_screen(self):
        """Largest game screen that fits the available height and at most 55% of
        the width, keeps the aspect ratio and is at most `scale` x. The canvas
        width follows, so no space is wasted next to the screen."""
        height = self.screen.winfo_height()
        body_w = self._body.winfo_width()
        if height <= 1 or body_w <= 1:
            return
        s = min(height / float(SCREEN_H), 0.55 * body_w / float(SCREEN_W), self.max_scale)
        s = max(s, 0.5)
        self._screen_size = (int(SCREEN_W * s), int(SCREEN_H * s))
        want = self._screen_size[0] + 2
        if abs(int(self.screen.cget('width')) - want) > 2:
            self.screen.configure(width=want)
        self.screen.coords(self.screen_image, want // 2, 0)
        self.screen.coords(self.screen_text, want // 2, height // 2)

    def _draw_frame(self):
        item = self.bridge.take_frame()
        if item is None or not self.show_var.get():
            return
        frame, self._frame_info = item
        img = Image.fromarray(frame)
        if img.size != self._screen_size:
            img = img.resize(self._screen_size, Image.NEAREST)
        if self._photo is None or (self._photo.width(), self._photo.height()) != img.size:
            self._photo = ImageTk.PhotoImage(img, master=self)
            self.screen.itemconfigure(self.screen_image, image=self._photo)
        else:
            self._photo.paste(img)

    # -------------------------------------------------------------------- poll
    def _start_polling(self):
        if not self._polling:
            self._polling = True
            self.after(50, self._poll)

    def _poll(self):
        if not self.winfo_exists():
            return
        self._draw_frame()
        self._update_step()
        try:
            for _ in range(200):
                self._handle(self.bridge.events.get_nowait())
        except queue.Empty:
            pass
        if self._chart_dirty and time.time() - self._last_chart > 0.5:
            self._draw_chart()
        if self.state in ('starting', 'running', 'paused') or self.bridge.is_running():
            self.after(max(15, int(1000 * self.bridge.frame_interval)), self._poll)
        else:
            self._polling = False

    def _set_status(self, text):
        run_dir = self.bridge.trainer.logger.run_dir if self.bridge.trainer else ''
        self.status.configure(text='%s   ·   %s' % (text, self.tr('run_dir', path=run_dir)) if run_dir else text)

    def _update_step(self):
        info = self.bridge.latest_step
        if info is None:
            return
        # the header describes the frame on screen (frames are sampled), the
        # statistics the latest step
        shown = self._frame_info if (self.show_var.get() and self._frame_info is not None) else info
        key = 'episode' if shown.phase == 'train' else 'test_episode'
        self.episode_label.configure(text=self.tr(key, n=shown.episode))
        self.sub_label.configure(text='%s   ·   %s' % (self.tr('game_no', n=shown.game),
                                                       self.tr('score', s=shown.game_score)))
        s = self.stats
        s['stat_phase'].configure(text=self.tr('phase_' + info.phase))
        s['stat_epoch'].configure(text='%d / %d' % (info.epoch, self.experiment.trainer_config.epochs))
        s['stat_steps'].configure(text=_fmt_num(info.total_steps))
        if self.paper_score is not None:   # how far we are towards the 10M frames of the paper's number
            frames = info.total_steps * self.experiment.env_config.frame_skip
            s['stat_paper'].configure(text=self.tr('paper_progress', score=self.paper_score,
                                                   pct=100.0 * frames / paper_results.TABLE3_FRAMES))
        s['stat_ep_reward'].configure(text=_fmt_num(info.episode_reward))
        if self.state in ('running', 'starting'):
            s['stat_elapsed'].configure(text=_fmt_time(time.time() - self.start_time))

    def _handle(self, event):
        kind = event[0]
        s = self.stats
        if kind == 'started':
            trainer = event[1]
            self.action_names = list(getattr(trainer.env, 'action_meanings', []))
            self._set_status(self.tr('testing' if self.test_mode else 'running'))
            # memory panel right away (a loaded agent already has a memory)
            self._last_memory = trainer.agent.stats()
            self._show_settings(trainer.agent.config)   # what the agent really uses (a demo: its own)
            self._draw_memory()
        elif kind == 'running':
            if self.state == 'starting':
                self._set_state('running')
        elif kind == 'episode':
            r, best_reward, best_score = event[1], event[2], event[3]
            if r.phase == 'train' or self.test_mode:   # the chart shows the phase this page runs
                self.rewards.append(r.reward)
                self.last100.append(r.reward)
                self._chart_dirty = True
            if r.phase == 'train':
                self._last_memory = r.agent_stats or {}
                self._draw_memory()
            s['stat_last_reward'].configure(text=_fmt_num(r.reward))
            if self.last100:
                s['stat_avg100'].configure(text=_fmt_num(sum(self.last100) / len(self.last100), 1))
            s['stat_best_reward'].configure(text=_fmt_num(best_reward))
            s['stat_best_score'].configure(text=_fmt_num(best_score))
            if (r.phase == 'train' or self.test_mode) and r.game_over:
                self.recent_games.append(r.game_score)
                s['stat_recent_games'].configure(
                    text='%s  (%d)' % (_fmt_num(sum(self.recent_games) / len(self.recent_games)),
                                       len(self.recent_games)))
            st = r.agent_stats or {}
            eps = st.get('acting_epsilon', st.get('epsilon'))   # the epsilon the actions were chosen with
            if eps is not None:
                s['stat_epsilon'].configure(text='%.4g' % eps)
            s['stat_speed'].configure(text=_fmt_num(r.steps_per_sec))
            if 'stat_updates' in s and st.get('updates') is not None:   # a network is trained (NEC)
                loss = st.get('loss')
                s['stat_updates'].configure(text=self.tr('updates_value', n=st['updates'], device=st.get('device', '-'),
                                                         loss='-' if loss is None else '%.3g' % loss))
        elif kind == 'end':
            trainer = self.bridge.trainer
            if self.test_mode:
                self._set_state('finished')
                self._set_status(self.tr('test_finished' if event[1] == 'finished' else 'test_stopped'))
            elif event[1] == 'finished' or (trainer is not None and trainer.finished):
                self._set_state('finished')
                self._set_status(self.tr('finished'))
            else:
                self._set_state('stopped')
                self._set_status(self.tr('stopped'))
            self._draw_chart()
        elif kind == 'error':
            self._set_state('error')
            self._set_status(self.tr('error_title'))
            messagebox.showerror(self.tr('error_title'), event[1][-3000:], parent=self.app.root)

    # ---------------------------------------------------------------- settings
    def _value_text(self, f, value):
        if f.name == 'actions' and value == '':
            return self.tr('actions_all')
        label = params.value_label(f, value, self.app.lang)
        if label:
            return label
        if isinstance(value, bool):
            return self.tr('on' if value else 'off')
        if isinstance(value, int) and abs(value) >= 10000:
            return '{:,}'.format(value)
        return str(value) if value != '' else self.tr('value_empty')

    def _show_settings(self, algo_config):
        """The settings of this run, by section; values that differ from the
        defaults are marked. ``algo_config`` None (a demo before the agent is
        loaded): the algorithm section waits for it."""
        box = self.settings_box
        for child in box.winfo_children():
            child.destroy()
        exp = self.experiment
        lang = self.app.lang
        ttk.Label(box, text=self.tr('settings_note'), style='PanelMuted.TLabel', justify='left',
                  wraplength=640).grid(row=0, column=0, columnspan=4, sticky='w', pady=(0, 4))
        sections = [('%s (%s)' % (self.tr('tab_algo'), exp.algorithm.upper()), algo_config),
                    (self.tr('tab_env'), exp.env_config), (self.tr('tab_reward'), exp.reward_config),
                    (self.tr('tab_trainer'), exp.trainer_config)]
        row = 1
        for title, cfg in sections:
            ttk.Label(box, text=title, style='PanelBold.TLabel').grid(row=row, column=0, columnspan=4, sticky='w',
                                                                      pady=(12, 4))
            row += 1
            if cfg is None:
                ttk.Label(box, text=self.tr('preparing'), style='PanelMuted.TLabel').grid(row=row, column=0, sticky='w')
                row += 1
                continue
            fields = params.setting_fields(type(cfg))
            half = (len(fields) + 1) // 2
            for i, f in enumerate(fields):     # two columns of name / value
                r, c = row + i % half, (i // half) * 2
                value = getattr(cfg, f.name)
                changed = not params.same_value(value, params.default_of(f))
                ttk.Label(box, text=params.short_name(f, lang) + ('  •' if changed else ''),
                          style='PanelMuted.TLabel').grid(row=r, column=c, sticky='w', padx=(0 if c == 0 else 32, 12),
                                                          pady=1)
                tk.Label(box, text=self._value_text(f, value), bg=theme.PANEL,
                         fg=theme.ACCENT if changed else theme.TEXT,
                         font=self.fonts.bold if changed else self.fonts.normal, anchor='w', justify='left',
                         wraplength=260).grid(row=r, column=c + 1, sticky='w', pady=1)
            row += half

    # ------------------------------------------------------------------ memory
    def _draw_memory(self):
        m = self._last_memory
        if not m:
            return
        cap = m.get('memory_capacity') or 0
        total = m.get('memory', 0)
        pct = 100.0 * total / cap if cap else 0.0
        self.mem_total.configure(text='%s / %s  (%.2f%%)' % (_fmt_num(total), _fmt_num(cap), pct))
        self.mem_last.configure(text=self.tr('memory_last', added=_fmt_num(m.get('last_added', 0)),
                                             repeats=_fmt_num(m.get('last_repeats', 0)),
                                             replaced=_fmt_num(m.get('last_replaced', 0))))
        rate = self.tr('memory_rate', rate=100.0 * m.get('repeat_rate', 0.0))
        paper = PAPER_REPEAT_RATE.get(self.game.env_id) if self.experiment.algorithm == 'mfec' else None
        if paper is not None:
            rate += '   ' + self.tr('memory_rate_paper', rate=paper)
        self.mem_rate.configure(text=rate)

        # one bar per action: stored pairs in that action's buffer
        c = self.mem_bars
        c.delete('all')
        per_action = m.get('memory_per_action') or []
        if not per_action:
            return
        n = len(per_action)
        width = max(300, c.winfo_width())
        names = [self.action_names[i] if i < len(self.action_names) else 'action %d' % i for i in range(n)]
        name_w = max(self.fonts.small.measure(name) for name in names) + 10
        num_w = self.fonts.small.measure('0,000,000') + 6
        cols = max(1, min(3, width // (name_w + num_w + 80), n))
        rows = int(math.ceil(n / float(cols)))
        row_h = 18
        c.configure(height=rows * row_h + 4)
        col_w = width // cols
        top = max(per_action) or 1
        for i, count in enumerate(per_action):
            col, row = divmod(i, rows)
            x0, y0 = col * col_w, row * row_h + 2
            c.create_text(x0, y0 + row_h // 2, text=names[i], anchor='w', fill=theme.MUTED, font=self.fonts.small)
            bar_w = col_w - name_w - num_w - 16
            c.create_rectangle(x0 + name_w, y0 + 4, x0 + name_w + bar_w, y0 + row_h - 4,
                               fill=theme.BG, outline='')
            c.create_rectangle(x0 + name_w, y0 + 4, x0 + name_w + bar_w * count / float(top), y0 + row_h - 4,
                               fill=theme.BAR, outline='')
            c.create_text(x0 + name_w + bar_w + num_w, y0 + row_h // 2, text=_fmt_num(count), anchor='e',
                          fill=theme.TEXT, font=self.fonts.small)

    # ------------------------------------------------------------------- chart
    def _draw_chart(self):
        self._chart_dirty = False
        self._last_chart = time.time()
        c = self.chart
        c.delete('all')
        values = self.rewards
        width = max(CHART_W, c.winfo_width())
        height = max(100, c.winfo_height())
        pad_l, pad_r, pad_t, pad_b = 56, 12, 10, 22
        w, h = width - pad_l - pad_r, height - pad_t - pad_b
        c.create_rectangle(pad_l, pad_t, pad_l + w, pad_t + h, outline=theme.BORDER)
        if not values:
            return
        # moving average over the last MOVING_AVERAGE episodes
        avg, acc, window = [], 0.0, collections.deque()
        for v in values:
            window.append(v)
            acc += v
            if len(window) > MOVING_AVERAGE:
                acc -= window.popleft()
            avg.append(acc / len(window))
        # at most one point per pixel
        n = len(values)
        step = max(1, int(math.ceil(n / float(w))))
        idx = list(range(0, n, step))
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            lo, hi = lo - 1, hi + 1

        def xy(i, v):
            x = pad_l + (i / float(max(1, n - 1))) * w
            y = pad_t + h - (v - lo) / (hi - lo) * h
            return x, y
        for i in idx:
            x, y = xy(i, values[i])
            c.create_oval(x - 2, y - 2, x + 2, y + 2, fill=theme.CHART_DOT, outline='')
        if len(idx) > 1:
            pts = []
            for i in idx:
                pts.extend(xy(i, avg[i]))
            c.create_line(*pts, fill=theme.ACCENT, width=2)
        for v in (lo, hi):
            c.create_text(pad_l - 6, xy(0, v)[1], text=_fmt_num(v), anchor='e', fill=theme.MUTED,
                          font=self.fonts.small)
        c.create_text(pad_l + w, height - 3, text=self.tr('chart_episodes', n=n), anchor='se', fill=theme.MUTED,
                      font=self.fonts.small)
