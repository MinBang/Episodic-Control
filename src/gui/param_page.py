"""Page 2: experiment parameters. The form is generated from the config
dataclasses (common.params), so new algorithms get a form automatically.

The bar at the bottom chooses where training starts: an empty memory (the
default) or a saved run to continue. A run can only be continued with the
settings it was trained with (only e.g. ``epochs`` may change); the fields that
differ are marked and listed before anything starts."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from common import params
from envs import AtariConfig, RewardConfig, RewardShaper, catalog, paper_results
from envs.hud import crop_rows

from trainer import presets, runs
from rl import list_algorithms
from trainer.config import TrainerConfig
from trainer.session import Experiment

from . import theme
from .action_picker import ActionPicker
from .config import DisplayConfig
from .widgets import ScrollableFrame, ValueChoice, numeric_entry

# experiment section -> config class of the form that shows it (None: the algorithm tab)
SECTION_FORMS = {'algo_config': None, 'env_config': AtariConfig, 'reward_config': RewardConfig,
                 'trainer_config': TrainerConfig}


def field_value_text(f, value, app):
    """A value of field ``f`` for people: the special value's name ('게임별 자동'),
    on / off, or the number."""
    return params.value_label(f, value, app.lang) or format_value(value, app.tr)


def format_value(value, tr=None):
    """A value as it is shown in the form (1_000_000, on / off, empty)."""
    if isinstance(value, bool):
        return tr('on' if value else 'off') if tr else str(value)
    if isinstance(value, int) and abs(value) >= 10000:
        return '{:_}'.format(value)   # 1_000_000 is easier to read; parse_value accepts it
    if value == '' and tr:
        return tr('value_empty')
    return str(value)


class ConfigForm(object):
    """Rows of (name, input, source badge, description) for one config class."""

    def __init__(self, parent, config_cls, values, app, context=None, row_offset=0, on_change=None):
        self.config_cls = config_cls
        self.app = app
        self.on_change = on_change
        self.conflicts = {}       # name -> value the continued run was trained with
        context = context or {}
        self.name_labels = {}
        self.conflict_labels = {}
        self.rows = {}   # name -> (field, var, widget)
        lang = app.lang
        parent.columnconfigure(1, weight=0)
        parent.columnconfigure(3, weight=1)
        for i, f in enumerate(params.setting_fields(config_cls)):
            r = i + row_offset
            value = values.get(f.name, params.default_of(f))
            t = params.field_type(f)
            meta = f.metadata
            row = 3 * r   # name / input / badge, then a full-width row (wide inputs), then the description
            name_label = ttk.Label(parent, text=params.display_name(f, lang), style='Name.TLabel')
            name_label.grid(row=row, column=0, sticky='w', padx=(16, 12), pady=(12, 0))
            self.name_labels[f.name] = name_label
            if meta.get('special'):   # e.g. -1 = per game: named choices or a number
                var = tk.StringVar(value=format_value(value))
                widget = ValueChoice(parent, var, f, lang, app.tr)
            elif t is bool:
                var = tk.BooleanVar(value=bool(value))
                widget = ttk.Checkbutton(parent, variable=var, style='Panel.TCheckbutton')
                # say what the state means next to the box
                def show_state(*_, v=var, w=widget):
                    w.configure(text=app.tr('on') if v.get() else app.tr('off'))
                var.trace_add('write', show_state)
                show_state()
            elif meta.get('widget') == 'actions' and context.get('actions'):
                var = tk.StringVar(value=str(value))
                widget = ActionPicker(parent, context['actions'], var, app.tr)
            elif meta.get('choices'):
                var = tk.StringVar(value=str(value))
                widget = ttk.Combobox(parent, textvariable=var, values=[str(c) for c in meta['choices']],
                                      state='readonly', width=18)
            else:
                var = tk.StringVar(value=format_value(value))
                widget = ttk.Entry(parent, textvariable=var, width=20)
                if t in (int, float):
                    numeric_entry(widget, t)
            if isinstance(widget, ActionPicker):   # wide: own row under the name
                widget.grid(row=row + 1, column=0, columnspan=4, sticky='w', padx=(16, 16), pady=(6, 0))
            else:
                widget.grid(row=row, column=1, sticky='w', pady=(12, 0))
            source = meta.get('source', params.OPTION)
            tk.Label(parent, text=params.SOURCE_LABELS[lang][source], bg=theme.SOURCE_COLORS[source],
                     fg=theme.BADGE_TEXT, font=app.fonts.small, padx=6).grid(
                row=row, column=2, sticky='w', padx=12, pady=(12, 0))
            extra = ttk.Frame(parent, style='Panel.TFrame')   # "browse" for paths, the trained value
            extra.grid(row=row, column=3, sticky='w', pady=(12, 0))
            if meta.get('widget') in ('file', 'dir'):
                ttk.Button(extra, text=app.tr('browse'),
                           command=lambda v=var, kind=meta['widget']: self._browse(v, kind)).pack(
                    side='left', padx=(0, 10))
            conflict = ttk.Label(extra, style='Conflict.TLabel')
            conflict.pack(side='left')
            self.conflict_labels[f.name] = conflict
            desc = ttk.Label(parent, text=params.description(f, lang), style='PanelMuted.TLabel',
                             wraplength=820, justify='left')
            desc.grid(row=row + 2, column=0, columnspan=4, sticky='w', padx=(16, 16), pady=(2, 0))
            self.rows[f.name] = (f, var, widget)
            var.trace_add('write', lambda *_, n=f.name: self._changed(n))
            self._mark(f.name)

    def _changed(self, name):
        self._mark(name)
        if self.on_change is not None:
            self.on_change()

    def _mark(self, name):
        """'•' next to the name when the value differs from the default; red with
        the trained value when it differs from the run that is continued."""
        f, var, widget = self.rows[name]
        try:
            changed = params.parse_value(f, var.get()) != params.default_of(f)
        except ValueError:
            changed = True
        label = params.display_name(f, self.app.lang)
        if name in self.conflicts:
            self.name_labels[name].configure(text=label + '  ≠', style='NameConflict.TLabel')
            self.conflict_labels[name].configure(
                text=self.app.tr('conflict_mark', value=field_value_text(f, self.conflicts[name], self.app)))
        else:
            self.name_labels[name].configure(text=label + ('  •' if changed else ''),
                                             style='NameChanged.TLabel' if changed else 'Name.TLabel')
            self.conflict_labels[name].configure(text='')

    def set_conflicts(self, conflicts):
        """{name: trained value} of the fields that block continuing a run."""
        if conflicts == self.conflicts:
            return
        self.conflicts = dict(conflicts)
        for name in self.rows:
            self._mark(name)

    def changed_count(self):
        return sum(1 for name in self.rows if self.name_labels[name].cget('text').endswith('•'))

    def _browse(self, var, kind):
        if kind == 'dir':
            path = filedialog.askdirectory(parent=self.app.root)
        else:
            path = filedialog.askopenfilename(parent=self.app.root,
                                              filetypes=[('checkpoint', '*.pkl'), ('all', '*')])
        if path:
            var.set(path)

    def set_values(self, values):
        for name, (f, var, widget) in self.rows.items():
            value = values.get(name, params.default_of(f))
            if isinstance(widget, ActionPicker):
                widget.set_string(value)
                continue
            var.set(value if isinstance(var, tk.BooleanVar) else format_value(value))
            if isinstance(widget, ttk.Entry):
                widget.configure(style='TEntry')

    def raw_values(self):
        return {name: var.get() for name, (f, var, widget) in self.rows.items()}

    def collect(self, errors):
        """Typed values; invalid entries are marked and appended to ``errors``."""
        out = {}
        for name, (f, var, widget) in self.rows.items():
            if isinstance(widget, ActionPicker) and var.get() == '-':
                errors.append(self.app.tr('actions_none'))
                continue
            try:
                out[name] = params.parse_value(f, var.get())
                invalid = False
            except ValueError as e:
                errors.append('%s: %s' % (params.short_name(f, self.app.lang), e))
                invalid = True
            if isinstance(widget, ttk.Entry):
                widget.configure(style='Invalid.TEntry' if invalid else 'TEntry')
            elif isinstance(widget, ValueChoice):
                widget.mark_invalid(invalid)
        return out


class ConflictDialog(tk.Toplevel):
    """The settings that differ from the run to continue, with a way out:
    take the trained values, or train anew with the current ones."""

    def __init__(self, page, run, conflicts, changeable):
        super().__init__(page.app.root)
        self.page = page
        self.run = run
        tr = page.tr
        self.title(tr('conflict_title'))
        self.configure(bg=theme.PANEL)
        self.transient(page.app.root)
        frame = ttk.Frame(self, style='Panel.TFrame', padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text=tr('conflict_head', name=run.name, n=len(conflicts)), style='PanelBold.TLabel',
                  wraplength=680, justify='left').pack(anchor='w')
        ttk.Label(frame, text=tr('conflict_help', fields=', '.join(changeable)), style='PanelMuted.TLabel',
                  wraplength=680, justify='left').pack(anchor='w', pady=(4, 12))
        cols = ('tab', 'trained', 'current')
        view = ttk.Treeview(frame, columns=cols, height=min(10, max(3, len(conflicts))), selectmode='none')
        view.heading('#0', text=tr('conflict_col_param'), anchor='w')
        view.column('#0', width=260, anchor='w')
        for c, w in zip(cols, (150, 170, 170)):
            view.heading(c, text=tr('conflict_col_' + c), anchor='w')
            view.column(c, width=w, anchor='w')
        for c in conflicts:
            f = page.field_of(c.section, c.name)
            show = (lambda v: field_value_text(f, v, page.app)) if f is not None else (lambda v: format_value(v, tr))
            view.insert('', 'end', text=page.field_label(c.section, c.name),
                        values=(page.section_title(c.section), show(c.trained), show(c.current)))
        view.pack(fill='both', expand=True)
        buttons = ttk.Frame(frame, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(14, 0))
        ttk.Button(buttons, text=tr('conflict_revert'), style='Accent.TButton', command=self._revert).pack(
            side='left')
        ttk.Button(buttons, text=tr('conflict_new'), command=self._start_new).pack(side='left', padx=(10, 0))
        ttk.Button(buttons, text=tr('close'), command=self.destroy).pack(side='right')
        self.bind('<Escape>', lambda e: self.destroy())
        self.update_idletasks()
        try:
            self.grab_set()
        except tk.TclError:
            pass
        self.focus_set()

    def _revert(self):
        page, run = self.page, self.run
        self.destroy()
        page.apply_run_settings(run, keep_epochs=True)
        page.set_start(run, load_settings=False)

    def _start_new(self):
        page = self.page
        self.destroy()
        page.set_start(None)
        page.start()


class ParamPage(ttk.Frame):
    def __init__(self, master, app, game):
        super().__init__(master)
        self.app = app
        self.tr = app.tr
        self.game = game
        self.algorithms = list_algorithms()
        self._ready = False           # the start bar exists (forms report changes to it)
        self._check_job = None
        self.runs = []
        self.continue_runs = []       # runs offered in the "start from" drop-down
        self.start_run = None         # the run to continue; None = new (empty memory)
        # starting values: what was typed for this game in this session, else the
        # settings saved for this game, else the defaults
        self.preset = presets.load(game.env_id)
        session = app.saved_params.get(game.env_id)
        if session is not None:
            self._initial = session
        elif self.preset is not None:
            self._initial = {name: dict(values) for name, values in self.preset.get('values', {}).items()}
            self._initial['algorithm'] = self.preset.get('algorithm')
        else:
            self._initial = {}
        names = [a.name for a in self.algorithms]
        self.algo = self._initial.get('algorithm') if self._initial.get('algorithm') in names else names[0]

        # header: back, the game, the algorithm, saved runs; paper scores on the right
        header = ttk.Frame(self, padding=(20, 12, 20, 6))
        header.pack(fill='x')
        ttk.Button(header, text=self.tr('back_to_games'), command=app.show_game_select).pack(side='left')
        self._photo = None
        path = catalog.thumbnail_path(game.rom)
        if path.exists():
            self._photo = ImageTk.PhotoImage(Image.open(path).convert('RGB').resize((48, 63), Image.LANCZOS),
                                             master=self)
            tk.Label(header, image=self._photo, bg=theme.BG, bd=0).pack(side='left', padx=(18, 10))
        title_box = ttk.Frame(header)
        title_box.pack(side='left')
        ttk.Label(title_box, text=game.title, style='Title.TLabel').pack(anchor='w')
        ttk.Label(title_box, text='ALE/%s-v5' % game.env_id, style='Muted.TLabel').pack(anchor='w')
        algo_box = ttk.Frame(header)
        algo_box.pack(side='left', padx=(28, 0))
        ttk.Label(algo_box, text=self.tr('algorithm'), style='Muted.TLabel').pack(anchor='w')
        self.algo_var = tk.StringVar(value=self._spec().title)
        combo = ttk.Combobox(algo_box, textvariable=self.algo_var, state='readonly', width=30,
                             values=[a.title for a in self.algorithms])
        combo.pack(anchor='w', pady=(2, 0))
        combo.bind('<<ComboboxSelected>>', lambda e: self._on_algorithm())
        self.paper = paper_results.reported(game.rom)
        if self.paper is not None:
            self._build_paper_box(header)

        # tabs
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill='both', expand=True, padx=20)
        self.forms = {}
        self._algo_tab = None
        self._build_algo_tab()
        context = {'actions': catalog.action_names(game.rom)}
        for key, cls in (('tab_env', AtariConfig), ('tab_reward', RewardConfig), ('tab_trainer', TrainerConfig),
                         ('tab_display', DisplayConfig)):
            header = {RewardConfig: self._reward_header, AtariConfig: self._env_header}.get(cls)
            self.forms[cls] = self._add_tab(self.tr(key), cls, context=context, header=header)
        self._setup_reward_tab()
        self._setup_env_tab()
        for cls, name in ((TrainerConfig, 'steps_per_epoch'), (AtariConfig, 'frame_skip')):
            self.forms[cls].rows[name][1].trace_add('write', lambda *_: self._update_paper_box())
        self._update_paper_box()

        # bottom: packed before the tabs so a small window never cuts it off
        bottom = ttk.Frame(self, padding=(20, 8, 20, 12))
        bottom.pack(fill='x', side='bottom', before=self.notebook)
        self._build_settings_bar(bottom)
        self._build_start_bar(bottom)
        self._build_runs_tab()
        self._update_preset_status()
        self._ready = True
        self._update_start_info()

    def _spec(self):
        return next(a for a in self.algorithms if a.name == self.algo)

    def destroy(self):
        if self._check_job is not None:
            try:
                self.after_cancel(self._check_job)
            except tk.TclError:
                pass
            self._check_job = None
        super().destroy()

    def _add_tab(self, title, cls, index='end', context=None, header=None):
        scroll = ScrollableFrame(self.notebook, background=theme.PANEL)
        if index == 'end' or not self.notebook.tabs():
            self.notebook.add(scroll, text=title)
        else:
            self.notebook.insert(index, scroll, text=title)
        if header is not None:
            header(scroll.inner)
        form = ConfigForm(scroll.inner, cls, self._initial.get(cls.__name__, {}), self.app, context,
                          row_offset=1 if header is not None else 0, on_change=self._schedule_start_check)
        ttk.Frame(scroll.inner, style='Panel.TFrame', height=16).grid(row=999, column=0)
        form.tab = scroll
        form.title = title
        return form

    def _build_algo_tab(self):
        spec = self._spec()
        title = '%s (%s)' % (self.tr('tab_algo'), spec.name.upper())
        if self._algo_tab is not None:
            self.notebook.forget(self._algo_tab.tab)
            self._algo_tab.tab.destroy()
        self._algo_tab = self._add_tab(title, spec.config_cls, index=0, header=self._algo_header)
        self.notebook.select(0)

    def _algo_header(self, parent):
        spec = self._spec()
        box = ttk.Frame(parent, style='Panel.TFrame', padding=(16, 12, 16, 2))
        box.grid(row=0, column=0, columnspan=4, sticky='we')
        ttk.Label(box, text=spec.title, style='PanelBold.TLabel').pack(anchor='w')
        text = spec.description(self.app.lang)
        if spec.reference:
            text += '\n' + spec.reference
        ttk.Label(box, text=text, style='PanelMuted.TLabel', wraplength=1000, justify='left').pack(
            anchor='w', pady=(2, 0))

    def _on_algorithm(self):
        self.algo = next(a.name for a in self.algorithms if a.title == self.algo_var.get())
        self._build_algo_tab()
        self._schedule_start_check()

    def field_of(self, section, name):
        """The dataclass field shown for ``name`` of an experiment section (or None)."""
        form = self._form_of(section) if section in SECTION_FORMS else None
        return form.rows[name][0] if form is not None and name in form.rows else None

    def field_label(self, section, name, short=False):
        """'이웃 수 k (knn)' (or with ``short`` just '이웃 수 k') for a conflict list."""
        f = self.field_of(section, name)
        if f is None:
            return self.tr('algorithm') if section == 'algorithm' else self.tr('conflict_game') if section == 'game' \
                else name
        return params.short_name(f, self.app.lang) if short else params.display_name(f, self.app.lang)

    def section_title(self, section):
        """Tab name of an experiment section (for the list of differences)."""
        if section == 'algo_config':
            return self._algo_tab.title
        if section in SECTION_FORMS:
            return self.forms[SECTION_FORMS[section]].title
        return self.tr('algorithm' if section == 'algorithm' else 'conflict_game')

    # ---------------------------------------------------------------- env tab
    def _env_header(self, parent):
        """The game screen with the rows that are cut off (score board) shaded."""
        box = ttk.Frame(parent, style='Panel.TFrame', padding=(16, 12, 16, 4))
        box.grid(row=0, column=0, columnspan=4, sticky='we')
        self.crop_canvas = tk.Canvas(box, width=160, height=210, bg='#000000', highlightthickness=1,
                                     highlightbackground=theme.BORDER)
        self.crop_canvas.pack(side='left')
        self._crop_photo = None
        path = catalog.thumbnail_path(self.game.rom)
        if path.exists():
            self._crop_photo = ImageTk.PhotoImage(Image.open(path).convert('RGB').resize((160, 210)), master=self)
            self.crop_canvas.create_image(0, 0, image=self._crop_photo, anchor='nw')
        text = ttk.Frame(box, style='Panel.TFrame')
        text.pack(side='left', fill='both', expand=True, padx=(16, 0))
        ttk.Label(text, text=self.tr('crop_title'), style='PanelBold.TLabel').pack(anchor='w')
        self.crop_info = ttk.Label(text, style='Panel.TLabel', justify='left', foreground=theme.ACCENT)
        self.crop_info.pack(anchor='w', pady=(4, 0))
        ttk.Label(text, text=self.tr('crop_help'), style='PanelMuted.TLabel', justify='left',
                  wraplength=700).pack(anchor='w', pady=(4, 0))

    def _setup_env_tab(self):
        rows = self.forms[AtariConfig].rows
        for name in ('crop_top', 'crop_bottom'):
            rows[name][1].trace_add('write', lambda *_: self._update_crop_preview())
        self._update_crop_preview()

    def _update_crop_preview(self):
        rows = self.forms[AtariConfig].rows
        try:
            top_v = params.parse_value(rows['crop_top'][0], rows['crop_top'][1].get())
            bottom_v = params.parse_value(rows['crop_bottom'][0], rows['crop_bottom'][1].get())
        except ValueError:
            return
        top, bottom = crop_rows(self.game.env_id, top_v, bottom_v)
        c = self.crop_canvas
        c.delete('crop')
        for y0, y1 in ((0, top), (210 - bottom, 210)):
            if y1 > y0:
                c.create_rectangle(0, y0, 160, y1, fill='#ff3030', stipple='gray50', outline='#ff3030', tags='crop')
        mode = self.tr('crop_auto') if (top_v < 0 or bottom_v < 0) else self.tr('crop_manual')
        self.crop_info.configure(text=self.tr('crop_info', mode=mode, top=top, bottom=bottom, left=210 - top - bottom))

    # ------------------------------------------------------------- reward tab
    def _reward_header(self, parent):
        box = ttk.Frame(parent, style='Panel.TFrame', padding=(16, 12, 16, 4))
        box.grid(row=0, column=0, columnspan=4, sticky='we')
        ttk.Label(box, text=self.tr('reward_formula'), style='PanelBold.TLabel', justify='left').pack(anchor='w')
        ttk.Label(box, text=self.tr('reward_formula_note'), style='PanelMuted.TLabel', justify='left',
                  wraplength=900).pack(anchor='w', pady=(2, 6))
        self.reward_preview = ttk.Label(box, text='', style='Panel.TLabel', justify='left', foreground=theme.ACCENT)
        self.reward_preview.pack(anchor='w')

    def _setup_reward_tab(self):
        form = self.forms[RewardConfig]
        for f, var, widget in form.rows.values():
            var.trace_add('write', lambda *_: self._update_reward_tab())
        self._update_reward_tab()

    def _update_reward_tab(self):
        form = self.forms[RewardConfig]
        rows = form.rows
        transform = rows['reward_transform'][1].get()
        # fields that only matter for one transform
        for name, used in (('reward_clip_min', transform == 'clip'), ('reward_clip_max', transform == 'clip'),
                           ('reward_scale', transform == 'scale'), ('reward_power', transform == 'power')):
            rows[name][2].configure(state='normal' if used else 'disabled')
        try:
            cfg = params.validate(params.from_dict(RewardConfig, form.raw_values()))
        except ValueError as e:
            self.reward_preview.configure(text=self.tr('reward_preview_invalid', error=e), foreground=theme.ERROR)
            return
        shaper = RewardShaper(cfg)
        samples = '   '.join('%+g → %s' % (s, self._fmt_reward(shaper(s))) for s in (10, 50, 200, 1600, -1))
        extras = self.tr('reward_preview_extras', step=self._fmt_reward(shaper(0)),
                         life=self._fmt_reward(shaper(0, life_lost=True)),
                         over=self._fmt_reward(shaper(0, life_lost=True, game_over=True)))
        text = self.tr('reward_preview', samples=samples) + '\n' + extras
        if cfg.death_penalty > 0:   # how the death penalty fades going back in time
            fade = '   '.join('%d step: %s' % (k, self._fmt_reward(-cfg.death_penalty * cfg.death_penalty_decay ** k))
                              for k in (0, 5, 15, 30, 60))
            text += '\n' + self.tr('reward_preview_death', fade=fade)
        self.reward_preview.configure(text=text, foreground=theme.ACCENT)

    @staticmethod
    def _fmt_reward(v):
        return ('%.3f' % v).rstrip('0').rstrip('.') if v else '0'

    # ------------------------------------------------------------ the forms
    def _all_forms(self):
        return [self._algo_tab] + [self.forms[c] for c in (AtariConfig, RewardConfig, TrainerConfig, DisplayConfig)]

    def _setting_forms(self):
        """Forms whose values belong to the experiment (not the display)."""
        return [f for f in self._all_forms() if f.config_cls is not DisplayConfig]

    def _form_of(self, section):
        cls = SECTION_FORMS.get(section)
        if section == 'algo_config':
            return self._algo_tab
        return self.forms.get(cls) if cls else None

    def _reset(self):
        for form in self._all_forms():
            form.set_values({})

    def _recommended(self):
        """Fill every tab with the recommended values (not saved until 'Save')."""
        for form in self._all_forms():
            form.set_values(presets.recommended_values(form.config_cls))
        self.preset_label.configure(text=self.tr('preset_recommended'))

    def _remember(self):
        """Keep what was typed for this game while the program runs."""
        saved = {'algorithm': self.algo}
        for form in self._all_forms():
            saved[form.config_cls.__name__] = form.raw_values()
        self.app.saved_params[self.game.env_id] = saved

    def _collect(self):
        """{config class: typed values}, or None after showing the errors."""
        errors = []
        values = {form.config_cls: form.collect(errors) for form in self._all_forms()}
        if not errors:
            try:   # rules between fields, e.g. reward_clip_min <= reward_clip_max
                params.validate(RewardConfig(**values[RewardConfig]))
            except ValueError as e:
                errors.append(str(e))
        if errors:
            messagebox.showerror(self.tr('invalid_title'), '\n'.join(errors), parent=self.app.root)
            return None
        return values

    def _experiment(self, values):
        spec = self._spec()
        return Experiment(self.game.env_id, spec.name,
                          spec.config_cls(**values[spec.config_cls]),
                          AtariConfig(**values[AtariConfig]),
                          TrainerConfig(**values[TrainerConfig]),
                          RewardConfig(**values[RewardConfig]))

    def _form_experiment(self):
        """Experiment from what is typed now, or None if a value is invalid (no messages)."""
        try:
            values = {form.config_cls: params.to_dict(params.from_dict(form.config_cls, form.raw_values()))
                      for form in self._setting_forms()}
        except (ValueError, TypeError):
            return None
        return self._experiment(values)

    # ------------------------------------------------------------ bottom bars
    def _build_settings_bar(self, parent):
        """Legend and saved-settings status on the left, settings buttons on the right."""
        bar = ttk.Frame(parent)
        bar.pack(fill='x')
        ttk.Button(bar, text=self.tr('preset_save'), command=self._save_preset).pack(side='right')
        self.delete_btn = ttk.Button(bar, text=self.tr('preset_delete'), command=self._delete_preset)
        self.delete_btn.pack(side='right', padx=(0, 8))
        ttk.Button(bar, text=self.tr('recommended'), command=self._recommended).pack(side='right', padx=(0, 8))
        ttk.Button(bar, text=self.tr('reset_defaults'), command=self._reset).pack(side='right', padx=(0, 8))
        ttk.Label(bar, text=self.tr('legend'), style='Muted.TLabel').pack(side='left')
        for source in (params.PAPER, params.ORIGINAL, params.REIMPL, params.OPTION):
            tk.Label(bar, text=params.SOURCE_LABELS[self.app.lang][source], bg=theme.SOURCE_COLORS[source],
                     fg=theme.BADGE_TEXT, font=self.app.fonts.small, padx=6).pack(side='left', padx=(6, 0))
        self.preset_label = ttk.Label(bar, style='Muted.TLabel')
        self.preset_label.pack(side='left', padx=(18, 0))

    def _build_start_bar(self, parent):
        """Where training starts (empty memory or a saved run) and the start button."""
        bar = ttk.Frame(parent, style='Card.TFrame', padding=(14, 10))
        bar.pack(fill='x', pady=(10, 0))
        self.start_btn = ttk.Button(bar, style='Accent.TButton', command=self.start)
        self.start_btn.pack(side='right', padx=(12, 0))
        ttk.Label(bar, text=self.tr('start_from'), style='PanelBold.TLabel').pack(side='left')
        self.start_var = tk.StringVar()
        self.start_combo = ttk.Combobox(bar, textvariable=self.start_var, state='readonly', width=56)
        self.start_combo.pack(side='left', padx=(10, 14))
        self.start_combo.bind('<<ComboboxSelected>>', lambda e: self._on_start_from())
        self.start_info = ttk.Label(bar, style='Panel.TLabel', justify='left')
        self.start_info.pack(side='left', fill='x', expand=True)
        self.start_info.bind('<Configure>', lambda e: self.start_info.configure(wraplength=max(200, e.width - 4)))

    def _start_label(self, run):
        if run is None:
            return self.tr('start_new')
        best = run.summary.get('best_game_score')
        epochs = (run.config.get('trainer_config') or {}).get('epochs')
        return self.tr('start_run', name=run.name, done=run.epochs_done, epochs=epochs or '?',
                       best='-' if best is None else '{:,.0f}'.format(best))

    def _update_start_options(self):
        """Runs that can be continued: a checkpoint, a known algorithm, no training writing to them."""
        known = {a.name for a in self.algorithms}
        self.continue_runs = [r for r in self.runs
                              if r.checkpoint is not None and r.algorithm in known and not r.is_active()]
        self.start_combo.configure(values=[self._start_label(None)] + [self._start_label(r)
                                                                       for r in self.continue_runs])
        current = self.start_run
        match = None if current is None else next((r for r in self.continue_runs if r.path == current.path), None)
        if current is not None and match is None:
            self.preset_label.configure(text=self.tr('start_run_gone', name=current.name))
        self.start_run = match
        self.start_combo.current(0 if match is None else self.continue_runs.index(match) + 1)
        self._update_start_info()

    def _on_start_from(self):
        i = self.start_combo.current()
        self.set_start(self.continue_runs[i - 1] if i > 0 else None)

    def set_start(self, run, load_settings=True):
        """Start from an empty memory (None) or continue ``run``; continuing fills
        the tabs with the settings it was trained with."""
        # the list may have been read again since ``run`` was picked: match by folder
        idx = None if run is None else next((i for i, r in enumerate(self.continue_runs) if r.path == run.path),
                                            None)
        run = None if idx is None else self.continue_runs[idx]
        self.start_run = run
        self.start_combo.current(0 if idx is None else idx + 1)
        if run is not None and load_settings:
            self.apply_run_settings(run)
        self._update_start_info()

    def apply_run_settings(self, run, keep_epochs=False):
        """Fill every tab with the settings ``run`` was trained with. epochs:
        the run's (or with ``keep_epochs`` the typed one) if it leaves room to
        continue, else 10 more than the run has done."""
        typed_epochs = None
        if keep_epochs:
            try:
                rows = self.forms[TrainerConfig].rows
                typed_epochs = params.parse_value(rows['epochs'][0], rows['epochs'][1].get())
            except ValueError:
                pass
        if run.algorithm != self.algo:
            self.algo = run.algorithm
            self.algo_var.set(self._spec().title)
            self._build_algo_tab()
        exp = run.experiment()
        self._algo_tab.set_values(params.to_dict(exp.algo_config))
        self.forms[AtariConfig].set_values(params.to_dict(exp.env_config))
        self.forms[RewardConfig].set_values(params.to_dict(exp.reward_config))
        tc = params.to_dict(exp.trainer_config)
        note = ''
        if typed_epochs is not None and typed_epochs > run.epochs_done:
            tc['epochs'] = typed_epochs
        elif tc['epochs'] <= run.epochs_done:   # all epochs done: give it room to continue
            tc['epochs'] = run.epochs_done + 10
            note = self.tr('runs_loaded_extended', epochs=tc['epochs'])
        self.forms[TrainerConfig].set_values(tc)
        self.preset_label.configure(text=self.tr('runs_loaded', name=run.name) + note)

    def _schedule_start_check(self):
        if self._ready and self._check_job is None:
            self._check_job = self.after(150, self._run_start_check)

    def _run_start_check(self):
        self._check_job = None
        if self.winfo_exists():
            self._update_start_info()

    def _update_start_info(self):
        """Start button text, the note next to the drop-down, and the marks on the
        fields that differ from the run to continue."""
        run = self.start_run
        conflicts = []
        if run is None:
            self.start_btn.configure(text=self.tr('start'))
            text, color = self.tr('start_new_info'), theme.MUTED
        else:
            self.start_btn.configure(text=self.tr('start_continue'))
            exp = self._form_experiment()
            if exp is None:
                text, color = self.tr('start_check_values'), theme.ERROR
            else:
                conflicts = runs.continue_conflicts(run, exp)
                done, epochs = run.epochs_done, exp.trainer_config.epochs
                if conflicts:
                    names = ', '.join(self.field_label(c.section, c.name, short=True) for c in conflicts[:4]) \
                        + (', …' if len(conflicts) > 4 else '')
                    text, color = self.tr('start_conflicts', n=len(conflicts), names=names), theme.ERROR
                elif epochs <= done:
                    text, color = self.tr('start_epochs_done', done=done), theme.ERROR
                else:
                    text, color = self.tr('start_same', start=done + 1, end=epochs), theme.SOURCE_COLORS[params.PAPER]
        self.start_info.configure(text=text, foreground=color)
        # mark the fields (and count them on the tabs)
        by_form = {}
        for c in conflicts:
            form = self._form_of(c.section)
            if form is not None:
                by_form.setdefault(id(form), {})[c.name] = c.trained
        for form in self._setting_forms():
            marks = by_form.get(id(form), {})
            form.set_conflicts(marks)
            title = form.title + ('  ⚠ %d' % len(marks) if marks else '')
            try:
                self.notebook.tab(form.tab, text=title)
            except tk.TclError:
                pass

    def start(self):
        """'Start': train anew, or continue the chosen run if the settings allow it."""
        values = self._collect()
        if values is None:
            return
        self._remember()
        exp = self._experiment(values)
        run = self.start_run
        if run is not None:
            fresh = runs.read_run(run.path)    # the folder may have changed since the list was made
            if fresh is None or fresh.checkpoint is None:
                messagebox.showerror(self.tr('conflict_title'), self.tr('start_run_gone', name=run.name),
                                     parent=self.app.root)
                self._refresh_runs()
                return
            if fresh.is_active():
                messagebox.showerror(self.tr('conflict_title'), self.tr('start_run_active', name=run.name),
                                     parent=self.app.root)
                return
            conflicts = runs.continue_conflicts(fresh, exp)
            if conflicts:
                ConflictDialog(self, run, conflicts, runs.changeable_fields(exp))
                return
            if exp.trainer_config.epochs <= fresh.epochs_done:
                messagebox.showerror(self.tr('conflict_title'), self.tr(
                    'start_epochs_msg', name=run.name, done=fresh.epochs_done, epochs=exp.trainer_config.epochs),
                    parent=self.app.root)
                return
            exp.trainer_config.resume = str(fresh.checkpoint)
        self.app.start_training(self.game, exp, DisplayConfig(**values[DisplayConfig]))

    # ------------------------------------------------------- saved runs
    def _build_runs_tab(self):
        tr = self.tr
        tab = ttk.Frame(self.notebook, style='Panel.TFrame', padding=(16, 12))
        self.notebook.add(tab, text=tr('runs_tab', n=0))
        self.runs_tab = tab
        ttk.Label(tab, text=tr('runs_help'), style='PanelMuted.TLabel', justify='left', wraplength=1000).pack(
            anchor='w', pady=(0, 8))
        cols = ('chk', 'status', 'epochs', 'steps', 'best', 'last', 'ckpt')
        box = ttk.Frame(tab, style='Panel.TFrame')
        self.runs_view = ttk.Treeview(box, columns=cols, height=6, selectmode='browse',
                                      displaycolumns=cols)
        self.runs_view.heading('#0', text=tr('runs_col_run'), anchor='w')
        self.runs_view.column('#0', width=300, anchor='w')
        self.runs_view.heading('chk', text='☑', command=self._toggle_all_runs)
        self.runs_view.column('chk', width=40, anchor='center', stretch=False)
        for c, w in zip(cols[1:], (90, 100, 110, 120, 150, 110)):
            self.runs_view.heading(c, text=tr('runs_col_' + c), anchor='e')
            self.runs_view.column(c, width=w, anchor='e')
        self.runs_view.bind('<Button-1>', self._on_runs_click, add='+')
        self.checked_runs = set()
        sb = ttk.Scrollbar(box, orient='vertical', command=self.runs_view.yview)
        self.runs_view.configure(yscrollcommand=sb.set)
        self.runs_view.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        self._runs_box = box
        self.runs_view.bind('<Double-1>', lambda e: self._continue_selected_run())
        self.runs_view.bind('<<TreeviewSelect>>', lambda e: self._update_run_buttons())

        # the selected run: continue it / manage the list
        actions = ttk.Frame(tab, style='Panel.TFrame')
        self.run_continue_btn = ttk.Button(actions, text=tr('runs_continue'), style='Accent.TButton',
                                           command=self._continue_selected_run)
        self.run_continue_btn.pack(side='left')
        ttk.Button(actions, text=tr('select_all'), command=self._toggle_all_runs).pack(side='left', padx=(18, 0))
        self.run_delete_btn = ttk.Button(actions, command=self._delete_checked_runs)
        self.run_delete_btn.pack(side='left', padx=(8, 0))
        ttk.Button(actions, text=tr('runs_refresh'), command=self._refresh_runs).pack(side='right')
        # the selected run: only play it (no learning)
        demo = ttk.Frame(tab, style='Panel.TFrame')
        ttk.Label(demo, text=tr('runs_demo'), style='PanelBold.TLabel').pack(side='left')
        ttk.Label(demo, text=tr('runs_test_steps'), style='Panel.TLabel').pack(side='left', padx=(16, 6))
        self.test_steps_var = tk.StringVar(value='')
        ttk.Entry(demo, textvariable=self.test_steps_var, width=10).pack(side='left')
        ttk.Label(demo, text=tr('runs_test_epsilon'), style='Panel.TLabel').pack(side='left', padx=(14, 6))
        self.test_epsilon_var = tk.StringVar(value='0')
        ttk.Entry(demo, textvariable=self.test_epsilon_var, width=6).pack(side='left')
        self.test_realtime_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(demo, text=tr('realtime'), variable=self.test_realtime_var,
                        style='Panel.TCheckbutton').pack(side='left', padx=(12, 0))
        self.run_test_btn = ttk.Button(demo, text=tr('runs_test'), command=self._test_selected_run)
        self.run_test_btn.pack(side='left', padx=(14, 0))
        self.run_info = ttk.Label(tab, style='PanelMuted.TLabel', justify='left', wraplength=1000)
        # packed from the bottom: a small window shrinks the list, never the buttons
        self.run_info.pack(side='bottom', anchor='w', pady=(10, 0))
        demo.pack(side='bottom', fill='x', pady=(10, 0))
        actions.pack(side='bottom', fill='x', pady=(10, 0))
        self._runs_box.pack(fill='both', expand=True)
        # read the folders again whenever the tab is opened (runs may be deleted outside the GUI)
        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed, add='+')
        self._refresh_runs()

    def _refresh_runs(self):
        dirs = ['runs']
        try:
            out = self.forms[TrainerConfig].rows['output_dir'][1].get().strip()
            if out and out not in dirs:
                dirs.append(out)
        except (AttributeError, KeyError):
            pass
        self.runs = runs.list_runs(self.game.env_id, output_dirs=dirs)
        self.checked_runs = set()
        view = self.runs_view
        view.delete(*view.get_children())
        for i, r in enumerate(self.runs):
            s = r.summary
            epochs = (r.config.get('trainer_config') or {}).get('epochs')

            def num(v, digits=0):
                return '-' if v is None else '{:,.{d}f}'.format(v, d=digits)
            active = r.is_active()
            view.insert('', 'end', iid=str(i), text=r.name, values=(
                '⏳' if active else '☐',
                self.tr('run_status_running' if active else 'run_status_' + (s.get('status') or 'unknown')),
                '%d / %s' % (r.epochs_done, epochs if epochs else '?'),
                num(s.get('total_steps')), num(s.get('best_game_score')),
                num(s.get('last_epoch_avg_score'), 1),
                ('%.1f MB' % (r.checkpoint_size / 1e6)) if r.checkpoint else self.tr('runs_no_ckpt')))
        if self.runs:
            view.selection_set('0')
        self.notebook.tab(self.runs_tab, text=self.tr('runs_tab', n=len(self.runs)))
        self._update_run_buttons()
        self._update_start_options()

    def _on_tab_changed(self, event=None):
        try:
            if self.notebook.select() == str(self.runs_tab):
                self._refresh_runs()
        except tk.TclError:
            pass

    def _on_runs_click(self, event):
        view = self.runs_view
        if view.identify_region(event.x, event.y) != 'cell' or view.identify_column(event.x) != '#1':
            return None
        iid = view.identify_row(event.y)
        if iid:
            self._set_run_checked(int(iid), int(iid) not in self.checked_runs)
        return None

    def _set_run_checked(self, i, checked):
        if self.runs[i].is_active():
            return                                    # a training is writing there
        if checked:
            self.checked_runs.add(i)
        else:
            self.checked_runs.discard(i)
        self.runs_view.set(str(i), 'chk', '☑' if checked else '☐')
        self._update_run_buttons()

    def _toggle_all_runs(self):
        selectable = [i for i, r in enumerate(self.runs) if not r.is_active()]
        check = len(self.checked_runs) < len(selectable)
        for i in selectable:
            self._set_run_checked(i, check)

    def _delete_checked_runs(self):
        chosen = [self.runs[i] for i in sorted(self.checked_runs)]
        if not chosen:
            return
        size = sum(r.size for r in chosen) / 1e6
        names = '\n'.join('  ' + r.name for r in chosen[:8]) + ('\n  …' if len(chosen) > 8 else '')
        if not messagebox.askyesno(self.tr('runs_delete'),
                                   self.tr('runs_delete_confirm', n=len(chosen), size=size, names=names),
                                   icon='warning', parent=self.app.root):
            return
        errors, freed = [], 0
        for r in chosen:
            try:
                freed += runs.delete_run(r)
            except (OSError, ValueError, RuntimeError) as e:
                errors.append(str(e))
        self._refresh_runs()
        text = self.tr('runs_deleted', n=len(chosen) - len(errors), size=freed / 1e6)
        if errors:
            messagebox.showerror(self.tr('runs_delete'), '\n'.join(errors), parent=self.app.root)
        self.run_info.configure(text=text)

    def _selected_run(self):
        sel = self.runs_view.selection()
        return self.runs[int(sel[0])] if sel else None

    def _update_run_buttons(self):
        n = len(self.checked_runs)
        self.run_delete_btn.configure(text=self.tr('runs_delete_n', n=n))
        self.run_delete_btn.state(['!disabled'] if n else ['disabled'])
        run = self._selected_run()
        ok = run is not None and run.checkpoint is not None
        self.run_test_btn.state(['!disabled'] if ok else ['disabled'])
        self.run_continue_btn.state(['!disabled'] if ok and not run.is_active() else ['disabled'])
        if run is None:
            self.run_info.configure(text=self.tr('runs_none') if not self.runs else '')
            return
        steps = (run.config.get('trainer_config') or {}).get('steps_per_epoch')
        self.run_info.configure(text=self.tr('runs_info', path=run.path, steps=steps or '?'))

    def _continue_selected_run(self):
        """Make the selected run the start point (its settings fill the tabs)."""
        run = self._selected_run()
        if run is None or run.checkpoint is None:
            return
        match = next((r for r in self.continue_runs if r.path == run.path), None)
        if match is None:
            self.run_info.configure(text=self.tr('start_run_active', name=run.name))
            return
        self.set_start(match)
        self.run_info.configure(text=self.tr('runs_chosen', name=run.name))

    def _test_selected_run(self):
        """Only play the run's agent: no learning, checkpoint unchanged."""
        run = self._selected_run()
        if run is None or run.checkpoint is None:
            return
        text = self.test_steps_var.get().strip().replace('_', '').replace(',', '')
        exp = run.experiment()
        try:
            steps = int(text) if text else exp.trainer_config.steps_per_epoch   # default: one epoch
            if steps < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror(self.tr('invalid_title'), self.tr('runs_bad_steps'), parent=self.app.root)
            return
        try:
            epsilon = float(self.test_epsilon_var.get().strip() or 0)
            if not 0 <= epsilon <= 1:
                raise ValueError
        except ValueError:
            messagebox.showerror(self.tr('invalid_title'), self.tr('runs_bad_epsilon'), parent=self.app.root)
            return
        exp.algo_config = None    # the stored agent keeps its own parameters
        errors = []
        display = self.forms[DisplayConfig].collect(errors)
        display = DisplayConfig(**display) if not errors else DisplayConfig()
        display.show_screen = True
        display.realtime = self.test_realtime_var.get()
        self._remember()
        self.app.start_training(self.game, exp, display, test_steps=steps, test_epsilon=epsilon)

    # ------------------------------------------------------- saved settings
    def _save_preset(self):
        values = self._collect()
        if values is None:
            return
        configs = [cls(**v) for cls, v in values.items()]
        self.preset = presets.save(self.game.env_id, self.algo, configs)
        self._remember()
        self._update_preset_status(just_saved=True)

    def _delete_preset(self):
        if not messagebox.askyesno(self.tr('preset_delete'), self.tr('preset_delete_confirm', game=self.game.title),
                                   parent=self.app.root):
            return
        presets.delete(self.game.env_id)
        self.preset = None
        # what you see is what the game opens with from now on: the defaults
        self.app.saved_params.pop(self.game.env_id, None)
        self._reset()
        self._update_preset_status()
        self.preset_label.configure(text=self.tr('preset_deleted'))

    def _update_preset_status(self, just_saved=False):
        if self.preset is None:
            self.preset_label.configure(text=self.tr('preset_none'))
            self.delete_btn.configure(state='disabled')
            return
        n = sum(len(v) for v in self.preset.get('values', {}).values())
        when = self.preset.get('saved_at', '').replace('T', ' ')
        key = 'preset_saved_now' if just_saved else 'preset_loaded'
        self.preset_label.configure(text=self.tr(key, n=n, when=when))
        self.delete_btn.configure(state='normal')

    # ------------------------------------------------------- paper results
    def _build_paper_box(self, parent):
        p = self.paper
        box = ttk.Frame(parent, style='Panel.TFrame', padding=(14, 8))
        box.pack(side='right')
        head = ttk.Frame(box, style='Panel.TFrame')
        head.pack(anchor='w', fill='x')
        ttk.Label(head, text=self.tr('paper_title'), style='PanelBold.TLabel').pack(side='left')
        if p['in_mfec_paper']:
            tk.Label(head, text=self.tr('paper_mfec_game'), bg=theme.SOURCE_COLORS[params.PAPER],
                     fg=theme.BADGE_TEXT, font=self.app.fonts.small, padx=6).pack(side='left', padx=8)
        self.paper_scores = ttk.Label(box, style='Panel.TLabel', justify='left')
        self.paper_scores.pack(anchor='w', pady=(4, 0))
        self.paper_note = ttk.Label(box, style='PanelMuted.TLabel', justify='left', wraplength=460)
        self.paper_note.pack(anchor='w', pady=(2, 0))

    def _update_paper_box(self):
        p = self.paper
        if p is None:
            return
        try:
            steps = int(params.parse_value(self.forms[TrainerConfig].rows['steps_per_epoch'][0],
                                           self.forms[TrainerConfig].rows['steps_per_epoch'][1].get()))
            skip = int(params.parse_value(self.forms[AtariConfig].rows['frame_skip'][0],
                                          self.forms[AtariConfig].rows['frame_skip'][1].get()))
            epochs = '%g' % round(paper_results.epochs_for_frames(p['frames'], steps, skip), 1)
        except ValueError:
            epochs = '?'
        s = p['scores']
        if s:
            text = self.tr('paper_scores', frames=p['frames'] // 1_000_000, epochs=epochs) + '\n' + '   '.join(
                '%s %s' % (name, '{:,.1f}'.format(s[name]).rstrip('0').rstrip('.'))
                for name in ('MFEC', 'NEC', 'Nature DQN', 'A3C'))
        else:
            text = self.tr('paper_no_table')
        self.paper_scores.configure(text=text)
        note = self.tr('paper_note_nec') if s else ''
        if p['in_mfec_paper']:
            note = (note + '\n' if note else '') + self.tr('paper_note_mfec', rate=p['repeat_rate'])
        self.paper_note.configure(text=note)
