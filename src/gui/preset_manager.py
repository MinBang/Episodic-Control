"""Window listing the saved settings of all games: check boxes, select all,
delete the checked ones, or save the recommended settings for every game."""
import tkinter as tk
from tkinter import messagebox, ttk

from trainer import presets

from . import theme


class PresetManager(tk.Toplevel):
    def __init__(self, page):
        super().__init__(page.app.root)
        self.page = page
        self.app = page.app
        self.tr = page.app.tr
        self.title(self.tr('presets_title'))
        self.configure(bg=theme.PANEL)
        self.geometry('760x520')
        self.transient(page.app.root)
        self.titles = {g.env_id: g.title for g in page.app.games}
        self.checked = set()

        frame = ttk.Frame(self, style='Panel.TFrame', padding=16)
        frame.pack(fill='both', expand=True)
        cols = ('chk', 'changed', 'saved')
        box = ttk.Frame(frame, style='Panel.TFrame')
        box.pack(fill='both', expand=True)
        self.view = ttk.Treeview(box, columns=cols, selectmode='browse')
        self.view.heading('#0', text=self.tr('presets_col_game'), anchor='w')
        self.view.column('#0', width=240, anchor='w')
        self.view.heading('chk', text='☑', command=self._toggle_all)
        self.view.column('chk', width=40, anchor='center', stretch=False)
        self.view.heading('changed', text=self.tr('presets_col_changed'), anchor='e')
        self.view.column('changed', width=120, anchor='e')
        self.view.heading('saved', text=self.tr('presets_col_saved'), anchor='e')
        self.view.column('saved', width=180, anchor='e')
        self.view['displaycolumns'] = cols
        sb = ttk.Scrollbar(box, orient='vertical', command=self.view.yview)
        self.view.configure(yscrollcommand=sb.set)
        self.view.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        self.view.bind('<Button-1>', self._on_click, add='+')

        buttons = ttk.Frame(frame, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(10, 0))
        ttk.Button(buttons, text=self.tr('select_all'), command=self._toggle_all).pack(side='left')
        self.delete_btn = ttk.Button(buttons, command=self._delete)
        self.delete_btn.pack(side='left', padx=(10, 0))
        ttk.Button(buttons, text=self.tr('close'), command=self.destroy).pack(side='right')
        ttk.Button(buttons, text=self.tr('presets_all_recommended'), style='Accent.TButton',
                   command=self._all_recommended).pack(side='right', padx=(0, 10))
        self.info = ttk.Label(frame, style='PanelMuted.TLabel', wraplength=700, justify='left')
        self.info.pack(anchor='w', pady=(8, 0))
        self._refresh()

    def _refresh(self):
        self.games = presets.list_saved()
        self.checked = set()
        self.view.delete(*self.view.get_children())
        for g in self.games:
            p = presets.load(g) or {}
            n = sum(len(v) for v in p.get('values', {}).values())
            self.view.insert('', 'end', iid=g, text=self.titles.get(g, g),
                             values=('☐', n, p.get('saved_at', '').replace('T', ' ')))
        self._update_buttons()
        if not self.games:
            self.info.configure(text=self.tr('presets_empty'))
        self.page.refresh_saved()   # badges on the game tiles

    def _update_buttons(self):
        n = len(self.checked)
        self.delete_btn.configure(text=self.tr('runs_delete_n', n=n))
        self.delete_btn.state(['!disabled'] if n else ['disabled'])

    def _set(self, g, checked):
        (self.checked.add if checked else self.checked.discard)(g)
        self.view.set(g, 'chk', '☑' if checked else '☐')
        self._update_buttons()

    def _on_click(self, event):
        if self.view.identify_region(event.x, event.y) == 'cell' and self.view.identify_column(event.x) == '#1':
            g = self.view.identify_row(event.y)
            if g:
                self._set(g, g not in self.checked)

    def _toggle_all(self):
        check = len(self.checked) < len(self.games)
        for g in self.games:
            self._set(g, check)

    def _delete(self):
        chosen = sorted(self.checked)
        if not chosen or not messagebox.askyesno(self.tr('presets_title'),
                                                 self.tr('presets_delete_confirm', n=len(chosen)), parent=self):
            return
        presets.delete_many(chosen)
        for g in chosen:
            self.app.saved_params.pop(g, None)   # also forget what was typed for them in this run
        self._refresh()
        self.info.configure(text=self.tr('runs_deleted', n=len(chosen), size=0).split(' (')[0])

    def _all_recommended(self):
        ids = [g.env_id for g in self.app.games]
        if not messagebox.askyesno(self.tr('presets_title'),
                                   self.tr('presets_all_recommended_confirm', n=len(ids)), parent=self):
            return
        folder = presets.save_recommended(ids)
        for g in ids:
            self.app.saved_params.pop(g, None)
        self._refresh()
        self.info.configure(text=self.tr('presets_done', n=len(ids), backup=self.tr(
            'presets_backup', path=folder) if folder else ''))
