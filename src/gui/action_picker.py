"""Check boxes for choosing the actions of the selected game."""
import tkinter as tk
from tkinter import ttk

DIRECTIONS = ('UP', 'DOWN', 'LEFT', 'RIGHT')


def is_diagonal(name):
    return any(v in name for v in ('UP', 'DOWN')) and any(h in name for h in ('LEFT', 'RIGHT'))


class ActionPicker(ttk.Frame):
    """``var`` holds '' when all actions are chosen (= the default minimal set),
    else the chosen names joined by commas, or '-' when none is chosen."""

    def __init__(self, master, names, var, tr, columns=6):
        super().__init__(master, style='Panel.TFrame')
        self.names = list(names)
        self.var = var
        self.checks = {}
        for i, name in enumerate(self.names):
            v = tk.BooleanVar(value=True)
            ttk.Checkbutton(self, text=name, variable=v, style='Panel.TCheckbutton',
                            command=self._sync).grid(row=i // columns, column=i % columns, sticky='w', padx=(0, 14))
            self.checks[name] = v
        buttons = ttk.Frame(self, style='Panel.TFrame')
        buttons.grid(row=(len(self.names) - 1) // columns + 1, column=0, columnspan=columns, sticky='w', pady=(4, 0))
        ttk.Button(buttons, text=tr('actions_all'), command=lambda: self.set_string('')).pack(side='left')
        if any(is_diagonal(n) for n in self.names):
            ttk.Button(buttons, text=tr('actions_no_diagonal'), command=self._no_diagonal).pack(side='left', padx=6)
        self.count = ttk.Label(buttons, style='PanelMuted.TLabel')
        self.count.pack(side='left', padx=10)
        self.set_string(var.get())

    def _sync(self):
        chosen = [n for n in self.names if self.checks[n].get()]
        if len(chosen) == len(self.names):
            self.var.set('')
        elif not chosen:
            self.var.set('-')
        else:
            self.var.set(','.join(chosen))
        self.count.configure(text='%d / %d' % (len(chosen), len(self.names)))

    def set_string(self, text):
        wanted = {n.strip().upper() for n in (text or '').split(',') if n.strip()}
        wanted &= set(self.names)                 # names of another game are ignored
        for n in self.names:
            self.checks[n].set(not wanted or n in wanted)
        self._sync()

    def _no_diagonal(self):
        for n in self.names:
            self.checks[n].set(not is_diagonal(n))
        self._sync()
