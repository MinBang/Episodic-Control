import re
import tkinter as tk
from tkinter import ttk

from . import theme


def bind_wheel(widget, target):
    """Scroll ``target`` (anything with yview_scroll) with the mouse wheel while
    the pointer is over ``widget``. X11 sends Button-4/5 (MobaXterm too)."""
    def on_wheel(event):
        if getattr(event, 'num', None) == 4 or getattr(event, 'delta', 0) > 0:
            target.yview_scroll(-3, 'units')
        else:
            target.yview_scroll(3, 'units')
        return 'break'

    def enter(_):
        widget.bind_all('<Button-4>', on_wheel)
        widget.bind_all('<Button-5>', on_wheel)
        widget.bind_all('<MouseWheel>', on_wheel)

    def leave(_):
        widget.unbind_all('<Button-4>')
        widget.unbind_all('<Button-5>')
        widget.unbind_all('<MouseWheel>')
    widget.bind('<Enter>', enter, add='+')
    widget.bind('<Leave>', leave, add='+')


class ScrollableFrame(ttk.Frame):
    """A frame with a vertical scrollbar; put children in ``.inner``."""

    def __init__(self, master, background=None, **kwargs):
        super().__init__(master, **kwargs)
        background = background or theme.BG   # read when called: apply() sets the palette
        self.canvas = tk.Canvas(self, bg=background, highlightthickness=0, bd=0, yscrollincrement=20)
        self.scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.inner = ttk.Frame(self.canvas, style='Panel.TFrame' if background == theme.PANEL else 'TFrame')
        self._window = self.canvas.create_window(0, 0, window=self.inner, anchor='nw')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.scrollbar.pack(side='right', fill='y')
        self.inner.bind('<Configure>', lambda e: self._update_region())
        self.canvas.bind('<Configure>', self._on_resize)
        bind_wheel(self, self.canvas)

    def _on_resize(self, event):
        self.canvas.itemconfigure(self._window, width=event.width)
        self._update_region()

    def _update_region(self):
        """Scroll region at least as tall as the visible area: when everything
        fits there is nothing to scroll. (A region smaller than the window lets
        Tk scroll the content down to the bottom edge, leaving a gap on top.)"""
        bbox = self.canvas.bbox('all') or (0, 0, 0, 0)
        visible = self.canvas.winfo_height()
        self.canvas.configure(scrollregion=(0, 0, bbox[2], max(bbox[3], visible)))
        if bbox[3] <= visible:
            self.canvas.yview_moveto(0)


# ------------------------------------------------------------- number inputs
_INT_TEXT = re.compile(r'^-?[\d_,]*$')
_FLOAT_TEXT = re.compile(r'^-?[\d_,]*\.?[\d_]*(?:[eE][-+]?\d*)?$')


def numeric_entry(entry, kind):
    """Let ``entry`` take only what can become an int / a float while typing
    (digits, sign, separators; floats also '.', 'e')."""
    pattern = _INT_TEXT if kind is int else _FLOAT_TEXT
    vcmd = (entry.register(lambda text: bool(pattern.match(text))), '%P')
    entry.configure(validate='key', validatecommand=vcmd)


class ValueChoice(ttk.Frame):
    """Drop-down for a number whose special values mean something (e.g. -1 =
    per game, 0 = no limit): those values by name, or "enter a number" with a
    box that only takes numbers. ``var`` holds the number as text, like an entry."""

    def __init__(self, parent, var, field, lang, tr):
        from common import params
        super().__init__(parent, style='Panel.TFrame')
        self.params = params
        self.var, self.field = var, field
        self.special = list(field.metadata['special'].items())        # [(value, (ko, en))]
        self.labels = [(ko if lang == 'ko' else en) for _, (ko, en) in self.special] + [tr('value_manual')]
        self.combo = ttk.Combobox(self, values=self.labels, state='readonly',
                                  width=max(len(label) for label in self.labels) + 3)
        self.combo.pack(side='left')
        self.number = tk.StringVar()
        self.entry = ttk.Entry(self, textvariable=self.number, width=12)
        numeric_entry(self.entry, params.field_type(field))
        self._busy = False
        self.combo.bind('<<ComboboxSelected>>', self._on_choice)
        self.number.trace_add('write', self._on_number)
        var.trace_add('write', self._show)
        self._show()

    def _special_index(self, text):
        try:
            value = self.params.parse_value(self.field, text)
        except ValueError:
            return None
        return next((i for i, (v, _) in enumerate(self.special) if self.params.same_value(v, value)), None)

    def _show(self, *_):
        """The value (set from outside, e.g. defaults) -> drop-down and number box."""
        if self._busy:
            return
        text = self.var.get()
        i = self._special_index(text)
        self._busy = True
        try:
            if i is not None:
                self.combo.current(i)
                self.entry.pack_forget()
            else:
                self.combo.current(len(self.special))
                self.number.set(text)
                self.entry.pack(side='left', padx=(6, 0))
        finally:
            self._busy = False

    def _set(self, text):
        self._busy = True
        try:
            self.var.set(text)
        finally:
            self._busy = False

    def _on_choice(self, event=None):
        i = self.combo.current()
        if i < len(self.special):
            self.entry.pack_forget()
            self._set(str(self.special[i][0]))
        else:   # "enter a number": an empty box (no surprising default), to be filled in
            if self._special_index(self.number.get()) is not None:
                self.number.set('')
            self.entry.pack(side='left', padx=(6, 0))
            self._set(self.number.get())
            self.entry.focus_set()

    def _on_number(self, *_):
        if not self._busy and self.combo.current() == len(self.special):
            self._set(self.number.get())

    def mark_invalid(self, invalid):
        self.entry.configure(style='Invalid.TEntry' if invalid else 'TEntry')
