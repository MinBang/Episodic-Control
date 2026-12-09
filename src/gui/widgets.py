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
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        bind_wheel(self, self.canvas)
