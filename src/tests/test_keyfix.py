"""Typing when the X server gives Tk no keyboard map (keysym '??', keycode only)."""
import os

import pytest

from gui import keyfix


class Key:
    def __init__(self, keycode, state=0, keysym='??', char=''):
        self.keycode, self.state, self.keysym, self.char = keycode, state, keysym, char


def test_translate_keycodes():
    assert keyfix.translate(Key(38)) == ('char', 'a')
    assert keyfix.translate(Key(38, state=keyfix.SHIFT)) == ('char', 'A')
    assert keyfix.translate(Key(38, state=keyfix.CAPS)) == ('char', 'A')
    assert keyfix.translate(Key(10, state=keyfix.CAPS)) == ('char', '1')      # Caps Lock: letters only
    assert keyfix.translate(Key(20, state=keyfix.SHIFT)) == ('char', '_')
    assert keyfix.translate(Key(60)) == ('char', '.')
    assert keyfix.translate(Key(90)) == ('char', '0')                         # number pad
    assert keyfix.translate(Key(22)) == ('key', 'BackSpace')
    assert keyfix.translate(Key(9)) == ('key', 'Escape')
    assert keyfix.translate(Key(250)) is None
    # keys Tk could decode are left alone
    assert keyfix.translate(Key(38, keysym='a', char='a')) is None
    assert keyfix.translate(Key(22, keysym='BackSpace', char='\b')) is None


@pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='no X display')
def test_editing_an_entry():
    tk = pytest.importorskip('tkinter')
    from tkinter import ttk
    root = tk.Tk()
    try:
        var = tk.StringVar(value='0.005')
        e = ttk.Entry(root, textvariable=var)
        e.pack()
        e.select_range(0, 'end')
        e.icursor('end')
        for code in (10, 60, 19):                       # typing replaces the selection
            keyfix.apply_to_entry(e, *keyfix.translate(Key(code)))
        assert var.get() == '1.0'
        keyfix.apply_to_entry(e, *keyfix.translate(Key(22)))       # BackSpace
        assert var.get() == '1.'
        keyfix.apply_to_entry(e, *keyfix.translate(Key(97)))       # Home
        keyfix.apply_to_entry(e, *keyfix.translate(Key(107)))      # Delete
        assert var.get() == '.'
        assert not keyfix.apply_to_entry(e, *keyfix.translate(Key(36)))   # Return is left to the page
        combo = ttk.Combobox(root, values=['random'], state='readonly')
        assert not keyfix.apply_to_entry(combo, 'char', 'x')           # read-only: untouched
    finally:
        root.destroy()
