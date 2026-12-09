"""Typing when the X server does not give Tk a keyboard map.

Some X servers refuse the core GetKeyboardMapping request (MobaXterm's
"Moba/X" answered every request with BadAlloc). Tk then knows only the
physical key (keycode) of a key press: ``keysym`` is '??' and ``char`` is
empty, so nothing can be typed into any entry.

As a fallback this module turns keycodes into characters using the standard
PC layout (US QWERTY; the main block of keycodes is scancode + 8 on Linux,
XFree86 and Cygwin/MobaXterm X servers alike), and applies them to Entry
widgets. Keys that Tk understands are not touched.
"""
import tkinter as tk

SHIFT, CAPS = 0x1, 0x2

# keycode -> (normal, shifted)
_CHARS = {
    10: ('1', '!'), 11: ('2', '@'), 12: ('3', '#'), 13: ('4', '$'), 14: ('5', '%'), 15: ('6', '^'),
    16: ('7', '&'), 17: ('8', '*'), 18: ('9', '('), 19: ('0', ')'), 20: ('-', '_'), 21: ('=', '+'),
    24: ('q', 'Q'), 25: ('w', 'W'), 26: ('e', 'E'), 27: ('r', 'R'), 28: ('t', 'T'), 29: ('y', 'Y'),
    30: ('u', 'U'), 31: ('i', 'I'), 32: ('o', 'O'), 33: ('p', 'P'), 34: ('[', '{'), 35: (']', '}'),
    38: ('a', 'A'), 39: ('s', 'S'), 40: ('d', 'D'), 41: ('f', 'F'), 42: ('g', 'G'), 43: ('h', 'H'),
    44: ('j', 'J'), 45: ('k', 'K'), 46: ('l', 'L'), 47: (';', ':'), 48: ("'", '"'), 49: ('`', '~'),
    51: ('\\', '|'), 52: ('z', 'Z'), 53: ('x', 'X'), 54: ('c', 'C'), 55: ('v', 'V'), 56: ('b', 'B'),
    57: ('n', 'N'), 58: ('m', 'M'), 59: (',', '<'), 60: ('.', '>'), 61: ('/', '?'), 65: (' ', ' '),
    # number pad (Num Lock on)
    63: ('*', '*'), 79: ('7', '7'), 80: ('8', '8'), 81: ('9', '9'), 82: ('-', '-'), 83: ('4', '4'),
    84: ('5', '5'), 85: ('6', '6'), 86: ('+', '+'), 87: ('1', '1'), 88: ('2', '2'), 89: ('3', '3'),
    90: ('0', '0'), 91: ('.', '.'),
}
# keycode -> editing key. Navigation keys differ between the XFree86 and the
# evdev keycode sets; both are listed (they do not collide with each other's
# editing keys).
_KEYS = {
    9: 'Escape', 22: 'BackSpace', 23: 'Tab', 36: 'Return',
    97: 'Home', 100: 'Left', 102: 'Right', 103: 'End', 107: 'Delete',        # XFree86
    110: 'Home', 113: 'Left', 114: 'Right', 115: 'End', 119: 'Delete',       # evdev
}


def translate(event):
    """('char', c) / ('key', name) for a key press Tk could not decode, else None."""
    if event.char or getattr(event, 'keysym', '??') not in ('??', ''):
        return None
    code = getattr(event, 'keycode', 0)
    if code in _CHARS:
        normal, shifted = _CHARS[code]
        shift = bool(event.state & SHIFT)
        if normal.isalpha() and event.state & CAPS:
            shift = not shift
        return ('char', shifted if shift else normal)
    if code in _KEYS:
        return ('key', _KEYS[code])
    return None


def _delete_selection(w):
    try:
        if w.selection_present():
            w.delete('sel.first', 'sel.last')
            return True
    except tk.TclError:
        pass
    return False


def apply_to_entry(w, kind, value):
    """Do what the key would have done in an Entry. Returns True if handled."""
    if str(w.cget('state')) in ('disabled', 'readonly'):
        return False
    if kind == 'char':
        _delete_selection(w)
        w.insert('insert', value)
    elif value == 'BackSpace':
        if not _delete_selection(w):
            i = w.index('insert')
            if i > 0:
                w.delete(i - 1)
    elif value == 'Delete':
        if not _delete_selection(w):
            w.delete('insert')
    elif value == 'Left':
        w.icursor(max(0, w.index('insert') - 1))
    elif value == 'Right':
        w.icursor(w.index('insert') + 1)
    elif value == 'Home':
        w.icursor(0)
    elif value == 'End':
        w.icursor('end')
    elif value == 'Tab':
        nxt = w.tk_focusNext()
        if nxt is not None:
            nxt.focus_set()
    else:  # Return / Escape: let page-specific handlers deal with them
        return False
    w.xview('insert')
    return True


def _on_entry_key(event):
    t = translate(event)
    if t and apply_to_entry(event.widget, *t):
        return 'break'
    return None


def install(root):
    """Enable the fallback for every Entry / ttk.Entry / ttk.Combobox."""
    for cls in ('Entry', 'TEntry', 'TCombobox'):
        root.bind_class(cls, '<KeyPress>', _on_entry_key, add='+')
