"""Themes (light by default, dark optional), fonts and language detection.

The colour names below are module attributes that ``apply`` sets from the
chosen palette; widgets read them at creation time (``theme.BG`` ...).
"""
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

from common.params import OPTION, ORIGINAL, PAPER, REIMPL

PALETTES = {
    'light': dict(
        BG='#f3f4f6', PANEL='#ffffff', TILE='#ffffff', TILE_HOVER='#e7f0fd', FIELD='#ffffff',
        BORDER='#c9d1d9', TEXT='#1f2328', MUTED='#59636e',
        ACCENT='#0969da', ACCENT_ACTIVE='#0858b9', ACCENT_TEXT='#ffffff', HIGHLIGHT='#0969da',
        INFO='#0969da', ERROR='#cf222e', ERROR_BG='#ffebe9', CHART_BG='#ffffff', CHART_DOT='#9aa4ae',
        BAR='#54aeff', SOURCE_COLORS={PAPER: '#1a7f37', ORIGINAL: '#9a6700', REIMPL: '#8250df', OPTION: '#6e7781'},
        BADGE_TEXT='#ffffff'),
    'dark': dict(
        BG='#16181c', PANEL='#1f2329', TILE='#262b32', TILE_HOVER='#323943', FIELD='#2b3139',
        BORDER='#3d444d', TEXT='#f0f3f6', MUTED='#b3bcc6',
        ACCENT='#ffc83d', ACCENT_ACTIVE='#ffd76a', ACCENT_TEXT='#1a1400', HIGHLIGHT='#ffc83d',
        INFO='#58a6ff', ERROR='#ff7b72', ERROR_BG='#4a2124', CHART_BG='#16181c', CHART_DOT='#7d8590',
        BAR='#58a6ff', SOURCE_COLORS={PAPER: '#3fb950', ORIGINAL: '#d29922', REIMPL: '#a371f7', OPTION: '#8b949e'},
        BADGE_TEXT='#0d1117'),
}
globals().update(PALETTES['light'])   # defaults until apply() is called

KOREAN_FONTS = ['NanumGothic', 'NanumBarunGothic', 'Noto Sans CJK KR', 'Noto Sans KR',
                'Source Han Sans KR', 'UnDotum', 'Baekmuk Gulim', 'Malgun Gothic']
LATIN_FONTS = ['DejaVu Sans', 'Liberation Sans', 'Helvetica', 'Arial']
MONO_FONTS = ['NanumGothicCoding', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier']


class Fonts(object):
    pass


def _pick(families, candidates):
    for c in candidates:
        if c in families:
            return c
    return None


def detect_language(root):
    """'ko' when a Korean font is installed (Korean text needs one), else 'en'."""
    return 'ko' if _pick(set(tkfont.families(root)), KOREAN_FONTS) else 'en'


def _checkbox_images(root, size=18):
    """Check box images: empty box / filled box with a check mark (✓).
    (The default 'clam' check box draws an X, which reads like "off".)"""
    s = 4  # draw 4x larger and scale down for smooth edges

    def box(checked, disabled=False):
        img = Image.new('RGBA', (size * s, size * s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rect = (s, s, size * s - s - 1, size * s - s - 1)
        if checked:
            fill = MUTED if disabled else ACCENT
            d.rounded_rectangle(rect, radius=4 * s, fill=fill)
            pts = [(0.25, 0.52), (0.43, 0.70), (0.76, 0.32)]
            d.line([(x * size * s, y * size * s) for x, y in pts], fill=ACCENT_TEXT, width=int(2.2 * s),
                   joint='curve')
        else:
            d.rounded_rectangle(rect, radius=4 * s, fill=FIELD, outline=MUTED if not disabled else BORDER,
                                width=int(1.6 * s))
        return ImageTk.PhotoImage(img.resize((size, size), Image.LANCZOS), master=root)
    return box(False), box(True), box(False, True), box(True, True)


def apply(root, lang, mode='light'):
    globals().update(PALETTES[mode])
    families = set(tkfont.families(root))
    base = (_pick(families, KOREAN_FONTS) if lang == 'ko' else None) \
        or _pick(families, LATIN_FONTS) or 'TkDefaultFont'
    mono = _pick(families, MONO_FONTS) or 'TkFixedFont'

    f = Fonts()
    f.family = base
    f.normal = tkfont.Font(root, family=base, size=11)
    f.small = tkfont.Font(root, family=base, size=10)
    f.bold = tkfont.Font(root, family=base, size=11, weight='bold')
    f.tile = tkfont.Font(root, family=base, size=10, weight='bold')
    f.title = tkfont.Font(root, family=base, size=17, weight='bold')
    f.big = tkfont.Font(root, family=base, size=22, weight='bold')
    f.mono = tkfont.Font(root, family=mono, size=11, weight='bold')
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        try:
            tkfont.nametofont(name, root).configure(family=base, size=11)
        except tk.TclError:
            pass

    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=TEXT, fieldbackground=FIELD, bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, troughcolor=BG, focuscolor=ACCENT,
                    insertcolor=TEXT, selectbackground=INFO, selectforeground='#ffffff', font=f.normal)
    style.configure('TFrame', background=BG)
    style.configure('Panel.TFrame', background=PANEL)
    style.configure('Card.TFrame', background=PANEL, relief='solid', borderwidth=1)
    style.configure('TLabel', background=BG, foreground=TEXT)
    style.configure('Panel.TLabel', background=PANEL)
    style.configure('Muted.TLabel', foreground=MUTED, font=f.small)
    style.configure('PanelMuted.TLabel', background=PANEL, foreground=MUTED, font=f.small)
    style.configure('PanelBold.TLabel', background=PANEL, font=f.bold)
    style.configure('Title.TLabel', font=f.title)
    style.configure('PanelTitle.TLabel', background=PANEL, font=f.title)
    style.configure('Big.TLabel', font=f.big, foreground=ACCENT)
    style.configure('Name.TLabel', background=PANEL, font=f.mono)
    style.configure('NameChanged.TLabel', background=PANEL, font=f.mono, foreground=ACCENT)
    style.configure('NameConflict.TLabel', background=PANEL, font=f.mono, foreground=ERROR)
    style.configure('Conflict.TLabel', background=PANEL, foreground=ERROR, font=f.small)
    style.configure('TButton', background=PANEL, foreground=TEXT, padding=(12, 6), borderwidth=1)
    style.map('TButton', background=[('disabled', BG), ('active', TILE_HOVER)],
              foreground=[('disabled', MUTED)])
    style.configure('Accent.TButton', background=ACCENT, foreground=ACCENT_TEXT, font=f.bold,
                    bordercolor=ACCENT)
    style.map('Accent.TButton', background=[('disabled', BORDER), ('active', ACCENT_ACTIVE)],
              foreground=[('disabled', MUTED)])

    style.configure('Filter.Toolbutton', background=PANEL, foreground=TEXT, padding=(12, 5), borderwidth=1,
                    relief='solid')
    style.map('Filter.Toolbutton', background=[('selected', ACCENT), ('active', TILE_HOVER)],
              foreground=[('selected', ACCENT_TEXT)])

    # check boxes with a ✓ instead of the default X
    images = _checkbox_images(root)
    root._checkbox_images = images   # keep references (Tk does not)
    off, on, off_disabled, on_disabled = images
    try:
        style.element_create('Check.indicator', 'image', off,
                             ('disabled', 'selected', on_disabled), ('disabled', off_disabled),
                             ('selected', on), sticky='', padding=(0, 0, 8, 0))
    except tk.TclError:
        pass  # already created for this Tk interpreter
    style.layout('TCheckbutton', [('Checkbutton.padding', {'sticky': 'nswe', 'children': [
        ('Check.indicator', {'side': 'left', 'sticky': ''}),
        ('Checkbutton.focus', {'side': 'left', 'sticky': 'w', 'children': [
            ('Checkbutton.label', {'sticky': 'nswe'})]})]})])
    style.configure('TCheckbutton', background=BG, foreground=TEXT, padding=2)
    style.map('TCheckbutton', background=[('active', BG)])
    style.configure('Panel.TCheckbutton', background=PANEL)
    style.map('Panel.TCheckbutton', background=[('active', PANEL)])

    style.configure('TEntry', fieldbackground=FIELD, foreground=TEXT, insertcolor=TEXT, padding=5)
    style.map('TEntry', bordercolor=[('focus', ACCENT)], lightcolor=[('focus', ACCENT)])
    style.configure('Invalid.TEntry', fieldbackground=ERROR_BG, foreground=TEXT, bordercolor=ERROR)
    style.configure('TCombobox', fieldbackground=FIELD, background=PANEL, foreground=TEXT, arrowcolor=TEXT,
                    padding=5)
    style.map('TCombobox', fieldbackground=[('readonly', FIELD)], foreground=[('readonly', TEXT)],
              selectbackground=[('readonly', FIELD)], selectforeground=[('readonly', TEXT)])
    style.configure('TNotebook', background=BG, borderwidth=0)
    style.configure('TNotebook.Tab', background=BG, foreground=MUTED, padding=(16, 7))
    style.map('TNotebook.Tab', background=[('selected', PANEL)], foreground=[('selected', ACCENT)])
    style.configure('Treeview', background=FIELD, fieldbackground=FIELD, foreground=TEXT, rowheight=28,
                    font=f.normal, borderwidth=0)
    style.configure('Treeview.Heading', background=BG, foreground=TEXT, font=f.bold, padding=(6, 4))
    style.map('Treeview', background=[('selected', INFO)], foreground=[('selected', '#ffffff')])
    style.configure('Vertical.TScrollbar', background=PANEL, troughcolor=BG, arrowcolor=MUTED)
    root.option_add('*TCombobox*Listbox.background', FIELD)
    root.option_add('*TCombobox*Listbox.foreground', TEXT)
    root.option_add('*TCombobox*Listbox.selectBackground', INFO)
    root.option_add('*TCombobox*Listbox.selectForeground', '#ffffff')
    root.option_add('*TCombobox*Listbox.font', f.normal)
    return f
