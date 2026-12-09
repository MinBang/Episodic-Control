"""Page 1: grid of Atari screenshots with the name below. Hover highlights a
game, click selects it."""
import queue
import threading
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from envs import catalog, paper_results
from trainer import presets

from . import keyfix, theme
from .search import KOREAN_NAMES, keysym_to_keys, looks_like_korean_mode, search
from .widgets import bind_wheel

IMG_W, IMG_H = 128, 168     # 160x210 screenshots scaled by 0.8
TILE_W = IMG_W + 16
TILE_H = IMG_H + 16 + 36 + 18   # image + padding + two lines of name + reported score
GAP = 12


class GameSelectPage(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.tr = app.tr
        self.fonts = app.fonts
        self.games = app.games
        self.visible = list(self.games)
        self.saved = {g.env_id for g in self.games if presets.exists(g.env_id)}
        self.filter_var = tk.StringVar(value=app.game_filter)
        self.photos = {}            # rom -> PhotoImage (None while missing)
        self.tiles = []             # per visible index: (x0, y0, rect_id, name_id)
        self.hover = None
        self.columns = 1
        self._thumb_queue = queue.Queue()

        # header
        header = ttk.Frame(self, padding=(20, 16, 20, 8))
        header.pack(fill='x')
        ttk.Label(header, text=self.tr('select_title'), style='Title.TLabel').pack(side='left')
        self.hint = ttk.Label(header, text=self.tr('select_hint'), style='Muted.TLabel')
        self.hint.pack(side='left', padx=16, pady=(6, 0))
        self.search_var = tk.StringVar()
        self.search_var.trace_add('write', lambda *_: self._filter())
        self.entry = entry = ttk.Entry(header, textvariable=self.search_var, width=26)
        entry.pack(side='right')
        entry.bind('<Escape>', lambda e: self.search_var.set(''))
        ttk.Label(header, text=self.tr('search')).pack(side='right', padx=(0, 6))
        self.count = ttk.Label(header, style='Muted.TLabel')
        self.count.pack(side='right', padx=16, pady=(6, 0))
        # filter: all games / the five games of the MFEC paper / games with reported scores
        bar = ttk.Frame(self, padding=(20, 0, 20, 6))
        bar.pack(fill='x')
        counts = {'all': len(self.games),
                  'mfec': sum(1 for g in self.games if g.rom in paper_results.MFEC_PAPER_GAMES),
                  'reported': sum(1 for g in self.games if g.rom in paper_results.NEC_TABLE3)}
        for key in ('all', 'mfec', 'reported'):
            ttk.Radiobutton(bar, text='%s (%d)' % (self.tr('filter_' + key), counts[key]), value=key,
                            variable=self.filter_var, style='Filter.Toolbutton',
                            command=self._filter).pack(side='left', padx=(0, 6))
        self.manage_btn = ttk.Button(bar, command=self._open_presets)
        self.manage_btn.pack(side='left', padx=(18, 0))
        self.search_hint = ttk.Label(bar, text=self.tr('search_hint'), style='Muted.TLabel', anchor='e')
        self.search_hint.pack(side='right')
        self._hint_reset = None

        # grid
        body = ttk.Frame(self)
        body.pack(fill='both', expand=True, padx=(12, 0))
        self.canvas = tk.Canvas(body, bg=theme.BG, highlightthickness=0, bd=0, yscrollincrement=24)
        sb = ttk.Scrollbar(body, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        bind_wheel(self.canvas, self.canvas)

        # status line: shows the hovered game
        self.status = ttk.Label(self, style='Muted.TLabel', padding=(20, 6))
        self.status.pack(fill='x')

        self.canvas.bind('<Configure>', self._on_resize)
        self.canvas.bind('<Motion>', self._on_motion)
        self.canvas.bind('<Leave>', lambda e: self._set_hover(None))
        self.canvas.bind('<Button-1>', self._on_click)

        for g in self.games:
            self.photos[g.rom] = self._load_photo(g.rom)
        self._start_thumbnail_thread()
        if self.filter_var.get() != 'all':
            self._filter()
        self._update_count()
        self.manage_btn.configure(text=self.tr('presets_manage', n=len(self.saved)))
        entry.focus_set()
        # typing anywhere on this page goes to the search box
        self._key_binding = app.root.bind('<Key>', self._on_key, add='+')

    def _open_presets(self):
        from .preset_manager import PresetManager
        PresetManager(self)

    def refresh_saved(self):
        """Re-read which games have saved settings (badges, button)."""
        if not self.winfo_exists():
            return
        self.saved = {g.env_id for g in self.games if presets.exists(g.env_id)}
        self.manage_btn.configure(text=self.tr('presets_manage', n=len(self.saved)))
        self._layout()

    def destroy(self):
        try:
            self.app.root.unbind('<Key>', self._key_binding)
        except tk.TclError:
            pass
        super().destroy()

    def _show_korean_mode_hint(self):
        self.search_hint.configure(text=self.tr('korean_mode_hint'), foreground=theme.ERROR)
        if self._hint_reset is not None:
            self.after_cancel(self._hint_reset)

        def reset():
            self._hint_reset = None
            if self.winfo_exists():
                self.search_hint.configure(text=self.tr('search_hint'), foreground=theme.MUTED)
        self._hint_reset = self.after(6000, reset)

    def _on_key(self, event):
        if not self.winfo_exists():
            return
        fixed = keyfix.translate(event)   # X server without keyboard map: keycode -> key
        if fixed is not None:
            kind, value = fixed
            if kind == 'char':
                self.search_var.set(self.search_var.get() + value)
            elif value == 'BackSpace':
                self.search_var.set(self.search_var.get()[:-1])
            elif value == 'Escape':
                self.search_var.set('')
            else:
                return None
            self.entry.focus_set()
            self.entry.icursor('end')
            return 'break'
        keys = keysym_to_keys(event.keysym, event.char)
        if keys:   # Korean mode: Tk got a Hangul key but no text
            self.search_var.set(self.search_var.get() + keys)
            self.entry.focus_set()
            self.entry.icursor('end')
            return 'break'
        if looks_like_korean_mode(event.keysym, event.char):
            self._show_korean_mode_hint()
            return 'break'
        if self.focus_get() is self.entry:
            return
        if event.keysym == 'Escape':
            self.search_var.set('')
        elif event.keysym == 'BackSpace':
            self.search_var.set(self.search_var.get()[:-1])
        elif event.char and event.char.isprintable():
            self.search_var.set(self.search_var.get() + event.char)
        else:
            return
        self.entry.focus_set()
        self.entry.icursor('end')

    # -------------------------------------------------------------- thumbnails
    def _load_photo(self, rom):
        path = catalog.thumbnail_path(rom)
        if not path.exists():
            return None
        try:
            img = Image.open(path).convert('RGB').resize((IMG_W, IMG_H), Image.LANCZOS)
        except OSError:
            return None
        return ImageTk.PhotoImage(img, master=self)

    def _start_thumbnail_thread(self):
        missing = [g for g in self.games if self.photos[g.rom] is None]
        if not missing:
            return

        def work():
            try:
                catalog.build_thumbnails(missing, progress=lambda d, t, rom: self._thumb_queue.put((d, t, rom)))
            except Exception as e:  # GUI still works with placeholders
                self._thumb_queue.put((0, 0, 'error: %s' % e))
        threading.Thread(target=work, daemon=True).start()
        self.after(300, self._poll_thumbnails)

    def _poll_thumbnails(self):
        changed = False
        last = None
        while True:
            try:
                done, total, rom = self._thumb_queue.get_nowait()
            except queue.Empty:
                break
            last = (done, total)
            if rom and rom in self.photos:
                self.photos[rom] = self._load_photo(rom)
                changed = True
        if changed:
            self._layout()
        if last and last[1]:
            if last[0] < last[1]:
                self.hint.configure(text=self.tr('thumbs_progress', done=last[0], total=last[1]))
            else:
                self.hint.configure(text=self.tr('select_hint'))
                return
        if self.winfo_exists():
            self.after(300, self._poll_thumbnails)

    # ------------------------------------------------------------------ layout
    def _filter(self):
        mode = self.filter_var.get()
        self.app.game_filter = mode            # remembered while the program runs
        if mode == 'mfec':
            games = [g for g in self.games if g.rom in paper_results.MFEC_PAPER_GAMES]
        elif mode == 'reported':
            games = [g for g in self.games if g.rom in paper_results.NEC_TABLE3]
        else:
            games = self.games
        self.visible = search(games, self.search_var.get())
        self.canvas.yview_moveto(0)
        self._update_count()
        self._layout()

    def _update_count(self):
        self.count.configure(text=self.tr('games_count', n=len(self.visible)))

    def _on_resize(self, event):
        columns = max(1, (event.width - GAP) // (TILE_W + GAP))
        if columns != self.columns or not self.tiles:
            self.columns = columns
            self._layout()

    def _origin(self):
        width = self.canvas.winfo_width()
        used = self.columns * TILE_W + (self.columns - 1) * GAP
        return max(GAP, (width - used) // 2), GAP

    def _layout(self):
        c = self.canvas
        c.delete('all')
        self.tiles = []
        self.hover = None
        x_start, y_start = self._origin()
        for i, g in enumerate(self.visible):
            row, col = divmod(i, self.columns)
            x0 = x_start + col * (TILE_W + GAP)
            y0 = y_start + row * (TILE_H + GAP)
            rect = c.create_rectangle(x0, y0, x0 + TILE_W, y0 + TILE_H, fill=theme.TILE,
                                      outline=theme.BORDER, width=1)
            ix, iy = x0 + (TILE_W - IMG_W) // 2, y0 + 8
            photo = self.photos.get(g.rom)
            if photo is not None:
                c.create_image(ix, iy, image=photo, anchor='nw')
            else:  # placeholder until the screenshot exists
                c.create_rectangle(ix, iy, ix + IMG_W, iy + IMG_H, fill=theme.BORDER, outline='')
                c.create_text(ix + IMG_W // 2, iy + IMG_H // 2, text='…', fill=theme.MUTED,
                              font=self.fonts.big)
            name = c.create_text(x0 + TILE_W // 2, iy + IMG_H + 8, text=g.title, anchor='n',
                                 fill=theme.TEXT, font=self.fonts.tile, width=TILE_W - 8,
                                 justify='center')
            score = paper_results.mfec_score(g.rom)
            if score is not None:      # MFEC at 10M frames (NEC paper, Table 3)
                c.create_text(x0 + TILE_W // 2, y0 + TILE_H - 7, anchor='s', fill=theme.MUTED,
                              font=self.fonts.small, text='MFEC %s' % '{:,.0f}'.format(score))
            if g.rom in paper_results.MFEC_PAPER_GAMES:
                self._badge(ix + 3, iy + 3, 'nw', self.tr('tile_paper'), theme.SOURCE_COLORS['paper'])
            if g.env_id in self.saved:
                self._badge(ix + IMG_W - 3, iy + 3, 'ne', self.tr('tile_saved'), theme.ACCENT)
            self.tiles.append((x0, y0, rect, name))
        if not self.visible:
            c.create_text(c.winfo_width() // 2, 80, text=self.tr('no_results', q=self.search_var.get()),
                          fill=theme.MUTED, font=self.fonts.bold, justify='center')
        rows = (len(self.visible) + self.columns - 1) // self.columns
        height = y_start + rows * (TILE_H + GAP)
        c.configure(scrollregion=(0, 0, c.winfo_width(), height))

    def _badge(self, x, y, anchor, text, color):
        c = self.canvas
        t = c.create_text(x + (4 if anchor == 'nw' else -4), y + 1, text=text, anchor=anchor, fill='#ffffff',
                          font=self.fonts.small)
        x1, y1, x2, y2 = c.bbox(t)
        c.tag_lower(c.create_rectangle(x1 - 4, y1 - 1, x2 + 4, y2 + 1, fill=color, outline=''), t)

    # ------------------------------------------------------------ interaction
    def _index_at(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for i, (x0, y0, _, _) in enumerate(self.tiles):
            if x0 <= x <= x0 + TILE_W and y0 <= y <= y0 + TILE_H:
                return i
        return None

    def _set_hover(self, index):
        if index == self.hover:
            return
        c = self.canvas
        if self.hover is not None and self.hover < len(self.tiles):
            _, _, rect, name = self.tiles[self.hover]
            c.itemconfigure(rect, outline=theme.BORDER, width=1, fill=theme.TILE)
            c.itemconfigure(name, fill=theme.TEXT)
        self.hover = index
        if index is None:
            c.configure(cursor='')
            self.status.configure(text='')
            return
        _, _, rect, name = self.tiles[index]
        c.itemconfigure(rect, outline=theme.HIGHLIGHT, width=3, fill=theme.TILE_HOVER)
        c.itemconfigure(name, fill=theme.HIGHLIGHT)
        c.configure(cursor='hand2')
        g = self.visible[index]
        korean = KOREAN_NAMES.get(g.rom, '').split()
        title = '%s (%s)' % (g.title, korean[0]) if korean and self.app.lang == 'ko' else g.title
        text = '%s   ·   ALE/%s-v5   ·   ROM %s' % (title, g.env_id, g.rom)
        score = paper_results.mfec_score(g.rom)
        if score is not None:
            text += '   ·   MFEC %s @10M frames (NEC Table 3)' % '{:,.1f}'.format(score)
        if g.env_id in self.saved:
            text += '   ·   ' + self.tr('tile_saved')
        self.status.configure(text=text)

    def _on_motion(self, event):
        self._set_hover(self._index_at(event))

    def _on_click(self, event):
        index = self._index_at(event)
        if index is not None:
            self.app.select_game(self.visible[index])
