# Model-Free Episodic Control

An implementation of DeepMind's [Model-Free Episodic Control](http://arxiv.org/abs/1606.04460) (Blundell et al., 2016)
for Atari games, based on the latest gymnasium and ale-py releases.
Originally a modification of [ShibiHe/Model-Free-Episodic-Control](https://github.com/ShibiHe/Model-Free-Episodic-Control);
the code is now reorganised into an environment-independent algorithm (`src/rl`), environments (`src/envs`), a training loop (`src/trainer`) and a GUI (`src/gui`).

| Choose a game | Parameters (default = paper values) | Watch training |
|---|---|---|
| ![select](docs/images/select.png) | ![params](docs/images/params.png) | ![training](docs/images/training.png) |

## Installation (Ubuntu)

```bash
./install.sh
```

What it does:
- installs the system packages `python3-venv python3-tk fonts-nanum fontconfig xauth` (asks for the sudo password)
- creates the virtual environment `.venv` and installs `requirements.txt` (numpy, pillow, gymnasium, ale-py) and hnswlib (fast kNN, compiled)
- generates screenshots of the 104 Atari games for the GUI (`src/.cache/thumbnails`)

Options: `--no-sudo` (without sudo: uses uv's Python, and the GUI may fall back to English), `--recreate`, `--test`, `--venv DIR`.

## Running

### GUI (MobaXterm)
1. MobaXterm session settings → SSH → Advanced SSH settings → enable **X11-Forwarding**, then reconnect
2. Check that `echo $DISPLAY` prints something like `localhost:10.0`
3. Start the GUI:

```bash
./run.sh
```

- **Game selection**: game screenshots in a grid, with names underneath. Hovering highlights a game, clicking selects it.
  Filters: **All (104)** / **MFEC paper games (5)**: Ms. Pac-Man, Q*bert, River Raid, Frostbite, Space Invaders /
  **Games with scores (57)**. Tiles show the reported MFEC score, a "paper" badge and a "saved" badge (game has saved settings).
  Search: type anywhere on the page. English name parts (`pac`, `pong`) or Korean names (`팩맨`, `벽돌깨기`); Esc clears.
  Some X servers (MobaXterm's Moba/X in our setup) refuse to send Tk the keyboard map, so Tk only sees key codes (`??`).
  The GUI then translates key codes itself with the US PC layout (`src/gui/keyfix.py`), so typing in the search box and the parameter fields still works.
- **Parameters**: algorithm / environment / reward / training / display tabs. Each value has a short description and a badge showing where its default comes from (**paper** / **original code** / **option**).
  On/off values are check boxes (✓ = on, with "켜짐/꺼짐" next to them). "Paper defaults" resets every field to its default.
  - **Saved settings per game**: "Save for this game" stores the values that differ from the defaults in
    `src/.settings/games/<Game>.json`; the next time that game is opened, these values are used instead of the defaults
    (changed fields are marked with •). "Delete saved" removes them. Without the GUI: `./run.sh train --game MsPacman --use-saved`.
  - **Start from** (bottom bar): **New training (empty memory)** is the default every time the page opens, also after
    coming back from a training. Choosing a saved run there (or **Continue from this run** in the results tab) fills
    every tab with the settings that run was trained with; the button becomes **Continue ▶** and training goes on in the
    same run folder. A run can only be continued with its own settings: only `epochs` (to go further),
    `checkpoint_every` and `output_dir` may change. Any other difference is marked in red next to the field
    ("≠ trained with: …", the tab shows ⚠ and a count) and **Continue** opens a list of the differences with
    **Use the trained values** or **Train anew with these settings**. The same check runs without the GUI (`--resume`).
  - **Results tab**: earlier runs of the game with status, epochs, steps, best game score; check boxes to delete several.
    **Demo** plays the stored agent: no learning and no memory updates, ε = 0 by default (always the action with
    the highest value; ties are broken at random), one epoch at real speed with the screen on. The checkpoint is not changed;
    results go to `test_results.csv`. Continuing a run is different: it keeps exploring with its ε schedule and keeps
    updating the memory. Without the GUI:
    `./run.sh train --game MsPacman --resume runs/<run>/checkpoint_latest.pkl [--test-only [--test-epsilon 0]] [--test-steps N]`.
  - **Reported scores** (top right): MFEC / NEC / DQN / A3C scores at 10M frames and how many epochs that is with the current
    `steps_per_epoch` x `frame_skip` (default 250 epochs). The training view shows the MFEC number and the progress towards 10M frames.
  - **Environment → score board crop** (`crop_top`, `crop_bottom`, rows of the 210-row screen): -1 (default) = per game,
    0 = no cut (paper). For 37 games whose top or bottom band only holds the score, lives or a clock, that band is cut
    before the 84x84 rescale, so the same situation is not a different state just because the score differs. Bands that
    matter for playing (fuel, oxygen, power, radar, items) are never cut. The tab shows the screen with the cut rows in red;
    all choices: [docs/hud_crops.png](docs/hud_crops.png), table in `src/envs/hud.py`. Runs made before this option are
    continued without cropping.
  - **Environment → actions**: check boxes with the game's actions (ALE minimal action set, e.g. 9 for Ms. Pac-Man, 5 for Pac-Man),
    with "All" / "No diagonals". Fewer actions = fewer per-action buffers and kNN lookups (faster), but differs from the paper.
  - **Reward tab**: `agent reward = transform(game reward) + step_reward [+ life_loss_reward] [+ game_over_reward]`,
    transform = clip (default, [-1, 1]) / sign / raw / scale / power (sign(r)·|r|^p, `reward_power` p, default 0.75:
    big rewards are squeezed less than with log; p=1 is raw) / log; a live preview shows e.g. what +10 / +200 / +1600 points become.
    Only what the agent learns from changes; the score, the chart and the CSV files keep the game score.
    **Death penalty** (`death_penalty` P, `death_penalty_decay` λ): when the returns are computed, the state k steps before a
    lost life gets -P·λ^k, so only the moments before a death are lowered. A plain `life_loss_reward` does not help MFEC:
    with discount 1 it lowers every earlier state of the episode by the same amount, and we measured that it changes no
    decision at all (same states, same scores as without it).
- **Training view**: the episode number and current game score above the game screen; live statistics, the episodic memory and the reward chart on the right.
  - "Show screen" and "Real-time speed" can be toggled while training runs. The game screen shrinks to fit the window.
  - **Pause / Resume**, **Stop** (saves a checkpoint). After a stop: **Continue** (same agent, same run folder, next epoch),
    **Start over** (new agent, same parameters), **← Parameters**, **New experiment**.
  - **Episodic memory**: stored states / capacity, stored states per action, and for the last episode how many states were new,
    already stored (same screen + same action: only the value is updated to max(old, new return), no new entry) and replaced (buffer full);
    plus the repeat rate so far (the paper reports e.g. ~50% for Ms. Pac-Man).
- Light theme by default; `./run.sh gui --theme dark` for the dark one. `--geometry 1200x800` sets the window size.
- If the network is slow, lower `display_fps` on the parameters page, or turn the screen off (training speed is unaffected).

### Without the GUI

```bash
./run.sh train --game MsPacman                    # paper defaults
./run.sh train --game Pong --knn 50 --epochs 100  # change parameters
./run.sh train --help                             # all parameters, with descriptions and default sources
./run.sh games                                    # list of games
```

Ctrl+C stops after the current episode and saves a checkpoint. To continue (same folder, the run's own settings; only
`--epochs`, `--checkpoint-every` may be given): `--resume runs/<run>/checkpoint_latest.pkl`; add `--test-only` to only
test that agent.

### Results
Each run is saved under `runs/<Game>_<algo>_<time>/` (next to `install.sh`; runs of older versions in `src/runs/` are
still listed and can be continued or moved to `runs/`):
`config.json` (all parameters), `summary.json` (status, epochs, best scores), `episodes.csv` (per episode, incl. new / repeated / replaced memory entries), `results.csv` / `test_results.csv` (per epoch), `checkpoint_latest.pkl`.

## Recommended settings

Saved for every game (`./run.sh presets --recommended-all`, or "Recommended for all games" in the GUI's saved-settings
window; "Recommended" on the parameter page fills them in; "Paper defaults" goes back to the paper values).

| Setting | Paper default | Recommended | Evidence (Ms. Pac-Man, 15 epochs, 2 seeds, mean game score of epochs 11-15) |
|---|---|---|---|
| ε | 0.005 fixed | 1.0 → 0.005 over 10,000 steps | earlier runs: slow decay (100,000 steps) scored far lower |
| `reward_transform` | clip [-1, 1] | **raw** | clip 1,123 → raw **1,319**; the NEC paper's MFEC numbers are unclipped too |
| `death_penalty` (decay 0.95) | 0 | 0 (off) | P=10: 966, P=30: 778 (longer lives with P=10, but lower scores) |
| `life_loss_reward` | 0 | 0 | with discount 1 it changes no decision (same states and scores as 0) |
| sticky actions | 0 | 0 | with 0.25 the max update kept a better stored value for 86% (instead of 63.5%) of revisits |
| `epochs` | 5000 | 250 | = 10M frames, the point of the reported scores |

These are small experiments on one game; treat them as a starting point, not as tuned values for every game.

## Structure

```
install.sh             installs system packages, .venv and Python packages, and creates the game screenshots
run.sh                 runs the GUI or main.py commands with .venv
requirements.txt       Python packages
runs/                  results of the trainings (created on the first run, not in git)
src/
├── main.py
├── common/params.py   parameter metadata → GUI form and CLI arguments generated automatically
├── rl/                algorithms (no environment dependencies)
│   ├── base.py        Agent interface (act / observe / end_episode)
│   ├── registry.py    @register_algorithm
│   └── episodic/      MFEC: config, embedding, qec_table, agent
├── envs/              Atari (gymnasium ALE/*-v5) + preprocessing, game list/screenshots
├── trainer/           training loop, logging/checkpoints, CLI
├── gui/               Tkinter GUI
└── tests/             pytest (cd src && ../.venv/bin/python -m pytest)
```

Dependencies flow only `gui → trainer → rl, envs`. Requirements, design decisions, and how to add a new algorithm are in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

## Comparison with the paper

| Item | Paper | This implementation |
|---|---|---|
| Update | not in table: store R_t; in table: max(Q, R_t), applied backward at episode end | same |
| Estimate | in table: stored value; otherwise mean of the k nearest neighbours (k=11) | same |
| Buffers | one per action, 1M entries, least recently used entry replaced | same |
| Embedding | 64-dim random projection, 84x84 grayscale | same (VAE not implemented) |
| γ, frame skip, ε | 1, 4, 0.005 fixed | same (default values) |
| Reward clipping, life loss = episode end | not in the paper | original code values are the defaults; can be turned off |

Reported scores: the MFEC paper shows its Atari results only as learning curves (Figure 1, 5 seeds, 0-50M frames) and prints no
score table. Per-game numbers come from the follow-up NEC paper (Pritzel et al. 2017, arXiv:1703.01988), Appendix Table 3
"Scores at 10 Million Frames", whose MFEC runs used random projections, γ=1 and **no reward clipping**
(`reward_transform=raw` in the reward tab). The values are in `src/envs/paper_results.py` and were checked against the PDF.

Nearest neighbours (`knn_index` in the algorithm tab): `approx` (default) uses an HNSW graph (hnswlib) and stays fast
as the memory grows; it finds about 97-99% of the true 11 nearest states (`approx_ef` trades speed for accuracy).
`exact` compares with every stored state (numpy) and gives exactly the paper's estimate, but slows down with the memory.
Exact matches (a state that is already stored) are found with a hash table in both cases. Measured on real Ms. Pac-Man
states, per lookup: KD-tree (previous version) 17 ms at 100k states per action, exact 1.6 ms, approx 0.07-0.24 ms.

Implementation notes:
- **Ties between actions**: broken at random (otherwise action 0 is always chosen while all estimates are equal).
- **kNN**: no tree to rebuild; exact matches by hash, neighbours by the exact or the HNSW index (see above).
- **Exact-match test**: shares one tree query with the kNN lookup.
- **Checkpoints**: store only the filled entries.
