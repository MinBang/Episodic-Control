# Model-Free Episodic Control

An implementation of DeepMind's [Model-Free Episodic Control](http://arxiv.org/abs/1606.04460) (MFEC, Blundell et al., 2016)
and its successor [Neural Episodic Control](https://arxiv.org/abs/1703.01988) (NEC, Pritzel et al., 2017)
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
- installs PyTorch for NEC: the GPU build when an NVIDIA GPU is found (about 3 GB), otherwise the CPU build (about 0.2 GB)
- generates screenshots of the 104 Atari games for the GUI (`src/.cache/thumbnails`)

Options: `--no-sudo` (without sudo: uses uv's Python, and the GUI may fall back to English), `--recreate`, `--test`, `--venv DIR`,
`--torch-cpu` (CPU build of PyTorch even with a GPU), `--no-torch` (no PyTorch: MFEC only).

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
- **Parameters**: algorithm / environment / reward / training / display tabs. Each value is shown as "readable name (variable name)",
  e.g. "이웃 수 k (knn)", with a short description and a badge showing where its default comes from (**paper** /
  **original code** / **reimplementation** / **option**). Number boxes only take numbers; values with a meaning of
  their own are chosen by name from a drop-down ("per game (auto)", "no cut", "no test", "only at the end", ... or
  "enter a number"), and the display settings offer fixed choices.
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
  - **Environment → score board crop** (`crop_top`, `crop_bottom`, rows of the 210-row screen): drop-down "per game
    (auto)" (default, -1 on the command line), "no cut (paper)" (0) or a number of rows. For 37 games whose top or bottom band only holds the score, lives or a clock, that band is cut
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
- **Training view**: the episode number and current game score above the game screen; on the right two tabs:
  **Progress** (live statistics, the episodic memory and the reward chart) and **Settings** (every setting of this
  run by section, values that differ from the defaults highlighted).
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

### Reward backtest (without the game)

```bash
./run.sh backtest --quick                     # main assumptions, ~20 s: paper defaults and recommended settings
./run.sh backtest --run runs/<run>            # also the settings of a run; all 11 assumption variants (a few minutes)
./run.sh backtest --setting "mine: reward_transform=power reward_power=0.9 discount=0.995 step_reward=2.8"
```

Scores reward settings (transform, step / life loss / game over reward, death penalty P / λ, MFEC discount) on
scripted choices of one-life Ms. Pac-Man ("life loss restarts the game"), without running the game. Each scenario
is a choice between two actions at one state, e.g. more pellets into a ghost vs escaping, a power pill detour for
ghosts vs a pellet path, a rich area that is a trap 200 steps ahead vs a safe one, dawdling vs scoring. An action
that survives goes on with a random rest of the life calibrated on a one-life run. The truth is "more points in the
life, then the longer life, then sooner"; the agent's view is the MFEC return of the first state (the same
arithmetic as `RewardShaper` and `MFECAgent.end_episode`, compared in the tests), averaged over k = 11 tries plus
estimation noise. The score is the probability of ranking the pair right (0.5 = coin flip), averaged over 9
scenario families, and also under other assumptions (sample, k, noise, length and richness of the rest of the
life). It also lists the best of a grid of 16,800 settings and how the score of each given setting changes with
the step reward. The max update, kNN generalisation, exploration and the screen embedding are not modelled: use it
to compare reward arithmetic, then check in the game. Code: `src/tools/reward_backtest.py`.

## VAE embedding (MFEC)

A random projection only makes the pixel distance cheaper to compute: two screens are neighbours when their pixels
are close. The MFEC paper also used the latent space of a VAE trained on frames of the game; set the state embedding
(`projection`) to **VAE** to use one:

```bash
./run.sh vae --game MsPacman --use-saved      # random play -> 50,000 frames -> VAE (CPU), models/vae/MsPacman.npz
./run.sh train --game MsPacman --projection VAE
```

- The VAE (encoder: the DQN convolutions; decoder mirrored) learns from frames of random play with the
  environment settings of training; `--use-saved` takes the game's saved settings, other environment options are
  given like for `train`. Options: `--frames`, `--epochs`, `--latent` (key size, default 64), `--threads` (CPU).
- MFEC uses the mean μ(x) of the encoder as the key. The encoder is fixed, so the same screen always gives the same
  key (exact matches and the max update work as before); the key size is the VAE's latent size.
- A new run finds `models/vae/<Game>.npz` (or the `vae_file` setting) and refuses a VAE trained on another game or on
  other screens (screen size, crop). The encoder weights go into the checkpoint, so continuing a run does not need
  the file. Training and the embedding run on the CPU (PyTorch; `torch.optim` is not used, as it opens a CUDA
  context even for CPU tensors).
- Random play mostly sees the first maze: a VAE does not know screens it never saw, and small sprites (Ms. Pac-Man,
  ghosts) weigh little in a pixel reconstruction loss. Compare it with the random projection in the game.

## NEC (Neural Episodic Control)

Choose **NEC** in the algorithm box of the parameter page (or `./run.sh train --game MsPacman --algo nec`).
Instead of MFEC's random projection, the convolutional network of DQN turns the last 4 frames into a key; each action
has a differentiable neural dictionary (DND) of (key, N-step Q value) pairs; Q(s, a) is the kernel-weighted mean of the
p = 50 nearest keys, k(h, hᵢ) = 1 / (‖h − hᵢ‖² + δ). At the end of an episode the N-step targets
(N = 100, γ = 0.99, bootstrapped with max Q of the state N steps later) are written to the DNDs (a stored key gets
Q ← Q + α(target − Q)) and to a replay buffer; every 4 steps (16 frames) a minibatch of 32 trains the network and the
neighbouring keys and values with RMSProp on the L2 loss. Code: `src/rl/nec/`.

Defaults and where they come from (badges on the parameter page):

| | values |
|---|---|
| **paper** (Pritzel et al. 2017) | p = 50, δ = 10⁻³, 5×10⁵ entries per action, γ = 0.99, N = 100, replay 10⁵, batch 32, one update per 16 frames, DQN network, 4 frames |
| **reimplementation** (tuned in the paper but not published; values of Agostinelli et al. 2019, arXiv:1911.09560, Table 5, Atari) | key size 128, α = 0.1, RMSProp lr 7.92×10⁻⁶ (decay 0.95, ε 0.01), training starts after 50,000 steps, ε 1 → 0.001 between steps 5,000 and 25,000 |

Notes:
- `device=auto` uses the GPU only if it has 2 GB free, otherwise the CPU (`cpu_threads` threads). The network is small,
  so the CPU works; the kNN searches run on the CPU either way.
- Memory at full size: keys 5×10⁵ × 128 floats per action (256 MB) plus their RMSProp state and the HNSW graph, so
  about 1 GB per action, and 0.7 GB for the replay frames. Lower `dnd_size` on small machines.
- Writes happen at the end of an episode (the paper allows batching them), so in games without lives (e.g. Pong) the
  first update comes after the first game.
- The paper does not clip rewards for NEC (and MFEC): set `reward_transform` to `raw` (the "Recommended" button does).
- The HNSW graph keeps a key where it was written; the tiny gradient steps (lr ~10⁻⁵) are not re-inserted, while the
  weights always use the current keys.

## Recommended settings

Saved for every game (`./run.sh presets --recommended-all`, or "Recommended for all games" in the GUI's saved-settings
window; "Recommended" on the parameter page fills them in; "Paper defaults" goes back to the paper values).

| Setting | Paper default | Recommended | Why |
|---|---|---|---|
| ε | 0.005 fixed | 1.0 → 0.005 over 10,000 steps | measured: slow decay (100,000 steps) scored far lower |
| discount γ (MFEC) | 1.0 | **0.99** | reasoning, not measured: a reward soon is worth more than later (100 steps later: 37%), so the agent goes for nearby rewards instead of idling; rewards are never negative, so dying never pays. 0.98 is stronger but weakens longer plans (power pellet → ghosts) |
| `reward_transform` | clip [-1, 1] | **log** | big rewards (ghosts 1,600) do not drown out pellets (10). Measured with γ = 1 (15 epochs): clip 1,123, raw 1,319, log 1,151; log was chosen for γ 0.99 + death penalty, not measured |
| `death_penalty` P / decay λ | 0 / 0.95 | **10 / 0.94** | on the log scale a pellet is ~2.4, so P = 10 is ~4 pellets just before a death (λ 0.94: half after 11 steps). P = 100 would outweigh every nearby reward and make the agent overly cautious. Measured with clip and γ = 1: P = 10 lowered the score (966), so check it |
| `step_reward` | 0 | 0 | with episodes that end at a death, a negative step reward makes dying sooner pay off; for urgency use γ < 1 |
| `life_loss_reward` | 0 | 0 | with γ = 1 it changes no decision (measured) |
| life loss ends the episode | on | on | off: rewards after the respawn still count, so a death costs only P; and MFEC writes its memory once per game instead of once per life |
| life loss restarts the game (one life) | off | off | option, not measured: every training episode is one life from a new game, so the agent learns to do its best with one life and replays the start states often (a cleaner search in a deterministic game); it sees fewer late-game states. Training scores are then scores of one life (the GUI badge says so); tests always play the whole game |
| sticky actions | 0 | 0 | with 0.25 the max update kept a better stored value for 86% (instead of 63.5%) of revisits |
| `epochs` | 5000 | 250 | = 10M frames, the point of the reported scores |

The measurements are small experiments on one game and the rest is reasoning: treat the values as a starting point, not as tuned values for every game. NEC keeps its own paper discount (0.99).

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
│   ├── episodic/      MFEC: config, embedding (random projection), vae (VAE embedding), qec_table, agent
│   └── nec/           NEC: config, dnd (memory), network (PyTorch), replay, agent
├── envs/              Atari (gymnasium ALE/*-v5) + preprocessing, game list/screenshots
├── trainer/           training loop, logging/checkpoints, CLI
├── gui/               Tkinter GUI
├── tools/             reward backtest (scores reward settings without the game)
└── tests/             pytest (cd src && ../.venv/bin/python -m pytest)
```

Dependencies flow only `gui → trainer → rl, envs` (and `tools → trainer, rl, envs`). Requirements, design decisions, and how to add a new algorithm are in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

## Comparison with the paper

| Item | Paper | This implementation |
|---|---|---|
| Update | not in table: store R_t; in table: max(Q, R_t), applied backward at episode end | same |
| Estimate | in table: stored value; otherwise mean of the k nearest neighbours (k=11) | same |
| Buffers | one per action, 1M entries, least recently used entry replaced | same |
| Embedding | 64-dim random projection, 84x84 grayscale (also a VAE) | same; VAE option trained on random play (`./run.sh vae`) |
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
