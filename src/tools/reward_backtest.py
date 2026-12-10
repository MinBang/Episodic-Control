"""Reward backtest: score reward settings on scripted Ms. Pac-Man choices, without the game.

    ./run.sh backtest                          all 11 assumption variants (a few minutes)
    ./run.sh backtest --quick                  main assumptions only (about 20 s)
    ./run.sh backtest --run runs/<run>         also score the settings of these runs
    ./run.sh backtest --setting "mine: reward_transform=power reward_power=0.9 discount=0.995 step_reward=2.8"

Without --run / --setting the paper defaults and the recommended settings are scored.

What is measured
----------------
One-life mode ("Life loss restarts the game"): every episode is one life. Each
scenario is a choice between two actions at one state. Each action is followed
by a scripted stretch of steps: what is eaten when, and whether and when
Ms. Pac-Man dies. An action that survives the stretch goes on with a random
rest of the life (pellets, now and then a power pill and ghosts, then death).
The rest of the life is calibrated on a MsPacman one-life run (on average 586
steps and 1,903 points per life, 3.25 points per step).

Truth (the goal of one-life training): more game points in the life; for equal
points the longer life; then the points that come sooner. Ghosts and pellets
count with their real points.

Agent: the MFEC return of the first state under the reward settings (the same
arithmetic as RewardShaper and MFECAgent.end_episode; the tests compare them),
averaged over k tries like the kNN mean, with estimation noise of sigma pellets.
A risky action dies in a random share of its tries.

Score: the probability that the returns rank the two actions like the truth
(0.5 = coin flip), averaged over the scenario families with equal weight. The
settings are also scored under other assumptions (sample, k, noise, length and
richness of the rest of the life) and the mean over them is reported.

Not modelled: MFEC's max update, kNN generalisation between different states,
exploration, the screen embedding. The families and their weights are a choice.
Use the result to compare reward arithmetic, then check in the game.
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from envs.reward import RewardConfig, RewardShaper

PELLET, PILL = 10, 50
GHOSTS = [200, 400, 800, 1600]


# ------------------------------------------------------------------ scenarios
class Outcome(object):
    """Scripted events (step, points) followed by death at step ``death``, or by
    survival to step ``window`` (then the random rest of the life)."""

    def __init__(self, events, death=None, window=None):
        merged = {}   # one game reward per step: points eaten in the same step add up
        for t, p in events:
            merged[int(t)] = merged.get(int(t), 0) + p
        self.t = np.array(sorted(merged), dtype=np.int64)
        self.p = np.array([merged[t] for t in sorted(merged)], dtype=np.float64)
        self.death = death
        self.window = window if death is None else None
        if death is not None and len(self.t):
            assert self.t.max() <= death

    @property
    def survives(self):
        return self.death is None


class Risky(object):
    """An action that dies (``die``) in a share ``q`` of its tries, otherwise gets ``live``."""

    def __init__(self, q, die, live):
        self.q, self.die, self.live = q, die, live


def _pellets(rng, t0, t1, lo, hi):
    """Pellets from t0 to t1, a random gap of lo..hi steps apart."""
    out, t = [], t0 + rng.randint(lo, hi + 1)
    while t < t1:
        out.append((t, PELLET))
        t += rng.randint(lo, hi + 1)
    return out


def _ghosts(rng, t0, n, gap_lo, gap_hi, start=0):
    """n ghosts eaten one after another after t0 (200, 400, ...); returns events and the last step."""
    out, t = [], t0
    for i in range(n):
        t += rng.randint(gap_lo, gap_hi + 1)
        out.append((t, GHOSTS[start + i]))
    return out, t


def live_longer(rng):
    d_a = rng.randint(5, 251)
    d_b = d_a + rng.randint(10, 401)
    common = _pellets(rng, 0, min(d_a, 25), 2, 4)
    extra = [(d_a + 1 + rng.randint(0, d_b - d_a - 1), PELLET) for _ in range(rng.randint(0, 3))]
    return Outcome(common, death=d_a), Outcome(common + extra, death=d_b)


def greedy_into_ghost(rng):
    n_a = rng.randint(1, 6)
    d_a = 2 * n_a + rng.randint(1, 16)
    n_b = rng.randint(0, n_a)
    return (Outcome([(2 * i + 1, PELLET) for i in range(n_a)], death=d_a),
            Outcome([(2 * i + 1, PELLET) for i in range(n_b)], window=30))


def ghost_hunt(rng):
    w = 100
    t_p = rng.randint(5, 36)
    a = _pellets(rng, 0, t_p, 5, 8) + [(t_p, PILL)]
    ghosts, last = _ghosts(rng, t_p, rng.choice(5, p=[0.2, 0.3, 0.25, 0.15, 0.1]), 6, 20)
    a += ghosts + _pellets(rng, max(last, t_p + 20), w, 3, 5)
    return Outcome(a, window=w), Outcome(_pellets(rng, 0, w, 2, 4), window=w)


def chase_too_long(rng):
    t_p = rng.randint(3, 16)
    first, t1 = _ghosts(rng, t_p, 1, 6, 15)
    common = [(t_p, PILL)] + first
    more, last = _ghosts(rng, t1, rng.randint(1, 4), 6, 15, start=1)
    d_a = last + rng.randint(3, 26)
    w = d_a + 10
    return Outcome(common + more, death=d_a), Outcome(common + _pellets(rng, t1, w, 4, 6), window=w)


def late_reward(rng):
    def soon():
        kind = rng.randint(3)
        if kind == 0:
            return [(1 + 2 * i, PELLET) for i in range(rng.randint(1, 7))]
        return [(rng.randint(1, 11), [100, 200][kind - 1])]

    def late(d):
        kind = rng.randint(3)
        if kind == 0:
            return [(d + 2 * i, PELLET) for i in range(rng.randint(3, 16))]
        if kind == 1:
            return [(d, int(rng.choice([100, 200, 500])))]
        ghosts, _ = _ghosts(rng, d, rng.randint(1, 3), 6, 12)
        return [(d, PILL)] + ghosts

    d = rng.randint(10, 251)
    w = d + 60
    return Outcome(soon(), window=w), Outcome(late(d), window=w)


def far_trap(rng):
    d_a = rng.randint(20, 301)
    return Outcome(_pellets(rng, 0, d_a, 2, 4), death=d_a), Outcome(_pellets(rng, 0, d_a, 4, 8), window=d_a)


def sooner(rng):
    n = rng.randint(3, 16)
    a = [(1 + 2 * i, PELLET) for i in range(n)]
    shift = rng.randint(5, 101)
    w = 2 * n + shift + 5
    return Outcome(a, window=w), Outcome([(t + shift, p) for t, p in a], window=w)


def risky_gain(rng):
    q = rng.uniform(0.02, 0.4)
    if rng.randint(2) == 0:
        gain = _pellets(rng, 0, rng.randint(10, 41), 2, 3) or [(2, PELLET)]
    else:
        t_p = rng.randint(3, 12)
        ghosts, _ = _ghosts(rng, t_p, rng.randint(1, 4), 6, 15)
        gain = [(t_p, PILL)] + ghosts
    end = max(t for t, _ in gain)
    w = end + 10
    d = rng.randint(2, end + 1)
    risky = Risky(q, Outcome([e for e in gain if e[0] < d], death=d), Outcome(gain, window=w))
    return risky, Outcome(_pellets(rng, 0, w, 6, 10), window=w)


def dawdle(rng):
    d_a = rng.randint(100, 501)
    d_b = int(d_a * rng.uniform(1.2, 3.0))
    return Outcome(_pellets(rng, 0, d_a, 2, 4), death=d_a), Outcome(_pellets(rng, 0, d_b, 10, 30), death=d_b)


# (key, description, generator, near ties in points are dropped)
FAMILIES = [
    ('F1', 'live longer: same points, one action dies later', live_longer, False),
    ('F2', 'more pellets into a ghost vs fewer pellets and escape', greedy_into_ghost, False),
    ('F3', 'detour to a power pill and hunt ghosts vs stay on a pellet path', ghost_hunt, True),
    ('F4', 'after the first ghost: keep chasing and get caught vs flee', chase_too_long, True),
    ('F5', 'small reward now vs a bigger (or not) reward 10-250 steps later', late_reward, True),
    ('F6', 'rich area that is a trap 20-300 steps ahead vs poorer safe area', far_trap, False),
    ('F7', 'the same pellets now vs after a useless detour', sooner, False),
    ('F8', 'extra points that kill in 2-40% of tries vs a safe path', risky_gain, True),
    ('F9', 'score briskly and die vs dawdle in cleared corridors and die later', dawdle, False),
]


# ------------------------------------------------------------- rest of the life
POOL = dict(life_lo=50, life_hi=900, gap_lo=3, gap_hi=7, pill_every=400)


def make_pool(rng, n, life_lo, life_hi, gap_lo, gap_hi, pill_every):
    """Random rests of the life: pellets, power pills (exponential gaps) with 0-3 ghosts, death at the end."""
    pool = []
    for _ in range(n):
        life = rng.randint(life_lo, life_hi + 1)
        events = _pellets(rng, 0, life, gap_lo, gap_hi)
        t = rng.exponential(pill_every)
        while t < life:
            events.append((int(t), PILL))
            ghosts, _ = _ghosts(rng, int(t), rng.choice(4, p=[0.3, 0.35, 0.25, 0.1]), 8, 25)
            events += [e for e in ghosts if e[0] < life]
            t += rng.exponential(pill_every)
        pool.append(Outcome(events, death=life))
    return pool


def _flatten(outcomes):
    idx = np.concatenate([np.full(len(o.t), i, dtype=np.int64) for i, o in enumerate(outcomes)])
    return idx, np.concatenate([o.t for o in outcomes]), np.concatenate([o.p for o in outcomes])


def _norm_cdf(x):
    """Standard normal CDF (Abramowitz & Stegun 7.1.26, error < 1.5e-7)."""
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return 0.5 * (1.0 + np.sign(x) * (1.0 - poly * np.exp(-z * z)))


def _transform_key(reward):
    return (reward.reward_transform, reward.reward_power, reward.reward_scale,
            reward.reward_clip_min, reward.reward_clip_max)


# ------------------------------------------------------------------ evaluation
class Bench(object):
    """Scenario pairs of one random sample and the terms of their returns.

    Return of an action, mean over its k tries (d = step of the death in a try):
        Q = sum_t gamma^t f(points_t) + step * sum_{t<=d} gamma^t
            + (life_loss + game_over) * gamma^d - P * lambda^d
    """

    def __init__(self, seed, n_per_family=400, k=11, pool=None):
        rng = np.random.RandomState(seed)
        self.k = k
        self.pool = make_pool(rng, 4000, **dict(POOL, **(pool or {})))
        self.pool_life = np.array([o.death for o in self.pool], dtype=float)
        self.rest_points = float(np.mean([o.p.sum() for o in self.pool]))
        self.rest_life = float(self.pool_life.mean())

        options, family, better = [], [], []
        for fi, (_, _, generate, points_decide) in enumerate(FAMILIES):
            made = 0
            while made < n_per_family:
                a, b = generate(rng)
                ta, tb = self.truth(a), self.truth(b)
                if ta == tb or (points_decide and abs(ta[0] - tb[0]) < 15):   # near ties tell nothing
                    continue
                options += [a, b]
                family.append(fi)
                better.append(0 if ta > tb else 1)
                made += 1
        self.options = options
        self.family = np.array(family)
        self.better = np.array(better)

        n = len(options)
        uniq, ids = [], {}
        self.sub = np.zeros((n, k), dtype=np.int64)
        for i, o in enumerate(options):
            for j in range(k):
                s = o if isinstance(o, Outcome) else (o.die if rng.rand() < o.q else o.live)
                if id(s) not in ids:
                    ids[id(s)] = len(uniq)
                    uniq.append(s)
                self.sub[i, j] = ids[id(s)]
        self.uniq = uniq
        u_surv = np.array([u.survives for u in uniq])
        u_window = np.array([u.window if u.survives else 0 for u in uniq], dtype=float)
        u_death = np.array([0 if u.survives else u.death for u in uniq], dtype=float)
        self.sub_surv = u_surv[self.sub]
        self.sub_window = u_window[self.sub]
        self.picks = rng.randint(len(self.pool), size=(n, k))
        self.death = np.where(self.sub_surv, self.sub_window + self.pool_life[self.picks], u_death[self.sub])

        self.flat = _flatten(uniq)
        self.pool_flat = _flatten(self.pool)
        self.values = np.unique(np.concatenate([self.flat[2], self.pool_flat[2], [PELLET]]))
        self._value_index = (np.searchsorted(self.values, self.flat[2]), np.searchsorted(self.values, self.pool_flat[2]))
        self._cache = {}

    def outcome(self, i, j):
        """The scripted outcome of try j of option i (with self.picks[i, j] as its rest of the life)."""
        return self.uniq[self.sub[i, j]]

    def truth(self, o):
        """(points, life, soonness) of an option; risky options use expected values."""
        if isinstance(o, Risky):
            d, a = self.truth(o.die), self.truth(o.live)
            return (o.q * d[0] + (1 - o.q) * a[0], o.q * d[1] + (1 - o.q) * a[1], 0.0)
        soon = -float((o.t * o.p).sum() / o.p.sum()) if o.p.sum() else 0.0
        if o.survives:
            return (o.p.sum() + self.rest_points, o.window + self.rest_life, soon)
        return (o.p.sum(), float(o.death), soon)

    def transformed(self, reward):
        """f(points) of every distinct game reward, computed by the project's RewardShaper."""
        key = ('f',) + _transform_key(reward)
        if key not in self._cache:
            shaper = RewardShaper(reward)
            self._cache[key] = np.array([shaper.transform(float(v)) for v in self.values])
        return self._cache[key]

    def pellet_value(self, reward):
        return float(self.transformed(reward)[np.searchsorted(self.values, PELLET)])

    def terms(self, reward, gamma):
        """(q0, steps, ends): Q = q0 + step * steps + (life_loss + game_over) * ends - P * decays(lambda)."""
        key = ('t', gamma) + _transform_key(reward)
        if key not in self._cache:
            fv = self.transformed(reward)
            idx, t, _ = self.flat
            pidx, pt, _ = self.pool_flat
            ws = np.bincount(idx, gamma ** t * fv[self._value_index[0]], minlength=len(self.uniq))[self.sub]
            cs = np.bincount(pidx, gamma ** pt * fv[self._value_index[1]], minlength=len(self.pool))
            rest = np.where(self.sub_surv, gamma ** self.sub_window * cs[self.picks], 0.0)
            q0 = (ws + rest).mean(axis=1)
            if gamma == 1.0:
                steps = (self.death + 1).mean(axis=1)
            else:
                steps = ((1.0 - gamma ** (self.death + 1)) / (1.0 - gamma)).mean(axis=1)
            ends = (gamma ** self.death).mean(axis=1)
            self._cache[key] = (q0, steps, ends)
        return self._cache[key]

    def decays(self, lam):
        key = ('d', lam)
        if key not in self._cache:
            self._cache[key] = (lam ** self.death).mean(axis=1)
        return self._cache[key]

    def returns(self, reward, gamma):
        """Return of every option (first state, mean over the k tries)."""
        q0, steps, ends = self.terms(reward, gamma)
        return (q0 + reward.step_reward * steps + (reward.life_loss_reward + reward.game_over_reward) * ends
                - reward.death_penalty * self.decays(reward.death_penalty_decay))

    def family_scores(self, q, sigma):
        """q: (..., options). Probability of the right order, per family: (..., families)."""
        a, b = q[..., 0::2], q[..., 1::2]
        diff = np.where(self.better == 0, a - b, b - a)
        prob = _norm_cdf(diff / (sigma * math.sqrt(2.0))) if sigma > 0 else (diff > 0) + 0.5 * (diff == 0)
        return np.stack([prob[..., self.family == fi].mean(axis=-1) for fi in range(len(FAMILIES))], axis=-1)


# ------------------------------------------------------------------ variants
VARIANTS = [
    dict(key='main', label='main assumptions (k=11, noise 0.5 pellet)'),
    dict(key='sample', label='other scenario sample', seeds=(11, 12, 13)),
    dict(key='k1', label='k=1 (one return per estimate)', k=1),
    dict(key='k3', label='k=3', k=3),
    dict(key='noise0.25', label='noise 0.25 pellet', sigma=0.25),
    dict(key='noise1', label='noise 1 pellet', sigma=1.0),
    dict(key='noise2', label='noise 2 pellets', sigma=2.0),
    dict(key='short', label='short rest of life (30-400 steps)', pool=dict(life_lo=30, life_hi=400)),
    dict(key='long', label='long rest of life (200-1500 steps)', pool=dict(life_lo=200, life_hi=1500)),
    dict(key='rich', label='more pellets (one every 2-5 steps)', pool=dict(gap_lo=2, gap_hi=5)),
    dict(key='sparse', label='fewer pellets (5-10 steps), rare power pills',
         pool=dict(gap_lo=5, gap_hi=10, pill_every=700)),
]


class Variant(object):
    def __init__(self, spec, n_per_family):
        self.key, self.label = spec['key'], spec['label']
        self.sigma = spec.get('sigma', 0.5)
        self.benches = [Bench(s, n_per_family, k=spec.get('k', 11), pool=spec.get('pool'))
                        for s in spec.get('seeds', (1, 2, 3))]

    def scores(self, reward, gamma):
        """Per-family scores of one setting, mean over the seeds."""
        out = []
        for b in self.benches:
            out.append(b.family_scores(b.returns(reward, gamma), self.sigma * abs(b.pellet_value(reward))))
        return np.mean(out, axis=0)


@dataclasses.dataclass
class Setting:
    name: str
    reward: RewardConfig
    discount: float
    note: str = ''

    def describe(self):
        r = self.reward
        tr = r.reward_transform + (' %g' % r.reward_power if r.reward_transform == 'power' else '')
        if r.reward_transform == 'scale':
            tr += ' x%g' % r.reward_scale
        if r.reward_transform == 'clip':
            tr += ' [%g, %g]' % (r.reward_clip_min, r.reward_clip_max)
        text = '%s, discount %g, step %g, P %g / decay %g' % (
            tr, self.discount, r.step_reward, r.death_penalty, r.death_penalty_decay)
        if r.life_loss_reward or r.game_over_reward:
            text += ', life loss %g, game over %g' % (r.life_loss_reward, r.game_over_reward)
        return text


# ------------------------------------------------------------------ grid
GRID_TRANSFORMS = [
    ('power 0.5', dict(reward_transform='power', reward_power=0.5)),
    ('power 0.6', dict(reward_transform='power', reward_power=0.6)),
    ('power 0.75', dict(reward_transform='power', reward_power=0.75)),
    ('power 0.9', dict(reward_transform='power', reward_power=0.9)),
    ('log', dict(reward_transform='log')),
    ('clip', dict(reward_transform='clip', reward_clip_min=-1.0, reward_clip_max=1.0)),
    ('raw', dict(reward_transform='raw')),
]
GRID_DISCOUNTS = [0.98, 0.99, 0.995, 0.998, 0.999, 1.0]
# step reward and death penalty for power 0.75 (a pellet is 5.62); other transforms
# get the same values counted in pellets
GRID_STEPS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]
GRID_PENALTIES = [0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0]
GRID_DECAYS = [0.9, 0.95, 0.97, 0.99, 0.995]
GRID_REFERENCE_PELLET = PELLET ** 0.75


def grid_scores(variant):
    """Per-family scores of every grid setting: (transform, discount, decay, step, P, family)."""
    out = np.zeros((len(GRID_TRANSFORMS), len(GRID_DISCOUNTS), len(GRID_DECAYS),
                    len(GRID_STEPS), len(GRID_PENALTIES), len(FAMILIES)))
    for ti, (_, fields) in enumerate(GRID_TRANSFORMS):
        base = RewardConfig(**fields)
        for b in variant.benches:
            v = b.pellet_value(base)
            steps = np.array(GRID_STEPS) * v / GRID_REFERENCE_PELLET
            pens = np.array(GRID_PENALTIES) * v / GRID_REFERENCE_PELLET
            sigma = variant.sigma * abs(v)
            for gi, g in enumerate(GRID_DISCOUNTS):
                q0, st, _ = b.terms(base, g)
                for li, lam in enumerate(GRID_DECAYS):
                    q = (q0[None, None, :] + steps[:, None, None] * st[None, None, :]
                         - pens[None, :, None] * b.decays(lam)[None, None, :])
                    out[ti, gi, li] += b.family_scores(q, sigma)
    return out / len(variant.benches)


def grid_setting(ti, gi, li, si, pi, pellet):
    name, fields = GRID_TRANSFORMS[ti]
    scale = pellet / GRID_REFERENCE_PELLET
    reward = RewardConfig(**dict(fields, step_reward=float('%.3g' % (GRID_STEPS[si] * scale)),
                                 death_penalty=float('%.3g' % (GRID_PENALTIES[pi] * scale)),
                                 death_penalty_decay=GRID_DECAYS[li]))
    return Setting(name, reward, GRID_DISCOUNTS[gi])


# ------------------------------------------------------------------ settings to score
def _mfec_default_discount():
    from rl.episodic.config import MFECConfig
    return MFECConfig().discount


def default_settings():
    from rl.episodic.config import MFECConfig
    from trainer.presets import recommended_values
    paper = Setting('paper defaults', RewardConfig(), _mfec_default_discount())
    rec = recommended_values(RewardConfig)
    recommended = Setting('recommended', dataclasses.replace(RewardConfig(), **rec),
                          recommended_values(MFECConfig).get('discount', paper.discount))
    return [paper, recommended]


def setting_from_run(path):
    path = Path(path)
    config_path = path / 'config.json' if path.is_dir() else path
    with open(config_path) as f:
        config = json.load(f)
    fields = {f.name for f in dataclasses.fields(RewardConfig)}
    reward = dataclasses.replace(RewardConfig(), **{k: v for k, v in config.get('reward_config', {}).items()
                                                    if k in fields})
    discount = float(config.get('algo_config', {}).get('discount', _mfec_default_discount()))
    notes = []
    if config.get('algorithm', 'mfec') != 'mfec':
        notes.append('%s run: scored with MFEC returns' % config.get('algorithm'))
    if not config.get('env_config', {}).get('restart_on_life_loss', False):
        notes.append('this run is not in one-life mode')
    name = config_path.parent.name if config_path.name == 'config.json' else config_path.stem
    return Setting(name, reward, discount, '; '.join(notes))


def parse_setting(spec):
    """'name: key=value ...' with RewardConfig fields and discount."""
    name, _, body = spec.partition(':') if ':' in spec.split('=')[0] else ('', '', spec)
    defaults = RewardConfig()
    values, discount = {}, _mfec_default_discount()
    for item in body.split():
        key, eq, value = item.partition('=')
        if not eq:
            raise ValueError('expected key=value, got %r' % item)
        if key == 'discount':
            discount = float(value)
        elif hasattr(defaults, key):
            values[key] = type(getattr(defaults, key))(value)
        else:
            raise ValueError('unknown field %r (RewardConfig fields or discount)' % key)
    reward = dataclasses.replace(defaults, **values)
    reward.check()
    return Setting(name.strip() or body.strip(), reward, discount)


# ------------------------------------------------------------------ report
def _families(per):
    return ' '.join('%.2f' % x for x in per)


def run(settings, variant_specs, n_per_family=400, top=10, log=None):
    log = log or sys.stderr
    variants = []
    for i, spec in enumerate(variant_specs):
        t0 = time.time()
        variants.append(Variant(spec, n_per_family))
        print('[%d/%d] %s: scenarios built (%.0f s)' % (i + 1, len(variant_specs), spec['label'], time.time() - t0),
              file=log)
    grids = []
    for i, v in enumerate(variants):
        t0 = time.time()
        grids.append(grid_scores(v))
        print('[%d/%d] %s: %d grid settings scored (%.0f s)' % (
            i + 1, len(variants), v.label, grids[-1][..., 0].size, time.time() - t0), file=log)
    grid = np.stack(grids)                    # (variant, transform, discount, decay, step, P, family)
    grid_mean = grid.mean(axis=-1)            # mean over families
    overall = grid_mean.mean(axis=0)          # mean over variants
    worst = grid_mean.min(axis=0)
    flat_sorted = np.sort(overall.ravel())[::-1]

    def rank(x):
        return int(np.searchsorted(-flat_sorted, -x, side='left')) + 1

    pellet = {ti: variants[0].benches[0].pellet_value(RewardConfig(**f)) for ti, (_, f) in enumerate(GRID_TRANSFORMS)}
    result = dict(variants=[v.label for v in variants], families=[(k, d) for k, d, _, _ in FAMILIES],
                  rest_of_life=dict(steps=variants[0].benches[0].rest_life,
                                    points=variants[0].benches[0].rest_points),
                  grid_size=int(overall.size), settings=[], top=[])

    for s in settings:
        per_variant = np.array([v.scores(s.reward, s.discount) for v in variants])   # (variant, family)
        means = per_variant.mean(axis=1)
        step_curve = []
        for step in sorted(set(GRID_STEPS + [s.reward.step_reward])):
            r = dataclasses.replace(s.reward, step_reward=step)
            step_curve.append((step, float(np.mean([v.scores(r, s.discount).mean() for v in variants]))))
        result['settings'].append(dict(
            name=s.name, describe=s.describe(), note=s.note, mean=float(means.mean()), worst=float(means.min()),
            rank=rank(means.mean()), per_family_main=[float(x) for x in per_variant[0]],
            per_variant=dict(zip([v.key for v in variants], [float(x) for x in means])), step_curve=step_curve))

    order = np.argsort(overall.ravel())[::-1]
    for flat_index in order[:top]:
        ti, gi, li, si, pi = np.unravel_index(flat_index, overall.shape)
        s = grid_setting(ti, gi, li, si, pi, pellet[ti])
        result['top'].append(dict(describe=s.describe(), mean=float(overall[ti, gi, li, si, pi]),
                                  worst=float(worst[ti, gi, li, si, pi]),
                                  per_family_main=[float(x) for x in grid[0, ti, gi, li, si, pi]]))

    def best_where(mask_fn):
        best, where = -1.0, None
        for idx in np.ndindex(overall.shape):
            if mask_fn(*idx) and overall[idx] > best:
                best, where = overall[idx], idx
        s = grid_setting(*where, pellet[where[0]])
        return dict(describe=s.describe(), mean=float(best), worst=float(worst[where]))

    result['best_per_transform'] = [dict(best_where(lambda t, *_r, ti=ti: t == ti), transform=name)
                                    for ti, (name, _) in enumerate(GRID_TRANSFORMS)]
    result['best_per_discount'] = [dict(best_where(lambda t, g, *_r, gi=gi: g == gi), discount=d)
                                   for gi, d in enumerate(GRID_DISCOUNTS)]
    return result


def print_report(result, out=None):
    out = out or sys.stdout
    w = lambda *a: print(*a, file=out)   # noqa: E731
    w('Reward backtest (one-life Ms. Pac-Man, no game). Score = probability that the returns rank two actions')
    n = len(result['variants'])
    w('like the truth (0.5 = coin flip), mean over %d scenario families; "mean" averages %d assumption variant%s.'
      % (len(result['families']), n, '' if n == 1 else 's'))
    w('Rest of the life in the main assumptions: %.0f steps, %.0f points on average.'
      % (result['rest_of_life']['steps'], result['rest_of_life']['points']))
    w('')
    for key, desc in result['families']:
        w('  %s  %s' % (key, desc))
    w('')
    w('Settings (rank among %d grid settings by mean):' % result['grid_size'])
    w('  %-28s %6s %6s %7s   %s' % ('', 'mean', 'worst', 'rank', 'F1..F9 (main assumptions)'))
    for s in result['settings']:
        w('  %-28s %6.3f %6.3f %7s   %s' % (s['name'][:28], s['mean'], s['worst'], '#%d' % s['rank'],
                                           _families(s['per_family_main'])))
        w('      %s%s' % (s['describe'], ('   (%s)' % s['note']) if s['note'] else ''))
        best_step, best = max(s['step_curve'], key=lambda x: x[1])
        w('      step reward, the rest unchanged: ' + '  '.join('%g: %.3f' % (st, sc) for st, sc in s['step_curve'])
          + '   -> best %g' % best_step)
    w('')
    w('Top %d of the grid (mean over variants):' % len(result['top']))
    for t in result['top']:
        w('  %6.3f (worst %.3f)  %s   %s' % (t['mean'], t['worst'], t['describe'], _families(t['per_family_main'])))
    w('')
    w('Best per transform:')
    for t in result['best_per_transform']:
        w('  %-11s %6.3f (worst %.3f)  %s' % (t['transform'], t['mean'], t['worst'], t['describe']))
    w('Best per discount:')
    for t in result['best_per_discount']:
        w('  %-11g %6.3f (worst %.3f)  %s' % (t['discount'], t['mean'], t['worst'], t['describe']))
    w('')
    w('Variants: ' + '; '.join(result['variants']))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='main.py backtest',
        description='Score reward settings on scripted one-life Ms. Pac-Man choices, without running the game '
                    '(see src/tools/reward_backtest.py for what is measured).')
    parser.add_argument('--quick', action='store_true', help='main assumptions only (no other variants)')
    parser.add_argument('--run', action='append', default=[], metavar='RUN',
                        help='score the settings of this run folder (or its config.json); repeatable')
    parser.add_argument('--setting', action='append', default=[], metavar='SPEC',
                        help='"name: key=value ..." with RewardConfig fields and discount; repeatable')
    parser.add_argument('--n', type=int, default=400, help='scenario pairs per family and seed (default %(default)s)')
    parser.add_argument('--top', type=int, default=10, help='grid settings to list (default %(default)s)')
    parser.add_argument('--json', metavar='FILE', help='also write the results to this JSON file')
    args = parser.parse_args(argv)
    try:
        settings = [setting_from_run(p) for p in args.run] + [parse_setting(s) for s in args.setting]
    except (OSError, ValueError, TypeError) as e:
        parser.error(str(e))
    if not settings:
        settings = default_settings()
    specs = VARIANTS[:1] if args.quick else VARIANTS
    result = run(settings, specs, n_per_family=args.n, top=args.top)
    print_report(result)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
