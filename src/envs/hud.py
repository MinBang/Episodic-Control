"""Score boards / lives counters to cut off before the observation is made.

Rows of the original 210 x 160 Atari screen: (rows removed at the top, rows
removed at the bottom). Only games whose top or bottom band holds nothing but
the score, the lives or similar counters are listed; bands that matter for
playing (fuel, oxygen, energy, time, items) are kept. Games that are not
listed are not cut. Chosen per row from the screens: each cut lies in the empty
band between the play area and the score (docs/hud_crops.png shows them).
Not cut on purpose, e.g.: Riverraid (fuel), Hero (power), Enduro (cars left),
ChopperCommand / Defender / Robotank (radar), MontezumaRevenge (items),
Asteroids / Solaris / SpaceInvaders / Zaxxon (no gap between score and play).
"""

HUD_CROP = {
    'Alien': (0, 37),
    'Amidar': (0, 40),
    'Assault': (12, 0),  # score only; the heat gauge at the bottom is kept
    'Atlantis': (0, 28),
    'BattleZone': (0, 32),
    'BeamRider': (42, 0),  # score, sector and enemies left; the lives next to the player are kept
    'Berzerk': (0, 29),
    'Bowling': (45, 0),
    'Boxing': (24, 0),
    'Breakout': (15, 0),
    'Centipede': (0, 25),
    'CrazyClimber': (40, 0),
    'DemonAttack': (18, 0),
    'DoubleDunk': (26, 0),
    'FishingDerby': (16, 0),
    'Freeway': (14, 0),
    'Frostbite': (20, 0),  # score only; the temperature / lives row below is kept
    'Gopher': (22, 0),
    'IceHockey': (24, 0),
    'Jamesbond': (24, 29),
    'Kangaroo': (0, 29),
    'KungFuMaster': (28, 0),  # score and clock; floor indicator and energy bars are kept
    'MsPacman': (0, 39),
    'Pacman': (0, 10),  # the score cut by the screen edge
    'Phoenix': (19, 0),
    'Pitfall': (30, 0),  # score, lives and the running clock
    'Pong': (22, 0),
    'PrivateEye': (27, 0),
    'Seaquest': (19, 0),  # score only; the oxygen bar at the bottom is kept
    'Skiing': (26, 0),  # gates left and the running clock
    'Surround': (24, 0),
    'Tennis': (14, 0),
    'TimePilot': (27, 0),
    'UpNDown': (14, 15),  # score and lives; the flags to collect are kept
    'Venture': (20, 0),
    'VideoPinball': (16, 0),
    'WizardOfWor': (14, 0),
}


def crop_rows(game_id, crop_top=-1, crop_bottom=-1):
    """Effective (top, bottom) rows to cut: -1 = this game's entry (or 0)."""
    auto_top, auto_bottom = HUD_CROP.get(game_id, (0, 0))
    return (auto_top if crop_top < 0 else crop_top,
            auto_bottom if crop_bottom < 0 else crop_bottom)
