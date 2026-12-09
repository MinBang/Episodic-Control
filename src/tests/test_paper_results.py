from envs import list_games, paper_results as pr


def test_table3_has_57_games_that_exist_in_ale():
    roms = {g.rom for g in list_games()}
    assert len(pr.NEC_TABLE3) == 57 and set(pr.NEC_TABLE3) <= roms
    assert set(pr.MFEC_PAPER_GAMES) <= set(pr.NEC_TABLE3)


def test_values_checked_against_the_pdf():
    # NEC paper, Table 3 "Scores at 10 Million Frames", MFEC column
    assert {rom: pr.mfec_score(rom) for rom in pr.MFEC_PAPER_GAMES} == {
        'ms_pacman': 3802.7, 'qbert': 12500.4, 'riverraid': 4195.0, 'frostbite': 925.1, 'space_invaders': 2027.8}
    assert pr.reported('ms_pacman')['scores']['NEC'] == 4142.8
    assert pr.reported('pong')['scores']['MFEC'] == -20.0 and not pr.reported('pong')['in_mfec_paper']
    assert pr.reported('adventure') is None


def test_epochs():
    assert pr.epochs_for_frames(pr.TABLE3_FRAMES, 10000, 4) == 250
    assert pr.epochs_for_frames(pr.TABLE3_FRAMES, 5000, 4) == 500
