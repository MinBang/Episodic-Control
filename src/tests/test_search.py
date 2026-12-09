from envs import list_games
from gui.search import hangul_to_keys, search


def titles(text):
    return [g.title for g in search(list_games(), text)]


def test_hangul_mode_typing_is_converted_to_keys():
    assert hangul_to_keys('ㅔㅁㅊ') == 'pac'        # 'pac' typed in Korean mode
    assert hangul_to_keys('ㅔㅐㅜㅎ') == 'pong'
    assert hangul_to_keys('퍽') == 'vjr' and hangul_to_keys('퍀') == 'voz'
    assert hangul_to_keys('ㅠㄱㄷ마ㅐㅕㅅ') == 'breakout'


def test_english_search_ranks_prefix_matches_first():
    result = titles('pac')
    assert result[:2] == ['Ms Pacman', 'Pacman'] or result[:2] == ['Pacman', 'Ms Pacman']
    assert 'Space Invaders' in result                      # substring match comes later
    assert result.index('Space Invaders') > result.index('Pacman')
    assert titles('PONG') == ['Pong']
    assert titles('') == [g.title for g in list_games()]
    assert titles('zzzz') == []


def test_korean_mode_and_korean_names():
    assert titles('ㅔㅐㅜㅎ') == ['Pong']
    assert 'Pacman' in titles('ㅔㅁㅊ')
    assert set(titles('팩맨')) == {'Pacman', 'Ms Pacman'}
    assert titles('벽돌깨기') == ['Breakout']


def test_hangul_keysyms_from_the_x_server():
    from gui.search import keysym_to_keys, looks_like_korean_mode
    assert keysym_to_keys('Hangul_E', '') == 'p'
    assert keysym_to_keys('U3154', '') == 'p'          # ㅔ as a Unicode keysym
    assert keysym_to_keys('p', 'p') is None            # normal key: Tk inserts it
    assert keysym_to_keys('Shift_L', '') is None
    assert looks_like_korean_mode('??', '')
    assert not looks_like_korean_mode('Shift_L', '') and not looks_like_korean_mode('a', 'a')
