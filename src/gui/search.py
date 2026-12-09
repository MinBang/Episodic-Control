"""Game search: English names, Korean names, and English typed while the
keyboard is in Korean (Hangul) mode, e.g. 'ㅔㅁㅊ' for 'pac'."""

# initial / medial / final jamo of a Hangul syllable -> keys on a 2-set (dubeolsik) keyboard
_INITIAL = 'r R s e E f a q Q t T d w W c z x v g'.split()
_MEDIAL = 'k o i O j p u P h hk ho hl y n nj np nl b m ml l'.split()
_FINAL = [''] + 'r R rt s sw sg e f fr fa fq ft fx fv fg a q qt t T d w c z x v g'.split()
# compatibility jamo (typed alone) U+3131..U+3163 -> keys
_JAMO = dict(zip(
    [chr(c) for c in range(0x3131, 0x3164)],
    ('r R rt s sw sg e E f fr fa fq ft fx fv fg a q Q qt t T d w W c z x v g '
     'k o i O j p u P h hk ho hl y n nj np nl b m ml l').split()))

# X keysym names of Hangul jamo (sent by some X servers in Korean mode) -> key
_HANGUL_KEYSYMS = {
    'Hangul_Kiyeog': 'r', 'Hangul_SsangKiyeog': 'R', 'Hangul_Nieun': 's', 'Hangul_Dikeud': 'e',
    'Hangul_SsangDikeud': 'E', 'Hangul_Rieul': 'f', 'Hangul_Mieum': 'a', 'Hangul_Pieub': 'q',
    'Hangul_SsangPieub': 'Q', 'Hangul_Sios': 't', 'Hangul_SsangSios': 'T', 'Hangul_Ieung': 'd',
    'Hangul_Jieuj': 'w', 'Hangul_SsangJieuj': 'W', 'Hangul_Cieuc': 'c', 'Hangul_Khieuq': 'z',
    'Hangul_Tieut': 'x', 'Hangul_Phieuf': 'v', 'Hangul_Hieuh': 'g',
    'Hangul_A': 'k', 'Hangul_AE': 'o', 'Hangul_YA': 'i', 'Hangul_YAE': 'O', 'Hangul_EO': 'j',
    'Hangul_E': 'p', 'Hangul_YEO': 'u', 'Hangul_YE': 'P', 'Hangul_O': 'h', 'Hangul_YO': 'y',
    'Hangul_U': 'n', 'Hangul_YU': 'b', 'Hangul_EU': 'm', 'Hangul_I': 'l',
}


def keysym_to_keys(keysym, char):
    """Latin keys for a key event that Tk could not turn into text because the
    keyboard is in Korean mode, or None. ('Hangul_E' -> 'p', 'U3154' -> 'p')"""
    if char:
        return None
    if keysym in _HANGUL_KEYSYMS:
        return _HANGUL_KEYSYMS[keysym].lower()
    if len(keysym) >= 5 and keysym[0] == 'U':
        try:
            ch = chr(int(keysym[1:], 16))
        except ValueError:
            return None
        if has_hangul(ch):
            return hangul_to_keys(ch).lower()
    return None


def looks_like_korean_mode(keysym, char):
    """A key that produced no text and is not a normal control key: typical
    for Korean IME input that the X server could not pass on ('??')."""
    return not char and (keysym == '??' or keysym.startswith('Hangul_') or
                         (len(keysym) >= 5 and keysym[0] == 'U'))


KOREAN_NAMES = {
    'adventure': '어드벤처', 'air_raid': '에어레이드', 'alien': '에일리언', 'amidar': '아미다',
    'assault': '어썰트', 'asterix': '아스테릭스', 'asteroids': '아스테로이드 운석', 'atlantis': '아틀란티스',
    'backgammon': '백개먼', 'bank_heist': '뱅크하이스트 은행강도', 'basic_math': '수학',
    'battle_zone': '배틀존 탱크', 'beam_rider': '빔라이더', 'berzerk': '버저크', 'blackjack': '블랙잭',
    'bowling': '볼링', 'boxing': '복싱 권투', 'breakout': '브레이크아웃 벽돌깨기', 'carnival': '카니발',
    'casino': '카지노', 'centipede': '센티피드 지네', 'chopper_command': '초퍼커맨드 헬기',
    'crazy_climber': '크레이지클라이머', 'defender': '디펜더', 'demon_attack': '데몬어택',
    'donkey_kong': '동키콩', 'double_dunk': '더블덩크 농구', 'enduro': '엔듀로 자동차 레이싱',
    'fishing_derby': '피싱더비 낚시', 'freeway': '프리웨이 닭', 'frogger': '프로거 개구리',
    'frostbite': '프로스트바이트', 'galaxian': '갤럭시안', 'gopher': '고퍼', 'gravitar': '그래비타',
    'hangman': '행맨', 'hero': '히어로', 'ice_hockey': '아이스하키', 'jamesbond': '제임스본드',
    'journey_escape': '저니이스케이프', 'kangaroo': '캥거루', 'king_kong': '킹콩', 'krull': '크롤',
    'kung_fu_master': '쿵푸마스터', 'mario_bros': '마리오브라더스 마리오', 'miniature_golf': '미니골프 골프',
    'montezuma_revenge': '몬테주마의복수 몬테수마', 'ms_pacman': '미스팩맨 팩맨', 'name_this_game': '네임디스게임',
    'othello': '오델로 오셀로', 'pacman': '팩맨', 'phoenix': '피닉스', 'pitfall': '핏폴', 'pitfall2': '핏폴2',
    'pong': '퐁 탁구', 'pooyan': '푸얀', 'private_eye': '프라이빗아이', 'qbert': '큐버트',
    'riverraid': '리버레이드', 'road_runner': '로드러너', 'robotank': '로보탱크', 'seaquest': '씨퀘스트 시퀘스트 잠수함',
    'skiing': '스키', 'solaris': '솔라리스', 'space_invaders': '스페이스인베이더 인베이더',
    'space_war': '스페이스워', 'star_gunner': '스타거너', 'superman': '슈퍼맨', 'surround': '서라운드',
    'tennis': '테니스', 'tetris': '테트리스', 'tic_tac_toe_3d': '틱택토', 'time_pilot': '타임파일럿',
    'tutankham': '투탕카멘', 'up_n_down': '업앤다운', 'venture': '벤처', 'video_checkers': '체커',
    'video_chess': '체스', 'video_pinball': '비디오핀볼 핀볼', 'wizard_of_wor': '위저드오브워',
    'yars_revenge': '야스리벤지', 'zaxxon': '잭슨',
}


def hangul_to_keys(text):
    """The keys that produce ``text`` on a 2-set Korean keyboard ('퍀' -> 'vjr')."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:          # composed syllable
            code -= 0xAC00
            out.append(_INITIAL[code // 588] + _MEDIAL[(code % 588) // 28] + _FINAL[code % 28])
        elif ch in _JAMO:
            out.append(_JAMO[ch])
        else:
            out.append(ch)
    return ''.join(out)


def has_hangul(text):
    return any(0xAC00 <= ord(c) <= 0xD7A3 or 0x3131 <= ord(c) <= 0x3163 for c in text)


def _norm(text):
    return ''.join(text.lower().split()).replace('_', '').replace('-', '').replace('.', '')


def _rank(query, game):
    """0 best ... 3 no match."""
    title = game.title.lower()
    flat = _norm(game.title)
    if flat.startswith(query) or _norm(game.env_id).startswith(query):
        return 0
    if any(word.startswith(query) for word in title.split()):
        return 1
    if query in flat or query in _norm(game.rom) or query in _norm(game.env_id):
        return 2
    return 3


def search(games, text):
    """Games matching ``text``, best matches first (all games for empty text)."""
    raw = text.strip()
    if not raw:
        return list(games)
    queries = [_norm(raw)]
    if has_hangul(raw):
        queries.append(_norm(hangul_to_keys(raw)).lower())   # typed in Korean mode
    hits = []
    for i, g in enumerate(games):
        rank = min(_rank(q, g) for q in queries if q)
        korean = _norm(KOREAN_NAMES.get(g.rom, ''))
        if rank == 3 and has_hangul(raw) and _norm(raw) in korean:
            rank = 1
        if rank < 3:
            hits.append((rank, i, g))
    return [g for _, _, g in sorted(hits)]
