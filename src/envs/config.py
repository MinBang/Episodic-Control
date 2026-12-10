from dataclasses import dataclass

from common.params import OPTION, ORIGINAL, PAPER, param


@dataclass
class AtariConfig:
    frame_skip: int = param(
        4, source=PAPER, minimum=1,
        name_ko='행동 반복 프레임 수', name_en='Frame skip',
        ko='한 행동을 반복하는 프레임 수 (논문: 행동 4번 반복, 초당 15번 결정)',
        en='frames each action is repeated (paper: 4, i.e. 15 decisions per second)')
    screen_size: int = param(
        84, source=PAPER, minimum=8,
        name_ko='관측 크기', name_en='Observation size',
        ko='관측을 줄이는 크기 (84x84 흑백). 마지막 두 프레임의 최댓값을 사용',
        en='observations are rescaled to N x N grayscale (max of the last two frames)')
    noop_max: int = param(
        30, source=PAPER, minimum=0,
        special={30: ('30 (논문)', '30 (paper)'), 0: ('사용 안 함', 'none')},
        name_ko='시작 NOOP 최대 수', name_en='Max start no-ops',
        ko='게임 시작 시 0~N 개의 무작위 NOOP 프레임 (논문: 30가지 시작 상태)',
        en='0..N random NOOP frames at game start (paper: one of thirty initial states)')
    terminal_on_life_loss: bool = param(
        True, source=ORIGINAL,
        name_ko='생명 잃으면 에피소드 끝', name_en='Life loss ends episode',
        ko='학습 중 생명을 잃으면 에피소드를 끝낸다 (게임은 이어서 진행). 논문에는 언급 없음',
        en='end the training episode when a life is lost (the game continues); not stated in the paper')
    restart_on_life_loss: bool = param(
        False, source=OPTION,
        name_ko='생명 잃으면 새 게임 (생명 1개)', name_en='Life loss restarts the game (one life)',
        ko='학습 중 생명을 잃으면 에피소드를 끝내고, 다음 에피소드는 생명이 모두 있는 새 게임으로 시작한다. '
           '생명 1개로 최대한 잘하도록 학습한다. 켜면 "생명 잃으면 에피소드 끝"과 상관없이 생명을 잃을 때 '
           '에피소드가 끝나고, 그 생명이 끝난 것을 게임 오버로 본다(학습 점수 = 생명 1개 점수, 게임 오버 보상도 '
           '이때 더함). 테스트는 늘 생명을 모두 쓰는 원래 게임으로 한다. 생명이 없는 게임(Pong 등)은 영향 없음',
        en='while training, a lost life ends the episode and the next episode starts a new game with all lives: '
           'the agent learns to do its best with one life. When on, a lost life always ends the episode '
           '(whatever "Life loss ends episode" says) and counts as the end of the game (training score = '
           'score of one life; the game over reward is added then). Tests always play the whole game. '
           'No effect in games without lives (Pong, ...)')
    actions: str = param(
        '', source=ORIGINAL, widget='actions',
        name_ko='사용할 행동', name_en='Actions',
        ko='사용할 행동 (쉼표로 구분, 예: NOOP,UP,RIGHT,LEFT,DOWN). 비우면 ALE 최소 행동 집합 전체(기존 코드·DQN 관례). '
           '행동을 줄이면 행동별 버퍼·kNN 조회가 줄어 빨라지지만 논문 설정과 달라진다',
        en='actions to use (comma separated, e.g. NOOP,UP,RIGHT,LEFT,DOWN); empty = the whole ALE minimal action set '
           '(original code, DQN). Fewer actions = fewer buffers and kNN lookups, but differs from the paper')
    repeat_action_probability: float = param(
        0.0, source=ORIGINAL, minimum=0.0, maximum=1.0,
        name_ko='행동 고착 확률', name_en='Sticky action probability',
        ko='sticky action 확률. gymnasium v5 기본값은 0.25 지만 기존 코드·논문 시기 설정은 0',
        en='sticky action probability; gymnasium v5 uses 0.25, the original code 0')
    crop_top: int = param(
        -1, source=OPTION, minimum=-1, maximum=150,
        special={-1: ('게임별 자동', 'per game (auto)'), 0: ('자르지 않음 (논문)', 'no cut (paper)')},
        name_ko='위쪽 자르기', name_en='Crop top',
        ko='화면 위에서 잘라낼 줄 수 (원본 210줄 기준, 84x84 로 줄이기 전). 게임별 자동: 점수판·생명 표시만 있는 띠를 '
           '자르고 연료·산소처럼 플레이에 필요한 표시는 남김(목록에 없는 게임은 자르지 않음) / 직접 입력: 1~150줄',
        en='rows cut from the top (of the original 210-row screen, before the 84x84 rescale). -1: per game '
           '(cuts bands that only hold the score / lives; keeps bands needed for playing such as fuel or oxygen; '
           'other games 0) / 0: no cut (paper)')
    crop_bottom: int = param(
        -1, source=OPTION, minimum=-1, maximum=150,
        special={-1: ('게임별 자동', 'per game (auto)'), 0: ('자르지 않음 (논문)', 'no cut (paper)')},
        name_ko='아래쪽 자르기', name_en='Crop bottom',
        ko='화면 아래에서 잘라낼 줄 수. 게임별 자동 / 자르지 않음(논문) / 직접 입력: 1~150줄',
        en='rows cut from the bottom. -1: per game / 0: no cut (paper)')
    max_episode_frames: int = param(
        108000, source=OPTION, minimum=0,
        special={108000: ('30분 (108,000 프레임)', '30 minutes (108,000 frames)'), 0: ('제한 없음', 'no limit')},
        name_ko='게임당 최대 프레임', name_en='Max frames per game',
        ko='한 게임의 최대 프레임 수 (108000 = 30분). 0 이면 제한 없음',
        en='max frames per game (108000 = 30 minutes); 0 = no limit')
