from dataclasses import dataclass

from common.params import OPTION, ORIGINAL, PAPER, param


@dataclass
class AtariConfig:
    frame_skip: int = param(
        4, source=PAPER, minimum=1,
        ko='한 행동을 반복하는 프레임 수 (논문: 행동 4번 반복, 초당 15번 결정)',
        en='frames each action is repeated (paper: 4, i.e. 15 decisions per second)')
    screen_size: int = param(
        84, source=PAPER, minimum=8,
        ko='관측을 줄이는 크기 (84x84 흑백). 마지막 두 프레임의 최댓값을 사용',
        en='observations are rescaled to N x N grayscale (max of the last two frames)')
    noop_max: int = param(
        30, source=PAPER, minimum=0,
        ko='게임 시작 시 0~N 개의 무작위 NOOP 프레임 (논문: 30가지 시작 상태)',
        en='0..N random NOOP frames at game start (paper: one of thirty initial states)')
    terminal_on_life_loss: bool = param(
        True, source=ORIGINAL,
        ko='학습 중 생명을 잃으면 에피소드를 끝낸다 (게임은 이어서 진행). 논문에는 언급 없음',
        en='end the training episode when a life is lost (the game continues); not stated in the paper')
    actions: str = param(
        '', source=ORIGINAL, widget='actions',
        ko='사용할 행동 (쉼표로 구분, 예: NOOP,UP,RIGHT,LEFT,DOWN). 비우면 ALE 최소 행동 집합 전체(기존 코드·DQN 관례). '
           '행동을 줄이면 행동별 버퍼·kNN 조회가 줄어 빨라지지만 논문 설정과 달라진다',
        en='actions to use (comma separated, e.g. NOOP,UP,RIGHT,LEFT,DOWN); empty = the whole ALE minimal action set '
           '(original code, DQN). Fewer actions = fewer buffers and kNN lookups, but differs from the paper')
    repeat_action_probability: float = param(
        0.0, source=ORIGINAL, minimum=0.0, maximum=1.0,
        ko='sticky action 확률. gymnasium v5 기본값은 0.25 지만 기존 코드·논문 시기 설정은 0',
        en='sticky action probability; gymnasium v5 uses 0.25, the original code 0')
    crop_top: int = param(
        -1, source=OPTION, minimum=-1, maximum=150,
        ko='화면 위에서 잘라낼 줄 수 (원본 210줄 기준, 84x84 로 줄이기 전). -1: 게임별 자동(점수판·생명 표시만 있는 띠를 '
           '자름, 연료·산소처럼 플레이에 필요한 표시는 남김, 목록에 없는 게임은 0) / 0: 자르지 않음(논문)',
        en='rows cut from the top (of the original 210-row screen, before the 84x84 rescale). -1: per game '
           '(cuts bands that only hold the score / lives; keeps bands needed for playing such as fuel or oxygen; '
           'other games 0) / 0: no cut (paper)')
    crop_bottom: int = param(
        -1, source=OPTION, minimum=-1, maximum=150,
        ko='화면 아래에서 잘라낼 줄 수. -1: 게임별 자동 / 0: 자르지 않음(논문)',
        en='rows cut from the bottom. -1: per game / 0: no cut (paper)')
    max_episode_frames: int = param(
        108000, source=OPTION, minimum=0,
        ko='한 게임의 최대 프레임 수 (108000 = 30분). 0 이면 제한 없음',
        en='max frames per game (108000 = 30 minutes); 0 = no limit')
