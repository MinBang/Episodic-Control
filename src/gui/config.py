from dataclasses import dataclass

from common.params import OPTION, param


@dataclass
class DisplayConfig:
    show_screen: bool = param(
        True, source=OPTION,
        ko='학습 중 게임 화면을 보여준다. 학습 화면에서도 언제든 켜고 끌 수 있다',
        en='show the game while training (can be toggled any time on the training page)')
    realtime: bool = param(
        False, source=OPTION,
        ko='게임을 실제 속도(초당 60프레임)로 진행한다. 끄면 최대 속도로 학습하고 화면은 일부 프레임만 보여준다',
        en='run at the real game speed (60 frames/s); off = train at full speed and show sampled frames')
    display_fps: int = param(
        30, source=OPTION, minimum=1, maximum=60,
        ko='화면 갱신 횟수(초당). MobaXterm 연결이 느리면 낮춘다',
        en='screen refreshes per second; lower it on a slow MobaXterm connection')
    scale: int = param(
        3, source=OPTION, minimum=1, maximum=5,
        ko='게임 화면 최대 확대 배율 (원본 160x210). 창이 작으면 잘리지 않게 자동으로 줄인다',
        en='max zoom of the game screen (original 160x210); shrinks automatically to fit the window')
