from dataclasses import dataclass

from common.params import OPTION, ORIGINAL, param


@dataclass
class TrainerConfig:
    epochs: int = param(
        5000, source=ORIGINAL, minimum=1,
        ko='학습 epoch 수. epoch 마다 결과를 기록한다',
        en='number of training epochs (results are logged per epoch)')
    steps_per_epoch: int = param(
        10000, source=ORIGINAL, minimum=1,
        ko='epoch 당 학습 step(=행동 선택) 수. epoch 는 진행 중인 에피소드가 끝날 때 마감',
        en='training steps (agent decisions) per epoch; an epoch closes when the running episode ends')
    test_steps: int = param(
        0, source=ORIGINAL, minimum=0,
        ko='epoch 마다 실행할 테스트 step 수 (학습 안 함, eval_epsilon 사용). 0 이면 생략. 논문은 학습 중 점수를 보고',
        en='test steps after each epoch (no learning, eval_epsilon); 0 = none. The paper reports training scores')
    seed: int = param(
        123456, source=ORIGINAL, minimum=0,
        ko='난수 시드 (환경·에이전트). 논문은 시드 5개 평균',
        en='random seed (environment and agent); the paper averages 5 seeds')
    checkpoint_every: int = param(
        10, source=OPTION, minimum=0,
        ko='N epoch 마다 체크포인트 저장 (같은 파일에 덮어씀). 0 이면 끝날 때만 저장',
        en='save a checkpoint every N epochs (overwrites one file); 0 = only at the end')
    output_dir: str = param(
        'runs', source=OPTION, widget='dir',
        ko='결과 폴더 (src 기준 상대 경로 가능). 실행마다 하위 폴더가 생긴다',
        en='output folder (relative to src); each run gets its own sub-folder')
    resume: str = param(
        '', source=OPTION, widget='file',
        ko='이어서 학습할 체크포인트(.pkl). 같은 결과 폴더에 이어서 기록한다. 비우면 새로 시작. ε·k 등은 바꿔도 되지만 state_dim·buffer_size·projection 은 바꿀 수 없다',
        en='checkpoint (.pkl) to continue from, in the same run folder; empty = start fresh. '
           'The memory-related parameters (state_dim, buffer_size, projection) cannot change')
