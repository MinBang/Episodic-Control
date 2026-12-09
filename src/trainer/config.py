from dataclasses import dataclass

from common.params import OPTION, ORIGINAL, param


@dataclass
class TrainerConfig:
    epochs: int = param(
        5000, source=ORIGINAL, minimum=1, continue_ok=True,
        name_ko='학습 epoch 수', name_en='Epochs',
        ko='학습 epoch 수 (전체 목표). epoch 마다 결과를 기록한다. 이어서 학습할 때 늘릴 수 있다',
        en='number of training epochs (the total); results are logged per epoch. Can be raised when continuing')
    steps_per_epoch: int = param(
        10000, source=ORIGINAL, minimum=1,
        name_ko='epoch 당 step 수', name_en='Steps per epoch',
        ko='epoch 당 학습 step(=행동 선택) 수. epoch 는 진행 중인 에피소드가 끝날 때 마감',
        en='training steps (agent decisions) per epoch; an epoch closes when the running episode ends')
    test_steps: int = param(
        0, source=ORIGINAL, minimum=0,
        special={0: ('테스트 안 함', 'no test')},
        name_ko='epoch 당 테스트 step', name_en='Test steps per epoch',
        ko='epoch 마다 실행할 테스트 step 수 (학습 안 함, eval_epsilon 사용). 0 이면 생략. 논문은 학습 중 점수를 보고',
        en='test steps after each epoch (no learning, eval_epsilon); 0 = none. The paper reports training scores')
    seed: int = param(
        123456, source=ORIGINAL, minimum=0,
        name_ko='난수 시드', name_en='Random seed',
        ko='난수 시드 (환경·에이전트). 논문은 시드 5개 평균',
        en='random seed (environment and agent); the paper averages 5 seeds')
    checkpoint_every: int = param(
        10, source=OPTION, minimum=0, continue_ok=True,
        special={0: ('끝날 때만', 'only at the end')},
        name_ko='체크포인트 저장 주기', name_en='Checkpoint period',
        ko='N epoch 마다 체크포인트 저장 (같은 파일에 덮어씀). 0 이면 끝날 때만 저장',
        en='save a checkpoint every N epochs (overwrites one file); 0 = only at the end')
    output_dir: str = param(
        'runs', source=OPTION, widget='dir', continue_ok=True,
        name_ko='결과 폴더', name_en='Output folder',
        ko='결과 폴더 (상대 경로는 install.sh 가 있는 프로젝트 폴더 기준). 실행마다 하위 폴더가 생긴다. 이어서 학습하면 원래 폴더에 계속 기록',
        en='output folder (relative paths: the project folder with install.sh); each run gets its own sub-folder. A continued run keeps writing to its own folder')
    resume: str = param(
        '', source=OPTION, widget='file', per_run=True,
        name_ko='이어서 학습할 체크포인트', name_en='Checkpoint to continue',
        ko='이어서 학습할 체크포인트(.pkl). 같은 결과 폴더에 이어서 기록한다. 비우면 새로 시작. '
           '설정은 학습 때와 같아야 한다 (epochs·checkpoint_every·output_dir 만 바꿀 수 있음). '
           'GUI 에서는 "시작점" 드롭다운으로 고른다',
        en='checkpoint (.pkl) to continue from, in the same run folder; empty = start fresh. The settings must be '
           'the ones the run was trained with (only epochs, checkpoint_every and output_dir may change). '
           'In the GUI: the "Start from" drop-down')
