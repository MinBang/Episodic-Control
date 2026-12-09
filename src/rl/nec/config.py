"""NEC parameters. ``paper``: stated in Pritzel et al. 2017; ``reimplementation``:
the paper tuned these by a sweep but did not publish the values, so the values
of later reimplementations are used (Agostinelli et al. 2019, arXiv:1911.09560,
Table 5, Atari column; same in Sarrico et al. 2019, arXiv:1911.09615)."""
from dataclasses import dataclass

from common.params import OPTION, PAPER, REIMPL, param


@dataclass
class NECConfig:
    knn: int = param(
        50, source=PAPER, minimum=1,
        name_ko='이웃 수 p', name_en='Neighbours p',
        ko='조회할 때 쓰는 최근접 이웃 수 p (논문: p=50)',
        en='nearest neighbours p used by a lookup (paper: p=50)')
    kernel_delta: float = param(
        1e-3, source=PAPER, minimum=0.0,
        name_ko='커널 δ', name_en='Kernel δ',
        ko='커널 k(h,hᵢ) = 1 / (‖h−hᵢ‖² + δ) 의 δ. 가까울수록 큰 가중치 (논문 식 5)',
        en='δ of the kernel k(h,hᵢ) = 1 / (‖h−hᵢ‖² + δ): closer keys weigh more (paper Eq. 5)')
    dnd_size: int = param(
        500_000, source=PAPER, minimum=1,
        name_ko='행동별 메모리(DND) 크기', name_en='Memory (DND) per action',
        ko='행동마다 DND 에 저장하는 (키, 값) 최대 개수. 가득 차면 가장 오래 이웃으로 안 쓰인 항목을 덮어쓴다 (논문: 5×10⁵)',
        en='max (key, value) pairs per action; when full, the entry that was least recently a neighbour is '
           'overwritten (paper: 5×10⁵)')
    key_size: int = param(
        128, source=REIMPL, minimum=1,
        name_ko='키 차원', name_en='Key size',
        ko='CNN 이 만드는 키(임베딩) 차원. 논문은 튜닝했다고만 씀',
        en='dimension of the key (embedding) produced by the CNN; the paper tuned it without giving the value')
    discount: float = param(
        0.99, source=PAPER, minimum=0.0, maximum=1.0,
        name_ko='할인율 γ', name_en='Discount γ',
        ko='할인율 γ (논문: 0.99, MFEC 와 달리 1 이 아님)',
        en='discount γ (paper: 0.99, unlike MFEC\'s 1)')
    n_step: int = param(
        100, source=PAPER, minimum=1,
        name_ko='N-step 길이 N', name_en='N-step horizon',
        ko='N-step Q 목표값의 N: N 개 보상 합 + γᴺ·max Q(s_{t+N}) (논문 식 3, N=100)',
        en='N of the N-step Q target: N rewards plus γᴺ·max Q(s_{t+N}) (paper Eq. 3, N=100)')
    alpha: float = param(
        0.1, source=REIMPL, minimum=0.0, maximum=1.0,
        name_ko='메모리 갱신율 α', name_en='Memory update rate α',
        ko='이미 저장된 키에 다시 쓸 때의 갱신율 α: Q ← Q + α(목표 − Q) (논문 식 4, 값은 미공개)',
        en='rate α when an already stored key is written again: Q ← Q + α(target − Q) (paper Eq. 4, value not given)')
    learning_rate: float = param(
        7.92e-6, source=REIMPL, minimum=0.0,
        name_ko='학습률', name_en='Learning rate',
        ko='RMSProp 학습률 (CNN 가중치와 DND 의 키·값). 논문: α 보다 훨씬 작게',
        en='RMSProp learning rate (CNN weights and the DND keys and values); paper: much lower than α')
    rmsprop_decay: float = param(
        0.95, source=REIMPL, minimum=0.0, maximum=1.0,
        name_ko='RMSProp 감쇠', name_en='RMSProp decay',
        ko='RMSProp 의 제곱 기울기 이동평균 계수',
        en='RMSProp decay of the squared-gradient average')
    rmsprop_eps: float = param(
        0.01, source=REIMPL, minimum=0.0,
        name_ko='RMSProp ε', name_en='RMSProp ε',
        ko='RMSProp 의 ε (분모 안정화)',
        en='RMSProp ε (keeps the denominator away from 0)')
    replay_size: int = param(
        100_000, source=PAPER, minimum=1,
        name_ko='리플레이 크기', name_en='Replay size',
        ko='리플레이 버퍼에 두는 최근 상태 수 (논문: 10⁵, DQN 은 10⁶)',
        en='recent states kept in the replay buffer (paper: 10⁵; DQN: 10⁶)')
    batch_size: int = param(
        32, source=PAPER, minimum=1,
        name_ko='배치 크기', name_en='Batch size',
        ko='한 번 학습할 때 리플레이에서 뽑는 (상태, 행동, 목표값) 개수',
        en='(state, action, target) samples per training step')
    update_every: int = param(
        4, source=PAPER, minimum=1,
        name_ko='학습 주기', name_en='Update period',
        ko='학습 주기 (step). 논문: 16 프레임마다 1번 = frame_skip 4 에서 4 step',
        en='training period in steps; paper: once every 16 frames = 4 steps with frame_skip 4')
    learn_start: int = param(
        50_000, source=REIMPL, minimum=0,
        name_ko='학습 시작 step', name_en='Learning starts at',
        ko='이 step 수가 지나야 CNN 학습을 시작한다 (그 전에는 메모리만 채움)',
        en='steps before the CNN starts training (until then the memory only fills)')
    frame_history: int = param(
        4, source=PAPER, minimum=1,
        name_ko='쌓는 프레임 수', name_en='Stacked frames',
        ko='한 상태로 쌓는 최근 프레임 수 (논문: DQN 과 같은 전처리 = 4 프레임)',
        en='recent frames stacked into one state (paper: DQN preprocessing = 4 frames)')
    epsilon_start: float = param(
        1.0, source=REIMPL, minimum=0.0, maximum=1.0,
        name_ko='시작 ε', name_en='Initial ε',
        ko='ε-greedy 시작 ε',
        en='initial ε of ε-greedy')
    epsilon_end: float = param(
        0.001, source=REIMPL, minimum=0.0, maximum=1.0,
        name_ko='최종 ε', name_en='Final ε',
        ko='ε 감소가 끝났을 때의 ε (재현 연구: 원 논문처럼 0.001)',
        en='ε after the decay (reimplementations: 0.001 as in the original)')
    epsilon_decay_start: int = param(
        5_000, source=REIMPL, minimum=0,
        name_ko='ε 감소 시작 step', name_en='ε decay start',
        ko='ε 을 줄이기 시작하는 학습 step',
        en='training step at which ε starts to decay')
    epsilon_decay_steps: int = param(
        20_000, source=REIMPL, minimum=0,
        special={0: ('바로 최종 ε', 'jump to the final ε')},
        name_ko='ε 감소 step 수', name_en='ε decay steps',
        ko='ε 을 시작값에서 끝값까지 선형으로 줄이는 step 수 (5,000 → 25,000 step)',
        en='steps to decay ε linearly from start to end (step 5,000 → 25,000)')
    eval_epsilon: float = param(
        0.001, source=OPTION, minimum=0.0, maximum=1.0,
        name_ko='테스트 ε', name_en='Test ε',
        ko='테스트(평가) 구간에서 쓰는 ε',
        en='ε used in test phases')
    knn_index: str = param(
        'approx', source=OPTION, choices=['approx', 'exact'],
        name_ko='이웃 검색 방식', name_en='Neighbour search',
        ko='최근접 이웃 검색. approx: HNSW 근사 검색(hnswlib, 논문도 근사 검색인 kd-tree 사용) / exact: 전부와 비교(numpy, '
           '메모리가 커지면 느림). 학습으로 키가 아주 조금씩 바뀌는 것은 approx 검색 그래프에 다시 넣지 않고, 가중치 계산에는 '
           '항상 현재 키를 쓴다',
        en='nearest-neighbour search. approx: HNSW (hnswlib; the paper also uses an approximate search, kd-trees) / '
           'exact: compares with every key (numpy, slower as the memory grows). The small changes training makes to '
           'the keys are not re-inserted into the approx graph; the weights always use the current keys')
    approx_ef: int = param(
        100, source=OPTION, minimum=1,
        name_ko='근사 검색 폭', name_en='Approx search width',
        ko='approx 검색의 탐색 폭 ef (p 보다 작으면 p 를 씀)',
        en='search width ef of the approx index (at least p is used)')
    device: str = param(
        'auto', source=OPTION, choices=['auto', 'cpu', 'cuda'],
        name_ko='계산 장치', name_en='Device',
        ko='CNN 을 돌릴 장치. auto: GPU 여유 메모리가 2GB 이상이면 GPU, 아니면 CPU',
        en='device for the CNN. auto: the GPU if it has 2 GB free, otherwise the CPU')
    cpu_threads: int = param(
        4, source=OPTION, minimum=1,
        name_ko='CPU 스레드 수', name_en='CPU threads',
        ko='CPU 에서 학습할 때 PyTorch 가 쓰는 스레드 수',
        en='PyTorch threads when training on the CPU')
