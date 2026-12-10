from dataclasses import dataclass

from common.params import OPTION, PAPER, param


@dataclass
class MFECConfig:
    knn: int = param(
        11, source=PAPER, minimum=1,
        name_ko='이웃 수 k', name_en='Neighbours k',
        ko='처음 보는 상태의 Q 값을 추정할 때 평균 내는 최근접 이웃 수 k (논문 식 2)',
        en='number of nearest neighbours k averaged for unseen states (paper Eq. 2)')
    discount: float = param(
        1.0, source=PAPER, minimum=0.0, maximum=1.0,
        name_ko='할인율 γ', name_en='Discount γ',
        ko='할인율 γ. 에피소드 끝에서 거꾸로 R_t = r_t + γ·R_{t+1} 을 계산한다',
        en='discount γ of the return R_t = r_t + γ·R_{t+1}')
    buffer_size: int = param(
        1_000_000, source=PAPER, minimum=1,
        name_ko='행동별 메모리 크기', name_en='Memory per action',
        ko='행동마다 저장하는 (상태, 값) 최대 개수. 가득 차면 가장 오래 안 쓴 항목을 지운다',
        en='max (state, value) pairs per action; the least recently used entry is replaced when full')
    state_dim: int = param(
        64, source=PAPER, minimum=1,
        name_ko='임베딩 차원', name_en='Embedding size',
        ko='랜덤 프로젝션 φ(x)=Ax 의 차원 F (A 는 표준정규분포). VAE 임베딩은 VAE 의 잠재 차원을 쓴다',
        en='dimension F of the random projection φ(x)=Ax (A ~ standard Gaussian); the VAE embedding uses its latent size')
    knn_index: str = param(
        'approx', source=OPTION, choices=['approx', 'exact'],
        name_ko='이웃 검색 방식', name_en='Neighbour search',
        ko='k 최근접 이웃 검색 방식. approx: HNSW 근사 검색(hnswlib) - 메모리가 커져도 거의 일정하게 빠름, 진짜 최근접 11개 중 '
           '약 97~99%를 찾음 / exact: 저장된 상태 전부와 비교(numpy) - 정확하지만 메모리 크기에 비례해 느려짐. '
           '이미 저장된 상태(정확히 같은 화면)는 두 방식 모두 해시로 정확히 찾는다. 논문은 방식을 명시하지 않음',
        en='nearest-neighbour search. approx: HNSW (hnswlib), about constant time as the memory grows, finds ~97-99% '
           'of the true 11 nearest / exact: compares with every stored state (numpy), exact but slower as the memory '
           'grows. Stored states (exact matches) are found exactly by a hash table either way')
    approx_ef: int = param(
        100, source=OPTION, minimum=11,
        name_ko='근사 검색 폭', name_en='Approx search width',
        ko='approx 검색의 탐색 폭 ef. 클수록 정확하고 느리다 (50: 약 96%, 200: 약 99%)',
        en='search width ef of the approx index; higher = more exact and slower (50: ~96%, 200: ~99%)')
    projection: str = param(
        'random', source=PAPER, choices=['random', 'VAE'],
        name_ko='상태 임베딩', name_en='State embedding',
        ko='상태를 kNN 키로 바꾸는 방법. random: 랜덤 프로젝션 φ(x)=Ax (논문 기본값; 픽셀 거리를 적은 계산으로 근사) / '
           'VAE: 게임 화면으로 미리 학습한 VAE 인코더의 평균 μ(x) (논문이 함께 실험한 방식; 학습 뒤 고정이라 같은 화면은 '
           '늘 같은 키). VAE 는 먼저 ./run.sh vae --game <게임> 으로 학습해야 하고, 키 크기는 VAE 의 잠재 차원을 따른다 '
           '(임베딩 차원 설정은 쓰지 않음)',
        en='how a state becomes its kNN key. random: random projection φ(x)=Ax (paper default; a cheap approximation '
           'of the pixel distance) / VAE: mean μ(x) of a VAE encoder trained on frames of the game (the paper\'s other '
           'embedding; fixed after training, so the same screen always gives the same key). Train the VAE first with '
           './run.sh vae --game <game>; the key size is then its latent size (the embedding size is not used)')
    vae_file: str = param(
        '', source=OPTION, widget='file', continue_ok=True,
        name_ko='VAE 파일', name_en='VAE file',
        ko='상태 임베딩이 VAE 일 때 쓸 파일 (.npz). 비우면 models/vae/<게임>.npz (./run.sh vae 가 저장하는 곳). '
           '인코더 가중치는 체크포인트에 함께 저장되므로 이어하기에는 이 파일이 필요 없다',
        en='file (.npz) for the VAE embedding; empty = models/vae/<game>.npz (where ./run.sh vae saves it). The '
           'encoder weights are stored in the checkpoint, so continuing a run does not need this file')
    epsilon_start: float = param(
        0.005, source=PAPER, minimum=0.0, maximum=1.0,
        name_ko='시작 ε', name_en='Initial ε',
        ko='ε-greedy 시작 ε. 논문은 ε=0.005 고정',
        en='initial ε of ε-greedy; the paper uses a fixed ε=0.005')
    epsilon_end: float = param(
        0.005, source=PAPER, minimum=0.0, maximum=1.0,
        name_ko='최종 ε', name_en='Final ε',
        ko='ε 감소가 끝났을 때의 ε',
        en='ε after the decay')
    epsilon_decay_steps: int = param(
        0, source=OPTION, minimum=0,
        special={0: ('감소 없음 (시작 ε 고정)', 'no decay (initial ε)')},
        name_ko='ε 감소 step 수', name_en='ε decay steps',
        ko='ε 을 시작값에서 끝값까지 선형으로 줄이는 학습 step 수. 0 이면 시작값 고정 (기존 코드: 1.0→0.005, 10000)',
        en='training steps to decay ε linearly from start to end; 0 keeps the start value (original code: 1.0→0.005 over 10000)')
    eval_epsilon: float = param(
        0.005, source=OPTION, minimum=0.0, maximum=1.0,
        name_ko='테스트 ε', name_en='Test ε',
        ko='테스트(평가) 구간에서 쓰는 ε',
        en='ε used in test phases')
