# 리팩토링 요구사항 및 설계

## 1. 요구사항

| # | 요구사항 | 반영 위치 |
|---|---|---|
| R1 | 소스는 `src/` 아래로 이동한다 | `src/` |
| R2 | 핵심 episodic 알고리즘(MFEC)은 환경과 무관한 코드로 분리한다 | `src/rl/episodic/` |
| R3 | 환경 종속 코드와 학습 루프를 분리한다 (env 와 trainer 도 분리) | `src/envs/`, `src/trainer/` |
| R4 | `rl/` 밑에 다른 모델·알고리즘을 추가할 수 있는 구조 | `rl/base.py`(공통 인터페이스), `rl/registry.py`(등록) |
| R5 | Ubuntu 에서 `install.sh` 한 번으로 venv·패키지·GUI 의존성 설치 (`.sh` 는 README 와 같은 최상위) | `install.sh`, `run.sh` |
| R6 | GUI 는 MobaXterm(X11 forwarding)으로 실행·표시 | Tkinter(X11 기본 지원), `fonts-nanum`, `xauth` |
| R7 | Atari 는 최신 버전 사용 | `gymnasium>=1.0` + `ale-py>=0.10` (ROM 내장) |
| R8 | 실행 시 Atari 게임을 스크린샷 + 이름(아래) 격자로 나열 | `gui/game_select.py` |
| R9 | 마우스 호버 시 하이라이트, 클릭 시 해당 게임을 실험 환경으로 선택 | `gui/game_select.py` |
| R10 | 이후 실험 파라미터 설정 화면(간단한 설명 포함, 기본값 = 논문값) | `gui/param_page.py`, 각 `config.py` |
| R11 | 학습 화면 표시를 옵션으로 켜고 끌 수 있음 (학습 중에도 전환) | `gui/train_page.py` |
| R12 | 학습 화면 상단에 현재 episode 번호 표시 | `gui/train_page.py` |
| R13 | 밝은 테마(기본), 체크박스는 ✓ + "켜짐/꺼짐" 표시 | `gui/theme.py`, `gui/param_page.py` |
| R14 | 메모리 정보: 저장된 상태 수/최대, 행동별 수, 에피소드별 새로 저장·기존 상태 갱신·교체 수, 재방문 비율 | `rl/episodic/agent.py` `stats()`, `gui/train_page.py` |
| R15 | 게임 화면이 창 크기에 맞게 줄어들어 아래 점수가 잘리지 않음 | `gui/train_page.py` |
| R16 | 게임 검색: 어디서든 입력, 한글 이름, 한글 입력 상태 처리 | `gui/search.py`, `gui/game_select.py` |
| R17 | 일시정지/재개, 중지 후 이어서 학습(같은 에이전트·같은 결과 폴더) / 처음부터 다시 | `gui/bridge.py`, `trainer/trainer.py` |
| R18 | X 서버가 키맵을 주지 않아도(MobaXterm Moba/X: GetKeyboardMapping → BadAlloc) 입력 가능 | `gui/keyfix.py` |
| R19 | 환경별로 사용할 행동 선택 (기본: ALE 최소 행동 집합 전체) | `envs/config.py` `actions`, `gui/action_picker.py` |
| R20 | 보상 탭: 보상 변환(clip/sign/raw/scale/log), step·생명 손실·게임 오버 보상, 미리보기 | `envs/reward.py`, `gui/param_page.py` |
| R21 | 게임 선택에서 MFEC 논문 게임(5) / 점수 보고된 게임(57) 필터, 보고 점수와 도달 epoch 표시 | `envs/paper_results.py`, `gui/game_select.py`, `gui/param_page.py` |
| R22 | 게임별 설정 저장: 저장하면 다음부터 그 게임은 저장값으로 열림 (기본값과 다른 값만 저장) | `trainer/presets.py`, `gui/param_page.py`, CLI `--use-saved` |
| R23 | 저장된 학습 결과 목록에서 설정 불러와 이어서 학습(같은 폴더), 테스트만 실행(기본 1 epoch, 실제 속도, 체크포인트 불변) | `trainer/runs.py`, `Trainer.run_test`, `gui/param_page.py` 학습 결과 탭, CLI `--test-only` |
| R24 | 메모리가 커져도 빠른 kNN: 정확히 같은 상태는 해시, 이웃은 approx(HNSW)/exact(numpy) 선택 | `rl/episodic/qec_table.py`, `knn_index` |
| R25 | 죽기 직전 구간 페널티: 생명을 잃기 k step 전 상태에 -P·λ^k (return 계산 시). life_loss_reward 는 할인율 1 에서 행동을 바꾸지 못함(측정) | `envs/reward.py` `death_penalty`, `MFECAgent.set_reward_shaping` |
| R26 | 결과 일괄 삭제(체크박스·전체 선택), 저장 설정 삭제가 화면에 반영, 저장 설정 관리 창, 모든 게임에 권장값 저장(백업 후) | `gui/param_page.py`, `gui/preset_manager.py`, `trainer/runs.py` `delete_run`, `main.py presets` |
| R27 | 점수판·생명·시계 띠 자르기: 게임별 자동(-1, 37개 게임을 화면 분석으로 결정) / 0 = 자르지 않음(논문), 환경 탭 미리보기, 예전 실행은 자르지 않고 이어감 | `envs/hud.py`, `envs/config.py`, `gui/param_page.py`, `docs/hud_crops.png` |
| R28 | 시작점 선택: 기본은 항상 새로 학습(빈 메모리). 저장된 결과를 드롭다운(또는 결과 탭의 "이 결과에서 이어서 학습")으로 고르면 그 학습 설정을 불러와 같은 폴더에 이어서 학습. 설정이 학습 때와 다르면 막고 다른 파라미터를 표시·목록으로 안내(epochs·checkpoint_every·output_dir 만 변경 가능). 체크포인트 경로는 게임 설정에 저장하지 않음 | `trainer/runs.py` `continue_conflicts`, `trainer/session.py`, `common/params.py` `continue_ok`/`per_run`, `gui/param_page.py` |
| R29 | requirements.txt 와 결과 폴더 runs/ 는 install.sh 옆(프로젝트 최상위). 예전 src/runs 도 목록에 표시 | `requirements.txt`, `trainer/logger.py`, `trainer/runs.py` |
| R30 | NEC(Pritzel 2017) 추가: DQN CNN 키, 행동별 DND(p=50 커널 가중 평균, α 갱신, LRU), N-step 목표, 리플레이 + RMSProp 로 CNN·키·값 학습. 논문값은 "논문", 논문이 공개 안 한 값은 재현 연구(Agostinelli 2019) 값으로 "재현 연구" 배지. GPU 여유 없으면 CPU | `src/rl/nec/`, `install.sh` (PyTorch), `gui/train_page.py` |
| R31 | "생명 잃으면 새 게임 (생명 1개)" 옵션: 학습 중 생명을 잃으면 에피소드와 게임을 함께 끝내고 다음 에피소드는 생명이 모두 있는 새 게임. 그 순간을 게임 오버로 기록(학습 점수 = 생명 1개 점수, 게임 오버 보상 적용), 테스트는 전체 게임. 기본값 꺼짐, 학습 화면 배지에 "생명 1개" 표시 | `envs/config.py`, `envs/atari.py`, `trainer/trainer.py` `_set_phase`, `gui/train_page.py` |
| R32 | 보상 백테스트: 게임을 돌리지 않고 생명 1개 MsPacman 의 가상 선택 상황(9종)에서 보상 설정(변환, step·생명·게임 오버 보상, 죽기 직전 페널티 P/λ, 할인율)을 채점. 정답은 "생명 1개 점수 → 더 오래 삶 → 더 빨리", 에이전트 판단은 프로젝트와 같은 계산의 MFEC return(테스트로 대조). 가정 11가지 평균, 실행 폴더 설정 채점, 16,800개 설정 grid 상위 목록 | `tools/reward_backtest.py`, `main.py backtest`, `tests/test_reward_backtest.py` |
| R33 | MFEC 상태 임베딩에 VAE 추가: 무작위 플레이 화면으로 게임별 합성곱 VAE 를 CPU 로 미리 학습(`./run.sh vae`), MFEC 는 인코더 평균 μ(x) 를 키로 사용(고정, 같은 화면 = 같은 키, 키 크기 = 잠재 차원). 새 실행은 models/vae/<게임>.npz 를 찾고 다른 게임·화면(크기, 자르기)으로 학습한 VAE 는 거부. 인코더 가중치는 체크포인트에 저장. torch.optim 대신 직접 쓴 Adam 으로 GPU 를 건드리지 않음 | `rl/episodic/vae.py`, `rl/episodic/embedding.py`, `trainer/vae.py`, `trainer/session.py`, `tests/test_vae.py` |

## 2. 구조

```
install.sh                # 시스템 패키지 + .venv + 썸네일 생성
run.sh                    # .venv 로 src/main.py 실행
requirements.txt          # Python 패키지
runs/                     # 학습 결과 (첫 학습 때 생김, git 제외)
README.md
src/
├── main.py               # gui | train | games | thumbnails
├── common/params.py      # 파라미터 메타데이터(설명·출처) → GUI 폼, CLI 인자 자동 생성
├── rl/                   # 알고리즘 (환경 무관)
│   ├── base.py           #   Agent 인터페이스: act / observe / end_episode / save / load
│   ├── registry.py       #   @register_algorithm
│   ├── episodic/         #   MFEC
│       ├── config.py     #     MFECConfig (논문값 기본)
│       ├── embedding.py  #     랜덤 프로젝션 φ(x)=Ax
│       ├── qec_table.py  #     행동별 kNN 버퍼 + LRU
│       └── agent.py      #     MFECAgent
│   └── nec/              #   NEC (PyTorch, 에이전트를 만들 때만 import)
│       ├── config.py     #     NECConfig (논문값 / 재현 연구값)
│       ├── dnd.py        #     미분 가능한 신경 사전: 행동별 키·값, kNN, α 쓰기, LRU, RMSProp
│       ├── network.py    #     DQN CNN (이미지) / MLP (작은 관측), 장치 선택
│       ├── replay.py     #     프레임을 한 번만 저장하는 리플레이 버퍼
│       └── agent.py      #     NECAgent
├── envs/                 # 환경 (Atari)
│   ├── config.py         #   AtariConfig (frame skip, 84x84, no-op start, 행동 선택 ...)
│   ├── reward.py         #   RewardConfig + RewardShaper (에이전트가 받는 보상)
│   ├── atari.py          #   gymnasium ALE + 전처리
│   └── catalog.py        #   게임 목록, 썸네일 생성/캐시
├── trainer/              # 학습 루프 (알고리즘·환경 무관)
│   ├── config.py         #   TrainerConfig
│   ├── trainer.py        #   Trainer + 콜백 (GUI 연동 지점)
│   ├── logger.py         #   CSV / 체크포인트
│   └── cli.py            #   GUI 없이 학습
├── gui/                  # Tkinter GUI
│   ├── app.py            #   페이지 전환
│   ├── game_select.py    #   게임 선택 격자
│   ├── param_page.py     #   파라미터 설정
│   └── train_page.py     #   학습 화면
└── tests/
```

의존 방향: `gui → trainer → (rl, envs) → common`. `rl` 은 `envs`·`trainer`·`gui` 를 import 하지 않는다.

## 3. 결정 사항

- **GUI 툴킷: Tkinter.** X11 forwarding 으로 그대로 표시되고 입력 폼(Entry, Combobox)이 기본 제공된다.
  한글은 서버의 fontconfig 로 렌더링되므로 서버에 `fonts-nanum` 이 필요하다 (install.sh 가 설치).
  한글 폰트가 없으면 GUI 는 영어로 표시된다.
- **Atari: gymnasium `ALE/<Game>-v5`**, `frameskip=1` 로 만들고 전처리는 직접 한다.
  gymnasium 의 `AtariPreprocessing` 은 life loss 때 게임 전체를 reset 해서 기존 동작(생명을 잃어도 게임은 이어서 진행)과 다르기 때문.
  v5 기본값인 sticky action(0.25)은 끄고(0.0) 기존 코드와 같게 한다.
- **기본값 = 논문값.** 논문에 없는 값은 기존 코드 값을 쓰고 GUI 에 출처(논문 / 기존 코드 / 옵션)를 표시한다.
  - 논문: k=11, γ=1, 버퍼 1M/행동, 64차원 랜덤 프로젝션, ε=0.005 고정, frame skip 4, 84x84 흑백, 시작 no-op ≤30
  - 기존 코드: 보상 클리핑 [-1,1], 생명 잃으면 에피소드 종료, epoch=10000 step
- **epoch 경계에서 에피소드를 자르지 않는다.** 기존 코드는 epoch 마지막 에피소드를 잘라서 잘린 return 을 저장했다.
  이제 epoch 는 기록 단위일 뿐이고, step 수가 채워진 뒤 진행 중인 에피소드가 끝나면 epoch 를 마감한다.
- **체크포인트는 덮어쓴다** (`checkpoint_latest.pkl`, 기본 10 epoch 마다). 버퍼가 가득 차면 수 GB 이기 때문.

## 4. 새 알고리즘 추가 방법

1. `src/rl/<name>/` 패키지를 만든다.
2. `@dataclass` 설정 클래스를 만들고 각 필드를 `common.params.param(...)` 로 선언한다 (기본값, 한/영 설명, 출처).
3. `rl.base.Agent` 를 상속해 `act`, `observe` (필요하면 `end_episode`) 를 구현한다.
4. `@register_algorithm("<name>", config_cls=..., title=..., ko=..., en=...)` 로 등록하고
   `src/rl/__init__.py` 에서 import 한다.

GUI 파라미터 화면과 CLI 인자는 설정 클래스에서 자동으로 생성된다.
