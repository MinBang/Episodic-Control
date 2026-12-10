"""The reward the agent learns from, computed from the game reward.

    agent reward = transform(game reward of the step)
                 + step_reward
                 + life_loss_reward   (when a life is lost)
                 + game_over_reward   (when the game ends, not on the time limit)

``death_penalty`` / ``death_penalty_decay`` are not a per-step reward: the
agent applies them backwards from each lost life when it computes returns
(see MFECAgent.set_reward_shaping).

The score shown in the GUI and written to the CSV files is always the
unchanged game score.
"""
import math
from dataclasses import dataclass

from common.params import OPTION, ORIGINAL, param

TRANSFORMS = ['clip', 'sign', 'raw', 'scale', 'power', 'log']


@dataclass
class RewardConfig:
    reward_transform: str = param(
        'clip', source=ORIGINAL, choices=TRANSFORMS,
        name_ko='보상 변환', name_en='Reward transform',
        ko='게임 보상 변환. clip: [하한, 상한]으로 자름(기존 코드·DQN) / sign: 부호만(-1, 0, 1) / raw: 점수 그대로 / '
           'scale: 배율을 곱함 / power: sign(r)·|r|^지수 (큰 점수를 log 보다 덜 줄임, 지수 1 = raw) / '
           'log: sign(r)·log(1+|r|) (큰 점수를 강하게 압축). 논문에는 언급 없음',
        en='how the game reward is changed. clip: to [min, max] (original code, DQN) / sign: -1, 0, 1 / raw: the score '
           'as is / scale: times the factor / power: sign(r)·|r|^exponent (squeezes large rewards less than log; '
           'exponent 1 = raw) / log: sign(r)·log(1+|r|) (squeezes strongly)')
    reward_clip_min: float = param(
        -1.0, source=ORIGINAL,
        name_ko='자르기 하한', name_en='Clip min',
        ko='clip 의 하한', en='lower bound for clip')
    reward_clip_max: float = param(
        1.0, source=ORIGINAL,
        name_ko='자르기 상한', name_en='Clip max',
        ko='clip 의 상한. 1 이면 10점짜리 알과 1600점짜리 유령이 같은 보상이 된다',
        en='upper bound for clip; with 1 a 10-point pellet and a 1600-point ghost give the same reward')
    reward_scale: float = param(
        1.0, source=OPTION,
        name_ko='배율', name_en='Scale factor',
        ko='scale 에서 곱하는 값 (예: 0.01 이면 200점 → 2.0)', en='factor for scale (e.g. 0.01: 200 points -> 2.0)')
    reward_power: float = param(
        0.75, source=OPTION, minimum=0.05, maximum=1.0,
        name_ko='거듭제곱 지수 p', name_en='Power p',
        ko='power 의 지수 p. 1 = raw, 작을수록 큰 점수를 더 줄인다. 0.75: 10→5.6, 200→53, 1600→253 (1600/10 비율 160배 → 45배) / '
           '0.5: 10→3.2, 200→14, 1600→40 (13배). 참고로 log 는 3배',
        en='exponent p for power; 1 = raw, smaller squeezes large scores more. 0.75: 10->5.6, 200->53, 1600->253 '
           '(1600/10 ratio 160 -> 45) / 0.5: 10->3.2, 200->14, 1600->40 (13); log gives 3')
    step_reward: float = param(
        0.0, source=OPTION,
        name_ko='step 마다 보상', name_en='Reward per step',
        ko='매 step 더하는 값. 음수면 시간 페널티(빨리 점수를 얻게), 양수면 생존 보너스. 0 이면 없음(논문·기존 코드)',
        en='added every step; negative = time penalty, positive = survival bonus; 0 = none (paper, original code)')
    life_loss_reward: float = param(
        0.0, source=OPTION,
        name_ko='생명 잃을 때 보상', name_en='Life loss reward',
        ko='생명을 잃은 step 의 보상에 더하는 값 (예: -1). 0 이면 없음(논문·기존 코드). 주의: 할인율 1 에서는 그 에피소드의 '
           '모든 이전 상태 return 이 똑같이 내려가서 행동 선택이 바뀌지 않는다(측정으로 확인). 죽음 회피에는 death_penalty 를 쓴다',
        en='added to the reward of the step where a life is lost (e.g. -1); 0 = none (paper, original code). Note: with '
           'discount 1 every earlier return of the episode drops by the same amount and no decision changes (measured); '
           'use death_penalty to avoid deaths')
    death_penalty: float = param(
        0.0, source=OPTION, minimum=0.0,
        name_ko='죽기 직전 페널티 P', name_en='Death penalty P',
        ko='죽기 직전 구간 페널티 P. 생명을 잃은 step 은 -P, 그 k step 전은 -P·decay^k 를 return 에 더한다 (에피소드 끝에서 '
           'return 을 계산할 때 적용). life_loss_reward 는 할인율 1 에서 모든 이전 상태에 똑같이 붙어 행동을 바꾸지 못하지만, '
           '이것은 죽음 직전만 낮춘다. 0 이면 끔(논문·기존 코드)',
        en='penalty P for the moments before a death: the step where a life is lost gets -P, k steps earlier -P·decay^k '
           '(applied when returns are computed). Unlike life_loss_reward, which with discount 1 shifts every earlier '
           'state equally and changes no decision, this only lowers the moments before a death. 0 = off')
    death_penalty_decay: float = param(
        0.95, source=OPTION, minimum=0.0, maximum=1.0,
        name_ko='페널티 감쇠 λ', name_en='Penalty decay λ',
        ko='죽기 직전 페널티가 과거로 줄어드는 비율. 0.95: 반감기 약 13 step(0.9초), 60 step(4초) 전에는 5% / '
           '0: 죽은 step 만 / 1: 생명 전체에 같은 값(= life_loss_reward 와 같음)',
        en='how fast the death penalty fades going back: 0.95 halves every ~13 steps (0.9 s), 5% after 60 steps / '
           '0: only the step of the death / 1: the whole life (= life_loss_reward)')
    game_over_reward: float = param(
        0.0, source=OPTION,
        name_ko='게임 오버 보상', name_en='Game over reward',
        ko='게임이 끝날 때(마지막 생명) 더하는 값. "생명 잃으면 새 게임"이 켜져 있으면 생명을 잃을 때. '
           '시간 제한으로 끝난 경우는 제외. 0 이면 없음',
        en='added when the game ends (last life; with "Life loss restarts the game" when a life is lost), '
           'not when the time limit ends it; 0 = none')

    def check(self):
        if self.reward_transform == 'clip' and self.reward_clip_min > self.reward_clip_max:
            raise ValueError('reward_clip_min must be <= reward_clip_max')


class RewardShaper(object):
    def __init__(self, config=None):
        self.config = config or RewardConfig()

    def transform(self, r):
        c = self.config
        t = c.reward_transform
        if t == 'clip':
            return float(min(max(r, c.reward_clip_min), c.reward_clip_max))
        if t == 'sign':
            return float((r > 0) - (r < 0))
        if t == 'scale':
            return float(r) * c.reward_scale
        if t == 'power':
            return math.copysign(abs(r) ** c.reward_power, r) if r else 0.0
        if t == 'log':
            return math.copysign(math.log1p(abs(r)), r) if r else 0.0
        return float(r)   # raw

    def __call__(self, game_reward, life_lost=False, game_over=False):
        c = self.config
        r = self.transform(game_reward) + c.step_reward
        if life_lost:
            r += c.life_loss_reward
        if game_over:
            r += c.game_over_reward
        return r
