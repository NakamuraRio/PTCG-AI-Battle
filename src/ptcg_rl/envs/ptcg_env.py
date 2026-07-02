"""`cg` SDK を包んだ自己対戦環境。

このゲームは「1手ごとの選択」が逐次続き、各選択で `current.yourIndex` が
"今選ぶプレイヤー" を示す。標準の単一エージェントGymとは形が違うため、
両プレイヤーに方策を与えて1ゲームを進める **ゲームドライバ** として実装する。

- battle_start(deck, deck) で両デッキを渡すため、ループ中に select=None
  （デッキ選択）は発生しない＝デッキ構築は扱わない（固定デッキ前提）。
- 報酬は終端のみ: 勝=+1 / 負=-1 / 分=0（競技μ評価と一致）。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import random

from . import sdk_adapter


def load_deck(path: str | Path) -> list[int]:
    ids = [int(x) for x in Path(path).read_text().split() if x.strip()]
    if len(ids) != 60:
        raise ValueError(f"デッキは60枚必須: {len(ids)} 枚")
    return ids


# 選択を返すエージェント契約: obs_dict -> 選択index列（len ∈ [minCount,maxCount], 重複不可）
Policy = Callable[[dict], list[int]]


def random_policy(rng: Optional[random.Random] = None) -> Policy:
    """合法手から一様ランダムに選ぶベースライン方策。"""
    r = rng or random.Random()

    def choose(obs_dict: dict) -> list[int]:
        sel = obs_dict.get("select")
        if sel is None:  # 念のため（通常は来ない）
            return []
        n = len(sel["option"])
        k = min(r.randint(sel["minCount"], sel["maxCount"]), n)
        return r.sample(range(n), k) if k > 0 else []

    return choose


@dataclass
class Decision:
    """1意思決定の記録（後でPPOの軌跡に変換する素材）。"""
    player: int          # この選択を行ったプレイヤー (0/1)
    obs_dict: dict       # 生の観測（featurizer入力）
    n_options: int
    min_count: int
    max_count: int
    chosen: list[int]    # 選んだindex列


@dataclass
class GameResult:
    winner: int                       # 0/1、引き分けは -1
    reason: int | None                # RESULT ログの理由（取得できれば）
    steps: int
    turns: int
    decisions: list[Decision] = field(default_factory=list)
    replay: str | None = None       # capture_replay=True 時の visualize_data() 出力
    final_obs: dict | None = None    # 終端観測（サイド枚数等の集計用）

    def reward_for(self, player: int) -> float:
        if self.winner < 0:
            return 0.0
        return 1.0 if self.winner == player else -1.0


class PTCGGame:
    """1ゲーム分の薄いラッパ（reset/step/terminal/result）。"""

    def __init__(self, deck0: list[int], deck1: Optional[list[int]] = None) -> None:
        self._api, self._game = sdk_adapter.load_sdk()
        self.deck0 = deck0
        self.deck1 = deck1 if deck1 is not None else list(deck0)
        self.obs_dict: dict | None = None
        self._started = False

    def reset(self) -> dict:
        self.obs_dict, sd = self._game.battle_start(self.deck0, self.deck1)
        if not self._game.Battle.battle_ptr:
            raise RuntimeError(f"battle_start 失敗: errorPlayer={sd.errorPlayer} errorType={sd.errorType}")
        self._started = True
        return self.obs_dict

    @property
    def current(self) -> dict | None:
        return self.obs_dict.get("current") if self.obs_dict else None

    @property
    def acting_player(self) -> int:
        cur = self.current
        return int(cur["yourIndex"]) if cur else 0

    def is_terminal(self) -> bool:
        cur = self.current
        return bool(cur and cur.get("result", -1) != -1)

    def winner(self) -> int:
        cur = self.current
        if not cur:
            return -1
        result = int(cur.get("result", -1))
        # SDK契約は 0/1=勝者, 2=引き分け。内部契約は -1=引き分け。
        return result if result in (0, 1) else -1

    def step(self, indices: list[int]) -> dict:
        self.obs_dict = self._game.battle_select(list(indices))
        return self.obs_dict

    def visualize(self) -> str:
        """SDKの可視化用データ（全手番のJSONリプレイ文字列）を返す。finish前に呼ぶ。"""
        return self._game.visualize_data()

    def finish(self) -> None:
        if self._started:
            self._game.battle_finish()
            self._started = False


def play_game(policy0: Policy, policy1: Policy, deck0: list[int],
              deck1: Optional[list[int]] = None, max_steps: int = 20000,
              record: bool = True, capture_replay: bool = False) -> GameResult:
    """2方策で1ゲームを完走させ、決定記録と勝敗を返す。"""
    game = PTCGGame(deck0, deck1)
    policies = (policy0, policy1)
    obs = game.reset()
    decisions: list[Decision] = []
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        sel = obs.get("select")
        if sel is None:
            # 通常来ないが、来たら空選択で進める
            obs = game.step([])
            steps += 1
            continue
        p = game.acting_player
        chosen = policies[p](obs)
        if record:
            decisions.append(Decision(
                player=p, obs_dict=obs, n_options=len(sel["option"]),
                min_count=sel["minCount"], max_count=sel["maxCount"],
                chosen=list(chosen),
            ))
        obs = game.step(chosen)
        steps += 1

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    final_obs = game.obs_dict
    replay = game.visualize() if capture_replay else None
    game.finish()
    return GameResult(winner=winner, reason=None, steps=steps, turns=turns,
                      decisions=decisions if record else [],
                      replay=replay, final_obs=final_obs)
