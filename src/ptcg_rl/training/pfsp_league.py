"""Prioritized Fictitious Self-Play (PFSP) 対戦相手プール。

自己対戦のみに閉じた局所最適（クローン同士にしか通用しない方策）を防ぐため、
多様な対戦相手との対戦を組み込む。各相手に対する学習者の勝率EMAを追跡し、
「苦手な相手ほど優先的にサンプリングされる」PFSP重み付けを実装する。

対戦相手の種類:
  "neural"     - 過去の方策スナップショット（state_dict として保持）
  "rule_based" - 公式ルールベースエージェント（名前で遅延ロード）
  "random"     - ランダムエージェント

PFSP サンプリング重み:
  w_i = (1 - winrate_ema_i)^alpha + eps
  → learner が苦手（勝率が低い）相手ほど w_i が大きく、選ばれやすくなる。
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import numpy as np

Policy = Callable[[dict], list[int]]


@dataclass
class Opponent:
    kind: str                   # "neural" | "rule_based" | "random"
    name: str                   # 一意の識別名（ログ・EMA追跡キー）
    payload: Any                # neural=state_dict, rule_based=名前str, random=None
    deck: Optional[list[int]]   # 対戦相手デッキ（None=学習者デッキを流用）
    winrate_ema: float = 0.5    # learner の勝率EMA（初期0.5=強さ未知）
    ema_alpha: float = 0.1      # EMA 更新率（大きいほど直近の結果に敏感）


class PFSPLeague:
    """PFSP 対戦相手プール。

    add_snapshot / add_rule_based / add_random で相手を登録し、
    sample() で PFSP 重みに従ってサンプル。
    update_result() でゲーム結果を EMA に反映する。
    """

    def __init__(
        self,
        pool_size: int = 10,
        alpha: float = 1.0,
        eps: float = 0.1,
        self_play_ratio: float = 0.5,
        seed: Optional[int] = None,
        net_kwargs: Optional[dict] = None,
    ) -> None:
        """
        Args:
            pool_size: neural スナップショットの最大保持数。
            alpha:     PFSP 重みの指数（高い→苦手相手への集中が強くなる）。
            eps:       各相手への最低サンプリング確率の下限（探索保証）。
            self_play_ratio: 純粋自己対戦を選ぶ確率（0.5=半分は自己対戦）。
            seed:      再現性のためのシード。
            net_kwargs: neural スナップショット復元用の PointerActorCritic 引数
                        （hidden / card_emb）。メイン net と一致させること。
        """
        self.pool_size = pool_size
        self.alpha = alpha
        self.eps = eps
        self.self_play_ratio = self_play_ratio
        self._opponents: list[Opponent] = []
        self._rng = np.random.default_rng(seed)
        self._snap_count = 0      # スナップショット命名用カウンタ
        self._net_kwargs = net_kwargs or {}

    def __len__(self) -> int:
        return len(self._opponents)

    # ---- 対戦相手の追加 ----

    def add_snapshot(self, state_dict: dict, deck: Optional[list[int]] = None) -> None:
        """現在方策のスナップショットをプールに追加。

        pool_size を超えたら「最も弱い（learner が最も勝てる）相手」を除去することで、
        プールの強さを維持する。
        """
        name = f"snap_{self._snap_count}"
        self._snap_count += 1
        opp = Opponent(
            kind="neural", name=name,
            payload=copy.deepcopy(state_dict),
            deck=deck, winrate_ema=0.5,
        )
        self._opponents.append(opp)
        if len(self._opponents) > self.pool_size:
            # winrate_ema が最高（learner が勝ちやすい = 学習的価値が低い）を除去
            worst_idx = int(np.argmax([o.winrate_ema for o in self._opponents
                                       if o.kind == "neural"] or [0]))
            neural_indices = [i for i, o in enumerate(self._opponents) if o.kind == "neural"]
            if neural_indices:
                # neural の中で最高 winrate_ema のものを除去
                neural_emas = [(i, self._opponents[i].winrate_ema) for i in neural_indices]
                remove_idx = max(neural_emas, key=lambda x: x[1])[0]
                self._opponents.pop(remove_idx)

    def add_rule_based(self, name: str, deck: Optional[list[int]] = None) -> None:
        """ルールベースエージェントをプールに追加（重複不可）。"""
        if any(o.kind == "rule_based" and o.name == name for o in self._opponents):
            return
        self._opponents.append(
            Opponent(kind="rule_based", name=name, payload=name,
                     deck=deck, winrate_ema=0.5))

    def add_random(self) -> None:
        """ランダムエージェントをプールに追加（複数登録は不可）。"""
        if any(o.kind == "random" for o in self._opponents):
            return
        self._opponents.append(
            Opponent(kind="random", name="random", payload=None,
                     deck=None, winrate_ema=0.5))

    # ---- サンプリング ----

    def _weights(self) -> np.ndarray:
        """各対戦相手の PFSP サンプリング重み（正規化済み）。"""
        w = np.array(
            [(1.0 - o.winrate_ema) ** self.alpha + self.eps
             for o in self._opponents],
            dtype=np.float64,
        )
        return w / w.sum()

    def sample(self) -> Optional[Opponent]:
        """PFSP 重みで1対戦相手をサンプリング。プールが空なら None。"""
        if not self._opponents:
            return None
        idx = int(self._rng.choice(len(self._opponents), p=self._weights()))
        return self._opponents[idx]

    def should_self_play(self) -> bool:
        """self_play_ratio の確率で True（純粋自己対戦）を返す。"""
        return float(self._rng.random()) < self.self_play_ratio

    # ---- 結果フィードバック ----

    def update_result(self, opponent_name: str, learner_won: bool) -> None:
        """対戦結果で指定相手の勝率EMAを更新。

        learner_won=True  → winrate_ema が上がる（苦手度が下がる）
        learner_won=False → winrate_ema が下がる（苦手度が上がり次回の優先度↑）
        """
        for opp in self._opponents:
            if opp.name == opponent_name:
                opp.winrate_ema = (
                    (1 - opp.ema_alpha) * opp.winrate_ema
                    + opp.ema_alpha * float(learner_won)
                )
                return

    def winrate_summary(self) -> dict[str, float]:
        """{相手名: 勝率EMA} の辞書を返す（TensorBoard ログ用）。"""
        return {o.name: o.winrate_ema for o in self._opponents}

    # ---- Policy 解決 ----

    def resolve_policy(self, opp: Opponent) -> tuple[Optional[Policy], Optional[list[int]]]:
        """Opponent → (policy_fn, deck) に変換する。失敗時は (None, None)。

        resolve はゲームごとに呼ばれる可能性があるので、
        neural スナップショットはコピーを生成してオンデマンドでロードする。
        """
        if opp.kind == "random":
            from ..envs.ptcg_env import random_policy
            return random_policy(), None

        if opp.kind == "rule_based":
            try:
                from ..eval.rule_based_opponents import load_opponent
                _, policy = load_opponent(opp.payload)
                return policy, opp.deck
            except Exception:
                return None, None

        if opp.kind == "neural":
            try:
                from ..agents.pointer_policy import PointerActorCritic, NeuralPolicy
                net = PointerActorCritic(**self._net_kwargs)
                net.load_state_dict(opp.payload)
                # deterministic=False で探索性を保つ（固定スナップショット相手を貪欲にしない）
                return NeuralPolicy(net, device="cpu", deterministic=False), opp.deck
            except Exception:
                return None, None

        return None, None
