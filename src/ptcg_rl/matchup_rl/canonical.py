"""同値候補の正準化 — 「盤面上まったく同じ手」を1つに畳む。

## なぜ要るか（実測で確定した機序）

教師ルールベースは同名カードの別コピーに**同じスコア**を付ける
（実測 292/293 グループで spread 0.0）。`model.normalize_teacher_scores(tie_eps=1e-6)`
が教師の安定ソート順に `−1e-6 × rank` を足すので、**Δ=0 なら必ず小さい index が勝つ**
（退化検定 621決定 不一致0 の理由）。

ところが `encode_observation_v3` の候補特徴は、同名コピーの間でも**必ず違う**
（実測 293/293）。差の出所は `candidate_cont` 165列のうち2列だけである。

  - 列149 = `source_index / 60.0`   … **手札の生の位置**
  - 列156 = `dup_before`            … 自分より前にある同名候補の数（v3.2で意図的に追加）

そのため Δ が平均 0.017 ばらつく。これは同点を保つ閾値 `alpha × 1e-6 = 1.4e-6` の
**約1万倍**であり、**同点グループの順序は 100% Δ のノイズが決めていた**（293/293）。

結果として何が起きるか: 教師はカードで採点するので手札を並べ替えても同じ試合になるが、
学習腕は `source_index` を見ているせいで**別の試合**になる。
勝敗が割れた40試合を再生して最初の分岐を分類すると、**35% が「同一カードの別コピー」**＝
盤面効果ゼロの置換だった（`results/matchup_rl/m1_g2_divergence_class.json`）。
探索と KL 予算の3分の1が、盤面に何の影響も与えない置換に流れていたことになる。

## どう畳むか

**同値関係は新設しない。** `features._semantic_key` が既にあり、docstring は
「盤面上の意味が同じ候補をまとめる。生index/serialは意図的に除外する」——まさに必要な定義で、
`encode_observation_v3` の出力 `equiv_ids`（`BatchV3.equiv_ids` にも載る）として
**凍結側の正典が毎決定計算している**。これをそのまま使う。

畳み方は**行動空間の再定義**にする。各同値グループの**最小indexの1個だけ**を残し、
残りを既存の `banned` 機構（G1ハードマスクと同じ・on-policy整合はテスト済み）で落とす。
収集時に `banned` を遷移へ焼き込めば、更新時の logp 再計算で同じマスクが再現される。

### 契約（破ると壊れる）

1. **`maxCount > 1` の決定には適用しない。** 同名2枚を本当に選ぶ必要がある決定を壊すため。
2. **安全弁**: 残候補が `max(minCount, 1)` を割るならマスクを見送る（`_guard_ban` と同じ規約）。
3. **Δ=0 のとき挙動が変わらない。** 教師の tie_eps 規約は「同点なら最小index」であり、
   残す代表も最小indexなので、**退化検定は通ったまま**でなければならない。
   `assert_degenerate_safe()` がこの不変条件を1決定単位で検査する。
4. 学習・評価・（将来の）提出の3経路で**この関数だけ**を呼ぶ。
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np


def dedup_banned(
    equiv_ids: Sequence[int] | np.ndarray,
    valid: Iterable[bool] | np.ndarray,
    lo: int,
    hi: int,
    n: int,
) -> tuple[int, ...]:
    """同値グループの2個目以降の index を返す（＝行動空間から落とす候補）。

    Args:
        equiv_ids: `encode_observation_v3` が出す候補ごとの同値クラスID
        valid:     候補が有効か（`BatchV3.candidate_mask` 相当）
        lo, hi:    その決定の選択枚数の下限・上限（`_bounds` 後の値）
        n:         候補数

    Returns:
        落とす候補の index タプル。適用しない場合は空タプル。
    """
    if hi != 1:
        # 契約1: 多枚選択には適用しない（同名2枚を選ぶ決定を壊さない）
        return ()
    ids = np.asarray(equiv_ids)
    if ids.shape[0] < n:
        return ()
    v = np.asarray(valid, dtype=bool)
    seen: set[int] = set()
    banned: list[int] = []
    n_valid = 0
    for i in range(n):
        if i >= v.shape[0] or not bool(v[i]):
            continue
        n_valid += 1
        e = int(ids[i])
        if e in seen:
            banned.append(i)          # 同値グループの2個目以降＝最小indexが代表
        else:
            seen.add(e)
    if not banned:
        return ()
    if n_valid - len(banned) < max(int(lo), 1):
        # 契約2: 安全弁。必要枚数を満たせなくなるならマスクしない
        return ()
    return tuple(banned)


def dedup_banned_from_sample(sample: dict, sel: dict, lo: int, hi: int,
                             valid) -> tuple[int, ...]:
    """遷移の `sample`（encode_observation_v3 の出力）から直接計算する。"""
    ids = sample.get("equiv_ids")
    if ids is None:
        return ()
    n = min(len(sel.get("option") or []), int(np.asarray(ids).shape[0]))
    return dedup_banned(ids, valid, lo, hi, n)


# --------------------------------------------------------------------------
class CanonicalResidualPolicy:
    """残差蒸留の推論方策 ＋ 同値候補の正準化。

    `model.SoftDistillPolicy` は凍結なので継承も改変もせず、**同じ手順を辿りつつ
    banned を適用する**別実装として持つ。`canonicalize=False` にすると
    `SoftDistillPolicy` と1ビットも違わない挙動になる（`verify` で実測する）。
    """

    def __init__(self, net: Any, device: str = "cpu", history_events: int = 96,
                 teacher: Any = None, canonicalize: bool = True) -> None:
        import torch

        from ..soft_distill_v3 import features as V3
        from ..soft_distill_v3.decision_gate import get_gate
        from ..soft_distill_v3.model import collate_v3, topk_stable
        self._torch = torch
        self._V3 = V3
        self._collate = collate_v3
        self._topk = topk_stable
        self.net = net.to(device).eval()
        self.device = device
        self.history = V3.HistoryTracker(max_events=history_events)
        self.teacher = teacher
        if teacher is not None and not getattr(net.config, "residual_teacher", False):
            raise ValueError("teacher を渡すには residual_teacher=True の重みが必要")
        gate_name = getattr(net.config, "residual_gate", "") or ""
        self.gate = get_gate(gate_name) if gate_name else None
        self.canonicalize = bool(canonicalize)
        self.n_decisions = 0
        self.n_dedup_decisions = 0
        self.n_dedup_options = 0

    def reset(self) -> None:
        self.history.reset()

    def __call__(self, obs: dict) -> list[int]:
        torch = self._torch
        sel = obs.get("select")
        if sel is None:
            return []
        with torch.no_grad():
            sample = self._V3.encode_observation_v3(obs, self.history.observe(obs))
            if self.gate is not None:
                sample["residual_gate"] = 1.0 if self.gate(obs) else 0.0
            if self.teacher is not None:
                sample["selected"] = list(self.teacher.agent(obs))
                sample["teacher_scores"] = np.asarray(
                    self.teacher.last_option_scores, dtype=np.float32)
            batch = self._collate([sample], self.device)
            logits, count_logits, _ = self.net(batch)
            n = len(sel["option"])
            lo = max(0, int(sel["minCount"]))
            hi = min(int(sel["maxCount"]), n, self._V3.MAX_SELECT_COUNT)
            self.n_decisions += 1
            banned: tuple[int, ...] = ()
            if self.canonicalize:
                banned = dedup_banned_from_sample(
                    sample, sel, lo, hi, batch.candidate_mask[0].cpu().numpy())
                if banned:
                    self.n_dedup_decisions += 1
                    self.n_dedup_options += len(banned)
            count_mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
            count_mask[lo:hi + 1] = True
            k = int(count_logits[0].masked_fill(~count_mask, -1e9).argmax().item())
            if k <= 0:
                return []
            scores = logits[0, :n]
            if banned:
                scores = scores.clone()
                scores[[i for i in banned if i < n]] = -1e9
            return self._topk(scores, k)

    def stats(self) -> dict:
        return {"decisions": self.n_decisions,
                "dedup_decisions": self.n_dedup_decisions,
                "dedup_rate": self.n_dedup_decisions / max(self.n_decisions, 1),
                "dedup_options": self.n_dedup_options}
