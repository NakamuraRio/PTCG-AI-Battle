"""どの決定をラベル化するかの述語。

全決定はやらない。理由は3つ。

1. **コストが決定数に線形**。1決定に k×m 本のプレイアウトが必要で、教師は1試合
   あたり約60決定打つ。全部やる予算は無い。
2. **TO_HAND(サーチ)は Δ で触らない**。教師の「同名2枚目は -100000」という
   逐次規則は、候補を独立採点する推論経路では構造的に再現できない（複製NN単体が
   教師に -2.30pt だった原因そのもの）。Δ=0 のときだけ教師の最終スコアをそのまま
   並べ替えるので一致する。ここに Δ を入れると事故が再発する。
3. **k'>=2 の決定は Δ の行動空間が組合せになる**。残差方策は
   `topk_stable(alpha*t_norm + Δ, k')` なので、k'=1 の決定なら「どれを1位にするか」
   だけで済み、候補＝上位k個の単一選択という素直な形になる。k'>=2 は今回対象外。

対象クラス
----------
- `boss`       — ボスの指令(1182)の運用に関わる決定（打つ/打たない・誰を呼ぶか）。**全数**
- `main_close` — MAIN文脈で上位2候補のスコア差が小さい「迷い所」。
                 regret の 59.8% が MAIN/NONE 文脈に集まっているという実測に対応
- `tie_other`  — MAIN以外で上位2候補が同点の決定（例: ATTACH_TO は実測100%同点）。
                 既定では対象外。センサスの数字を見て親と確定する
"""
from __future__ import annotations

from . import teacher_state as TS

CTX_MAIN = 0

DEFAULT_CLASSES = ("boss", "main_close")


def gap_top2(scores: list[float]) -> float:
    """上位2候補のスコア差（教師がどれだけ迷っていないか）。候補1つなら inf。"""
    if len(scores) < 2:
        return float("inf")
    s = sorted(scores, reverse=True)
    return float(s[0] - s[1])


def logit_margin(scores: list[float], alpha: float = 1.0 / 0.7) -> float:
    """**Δ が実際に越えなければならない差**（正規化後のロジット差）。

    残差方策の logits は `alpha * normalize_teacher_scores(t) + Δ` なので、
    教師の生スコア差そのものではなく、状態内 robust scale(IQR) で正規化した後の
    差が「Δ にとっての難しさ」になる。生スコアの尺度は決定ごとに桁が違う
    （実測 p50=9,550 / p90=48,000）ので、生の差で「迷い所」を切ると
    決定ごとに意味の違う閾値になってしまう。選定にはこちらを使うほうが筋がよい。
    """
    if len(scores) < 2:
        return float("inf")
    import torch

    from ...soft_distill_v3.model import normalize_teacher_scores
    t = torch.tensor([scores], dtype=torch.float32)
    valid = torch.ones_like(t, dtype=torch.bool)
    n = normalize_teacher_scores(t, valid, tie_eps=1e-6)[0]
    top2 = torch.sort(n, descending=True, stable=True).values[:2]
    return float(alpha * (top2[0] - top2[1]))


def structurally_labelable(view) -> bool:
    """Δ の行動空間として扱える形か（クラス以前の前提条件）。"""
    if view.context == TS.CTX_TO_HAND:
        return False                       # サーチは対象外（上記2）
    if view.n_options < 2:
        return False
    if int(view.max_count) != 1 or len(view.chosen) != 1:
        return False                       # k'=1 の決定のみ（上記3）
    if len(view.scores) != view.n_options:
        return False                       # 計測口が壊れている決定は使わない
    # 教師の出力を再構成できない決定（安全ラッパへ落ちた等）は使わない
    if TS.reconstruct_output(view.scores, view.min_count, view.max_count,
                             view.context) != view.chosen:
        return False
    return True


def classify(view, threshold: float, metric: str = "margin") -> str:
    """ラベル対象クラス名を返す。対象外なら ""。

    metric="margin"（既定）は正規化後のロジット差＝**Δ が越えるべき量**で切る。
    metric="raw" は教師の生スコア差で切る（指令書の字面どおりの版・比較用）。

    生スコア差で切るのは筋が悪いことを実測で確認している（108試合7,317決定）:
    生の差が大きい MAIN 決定（"main_wide"）でも、正規化後のロジット差が 0.5 以下の
    ものが1試合あたり3.27件ある。生スコアの尺度が決定ごとに桁違い
    （差の p50=9,550 / p90=48,000）なので、生の差では決定ごとに意味の違う線を引く
    ことになる。
    """
    if not structurally_labelable(view):
        return ""
    from ...soft_distill_v3.decision_gate import boss_orders_gate
    if boss_orders_gate(view.obs):
        return "boss"
    if view.context == CTX_MAIN:
        g = (logit_margin(view.scores) if metric == "margin"
             else gap_top2(view.scores))
        return "main_close" if g <= threshold else "main_wide"
    # MAIN以外は「教師が完全に無差別（生スコアが同点）」だけを別クラスにする。
    # ここに margin 閾値を使うと非同点の決定まで巻き込んで採取量が跳ね上がり、
    # tie_other の2割上限（関門1の裁定）を超える。定義は素の同点で固定する。
    return "tie_other" if gap_top2(view.scores) <= 0.0 else "other"


def is_target(view, threshold: float, classes: tuple[str, ...],
              metric: str = "margin") -> str:
    cls = classify(view, threshold, metric)
    return cls if cls in classes else ""
