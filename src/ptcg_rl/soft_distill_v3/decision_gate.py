"""決定クラス・ゲート — 残差Δを流す決定を「選択肢集合だけ」から判定する述語。

なぜゲートするのか
------------------
残差蒸留の方策は `logits = alpha * normalize(教師スコア) + Δ` で、Δ=0 のとき教師
ルールベースと厳密に一致する。RLでΔを全決定に開けると2つの実測済みの問題が出る。

1. **勾配が狙いに届かない**。伸ばしたいボス関連決定は1試合5.91回＝全決定の8.54%
   しかない。全決定にΔを開けると、KLアンカーが許す移動量の大半が「どうでもいい
   200手」に消費される。ゲートすると同じKL予算がゲート内で11.7倍濃くなる。
2. **TO_HAND(サーチ)にΔを入れると教師 -2.30pt の事故が再発する**。推論は
   `model.topk_stable(logits, k)` で候補を**独立に**採点して top-k する。教師の
   「サーチで同名2枚目は -100000」という逐次規則は構造的に再現していない。Δ=0の
   ときだけ、教師が逐次計算し終えた最終スコアをそのまま並べ替えるので一致する。

述語の契約（ここを破ると壊れる）
--------------------------------
- **選択肢集合と観測だけから計算する**。選んだ結果や前の決定の履歴を使わない。
  ステートレスなので、学習・推論・提出パッケージの3箇所で同一実装を保てる。
- 学習時(`ppo.SoftPPOTrainer._act`)・推論時(`model.SoftDistillPolicy.__call__`)・
  評価プラグイン(`decks/HydrapplePathA/eval_plugin.py`)は**この関数だけ**を呼ぶ。
  提出パッケージへ移植するときも、この関数の本体をそのまま貼れる形にしてある
  （torch/numpy/リポジトリ内モジュールへの依存を持たない）。

ボスの指令(1182)ゲートの2種類の決定
-----------------------------------
1. **打つ／打たない** — MAIN文脈(context=0)で、手札のボスをPLAY(option type=7)する
   選択肢が実際に並んでいる決定。「手札にある」ではなく「打てる」を条件にするので、
   サポート権を既に使った番などは自動的に外れる。
2. **誰を呼ぶか** — ボスを打った直後の呼び出し対象選択。

2 の SelectContext は**実測で同定した**（コードからは断定できない。教師ルールベースは
SWITCH / TO_ACTIVE / SETUP_ACTIVE_POKEMON を同じ分岐で処理しているため）。
教師を48試合走らせてボスPLAY直後の決定を記録した結果、**34/34 が
`context == SelectContext.SWITCH (3)` かつ `select.effect.id == 1182`**、
選択肢は全て `type == CARD(3)` で `playerIndex == 1 - yourIndex`（相手側）、
`minCount == maxCount == 1` だった。TO_ACTIVE(4) では**なかった**。
"""
from __future__ import annotations

from typing import Callable

BOSS_ORDERS = 1182          # ボスの指令（デッキに2枚）

# cg.api.SelectContext / OptionType の値（import 順に依存しないよう定数で持つ。
# eval_plugin.py・metrics.py と同じ方針）
CTX_MAIN = 0
CTX_SWITCH = 3
OPT_PLAY = 7


def _hand_card_id(opt: dict, hand: list) -> int:
    """PLAY選択肢が指す手札カードのID（`eval_plugin.BossRecorder` と同一定義）。"""
    i = opt.get("index")
    if i is None or not 0 <= int(i) < len(hand):
        return 0
    card = hand[int(i)]
    return int(card.get("id", 0) or 0) if card else 0


def boss_orders_gate(obs: dict) -> bool:
    """この決定で残差Δを開けるか（ボスの指令1182の運用に関わる決定か）。"""
    sel = obs.get("select")
    if not sel:
        return False
    opts = sel.get("option") or []
    if not opts:
        return False
    cur = obs.get("current") or {}
    ctx = int(sel.get("context", -1))

    if ctx == CTX_MAIN:
        players = cur.get("players") or []
        me = int(cur.get("yourIndex", 0))
        if not 0 <= me < len(players):
            return False
        hand = players[me].get("hand") or []
        return any(int(o.get("type", 0)) == OPT_PLAY
                   and _hand_card_id(o, hand) == BOSS_ORDERS for o in opts)

    if ctx == CTX_SWITCH:
        # 自分がボスを打った直後の呼び出し対象選択。effect が 1182 であることに加え、
        # 選択肢が全て**相手側**を指すことを要求する（相手の効果でこちらが選ばされる
        # 対称ケースを取り違えないための保険。実測ではこの条件は常に真だった）。
        effect = sel.get("effect") or {}
        if int((effect or {}).get("id", 0) or 0) != BOSS_ORDERS:
            return False
        me = int(cur.get("yourIndex", 0))
        return all(o.get("playerIndex") is not None
                   and int(o["playerIndex"]) != me for o in opts)

    return False


def boss_orders_gate_kind(obs: dict) -> str:
    """ゲート内訳（"play" / "target" / ""）。センサス値との突き合わせ用の計測口。"""
    if not boss_orders_gate(obs):
        return ""
    sel = obs.get("select") or {}
    return "play" if int(sel.get("context", -1)) == CTX_MAIN else "target"


def labeled_contexts_gate(obs: dict) -> bool:
    """G2b（D29）: **ラベルを付けた文脈にだけ Δ を通す蓋**。

    G2 で +1.04pt が出たが説明できなかった。分岐の55%が **TO_HAND（サーチ）**に
    集中しており、そこはラベルを1件も付けていない文脈だった（＝Δの漏れ）。
    「学んでいない所では教師のまま」を L2 の弱い引力に任せず、**物理的にゼロ**にする。

    通すのは2つだけ:
      - MAIN 文脈（ラベルの main_close / boss(play) がここ）
      - ボスの指令(1182)の呼び出し対象選択（SWITCH 文脈・ラベルの boss(target)）

    これ以外（TO_HAND=サーチ / DISCARD / ATTACH_TO / TO_ACTIVE …）は Δ×0。
    `boss_orders_gate` と同じく**選択肢集合と観測だけ**から決まるステートレス述語なので、
    学習・推論・提出パッケージの3経路で同一実装を保てる。
    """
    sel = obs.get("select")
    if not sel or not (sel.get("option") or []):
        return False
    ctx = int(sel.get("context", -1))
    if ctx == CTX_MAIN:
        return True
    if ctx == CTX_SWITCH:
        effect = sel.get("effect") or {}
        if int((effect or {}).get("id", 0) or 0) != BOSS_ORDERS:
            return False
        cur = obs.get("current") or {}
        me = int(cur.get("yourIndex", 0))
        opts = sel.get("option") or []
        return all(o.get("playerIndex") is not None
                   and int(o["playerIndex"]) != me for o in opts)
    return False


GATES: dict[str, Callable[[dict], bool]] = {
    "boss_orders": boss_orders_gate,
    "labeled_contexts": labeled_contexts_gate,
}


def get_gate(name: str) -> Callable[[dict], bool]:
    """ゲート名 -> 述語。未知の名前は黙って素通しさせず必ず例外にする。"""
    try:
        return GATES[name]
    except KeyError:
        raise ValueError(
            f"未知の residual_gate: {name!r}（利用可能: {sorted(GATES)}）") from None
