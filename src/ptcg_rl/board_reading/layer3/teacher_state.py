"""教師ルールベースの「決定規則の再構成」と「試合内簿記のスナップショット」。

ここが層3で最初に固めるべき土台である。理由は2つ。

1. **候補の順位を教師と1ビットもずらさない**
   教師は `sorted(enumerate(scores), key=lambda x: x[1], reverse=True)` ＝ Python の
   安定ソートで並べ、先頭から `maxCount` 個を採る。推論側（`model.topk_stable`）は
   `torch.argsort(..., stable=True)` で同じ順序を作る。この2つが一致していないと、
   Δ=0（＝スコア完全一致）でも選ぶコピーがずれて別の試合になる
   （2026-08-08 実測: 191決定中20件が同点ずれ）。
   本モジュールの `stable_rank` / `reconstruct_output` は**教師の分岐そのもの**を
   写したもので、G1 検査でこれが教師の実出力と全決定一致することを要求する。

2. **フォークした先で教師が「途中から」でも同じ判断をする**
   ルールベースは `pre_turn_log` / `use_support` / `prize` 等のモジュール全域変数に
   試合内の簿記を溜める。探索サンドボックス内のプレイアウトで別インスタンスの教師を
   使うと、この簿記が空のまま＝本物の教師とは別の方策になる。フォーク時点で
   キャリア対局側の簿記を写し取り、プレイアウトごとに復元する。
"""
from __future__ import annotations

import copy
from types import ModuleType

# `rule_agent_hydrapple_patha.py` の「グローバル状態」節（L255-280）＋計測口。
# ここに載っていない名前は写されない。教師実装を差し替えるときは必ず読み直すこと。
TEACHER_STATE_NAMES: tuple[str, ...] = (
    "can_switch",
    "can_attack",
    "can_main_attack",
    "use_support",
    "bench_attacker",
    "pre_turn_log",
    "current_turn_log",
    "prize",
    "card_counts",
    "serial_set",
    "plan_a",
    "battle_stats",
    "last_option_scores",
    "last_option_output",
)

# select.context（cg.api.SelectContext）。import 順に依存しないよう定数で持つ
# （decision_gate.py / eval_plugin.py と同じ方針）。
CTX_SETUP_BENCH_POKEMON = 2
CTX_TO_BENCH = 5
CTX_TO_HAND = 7


def snapshot(mod: ModuleType) -> dict:
    """教師モジュールの試合内簿記を deepcopy で写し取る。

    未定義の名前があれば黙って飛ばさずに落とす（教師実装が変わったのに
    写し漏れる、という気づきにくい破綻を防ぐ）。
    """
    out: dict = {}
    for name in TEACHER_STATE_NAMES:
        if not hasattr(mod, name):
            raise AttributeError(
                f"教師モジュールに {name!r} がありません。"
                "TEACHER_STATE_NAMES を教師実装に合わせて更新すること")
        out[name] = copy.deepcopy(getattr(mod, name))
    return out


def restore(mod: ModuleType, snap: dict) -> None:
    """`snapshot` の内容を書き戻す（毎回 deepcopy する＝復元先での変異が漏れない）。"""
    for name, value in snap.items():
        setattr(mod, name, copy.deepcopy(value))


def stable_rank(scores: list[float]) -> list[int]:
    """スコア降順・同点は小さい index 優先の並び（教師の `sorted_scores` と同一）。

    `model.topk_stable(torch.tensor(scores), k)` の先頭 k 個と厳密に一致する。
    """
    return [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]


def reconstruct_output(scores: list[float], min_count: int, max_count: int,
                       context: int) -> list[int]:
    """教師 `agent()` 末尾の出力生成規則をそのまま再現する。

    元コード（rule_agent_hydrapple_patha.py L1573-1581）:

        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0 or select.minCount > i
                or (context != TO_BENCH and context != SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    条件は i について単調減少（スコアは降順・`minCount > i` も単調）なので、
    出力は必ず順位の**接頭辞**になる。本関数はその接頭辞長を求めて返す。
    元コードは `maxCount > len(scores)` で IndexError になり安全ラッパへ落ちるため、
    ここでも同じ位置で打ち切る（＝再現できない決定は空を返して呼び出し側が弾く）。
    """
    if not scores:
        return []
    order = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    out: list[int] = []
    bench_ctx = context in (CTX_TO_BENCH, CTX_SETUP_BENCH_POKEMON)
    for i in range(int(max_count)):
        if i >= len(order):
            return []          # 元コードなら IndexError → 安全ラッパ。再現不能扱い
        if order[i][1] >= 0 or int(min_count) > i or not bench_ctx:
            out.append(order[i][0])
        else:
            break              # 条件は単調なので以降も偽
    return out


def output_length(scores: list[float], min_count: int, max_count: int,
                  context: int) -> int:
    return len(reconstruct_output(scores, min_count, max_count, context))
