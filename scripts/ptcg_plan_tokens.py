#!/usr/bin/env python
"""正準トークン表（プラン語彙の単一の正）— 要件書 docs/プラン実行フレーム要件.md §4 末尾。

**なぜ必要か**: 同じ「行動」を指す語が3系統で食い違っていた。

| 概念 | Coronelマイナー | case4 列挙器 | case1/v10 プランログ |
|---|---|---|---|
| 基本エネ手貼り | `ATTACH` (OptionType名) | `ATT` | `MAIN/ATTACH` |
| 進化 | `EVOLVE` | `EVO` | `MAIN/EVOLVE` |
| 特性(みどりのまい) | `ABILITY` + card名 | `TEAL` | `MAIN/ABILITY` |
| 特性(じゅくせいチャージ) | `ABILITY` + card名 | `RIPEN` | `MAIN/ABILITY` |
| にげる | `RETREAT` | `RET` | `MAIN/RETREAT` |
| 攻撃 | `ATTACK` + `atk:<id>` | `ATK` | `MAIN/ATTACK` |
| カードを使う | `PLAY` + カード名 | （モデル化されず委譲） | `MAIN/PLAY` |

この不一致のせいで「マイナーが出したモチーフ」を「列挙器の列」へ機械変換できず、
プランログの集計器も系統ごとに別実装になっていた（案3/案4で指標の読み違いが発生）。

**本モジュールが正**: 正準トークン `PT_*` と、3系統からの写像を定義する。
エージェント側は提出物の自己完結性が要るため同じ表を**埋め込みで複製**し、
`scripts/test_plan_tokens_sync.py` が両者の一致を回帰テストで固定する。

正準トークンの設計原則:
  1. **1トークン=1エンジン行動種**（OptionTypeと1:1になる粒度を基本にする）
  2. 特性・カード使用のように「どのカードか」で意味が変わるものは
     `TOKEN[card_id]` の**パラメータ付き**として扱い、トークン自体は増やさない
     （case4 の TEAL/RIPEN は ABILITY[96]/ABILITY[150] の別名として定義）
  3. 表記は `TOKEN` または `TOKEN[arg]`。列は `>` 連結（case4 のラベル記法を踏襲）
"""
from __future__ import annotations

# ---- 正準トークン（エンジン行動種）----------------------------------------
PT_ATTACH = "ATTACH"     # 基本エネの手貼り（arg=貼り先serial）
PT_EVOLVE = "EVOLVE"     # 進化（arg=進化後cardId）
PT_ABILITY = "ABILITY"   # 特性起動（arg=特性を持つcardId）
PT_PLAY = "PLAY"         # 手札のカードを使う（arg=cardId）
PT_RETREAT = "RETREAT"   # にげる（arg=交代先serial）
PT_ATTACK = "ATTACK"     # ワザ（arg=attackId）
PT_END = "END"           # ターン終了
PT_SELECT = "SELECT"     # 効果の対象/サーチ先の選択（arg=cardId・R2で列に載る）

CANONICAL_TOKENS = (PT_ATTACH, PT_EVOLVE, PT_ABILITY, PT_PLAY,
                    PT_RETREAT, PT_ATTACK, PT_END, PT_SELECT)

# ---- 意図ラベル（案2/案6と同一定義・LLM対象外＝§3-1 境界⑤）----------------
INTENTS = ("SETUP", "RACE", "CLOSE", "DISRUPT")

# ---- 写像1: case4 列挙器の内部行動種 → 正準トークン -------------------------
# case4 は「特性の中身」を語彙に埋め込んでいた（TEAL/RIPEN）。正準側では
# ABILITY[cardId] に畳み、逆写像でカードIDを復元できるようにする。
CASE4_TO_CANON = {
    "ATT": PT_ATTACH,
    "EVO": PT_EVOLVE,
    "TEAL": PT_ABILITY,     # みどりのまい: ABILITY[96] (オーガポンex)
    "RIPEN": PT_ABILITY,    # じゅくせいチャージ: ABILITY[150] (カミツオロチex)
    "RET": PT_RETREAT,
    "ATK": PT_ATTACK,
    "END": PT_END,
    # F1 で新設（列挙器にカード使用を取り込む＝視野problemの本体対策）
    "PLAY": PT_PLAY,
    "PICK": PT_SELECT,
}
CASE4_ABILITY_CARD = {"TEAL": 96, "RIPEN": 150}

# ---- 写像2: OptionType名（Coronelマイナー/エンジン）→ 正準トークン ----------
OPTIONTYPE_TO_CANON = {
    "ATTACH": PT_ATTACH,
    "EVOLVE": PT_EVOLVE,
    "ABILITY": PT_ABILITY,
    "PLAY": PT_PLAY,
    "RETREAT": PT_RETREAT,
    "ATTACK": PT_ATTACK,
    "END": PT_END,
    "CARD": PT_SELECT,      # 対象選択・サーチ先選択はすべて CARD 選択肢で来る
}

# ---- 写像3: プランログの action_kind（case1/v10）→ 正準トークン --------------
# "MAIN/PLAY" のように文脈接頭辞が付く。接頭辞を落として写像する。
def from_action_kind(action_kind: str) -> str | None:
    """`MAIN/ATTACK` 等のログ表記 → 正準トークン（未知は None）。"""
    if not action_kind:
        return None
    tail = action_kind.split("/", 1)[-1]
    if tail in CANONICAL_TOKENS:
        return tail
    return OPTIONTYPE_TO_CANON.get(tail) or CASE4_TO_CANON.get(tail)


def from_case4(kind: str) -> str | None:
    """case4 内部行動種 → 正準トークン。"""
    return CASE4_TO_CANON.get(kind)


def token(name: str, arg=None) -> str:
    """正準表記を作る: `ATTACK[195]` / `END`。"""
    return f"{name}[{arg}]" if arg not in (None, "", 0) else name


def parse(tok: str) -> tuple:
    """`ATTACK[195]` → ("ATTACK", "195") / `END` → ("END", None)。"""
    if "[" in tok and tok.endswith("]"):
        h, _, t = tok.partition("[")
        return (h, t[:-1])
    return (tok, None)


def seq_label(tokens) -> str:
    """列ラベル（case4 の `ATT>TEAL>ATK` 記法を正準トークンで）。"""
    return ">".join(tokens) if tokens else "EMPTY"


# ---- カード分類（3系統で重複定義されていた集合を1か所に集約）----------------
# 出典: mine_coronel_plan_teacher.py L64-68 と rulebase_port のカードID定数。
BOSS_ORDERS = 1182
SEARCH_CARDS = frozenset({1094, 1121, 1152, 1127, 1097, 1188, 1122})
#              むしとりセット/ハイパーボール/ポケパッド/テラスタルオーブ/夜のタンカ/暗号マニア/ポケギア
DRAW_SUPPORTERS = frozenset({1227, 1231, 1184})     # リーリエ / ヒカリ / スイレン
DISRUPT_CARDS = frozenset({1213, 1080, 1197})       # ジャッジ / アンフェアスタンプ / サザレ
# F1 でプランの1ステップとして内定させるサーチ札（§2-1。ボスは完全決定論で別枠）
PLANNED_SEARCH = frozenset({1121, 1152, 1097, 1094})  # ハイボ/パッド/夜のタンカ/むしとり

__all__ = [n for n in dir() if n.startswith(("PT_", "CANONICAL", "INTENTS",
                                             "CASE4_", "OPTIONTYPE_", "BOSS_",
                                             "SEARCH_", "DRAW_", "DISRUPT_",
                                             "PLANNED_"))] + [
    "from_action_kind", "from_case4", "token", "parse", "seq_label"]
