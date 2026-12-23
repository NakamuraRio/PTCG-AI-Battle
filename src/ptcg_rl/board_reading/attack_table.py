"""C6 T8（orders REV:4/7/8・D22）: 相手の脅威を束縛する**三層技テーブル**。

**torch 非依存**（numpy も使わない。提出物へインライン同梱できる形）。
正典は `data/raw/JP_Card_Data.csv`（本文を引用してコメントに残す）で、
**記憶からのカード効果記述は禁止**という C6 の規約をここでも守る。

═══════════════════════════════════════════════════════════════════════════
三層の構造（T7 の実測 178,760 攻撃イベントに基づく）
═══════════════════════════════════════════════════════════════════════════

| 層 | 対象 | 中身 | 根拠 |
|---|---|---|---|
| 1 `exact` | 上位39技（**95.07%** を被覆） | 厳密式（基礎/係数式/条件付き/複合） | 使用率センサス |
| 2 `empirical` | 尾部184技（4.9%） | 経験上界（実測max＋観測nに応じた余裕） | 同 |
| 3 `unknown` | 未観測 | 未知フラグ（保守化） | — |

**damage の合成規則（REV:7 でスコープ確定）**

```
main  = (base + Σ 加算修整) × 弱点 − 抵抗          ← 相手のバトルポケモンへ
bench = bench_component                            ← 弱点・抵抗・加算修整を**適用しない**
```

- 加算修整は **26枚**（実測・最大 +120）。「相手のバトルポケモンへのダメージは +N」系で、
  **バトル場への打点にのみ効く**（ベンチ成分には乗らない）
- **軽減39枚は層1では実装しない**（親裁定 REV:7）。脅威の束縛では軽減は下振れ側＝
  入れなくても過大評価する方向にしか外れず保守側で安全。表は status に公開済み
- **ダメカン（damage counter）系は「ダメージ」ではない**ので、弱点・抵抗・加算修整の
  いずれも適用しない（1072 ハンドパワー / 154 ファントムダイブのベンチ成分）

═══════════════════════════════════════════════════════════════════════════
係数の元になる盤面量は**全件が可視**（2026-08-11 確定）
═══════════════════════════════════════════════════════════════════════════

`cg/api.py` の `PlayerState` は `handCount: int`（両者分）と
`hand: list[Card] | None`（**中身だけ**が相手では None）。つまり
**手札の枚数は公開情報**で、中身だけが不可視。C1 が 3,422決定で例外0を確認済み。

したがって層1は**隠れ情報の推定を一切必要としない**。残る不確定性は
(a) 相手の**選択**（608 のトラッシュ枚数 0〜2）と (b) **乱数**（1092 のコイン）だけで、
どちらも [min, max] で束縛する。
"""
from __future__ import annotations

from functools import lru_cache

# ---------------------------------------------------------------- 定数
DMG_COUNTER = 10          # ダメカン1個 = 10ダメージ

# 加算修整の「条件の種類」。盤面から判定するための分類（層1の共有スタック）
COND_ALWAYS = "always"                 # 無条件（自分の場に居るだけ等）
COND_SUBTYPE = "subtype"               # 「自分の◯◯のポケモン」が使うワザ
COND_VS_EX = "vs_ex"                   # 相手のバトル場が ex のとき
COND_VS_EVOLVED = "vs_evolved"         # 相手のバトル場が進化ポケモンのとき
COND_VS_ABILITY = "vs_ability"         # 相手のバトル場が特性を持つとき
COND_SELF_STATE = "self_state"         # 自分の状態（ダメカン数・エネ種類等）
COND_TURN_LOCAL = "turn_local"         # その番だけ（サポート/グッズ）

#: **サブタイプ照合は英語名で行う**（罠・実測で踏んだ）。
#: 本文の引用は正典（JP_Card_Data.csv）の日本語だが、実行時に照合する
#: `cards[].name` は **SDK の英語名**（例 "Hop's Phantump"）。日本語の「ホップの」で
#: 照合すると**永久に一致せず**、修整が全く効かないまま静かに過小評価する
#: （照合で残差 +90 = ホップ系3枚ぶんが丸ごと欠落する形で顕在化した）。
#: **アポストロフィの表記が混在している**（罠・実測で3度目に踏んだ）。
#: `Hop's Phantump` は ASCII の `'` だが `Iono’s Voltorb` は U+2019 の `’`。
#: 素朴に ASCII で照合すると Iono 系だけ**永久に一致せず**、係数が 0 になって
#: 静かに過小評価する（実測: 363 チェインボルトが 0% になった。式自体は正しかった）。
#: 照合は必ず `_norm()` を通すこと。
_APOS = "\u2019\u02bc\u2018`'"


def _norm(x: str) -> str:
    """カード名の照合用の正規化（アポストロフィの異体を1つに畳む）。"""
    out = x or ""
    for ch in _APOS:
        out = out.replace(ch, "'")
    return out


SUBTYPE_EN = {"ホップの": "Hop's", "シロナの": "Cynthia's",
              "ロケット団の": "Team Rocket's", "マリィの": "Marnie's",
              "ナンジャモの": "Iono's"}

#: 加算修整テーブル（26枚・T7 のプール走査＝陽性対照 1171/1255/304 で検証済み）。
#: `applies_to` は "active" 固定（本文が「相手のバトルポケモンへのダメージ」）。
#: `source` は tool / stadium / ability / supporter / item。
#: **本文は JP_Card_Data.csv からの引用**（要約していない）。
ADD_MODIFIERS: dict[int, dict] = {
    49:   {"self_only": True, "n": 120, "source": "ability", "cond": COND_SELF_STATE,
           "text": "自分の番に1回使える。このポケモンにダメカンを5個のせる。その場合、この番、"
                   "このポケモンが使うワザの、相手のバトルポケモンへのダメージは「+120」される。"},
    439:  {"self_only": True, "n": 120, "source": "ability", "cond": COND_SELF_STATE,
           "text": "このポケモンにダメカンが2個以上のっているなら、このポケモンが使うワザの、"
                   "相手のバトルポケモンへのダメージは「+120」される。"},
    829:  {"self_only": True, "n": 120, "source": "ability", "cond": COND_SUBTYPE, "board_dark_mega": True,
           "text": "自分の場に【悪】タイプの「メガシンカ【ex】」がいるなら、このポケモンが使う"
                   "ワザの、相手のバトルポケモンへのダメージは「+120」される。"},
    116:  {"self_only": True, "n": 100, "source": "ability", "cond": COND_SELF_STATE,
           "text": "このポケモンに【悪】エネルギーがついているなら、このポケモンの最大HPは"
                   "「+100」され、このポケモンが使うワザの、相手のバトルポケモンへのダメージは"
                   "「+100」される。"},
    525:  {"self_only": True, "n": 80, "source": "ability", "cond": COND_TURN_LOCAL,
           "text": "次の自分の番、このポケモンの「エコーボイス」のダメージは「+80」される。"},
    126:  {"self_only": True, "n": 50, "source": "ability", "cond": COND_VS_ABILITY,
           "text": "このポケモンが使うワザの、相手のバトル場の特性を持つポケモンへのダメージは"
                   "「+50」される。"},
    1158: {"n": 50, "source": "tool", "cond": COND_VS_EX,
           "text": "このカードをつけているポケモンが使うワザの、相手のバトル場の"
                   "「ポケモン【ex】」へのダメージは「+50」される。"},
    1178: {"n": 50, "source": "tool", "cond": COND_VS_EX,
           "text": "このカードをつけている「ピカチュウ【ex】」が使うワザの、相手のバトル場の"
                   "「ポケモン【ex】」へのダメージは「+50」される。"},
    1162: {"n": 40, "source": "tool", "cond": COND_SUBTYPE,
           "text": "このカードをつけている【どく】のポケモンが使うワザの、"
                   "相手のバトルポケモンへのダメージは「+40」される。"},
    1211: {"n": 40, "source": "supporter", "cond": COND_VS_EX,
           "text": "この番、自分のポケモンが使うワザの、相手のバトル場の「ポケモン【ex】」への"
                   "ダメージは「+40」される。"},
    155:  {"n": 30, "source": "ability", "cond": COND_VS_EVOLVED,
           "text": "このポケモンがいるかぎり、自分のポケモンが使うワザの、"
                   "相手のバトル場の進化ポケモンへのダメージは「+30」される。"},
    304:  {"n": 30, "source": "ability", "cond": COND_SUBTYPE, "subtype": "ホップの",
           "no_stack": True,
           "text": "このポケモンがいるかぎり、自分の「ホップのポケモン」が使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。この効果は、この特性を"
                   "持つポケモンが何匹いても、重ならない。"},
    342:  {"n": 30, "source": "ability", "cond": COND_SUBTYPE, "subtype": "シロナの",
           "text": "このポケモンがいるかぎり、自分の「シロナのポケモン」が使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。"},
    685:  {"n": 30, "source": "ability", "cond": COND_SUBTYPE, "energy_types": (6,),
           "text": "このポケモンがいるかぎり、自分の【闘】ポケモンが使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。"},
    1141: {"n": 30, "source": "item", "cond": COND_TURN_LOCAL,
           "text": "この番、自分の【闘】ポケモンが使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。"},
    1171: {"n": 30, "source": "tool", "cond": COND_SUBTYPE, "subtype": "ホップの",
           "text": "このカードをつけている「ホップのポケモン」は、ワザを使うためのエネルギーが"
                   "【無】エネルギー1個ぶん少なくなり、そのポケモンが使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。"},
    1175: {"n": 30, "source": "tool", "cond": COND_VS_EX,
           "text": "このカードをつけているポケモン（「ルールを持つポケモン」をのぞく）が使う"
                   "ワザの、相手のバトル場の「ポケモン【ex】」へのダメージは「+30」される。"},
    1191: {"n": 30, "source": "supporter", "cond": COND_TURN_LOCAL,
           "text": "◆この番、自分のポケモンが使うワザの、相手のバトル場の…ダメージは"
                   "「+30」される。"},
    1255: {"n": 30, "source": "stadium", "cond": COND_SUBTYPE, "subtype": "ホップの",
           "text": "おたがいの「ホップのポケモン」が使うワザの、"
                   "相手のバトルポケモンへのダメージは「+30」される。"},
}
#: ═══ ダメージ**軽減**（−N）39枚 — **データのみ。層1では適用しない** ═══
#:
#: 親裁定 REV:7:「軽減39枚は下振れ側。束縛としては保守側で安全なので層1の実装対象から
#: 外す。ただし表としては作って公開すること（C3 の期待値側＝誤警報削減に使う）」。
#: **ここに置いてあるのは表であって実装ではない**。`threat_damage` はこの表を読まない。
#:
#: C7 の全コーパス照合で、**層1の残差 −30 の主機構がこの表の 1244 フルメタルラボ**
#: （鋼ポケモンが受けるダメージ −30）であることが確定した。
#: `scripts/run_attack_table_verify.py` が残差の機構分類にこの表を使う。
#: `scope`: self=自分だけ / side=自分の場の一部 / active=バトル場にいる限り / any。
SUB_MODIFIERS: dict[int, dict] = {
    316:  {"n": 100, "source": "attack",  "scope": "attacker"},   # ニンフィアex: 受けた側の技-100
    175:  {"n": 60,  "source": "ability", "scope": "side"},       # バッフロン(2匹条件)
    298:  {"n": 60,  "source": "attack",  "scope": "self"},       # ホップのアーマーガア
    835:  {"n": 60,  "source": "attack",  "scope": "self"},       # エンペルトex
    1164: {"n": 60,  "source": "tool",    "scope": "self"},       # ウタンのみ(超から)
    1170: {"n": 60,  "source": "tool",    "scope": "self"},       # ハバンのみ(竜から)
    84:   {"n": 50,  "source": "attack",  "scope": "self"},       # ハッサムex
    407:  {"n": 50,  "source": "attack",  "scope": "self"},       # ロケット団のファイヤーex
    988:  {"n": 50,  "source": "attack",  "scope": "self"},       # レジスチルex
    1033: {"n": 50,  "source": "ability", "scope": "side"},       # アマルルガ(水エネ付き)
    1179: {"n": 50,  "source": "tool",    "scope": "self"},       # ぶあついうろこ
    591:  {"n": 40,  "source": "attack",  "scope": "self"},       # シンボラー
    68:   {"n": 30,  "source": "attack",  "scope": "self"},       # タネボー
    143:  {"n": 30,  "source": "attack",  "scope": "self"},       # ブロロン
    301:  {"n": 30,  "source": "attack",  "scope": "self"},       # コモルー
    383:  {"n": 30,  "source": "ability", "scope": "self"},       # バンバドロ
    547:  {"n": 30,  "source": "attack",  "scope": "self"},       # ゲノセクトex
    631:  {"n": 30,  "source": "ability", "scope": "self"},       # バッフロンex
    637:  {"n": 30,  "source": "ability", "scope": "side"},       # ダイゴのメレシー
    654:  {"n": 30,  "source": "attack",  "scope": "self"},       # ナッシー
    716:  {"n": 30,  "source": "ability", "scope": "active"},     # カエンジシ
    723:  {"n": 30,  "source": "attack",  "scope": "self"},       # メガユキノオーex
    766:  {"n": 30,  "source": "ability", "scope": "self"},       # メガディアンシーex
    799:  {"n": 30,  "source": "ability", "scope": "self"},       # ジュゴン(炎/水から)
    809:  {"n": 30,  "source": "attack",  "scope": "attacker"},   # パモ
    1056: {"n": 30,  "source": "attack",  "scope": "self"},       # メガジガルデex
    1140: {"n": 30,  "source": "item",    "scope": "side"},       # アイアンディフェンダー
    1150: {"n": 30,  "source": "ability", "scope": "active"},     # 古びたアゴの化石
    1177: {"n": 30,  "source": "tool",    "scope": "self"},       # せいなるおまもり
    1244: {"n": 30,  "source": "stadium", "scope": "any"},        # フルメタルラボ(鋼)
    1258: {"n": 30,  "source": "stadium", "scope": "any"},        # いしのどうくつ(ダイゴの)
    307:  {"n": 20,  "source": "attack",  "scope": "attacker"},   # ホップのココガラ
    622:  {"n": 20,  "source": "attack",  "scope": "self"},       # ギギアル
    623:  {"n": 20,  "source": "ability", "scope": "side"},       # ギギギアル(鋼エネ付き)
    758:  {"n": 20,  "source": "attack",  "scope": "attacker"},   # ミミロル
    888:  {"n": 20,  "source": "attack",  "scope": "self"},       # トロッゴン
    917:  {"n": 20,  "source": "attack",  "scope": "attacker"},   # チコリータ
    415:  {"n": 10,  "source": "attack",  "scope": "self"},       # パールル
    621:  {"n": 10,  "source": "attack",  "scope": "self"},       # ギアル
}

#: 上表に載せきれていない残り（+50/+100 の「次の自分の番」系など）。
#: 走査で26枚を確認しているが、**条件が1ターン限定で観測から復元できないもの**は
#: 層1では 0 として扱い、経験上界側に委ねる（保守側）。該当: 869 / 188 / 898 / 1178 の一部。
ADD_MODIFIERS_DEFERRED = (869, 188, 898)


# ---------------------------------------------------------------- 層1の式
#
# `formula(view)` は次を受け取る辞書だけで計算する（obs から作る・下記 board_view）:
#   attacker_hand      攻撃側の手札枚数        （`handCount`・**可視**）
#   attacker_bench     攻撃側のベンチ数
#   attacker_damage    攻撃ポケモン自身の被ダメージ量（`maxHp − hp`）
#   attacker_subtype_n 攻撃側の場の特定サブタイプのポケモン数
#   attacker_energy_n  攻撃側の場の特定色エネ総数
#   defender_hand      防御側の手札枚数
#   defender_prizes    防御側のサイド残枚数
#
# 返り値は (main_base, bench, note) の3つ組。main_base に加算修整と弱点を後段で掛ける。

def _f_1072(v: dict) -> tuple[int, int, str]:
    """ハンドパワー（フーディン743）: 自分の手札の枚数×2個ぶんのダメカンを相手のバトル場へ。

    ダメカンなので**弱点・抵抗・加算修整のいずれも適用しない**。
    """
    return (DMG_COUNTER * 2 * int(v.get("attacker_hand", 0)), 0, "damage_counter")


def _f_560(v: dict) -> tuple[int, int, str]:
    """ロケットラッシュ（ロケット団のワナイダー401）: 場の「ロケット団のポケモン」数×30。

    サブタイプは `board_view(subtype_hint="ロケット団の")` で数える（英語名 "Team Rocket's"
    へ変換して照合）。単色デッキでは「場の全ポケモン数」と一致するが、混成では違う。
    """
    return (30 * int(v.get("attacker_subtype_n", 0)), 0, "")


def _f_115(v: dict) -> tuple[int, int, str]:
    """ともだちのわ（カミッチュ93・**当方の札**）: 自分のベンチ数×20。"""
    return (20 * int(v.get("attacker_bench", 0)), 0, "")


def _f_224(v: dict) -> tuple[int, int, str]:
    """レイジングハンマー（ジュラルドン169）: 80 ＋ 自分にのっているダメカン数×10。"""
    dc = int(v.get("attacker_damage", 0)) // DMG_COUNTER
    return (80 + 10 * dc, 0, "")


def _f_1240(v: dict) -> tuple[int, int, str]:
    """うらみぶし（メガユキメノコex861）: 相手の手札枚数×50（＝**自分の**手札枚数）。"""
    return (50 * int(v.get("defender_hand", 0)), 0, "")


def _f_363(v: dict) -> tuple[int, int, str]:
    """チェインボルト（ナンジャモのビリリダマ265）: 20 ＋ 自分の「ナンジャモのポケモン」
    全員についている【雷】エネの数×20。"""
    return (20 + 20 * int(v.get("attacker_energy_n", 0)), 0, "")


def _f_608(v: dict) -> tuple[int, int, str]:
    """イレイザーボール（ロケット団のミュウツーex431）: 160 ＋ トラッシュしたベンチのエネ
    枚数（0〜2）×60。本文 "You **may** discard up to 2 Energy from your Benched Pokémon."

    **枚数は相手の選択**なので点予測できない。既定は **k=0**（実測の最頻値）。
    上界は `BOUND_FLAGS` が k=2 を渡す（`main_bound` 側）。
    ★C7 訂正: 既定を上界の k=2 にしていたため点予測が **0.0%（n=2,316）** だった。
    実測は 2,237/2,316 = 96.6% が k=0（＝相手はほぼ捨てない）。
    """
    k = int(v.get("erasure_discards", 0))
    return (160 + 60 * min(2, max(0, k)), 0, "opponent_choice")


def _f_1092(v: dict) -> tuple[int, int, str]:
    """マシンガンコンボ（メガガルーラex756）: 200 ＋ 表が出続けた回数×50（上限なし）。
    本文 "Flip a coin until you get tails. This attack does 50 more damage for each heads."

    **乱数依存**なので点予測は原理的に不可。既定は **0回**（最頻値・実測 49.2%）。
    上界は層2の経験上界（実測 max 750 = 200+50×11）を `threat_damage` が合成する。
    ★C7 訂正: 既定が 1回だったため点一致 23.6%（n=5,421）。0回で 49.2% になる。
    """
    return (200 + 50 * int(v.get("coin_heads", 0)), 0, "coin")


def _f_1267(v: dict) -> tuple[int, int, str]:
    """ホラーリベンジ（ホップのオーロット879）: 30。前の相手の番にワザのダメージで
    自分の「ホップのポケモン」がきぜつしていたなら +100。"""
    bonus = 100 if v.get("attacker_ko_last_turn") else 0
    return (30 + bonus, 0, "")


def _f_433(v: dict) -> tuple[int, int, str]:
    """きまぐれスピット（ホップのウッウ311）: 120。相手のサイド残が4枚・3枚でないなら失敗。"""
    p = int(v.get("defender_prizes", -1))
    return ((120 if p in (3, 4) else 0), 0, "conditional_fail")


def _f_980(v: dict) -> tuple[int, int, str]:
    """コスモビーム（ソルロック676）: 70。ベンチに「ルナトーン」がいないなら失敗。
    **このワザのダメージは弱点・抵抗力を計算しない**。"""
    ok = bool(v.get("attacker_has_lunatone", True))
    return ((70 if ok else 0), 0, "no_weakness")


def _f_937(v: dict) -> tuple[int, int, str]:
    """シャドーバレット（マリィのオーロンゲex648）: 180 ＋ 相手のベンチ1匹にも30。"""
    return (180, 30, "composite")


def _f_154(v: dict) -> tuple[int, int, str]:
    """ファントムダイブ（ドラパルトex121）: 200 ＋ ダメカン6個を相手のベンチへ。"""
    return (200, 6 * DMG_COUNTER, "composite;bench_is_counters")


def _f_1487(v: dict) -> tuple[int, int, str]:
    """ジェッティングブロー: 120 ＋ 相手のベンチ1匹にも50。"""
    return (120, 50, "composite")


def _f_583(v: dict) -> tuple[int, int, str]:
    """ダークフロスト（ロケット団のファイヤーex414）: 60。

    「このポケモンに『ロケット団エネルギー』がついているなら、60ダメージ追加。」
    （JP_Card_Data.csv 引用）。**ついている特殊エネのカードIDで判定できる**ので
    観測から厳密に決まる（15 = ロケット団エネルギー）。
    """
    return (60 + (60 if v.get("attacker_has_rocket_energy") else 0), 0, "")


def _f_183(v: dict) -> tuple[int, int, str]:
    """クルーエルアロー（キチキギスex140・**当方の札**）: 相手のポケモン1匹に100。
    ベンチは弱点・抵抗力を計算しない。"""
    return (100, 0, "snipe")


#: 層1の式表（上位10技＋複合3件＋条件付き3件）。値は
#: (formula, printed, cost, name, kind)。`kind` は報告とT9の分類に使う。
LAYER1: dict[int, dict] = {
    1072: {"f": _f_1072, "printed": 0,   "kind": "scaling",     "name": "ハンドパワー"},
    937:  {"f": _f_937,  "printed": 180, "kind": "composite",   "name": "シャドーバレット"},
    560:  {"f": _f_560,  "printed": 0,   "kind": "scaling",     "name": "ロケットラッシュ"},
    479:  {"f": None,    "printed": 120, "kind": "fixed",       "name": "グレートシザー"},
    1267: {"f": _f_1267, "printed": 30,  "kind": "conditional", "name": "ホラーリベンジ"},
    1266: {"f": None,    "printed": 10,  "kind": "fixed",       "name": "はねてかわす"},
    608:  {"f": _f_608,  "printed": 160, "kind": "scaling",     "name": "イレイザーボール"},
    253:  {"f": None,    "printed": 220, "kind": "fixed",       "name": "メタルディフェンダー"},
    1092: {"f": _f_1092, "printed": 200, "kind": "coin",        "name": "マシンガンコンボ"},
    154:  {"f": _f_154,  "printed": 200, "kind": "composite",   "name": "ファントムダイブ"},
    # --- 上位10の外だが式が確定しているもの（T8 の拡張分）---
    1487: {"f": _f_1487, "printed": 120, "kind": "composite",   "name": "ジェッティングブロー"},
    115:  {"f": _f_115,  "printed": 0,   "kind": "scaling",     "name": "ともだちのわ"},
    224:  {"f": _f_224,  "printed": 80,  "kind": "scaling",     "name": "レイジングハンマー"},
    1240: {"f": _f_1240, "printed": 0,   "kind": "scaling",     "name": "うらみぶし"},
    363:  {"f": _f_363,  "printed": 20,  "kind": "scaling",     "name": "チェインボルト"},
    433:  {"f": _f_433,  "printed": 120, "kind": "conditional", "name": "きまぐれスピット"},
    980:  {"f": _f_980,  "printed": 70,  "kind": "conditional", "name": "コスモビーム"},
    183:  {"f": _f_183,  "printed": 0,   "kind": "snipe",       "name": "クルーエルアロー"},
    # ─── C7（orders REV:11・残タスク5）: 上位39技へ拡張した21件 ───────────────
    # 本文は全件 JP_Card_Data.csv / SDK の attack.text で確認した。
    # 18件は「印刷値どおり＋共有修整スタック＋弱点」で表現でき、個別の式は要らない
    # （実測の p50 が印刷値と一致し、max が印刷値×2＋修整で説明できることを確認済み）。
    1071: {"f": None,    "printed": 30,  "kind": "fixed",       "name": "ちょうねんりき"},
    323:  {"f": None,    "printed": 10,  "kind": "fixed",       "name": "むずむずかふん"},
    982:  {"f": None,    "printed": 130, "kind": "fixed",       "name": "はどうづき"},
    1070: {"f": None,    "printed": 10,  "kind": "fixed",       "name": "テレポートアタック"},
    531:  {"f": None,    "printed": 100, "kind": "fixed",       "name": "スクリューダイブ"},
    478:  {"f": None,    "printed": 0,   "kind": "fixed",       "name": "しんかのおこう"},
    965:  {"f": None,    "printed": 50,  "kind": "fixed",       "name": "フレアターボ"},
    559:  {"f": None,    "printed": 30,  "kind": "fixed",       "name": "とっしん"},
    223:  {"f": None,    "printed": 30,  "kind": "fixed",       "name": "ぶちかます"},
    983:  {"f": None,    "printed": 270, "kind": "fixed",       "name": "メガブレイブ"},
    1353: {"f": None,    "printed": 60,  "kind": "fixed",       "name": "とうけつファング"},
    215:  {"f": None,    "printed": 0,   "kind": "fixed",       "name": "フラワーシャワー"},
    1488: {"f": None,    "printed": 210, "kind": "fixed",       "name": "ネビュラビーム"},
    1268: {"f": None,    "printed": 90,  "kind": "fixed",       "name": "おいつめる"},
    934:  {"f": None,    "printed": 0,   "kind": "fixed",       "name": "かすめとる"},
    716:  {"f": None,    "printed": 10,  "kind": "fixed",       "name": "はなみずまみれ"},
    147:  {"f": None,    "printed": 70,  "kind": "fixed",       "name": "グッドパンチ"},
    583:  {"f": _f_583,  "printed": 60,  "kind": "conditional", "name": "ダークフロスト"},
    936:  {"f": None,    "printed": 60,  "kind": "fixed",       "name": "どつく"},
    153:  {"f": None,    "printed": 70,  "kind": "fixed",       "name": "ジェットヘッド"},
    652:  {"f": None,    "printed": 0,   "kind": "fixed",       "name": "いちゃもん"},
}

#: 本文が「このワザのダメージは**弱点・抵抗力**を計算しない」と明記する技。
#: ★C7 訂正: **加算修整は乗る**。本文が否定しているのは弱点・抵抗力だけで、
#: 「相手のバトルポケモンへのダメージは +N」系の修整までは否定していない。
#: 旧実装はこの集合の技で `add` ごと 0 にしていた（980 の残差 +30/+60/+90 の一因）。
#: 183 クルーエルアロー は本文が「**ベンチは**弱点・抵抗力を計算しない」なので、
#: **バトル場を撃つときは弱点が乗る**（`threat_bound` はバトル場への打点を返すので除外しない）。
NO_WEAKNESS = frozenset({980, 1488, 148})

#: ダメカン（damage counter）を置く技。**「ダメージ」ではない**ので
#: 弱点・抵抗・加算修整のいずれも適用しない（1072 ハンドパワー / 154 のベンチ成分）。
NO_MODIFIER = frozenset({1072})

#: 「このワザのダメージは、**相手のバトルポケモンにかかっている効果**を計算しない」技。
#: 本文（SDK attack.text）:
#:   479  Superb Scissors "isn't affected by any effects on your opponent's Active Pokémon"
#:   1488 Nebula Beam / 148 Demolish  同上（＋弱点・抵抗も計算しない）
#: **軽減（`SUB_MODIFIERS`）を受けない**ので `main_expected` でも引かない。
#: これは推測ではなく実測とも整合する: 479 は 9,800件で一致率 **100.00%** であり、
#: 他の技を 30 過大にしていた 1244 フルメタルラボの影響を1件も受けていない。
IGNORE_DEFENDER_EFFECTS = frozenset({479, 1488, 148})

#: **ワザをコピーするポケモン**。場にいると「そのカードが持つ技」だけでは脅威を列挙できない。
#: 本文（JP_Card_Data.csv 引用）:
#:   434 ロケット団のミミッキュ「相手のバトル場の『テラスタル』のポケモンが持つワザを1つ選び、
#:       このワザとして使う」＝**こちらの技をそのまま撃ってくる**
#:   163 ヤドキング「山札を上から1枚トラッシュし、…そのポケモンが持っているワザを…使う」
#:   293 Nのゾロアークex「自分のベンチの『Nのポケモン』が持つワザを1つ選び、…使う」
#: T9-③（使われた技が usable_now か）の違反275件のうち **272件がこの3枚**だった。
#: `threat_bound` はこれらが相手のバトル場にいるとき `has_unknown` を立てる（保守化）。
COPY_ATTACK_CARDS = frozenset({434, 163, 293})

#: 相手の**選択**・**乱数**で決まる技の「上界側」の引数（`main_bound` の計算に使う）。
#: 点推定（`main`）は各式の既定＝実測の最頻値を使う。
BOUND_FLAGS: dict[int, dict] = {
    608: {"erasure_discards": 2},          # 捨てられる最大枚数
}

#: 特性を消すスタジアム。**1256 ロケット団の監視塔**:
#: 「おたがいの場の【無】ポケモン全員の特性は、すべてなくなる。」（JP_Card_Data.csv 引用）
#: これが出ていると、【無】ポケモンの**特性由来**の加算修整（例: 304 ホップのカビゴンの
#: ふとっぱら +30）は効かない。★C7 が照合の残差 −30 から発見した機構。
ABILITY_LOCK_STADIUM = {1256: {"energy_type": 0}}      # 0 = COLORLESS


@lru_cache(maxsize=1)
def _tables():
    from ..envs import sdk_adapter
    return sdk_adapter.card_table(), sdk_adapter.attack_table()


# ---------------------------------------------------------------- 盤面ビュー

#: 技ごとの「係数が数える対象」。board_view がこれを見て集計する。
COEFF_TARGET = {
    560:  {"subtype": "ロケット団の"},
    363:  {"subtype": "ナンジャモの", "energy": 4},     # 4 = LIGHTNING
}


def board_view(obs: dict, attacker_side: int, attack_id: int,
               subtype_hint: str | None = None) -> dict:
    """層1の式が必要とする盤面量だけを obs から抜く（**全件が可視**）。

    `attacker_side` は攻撃する側のプレイヤー番号。相手が攻撃する場合も
    `handCount` は公開情報なのでそのまま読める。
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return {}
    ap = players[attacker_side]
    dp = players[1 - attacker_side]
    a_arr = ap.get("active") or []
    a_act = a_arr[0] if a_arr else None
    bench = [b for b in (ap.get("bench") or []) if b]
    v = {
        "attacker_hand": int(ap.get("handCount", 0) or 0),
        "attacker_bench": len(bench),
        "attacker_damage": (int(a_act.get("maxHp", 0) or 0)
                            - int(a_act.get("hp", 0) or 0)) if a_act else 0,
        "defender_hand": int(dp.get("handCount", 0) or 0),
        "defender_prizes": len(dp.get("prize") or []),
    }
    cards, _ = _tables()
    mons = ([a_act] if a_act else []) + bench
    tgt = COEFF_TARGET.get(int(attack_id), {})
    sub = subtype_hint or tgt.get("subtype")
    def _nm(m):
        i = int(m.get("id", 0))
        return _norm(cards[i].name if i in cards else "")
    if sub:
        en = _norm(SUBTYPE_EN.get(sub, sub))
        sub_mons = [m for m in mons if en in _nm(m)]
    else:
        sub_mons = mons
    v["attacker_subtype_n"] = len(sub_mons)
    ecolor = tgt.get("energy")
    if ecolor is None:
        v["attacker_energy_n"] = sum(len(m.get("energies") or []) for m in mons)
    else:
        v["attacker_energy_n"] = sum(
            1 for m in sub_mons for e in (m.get("energies") or [])
            if int(e) == int(ecolor))
    v["attacker_has_lunatone"] = any(
        int(m.get("id", 0)) == 675 for m in bench)      # 675 = ルナトーン
    # 583 ダークフロスト: 攻撃ポケモンに「ロケット団エネルギー」(15) がついているか。
    # `energyCards` は**ついているエネのカードID**なので特殊エネを厳密に判定できる。
    v["attacker_has_rocket_energy"] = any(
        int((e or {}).get("id", 0)) == 15
        for e in ((a_act or {}).get("energyCards") or []))
    return v


def mons_of(obs: dict, side: int) -> list[dict]:
    """side 側の場のポケモン（バトル場＋ベンチ）。"""
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) <= side:
        return []
    p = players[side]
    arr = p.get("active") or []
    return ([arr[0]] if arr and arr[0] else []) + [b for b in (p.get("bench") or []) if b]


def _modifier_applies(cid: int, mod: dict, obs: dict, attacker_side: int) -> bool:
    """加算修整の**条件**を盤面から判定する。

    条件を見ずに「カードが場にあれば足す」とすると過大評価する。
    実測でこれが最大の誤差源だった（照合の残差 `−30` が全技に出た。例:
    ハロンタウン(1255) は「おたがいの**ホップの**ポケモンが使うワザ」限定なのに、
    ホップ以外の攻撃にも +30 していた）。
    """
    cards, _ = _tables()
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    ap, dp = players[attacker_side], players[1 - attacker_side]
    a_arr = ap.get("active") or []
    a_act = a_arr[0] if a_arr else None
    if a_act is None:
        return False
    a_cd = cards.get(int(a_act.get("id", 0)))
    d_arr = dp.get("active") or []
    d_act = d_arr[0] if d_arr else None
    d_cd = cards.get(int(d_act.get("id", 0))) if d_act else None
    cond = mod.get("cond")

    if cond == COND_SUBTYPE:
        sub = mod.get("subtype")
        if sub:
            # 攻撃しているポケモン自身がそのサブタイプであること。
            # **英語名で照合する**（SUBTYPE_EN のコメント参照）
            en = _norm(SUBTYPE_EN.get(sub, sub))
            return bool(a_cd is not None and en in _norm(a_cd.name))
        # ★C7: **型条件は盤面から確定できる**（`energyType`）。旧実装は一律 False に
        # していたため、982 はどうづき / 983 メガブレイブ（メガルカリオex＝【闘】）で
        # 残差 +30/+60/+90 が出ていた（過小評価＝逃げ信号で最も危険な向き）。
        et = mod.get("energy_types")
        if et:
            if a_cd is None or int(getattr(a_cd, "energyType", -1)) not in et:
                return False
            if mod.get("require_evolved") and not (getattr(a_cd, "stage1", False)
                                                   or getattr(a_cd, "stage2", False)):
                return False
            return True
        if mod.get("board_dark_mega"):
            # 829 ハブネーク:「自分の場に【悪】タイプの『メガシンカ【ex】』がいるなら」
            for m in mons_of(obs, attacker_side):
                cd = cards.get(int(m.get("id", 0)))
                if (cd is not None and int(getattr(cd, "energyType", -1)) == 7
                        and getattr(cd, "megaEx", False)):
                    return True
            return False
        return False          # 判定できない条件は 0（上界側で拾う）
    if cond == COND_VS_EX:
        return bool(d_cd is not None and (getattr(d_cd, "ex", False)
                                          or getattr(d_cd, "megaEx", False)))
    if cond == COND_VS_EVOLVED:
        return bool(d_cd is not None and (getattr(d_cd, "stage1", False)
                                          or getattr(d_cd, "stage2", False)))
    if cond == COND_VS_ABILITY:
        return bool(d_cd is not None and (d_cd.skills or []))
    if cond == COND_SELF_STATE:
        # ★C7: 「自分の状態」は**盤面から確定できるものが混ざっている**ので、
        # 一律 False にすると過小評価する（147 グッドパンチの実測 p50 が
        # 印刷70に対し170＝+100 だったのがこれ）。確定できるものだけ実装する。
        handler = _SELF_STATE.get(cid)
        if handler is not None:
            return bool(handler(a_act, a_cd, ap, cards))
        return False          # 復元できないもの（49 オーダイル等）は 0・上界側で拾う
    if cond == COND_TURN_LOCAL:
        return False          # その番だけの札は静的な盤面に痕跡が無い → 0（保守化）
    return cond == COND_ALWAYS


def _self_116(a_act, a_cd, ap, cards) -> bool:
    """116 イイネイヌ:「このポケモンに【悪】エネルギーがついているなら…+100」。

    条件は**攻撃しているのが 116 自身**であること＋悪エネがついていること。
    悪を供給するのは DARKNESS(7) と TEAM_ROCKET(11=【超】【悪】) と RAINBOW(10)。
    """
    if a_act is None or int(a_act.get("id", 0)) != 116:
        return False
    return any(int(e) in (7, 10, 11) for e in (a_act.get("energies") or []))


def _self_439(a_act, a_cd, ap, cards) -> bool:
    """439 コノヨザル:「このポケモンにダメカンが2個以上のっているなら…+120」。"""
    if a_act is None or int(a_act.get("id", 0)) != 439:
        return False
    dmg = int(a_act.get("maxHp", 0) or 0) - int(a_act.get("hp", 0) or 0)
    return dmg >= 2 * DMG_COUNTER


#: `COND_SELF_STATE` のうち**観測から確定できる**もの。ここに無いものは 0（保守化）。
_SELF_STATE = {116: _self_116, 439: _self_439}


def additive_bonus(obs: dict, attacker_side: int,
                   check_conditions: bool = True) -> tuple[int, list[int]]:
    """加算修整の合計と、効いたカードIDの一覧。

    `check_conditions=True`（点推定用）… 条件を盤面で判定して満たすものだけ足す。
    `check_conditions=False`（**上界用**）… 場にある修整を無条件に全部足す。
    脅威の束縛では上界側を、T9 の厳密照合では点推定側を使う（親裁定 REV:5 の要求2）。

    **重ならない**規定のある特性（304 等）は同一IDを1回だけ数える。
    条件が1ターン限定で観測から復元できないもの（`ADD_MODIFIERS_DEFERRED`）は
    0 として扱い、経験上界側に委ねる（保守側）。
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return (0, [])
    ap = players[attacker_side]
    # **枚数を数える**（`set` ではない）。カード本文に「この効果は、この特性を持つ
    # ポケモンが何匹いても、重ならない」と書いてあるものだけが1回きりで、
    # 書いていないものは**場にある枚数ぶん重なる**。
    # ★C7 が実測から発見: 531 スクリューダイブ（シロナのロズレイド342 が複数体）で
    # 一致率が 22.87% しかなく、残差 +30/+60 が「2体目・3体目のぶん」だった。
    # `set` で潰していたので**静かに過小評価**していた（逃げ信号で最も危険な向き）。
    ids: list[int] = []
    a_arr = ap.get("active") or []
    a_act = a_arr[0] if a_arr else None
    mons = ([a_act] if a_act else []) + [b for b in (ap.get("bench") or []) if b]
    # **特性は場に居れば効く / 道具は「つけているポケモン」にしか効く**。
    # ベンチのポケモンが持っている道具を数えると過大評価する（実測の残差 −30/−60）。
    for m in mons:
        ids.append(int(m.get("id", 0)))
    if a_act is not None:
        for t in (a_act.get("tools") or []):
            if t:
                ids.append(int(t.get("id", 0)))
    for st in (cur.get("stadium") or []):
        if st:
            ids.append(int(st.get("id", 0)))
    # **特性を消すスタジアム**が出ているかを先に判定する（1256 ロケット団の監視塔）。
    # 効いている間、その色のポケモンの**特性由来**の修整は存在しない。
    lock_types: set[int] = set()
    for st in (cur.get("stadium") or []):
        rule = ABILITY_LOCK_STADIUM.get(int((st or {}).get("id", 0)))
        if rule:
            lock_types.add(int(rule["energy_type"]))
    cards, _ = _tables() if lock_types else (None, None)

    total = 0
    hit: list[int] = []
    seen_no_stack: set[int] = set()
    for cid in sorted(ids):
        mod = ADD_MODIFIERS.get(cid)
        if not mod or cid in ADD_MODIFIERS_DEFERRED:
            continue
        if mod.get("self_only"):
            # 本文が「**このポケモン**が使うワザの…」= 攻撃しているポケモン自身の効果。
            # 場に同名が複数いても重ならないし、他のポケモンの攻撃には乗らない。
            # ★C7: 重ね掛け対応を入れた直後に 147 グッドパンチが 97.1% → 60% 台へ落ちて
            # 発覚した（イイネイヌ116 が2体いると +200 してしまう）。実測が無ければ
            # 「重ね掛けを実装して良くなった」で終わっていた。
            if a_act is None or int(a_act.get("id", 0)) != cid:
                continue
            if cid in seen_no_stack:
                continue
            seen_no_stack.add(cid)
        if mod.get("no_stack"):
            if cid in seen_no_stack:
                continue                    # 「何匹いても重ならない」（本文の明記）
            seen_no_stack.add(cid)
        if lock_types and mod.get("source") == "ability":
            cd = cards.get(cid) if cards else None
            if cd is not None and int(getattr(cd, "energyType", -1)) in lock_types:
                continue                    # 特性が消えている＝この修整は存在しない
        if check_conditions and not _modifier_applies(cid, mod, obs, attacker_side):
            continue
        total += int(mod["n"])
        hit.append(cid)
    return (total, hit)


def threat_damage(obs: dict, attacker_side: int, attack_id: int,
                  apply_weakness: bool = True,
                  flags: dict | None = None) -> dict:
    """相手の技1本が**自分のバトル場**へ与える打点（層1）。

    返り値: {"main": int, "bench": int, "base": int, "add": int,
             "modifiers": [cardId…], "kind": str, "layer": "exact"|…}
    """
    ent = LAYER1.get(int(attack_id))
    _cards, attacks = _tables()
    a = attacks.get(int(attack_id))
    if ent is None:
        return {"layer": "unknown", "main": None, "bench": 0,
                "printed": int(a.damage) if a else None}
    aid = int(attack_id)
    v = board_view(obs, attacker_side, aid)
    if flags:
        v.update(flags)          # attacker_ko_last_turn / coin_heads / erasure_discards
    if ent["f"] is None:
        base, bench, note = (int(ent["printed"]), 0, "")
        base_hi = base
    else:
        base, bench, note = ent["f"](v)
        # 上界側は「相手の選択が最悪だったら」を入れる（flags で明示指定があれば尊重）
        v_hi = dict(v)
        for k, x in BOUND_FLAGS.get(aid, {}).items():
            if not (flags and k in flags):
                v_hi[k] = x
        base_hi = ent["f"](v_hi)[0]
    add, mods = additive_bonus(obs, attacker_side, check_conditions=True)
    add_hi, mods_hi = additive_bonus(obs, attacker_side, check_conditions=False)
    if aid in NO_MODIFIER or note == "damage_counter":
        # ダメカンは「ダメージ」ではないので修整も弱点も乗らない
        main, main_hi = base, base_hi
        add, mods, add_hi, mods_hi = 0, [], 0, []
    else:
        main = base + add
        main_hi = base_hi + add_hi
        if apply_weakness and aid not in NO_WEAKNESS:
            main = _weakness(main, obs, attacker_side)
            main_hi = _weakness(main_hi, obs, attacker_side)
    # ─── `main_expected`（親裁定 REV:11 = Q-C7-001 = B）────────────────────
    # **`main` / `main_bound` は無改変**のまま、期待値側だけ軽減を引いた別フィールドを足す。
    # 束縛は保守側（軽減を引かない）で正しく、C3 の予測系は誤警報を減らしたいので
    # 両方を別フィールドで持つ（f7 の「フラグは硬く・数値は粗く」と同型）。
    red, red_ids = defender_reduction(obs, attacker_side, aid)
    main_exp = max(0, int(main) - red) if red else int(main)
    if ent["kind"] == "coin":
        # 乱数は式で束縛できない。上界は層2の経験上界（実測 max）へ委ねる
        mult, _res = weakness_factors(obs, attacker_side)
        eb = empirical_bound(aid, int(ent.get("printed") or 0), weakness_mult=mult)
        if eb.get("bound") is not None:
            main_hi = max(int(main_hi), int(eb["bound"]))
    return {"layer": "exact", "main": int(main), "main_bound": int(main_hi),
            "main_expected": int(main_exp), "reduction": int(red),
            "reduction_ids": red_ids,
            "bench": int(bench), "base": int(base), "add": int(add),
            "add_bound": int(add_hi), "modifiers": mods,
            "modifiers_bound": mods_hi, "kind": ent["kind"], "note": note}


def defender_reduction(obs: dict, attacker_side: int,
                       attack_id: int) -> tuple[int, list[int]]:
    """防御側にかかっている**軽減**の合計と、効いたカードIDの一覧。

    **`main` には入れない**（親裁定 REV:7: 束縛では軽減は下振れ側なので入れない）。
    `main_expected` だけがこれを引く（親裁定 REV:11 = Q-C7-001 = B）。

    実装しているのは**盤面から条件を確定できるもの**だけ:
      - `stadium` … スタジアム（1244 フルメタルラボ = 鋼 / 1258 いしのどうくつ = ダイゴの）
      - `ability` の `scope="self"`/`"active"` … 防御側バトル場自身が持つ特性
      - `tool` … 防御側バトル場についているどうぐ
    `source="attack"` のもの（「次の相手の番、このポケモンが受けるダメージは −N」）は
    **1ターン限定で静的な盤面に痕跡が無い**ので取らない（保守化）。

    `IGNORE_DEFENDER_EFFECTS` の技は本文が「相手のバトルポケモンにかかっている効果を
    計算しない」と明記しているので 0 を返す。
    """
    if int(attack_id) in IGNORE_DEFENDER_EFFECTS or int(attack_id) in NO_MODIFIER:
        return (0, [])
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return (0, [])
    dp = players[1 - attacker_side]
    d_arr = dp.get("active") or []
    d_act = d_arr[0] if d_arr else None
    if d_act is None:
        return (0, [])
    cards, _ = _tables()
    d_cd = cards.get(int(d_act.get("id", 0)))
    total, hit = 0, []

    def _take(cid: int) -> None:
        nonlocal total
        rule = SUB_MODIFIERS.get(int(cid))
        if rule and rule["source"] in ("stadium", "ability", "tool"):
            total += int(rule["n"])
            hit.append(int(cid))

    for st in (cur.get("stadium") or []):
        cid = int((st or {}).get("id", 0))
        rule = SUB_MODIFIERS.get(cid)
        if not rule or rule["source"] != "stadium":
            continue
        # 1244 フルメタルラボ:「おたがいの【鋼】ポケモンが…-30」→ 防御側が鋼のときだけ
        if cid == 1244 and not (d_cd is not None
                                and int(getattr(d_cd, "energyType", -1)) == 8):
            continue
        # 1258 いしのどうくつ:「おたがいの『ダイゴの』ポケモン全員が…-30」
        if cid == 1258 and not (d_cd is not None
                                and "Steven's" in _norm(d_cd.name)):    # ダイゴの
            continue
        _take(cid)
    a_arr = players[attacker_side].get("active") or []
    a_act = a_arr[0] if a_arr else None
    a_cd = cards.get(int((a_act or {}).get("id", 0)))

    def _cond_ok(cid: int) -> bool:
        """攻撃側の型に依存する軽減の条件（本文は `SUB_MODIFIERS` のコメント参照）。

        条件を無視して引くと**脅威を過小評価する**ので、判定できないものは引かない。
        """
        at = int(getattr(a_cd, "energyType", -1)) if a_cd is not None else -1
        if cid == 1164:                      # ウタンのみ: 相手の【超】から
            return at == 5
        if cid == 1170:                      # ハバンのみ: 相手の【竜】から
            return at == 9
        if cid == 1179:                      # ぶあついうろこ: 【竜】が 草炎水雷 から
            return (d_cd is not None and int(getattr(d_cd, "energyType", -1)) == 9
                    and at in (1, 2, 3, 4))
        if cid == 1177:                      # せいなるおまもり: 相手の特性持ちから
            return bool(a_cd is not None and (a_cd.skills or []))
        if cid == 799:                       # ジュゴン: 相手の【炎】【水】から
            return at in (2, 3)
        return True                          # 無条件のもの

    did = int(d_act.get("id", 0))
    if did in SUB_MODIFIERS:
        rule = SUB_MODIFIERS[did]
        if (rule["source"] == "ability" and rule["scope"] in ("self", "active")
                and _cond_ok(did)):
            _take(did)
    for t in (d_act.get("tools") or []):
        if t and _cond_ok(int(t.get("id", 0))):
            _take(int(t.get("id", 0)))
    return (total, sorted(set(hit)))


def weakness_factors(obs: dict, attacker_side: int) -> tuple[int, int]:
    """この盤面での (弱点の倍率, 抵抗の減算) を返す。倍率は 1 か 2。

    経験上界（層2）を**弱点抜きの素の打点**で持つために、倍率だけを取り出せる形にする。
    """
    cards, _ = _tables()
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return (1, 0)
    a_arr = players[attacker_side].get("active") or []
    d_arr = players[1 - attacker_side].get("active") or []
    if not a_arr or not d_arr or not a_arr[0] or not d_arr[0]:
        return (1, 0)
    a = cards.get(int(a_arr[0].get("id", 0)))
    d = cards.get(int(d_arr[0].get("id", 0)))
    if a is None or d is None:
        return (1, 0)
    mult = 2 if (d.weakness is not None
                 and int(d.weakness) == int(a.energyType)) else 1
    res = 30 if (d.resistance is not None
                 and int(d.resistance) == int(a.energyType)) else 0
    return (mult, res)


def _weakness(dmg: int, obs: dict, attacker_side: int) -> int:
    """弱点×2・抵抗−30（バトル場のみ）。"""
    if dmg <= 0:
        return dmg
    mult, res = weakness_factors(obs, attacker_side)
    return max(0, dmg * mult - res)


# ---------------------------------------------------------------- 層2: 経験上界

#: 層2 経験上界（T7 実測・topband+palsystem 16,888試合）。**弱点を割り戻した素の打点**。
#: 値は (本体max, 観測n, ベンチmax, 本体p90)。`empirical_bound()` が n に応じた余裕を足す。
EMPIRICAL: dict[int, tuple[int, int, int, int]] = {
    20: (240, 3, 0, 240),
    35: (30, 1, 0, 30),
    37: (0, 9, 0, 0),
    41: (0, 2, 0, 0),
    44: (120, 2, 0, 120),
    60: (90, 1, 0, 90),
    62: (0, 142, 0, 0),
    63: (160, 1, 0, 160),
    71: (0, 2, 0, 0),
    72: (350, 7, 0, 350),
    74: (10, 270, 0, 10),
    75: (30, 13, 0, 30),
    76: (90, 508, 0, 90),
    87: (60, 3, 0, 60),
    109: (20, 11, 0, 20),
    114: (60, 40, 0, 60),
    115: (260, 1821, 0, 130),
    120: (960, 241, 0, 600),
    130: (20, 1, 0, 20),
    135: (20, 48, 0, 20),
    136: (100, 20, 0, 100),
    141: (60, 109, 0, 60),
    146: (250, 21, 0, 250),
    147: (340, 757, 0, 340),
    148: (170, 402, 0, 140),
    150: (10, 62, 0, 10),
    151: (40, 68, 0, 40),
    152: (70, 197, 0, 70),
    153: (70, 551, 0, 70),
    154: (200, 5529, 60, 200),
    156: (30, 1, 0, 30),
    169: (0, 5, 0, 0),
    175: (670, 6, 0, 670),
    183: (200, 766, 0, 200),
    188: (110, 50, 0, 110),
    194: (40, 18, 0, 40),
    195: (1380, 191, 0, 780),
    196: (20, 1, 0, 20),
    213: (0, 88, 0, 0),
    214: (120, 3, 0, 120),
    215: (0, 1135, 0, 0),
    216: (40, 16, 0, 40),
    223: (60, 1301, 0, 30),
    224: (900, 1462, 0, 370),
    230: (70, 21, 0, 70),
    242: (0, 27, 0, 0),
    243: (200, 2, 0, 200),
    253: (440, 6013, 0, 220),
    288: (140, 7, 0, 140),
    305: (0, 12, 0, 0),
    313: (200, 2, 0, 200),
    323: (20, 2912, 0, 10),
    330: (130, 102, 0, 120),
    338: (0, 2, 0, 0),
    339: (310, 60, 0, 160),
    363: (800, 637, 0, 400),
    368: (230, 30, 0, 230),
    369: (30, 17, 0, 30),
    370: (70, 6, 0, 70),
    371: (480, 243, 0, 240),
    372: (0, 1, 0, 0),
    402: (40, 5, 0, 40),
    403: (0, 2, 0, 0),
    412: (120, 9, 0, 120),
    420: (660, 2, 0, 660),
    421: (340, 7, 0, 340),
    422: (230, 384, 0, 230),
    423: (0, 539, 0, 0),
    424: (20, 34, 0, 20),
    425: (120, 5, 0, 120),
    426: (150, 23, 0, 150),
    433: (210, 719, 0, 210),
    439: (230, 2, 0, 230),
    445: (40, 2, 0, 40),
    446: (820, 9, 0, 820),
    453: (200, 1, 0, 200),
    459: (100, 26, 0, 100),
    464: (60, 10, 0, 60),
    467: (20, 3, 0, 20),
    468: (210, 2, 0, 210),
    475: (220, 79, 0, 110),
    477: (60, 44, 0, 30),
    478: (0, 1807, 0, 0),
    479: (240, 9861, 0, 240),
    480: (10, 8, 0, 10),
    484: (0, 3, 0, 0),
    485: (120, 3, 0, 120),
    488: (60, 15, 0, 60),
    489: (80, 21, 0, 80),
    490: (580, 80, 0, 290),
    498: (20, 2, 0, 20),
    500: (10, 3, 0, 10),
    504: (60, 1, 0, 60),
    511: (0, 1, 0, 0),
    512: (0, 2, 0, 0),
    525: (20, 1, 0, 20),
    529: (160, 81, 0, 110),
    530: (260, 278, 0, 130),
    531: (380, 2430, 0, 190),
    532: (640, 587, 0, 350),
    540: (1080, 423, 0, 700),
    559: (120, 1557, 0, 30),
    560: (420, 10642, 0, 360),
    583: (120, 719, 0, 60),
    596: (30, 1, 0, 30),
    608: (560, 7441, 0, 220),
    609: (260, 23, 0, 170),
    610: (140, 43, 0, 70),
    611: (0, 1, 0, 0),
    652: (0, 603, 0, 0),
    653: (60, 7, 0, 60),
    670: (360, 16, 0, 340),
    671: (220, 1, 0, 220),
    675: (20, 5, 0, 20),
    716: (20, 777, 0, 10),
    754: (0, 1, 0, 0),
    780: (200, 4, 0, 200),
    858: (20, 2, 0, 20),
    934: (0, 933, 0, 0),
    935: (20, 95, 0, 20),
    936: (120, 708, 0, 120),
    937: (360, 15428, 30, 360),
    938: (300, 53, 0, 300),
    939: (10, 1, 0, 10),
    965: (100, 1618, 0, 100),
    976: (140, 235, 0, 40),
    977: (30, 4, 0, 30),
    978: (540, 404, 0, 420),
    979: (100, 21, 0, 100),
    980: (160, 1306, 0, 130),
    981: (180, 291, 0, 120),
    982: (440, 2887, 0, 260),
    983: (660, 1180, 0, 300),
    997: (40, 23, 0, 40),
    1027: (100, 3, 0, 100),
    1028: (280, 77, 0, 140),
    1035: (20, 4, 0, 20),
    1040: (0, 1, 0, 0),
    1042: (340, 78, 0, 140),
    1043: (130, 8, 0, 130),
    1044: (10, 39, 0, 10),
    1045: (30, 13, 0, 30),
    1046: (1200, 149, 0, 500),
    1047: (200, 61, 0, 200),
    1062: (30, 3, 0, 30),
    1070: (20, 2485, 0, 10),
    1071: (60, 4171, 0, 30),
    1072: (680, 44345, 0, 380),
    1074: (0, 5, 0, 0),
    1076: (0, 2, 0, 0),
    1078: (0, 3, 0, 0),
    1079: (350, 3, 0, 350),
    1092: (750, 6024, 0, 350),
    1096: (10, 1, 0, 10),
    1110: (240, 1, 0, 240),
    1111: (0, 1, 0, 0),
    1140: (40, 1, 0, 40),
    1141: (80, 1, 0, 80),
    1143: (110, 12, 0, 110),
    1146: (30, 1, 0, 30),
    1178: (10, 16, 0, 10),
    1179: (80, 22, 0, 80),
    1180: (80, 2, 0, 80),
    1191: (60, 5, 0, 60),
    1192: (140, 10, 0, 140),
    1193: (540, 9, 0, 540),
    1205: (0, 1, 0, 0),
    1223: (0, 4, 0, 0),
    1225: (230, 56, 0, 230),
    1226: (160, 37, 0, 160),
    1239: (20, 67, 0, 10),
    1240: (1250, 918, 0, 500),
    1241: (150, 4, 0, 150),
    1262: (0, 1, 0, 0),
    1266: (200, 8771, 0, 100),
    1267: (440, 9439, 0, 220),
    1268: (360, 987, 0, 180),
    1269: (60, 2, 0, 60),
    1285: (600, 88, 0, 300),
    1286: (100, 2, 0, 100),
    1304: (130, 1, 0, 130),
    1305: (70, 1, 0, 70),
    1306: (250, 2, 0, 250),
    1322: (0, 9, 0, 0),
    1323: (60, 2, 0, 60),
    1324: (120, 5, 0, 120),
    1341: (260, 4, 0, 260),
    1349: (140, 1, 0, 140),
    1350: (20, 95, 0, 10),
    1351: (60, 48, 0, 30),
    1352: (60, 14, 0, 60),
    1353: (120, 1261, 0, 60),
    1354: (170, 75, 0, 170),
    1357: (20, 1, 0, 20),
    1367: (100, 1, 0, 100),
    1368: (80, 1, 0, 80),
    1376: (40, 3, 0, 40),
    1377: (240, 2, 0, 240),
    1380: (30, 2, 0, 30),
    1408: (100, 4, 0, 100),
    1409: (0, 1, 0, 0),
    1428: (20, 2, 0, 20),
    1429: (80, 2, 0, 80),
    1486: (40, 250, 0, 20),
    1487: (240, 3973, 50, 120),
    1488: (210, 1054, 0, 210),
    1499: (0, 1, 0, 0),
    1501: (160, 1, 0, 160),
    1512: (290, 2, 0, 290),
    1519: (0, 6, 0, 0),
    1521: (160, 3, 0, 160),
    1524: (60, 1, 0, 60),
    1525: (200, 3, 0, 200),
    1546: (60, 2, 0, 60),
    1547: (0, 1, 0, 0),
}

#: 同じ実測から**弱点を割り戻した**素の打点の表（値の意味は上と同じ）。
#: `empirical_bound()` が「生の上界」と「素の上界×盤面の弱点倍率」の**大きい方**を採る。
#: 実測（T9-②・train で作り test で評価）: 生のみ 8/27,019 = 0.0300% /
#: 素のみ 10/27,019 = 0.0370% / **max を採ると 4/27,019 = 0.0150%** で半減した。
#: 「片方が見ていない上振れをもう片方が見ている」ので max が支配する。
EMPIRICAL_WF: dict[int, tuple[int, int, int, int]] = {
    20: (120, 3, 0, 120),
    35: (30, 1, 0, 30),
    37: (0, 9, 0, 0),
    41: (0, 2, 0, 0),
    44: (60, 2, 0, 60),
    60: (90, 1, 0, 90),
    62: (0, 142, 0, 0),
    63: (160, 1, 0, 160),
    71: (0, 2, 0, 0),
    72: (350, 7, 0, 350),
    74: (10, 270, 0, 10),
    75: (30, 13, 0, 30),
    76: (90, 508, 0, 90),
    87: (30, 3, 0, 30),
    109: (10, 11, 0, 10),
    114: (60, 40, 0, 60),
    115: (170, 1821, 0, 130),
    120: (570, 241, 0, 360),
    130: (20, 1, 0, 20),
    135: (20, 48, 0, 20),
    136: (100, 20, 0, 100),
    141: (60, 109, 0, 60),
    146: (250, 21, 0, 250),
    147: (170, 757, 0, 170),
    148: (170, 402, 0, 140),
    150: (10, 62, 0, 10),
    151: (40, 68, 0, 40),
    152: (70, 197, 0, 70),
    153: (70, 551, 0, 70),
    154: (200, 5529, 0, 200),
    156: (30, 1, 0, 30),
    169: (0, 5, 0, 0),
    175: (670, 6, 0, 670),
    183: (100, 766, 0, 100),
    188: (110, 50, 0, 110),
    194: (20, 18, 0, 20),
    195: (870, 191, 0, 570),
    196: (10, 1, 0, 10),
    213: (0, 88, 0, 0),
    214: (120, 3, 0, 120),
    215: (0, 1135, 0, 0),
    216: (40, 16, 0, 40),
    223: (30, 1301, 0, 30),
    224: (470, 1462, 0, 360),
    230: (70, 21, 0, 70),
    242: (0, 27, 0, 0),
    243: (200, 2, 0, 200),
    253: (220, 6013, 0, 220),
    288: (140, 7, 0, 140),
    305: (0, 12, 0, 0),
    313: (200, 2, 0, 200),
    323: (10, 2912, 0, 10),
    330: (130, 102, 0, 60),
    338: (0, 2, 0, 0),
    339: (310, 60, 0, 160),
    363: (460, 637, 0, 380),
    368: (230, 30, 0, 230),
    369: (30, 17, 0, 30),
    370: (70, 6, 0, 70),
    371: (280, 243, 0, 240),
    372: (0, 1, 0, 0),
    402: (20, 5, 0, 20),
    403: (0, 2, 0, 0),
    412: (120, 9, 0, 120),
    420: (660, 2, 0, 660),
    421: (170, 7, 0, 170),
    422: (230, 384, 0, 230),
    423: (0, 539, 0, 0),
    424: (20, 34, 0, 20),
    425: (120, 5, 0, 120),
    426: (150, 23, 0, 150),
    433: (210, 719, 0, 210),
    439: (230, 2, 0, 230),
    445: (20, 2, 0, 20),
    446: (410, 9, 0, 410),
    453: (200, 1, 0, 200),
    459: (100, 26, 0, 100),
    464: (60, 10, 0, 60),
    467: (20, 3, 0, 20),
    468: (210, 2, 0, 210),
    475: (110, 79, 0, 110),
    477: (30, 44, 0, 30),
    478: (0, 1807, 0, 0),
    479: (150, 9861, 0, 120),
    480: (10, 8, 0, 10),
    484: (0, 3, 0, 0),
    485: (120, 3, 0, 120),
    488: (30, 15, 0, 30),
    489: (50, 21, 0, 40),
    490: (290, 80, 0, 290),
    498: (20, 2, 0, 20),
    500: (10, 3, 0, 10),
    504: (60, 1, 0, 60),
    511: (0, 1, 0, 0),
    512: (0, 2, 0, 0),
    525: (20, 1, 0, 20),
    529: (110, 81, 0, 110),
    530: (190, 278, 0, 130),
    531: (190, 2430, 0, 190),
    532: (410, 587, 0, 350),
    540: (1080, 423, 0, 700),
    559: (60, 1557, 0, 30),
    560: (210, 10642, 0, 180),
    583: (120, 719, 0, 60),
    596: (30, 1, 0, 30),
    608: (280, 7441, 0, 220),
    609: (260, 23, 0, 170),
    610: (70, 43, 0, 70),
    611: (0, 1, 0, 0),
    652: (0, 603, 0, 0),
    653: (30, 7, 0, 30),
    670: (360, 16, 0, 340),
    671: (220, 1, 0, 220),
    675: (20, 5, 0, 20),
    716: (10, 777, 0, 10),
    754: (0, 1, 0, 0),
    780: (200, 4, 0, 200),
    858: (20, 2, 0, 20),
    934: (0, 933, 0, 0),
    935: (10, 95, 0, 10),
    936: (60, 708, 0, 60),
    937: (180, 15428, 0, 180),
    938: (300, 53, 0, 300),
    939: (10, 1, 0, 10),
    965: (50, 1618, 0, 50),
    976: (70, 235, 0, 40),
    977: (30, 4, 0, 30),
    978: (270, 404, 0, 240),
    979: (80, 21, 0, 50),
    980: (160, 1306, 0, 100),
    981: (120, 291, 0, 60),
    982: (220, 2887, 0, 160),
    983: (390, 1180, 0, 300),
    997: (20, 23, 0, 20),
    1027: (50, 3, 0, 50),
    1028: (140, 77, 0, 140),
    1035: (10, 4, 0, 10),
    1040: (0, 1, 0, 0),
    1042: (340, 78, 0, 140),
    1043: (130, 8, 0, 130),
    1044: (10, 39, 0, 10),
    1045: (30, 13, 0, 30),
    1046: (600, 149, 0, 500),
    1047: (200, 61, 0, 200),
    1062: (30, 3, 0, 30),
    1070: (10, 2485, 0, 10),
    1071: (30, 4171, 0, 30),
    1072: (680, 44345, 0, 380),
    1074: (0, 5, 0, 0),
    1076: (0, 2, 0, 0),
    1078: (0, 3, 0, 0),
    1079: (350, 3, 0, 350),
    1092: (750, 6024, 0, 350),
    1096: (10, 1, 0, 10),
    1110: (240, 1, 0, 240),
    1111: (0, 1, 0, 0),
    1140: (20, 1, 0, 20),
    1141: (40, 1, 0, 40),
    1143: (110, 12, 0, 110),
    1146: (15, 1, 0, 15),
    1178: (10, 16, 0, 10),
    1179: (80, 22, 0, 80),
    1180: (80, 2, 0, 80),
    1191: (30, 5, 0, 30),
    1192: (70, 10, 0, 70),
    1193: (270, 9, 0, 270),
    1205: (0, 1, 0, 0),
    1223: (0, 4, 0, 0),
    1225: (230, 56, 0, 230),
    1226: (160, 37, 0, 160),
    1239: (10, 67, 0, 10),
    1240: (1250, 918, 0, 500),
    1241: (150, 4, 0, 150),
    1262: (0, 1, 0, 0),
    1266: (140, 8771, 0, 100),
    1267: (220, 9439, 0, 220),
    1268: (180, 987, 0, 180),
    1269: (60, 2, 0, 60),
    1285: (480, 88, 0, 300),
    1286: (100, 2, 0, 100),
    1304: (130, 1, 0, 130),
    1305: (70, 1, 0, 70),
    1306: (250, 2, 0, 250),
    1322: (0, 9, 0, 0),
    1323: (30, 2, 0, 30),
    1324: (60, 5, 0, 60),
    1341: (130, 4, 0, 130),
    1349: (140, 1, 0, 140),
    1350: (10, 95, 0, 10),
    1351: (30, 48, 0, 30),
    1352: (60, 14, 0, 60),
    1353: (60, 1261, 0, 60),
    1354: (170, 75, 0, 170),
    1357: (20, 1, 0, 20),
    1367: (100, 1, 0, 100),
    1368: (80, 1, 0, 80),
    1376: (40, 3, 0, 40),
    1377: (240, 2, 0, 240),
    1380: (30, 2, 0, 30),
    1408: (50, 4, 0, 50),
    1409: (0, 1, 0, 0),
    1428: (20, 2, 0, 20),
    1429: (80, 2, 0, 80),
    1486: (20, 250, 0, 20),
    1487: (170, 3973, 0, 120),
    1488: (210, 1054, 0, 210),
    1499: (0, 1, 0, 0),
    1501: (160, 1, 0, 160),
    1512: (290, 2, 0, 290),
    1519: (0, 6, 0, 0),
    1521: (80, 3, 0, 80),
    1524: (60, 1, 0, 60),
    1525: (200, 3, 0, 200),
    1546: (60, 2, 0, 60),
    1547: (0, 1, 0, 0),
}


#: 観測数に応じた余裕（T8設計 §5・親承認）。観測が薄いほど上界を広く取る。
def empirical_bound(attack_id: int, printed: int = 0,
                    weakness_mult: int = 1) -> dict:
    """尾部の経験上界。返り値 {"bound": int, "n": int, "max": int, "layer": str}。

    余裕の決め方（`attack_table_design.md` §5・親承認）:
      n ≥ 100 → +0（分布の裾がほぼ見えている）
      20〜99  → +30（弱点の抜けを1段吸収）
      1〜19   → max(実測max, 印刷×2) + 60（観測が薄い）
      0       → 未観測 → `layer="unknown"`（数値を出さない）

    ★C7（T9-② の実測にもとづく変更）: **2つの上界の大きい方**を返す。
      (a) 生の実測 max（弱点込み）
      (b) 弱点を割り戻した max × **この盤面の弱点倍率**（`weakness_mult`）
    (a) は「train でその技が弱点相手に撃たれるのを見ていない」と破れ、
    (b) は「train で見ていない加算修整の重なり」で破れる。**破れる集合が違う**ので
    max を採ると holdout の破れが **0.0300% → 0.0150% へ半減**した（実測・仮説ではない）。
    """
    row = EMPIRICAL.get(int(attack_id))
    row_wf = EMPIRICAL_WF.get(int(attack_id))
    if (not row or int(row[1]) == 0) and (not row_wf or int(row_wf[1]) == 0):
        return {"layer": "unknown", "bound": None, "n": 0, "max": None}

    def _margin(mx: int, n: int) -> int:
        if n >= 100:
            return mx
        if n >= 20:
            return mx + 30
        return max(mx, int(printed) * 2) + 60

    mx, n, bench_mx, p90 = row if row else (0, 0, 0, 0)
    b = _margin(int(mx), int(n)) if n else 0
    if row_wf and int(row_wf[1]) > 0:
        b = max(b, _margin(int(row_wf[0]), int(row_wf[1])) * max(1, int(weakness_mult)))
    return {"layer": "empirical", "bound": int(b), "n": int(n),
            "max": int(mx), "bench_max": int(bench_mx), "p90": int(p90)}


# ---------------------------------------------------------------- 準備状態（readiness）

def _can_pay(cost: list[int], energies: list[int]) -> bool:
    """コスト充足。**C1 の最大二部マッチングを import 再利用**（指令の指定）。"""
    from .arithmetic_labels import can_pay
    return bool(can_pay([int(c) for c in cost], [int(e) for e in energies]))


#: **ワザのコストを軽くするどうぐ**。値は (減る【無】エネの数, 条件のサブタイプ)。
#: 1171 ホップのこだわりハチマキ:「このカードをつけている『ホップのポケモン』は、
#: ワザを使うためのエネルギーが【無】エネルギー1個ぶん少なくなり…」（JP_Card_Data.csv 引用）
#: ★C7 が T9-③ で発見: これが未実装だったため「使われた技が usable_now でない」違反の
#: **3,849/4,059 = 94.8%** がこの1枚で説明できた（準備判定のバグではなく式漏れ）。
COST_REDUCERS: dict[int, tuple[int, str | None]] = {
    1171: (1, "ホップの"),
}


def cost_reduction(mon: dict | None) -> int:
    """`mon` が付けているどうぐによる【無】エネ枠の軽減数。"""
    if not mon:
        return 0
    cards, _ = _tables()
    cd = cards.get(int(mon.get("id", 0)))
    n = 0
    for t in (mon.get("tools") or []):
        if not t:
            continue
        rule = COST_REDUCERS.get(int(t.get("id", 0)))
        if not rule:
            continue
        k, sub = rule
        if sub:
            en = _norm(SUBTYPE_EN.get(sub, sub))
            if cd is None or en not in _norm(cd.name):
                continue                  # 「ホップのポケモン」限定（英語名＋_norm で照合）
        n += k
    return n


def readiness(mon: dict | None, cost: list[int], max_gap: int = 3) -> dict:
    """技1本の準備状態（**全技に付ける・ユーザー必須要件**）。

    `usable_now` … 今のエネで支払える / `gap_k` … あと何枚で支払えるか（任意色で補う）
    `color_need` … 色別の不足枚数 / `colorless_need` … 無色枠の不足
    `gap_k` は k=0..max_gap を試して最小の k を返し、超えたら `max_gap + 1`。

    コスト軽減（`COST_REDUCERS`）は**【無】枠から先に**引く（規則どおり。
    色指定の枠は軽減されない）。`cost_reduced` に実際に引いた数を返す。
    """
    if mon is None:
        return {"usable_now": False, "gap_1": False, "gap_k": max_gap + 1,
                "color_need": {}, "colorless_need": 0, "cost_reduced": 0}
    have = [int(e) for e in (mon.get("energies") or [])]
    need = [int(c) for c in (cost or [])]
    red = cost_reduction(mon)
    dropped = 0
    while dropped < red and 0 in need:
        need.remove(0)                    # 0 = COLORLESS
        dropped += 1
    if _can_pay(need, have):
        return {"usable_now": True, "gap_1": False, "gap_k": 0,
                "color_need": {}, "colorless_need": 0, "cost_reduced": dropped}
    # 色別の不足: 各色について「必要数 − 保有数」の正部分
    import collections as _c
    hc, nc = _c.Counter(have), _c.Counter(c for c in need if c != 0)
    color_need = {c: max(0, nc[c] - hc.get(c, 0)) for c in nc if nc[c] > hc.get(c, 0)}
    colorless_need = max(0, len(need) - len(have))
    gap = max_gap + 1
    for k in range(1, max_gap + 1):
        # 任意色 k 枚を足して支払えるようになるか（不足色から順に足すのが最良）
        add = []
        rest = k
        for c, m in sorted(color_need.items(), key=lambda kv: -kv[1]):
            take = min(rest, m)
            add += [c] * take
            rest -= take
            if rest <= 0:
                break
        add += [0] * rest                      # 余りは無色枠へ
        if _can_pay(need, have + add):
            gap = k
            break
    return {"usable_now": False, "gap_1": gap == 1, "gap_k": gap,
            "color_need": color_need, "colorless_need": colorless_need,
            "cost_reduced": dropped}


# ---------------------------------------------------------------- 束縛（REV:9 の主API）

def threat_bound(obs: dict, my_side: int | None = None,
                 flags: dict | None = None) -> dict:
    """**任意の obs** に対して「相手が自分のバトル場へ与えうる最大打点」を返す。

    ═══ REV:9（D27）の要件 ═══
    この関数は**観測された盤面にも、自分が交代した後の仮想盤面にも、そのまま適用できる**。
    渡された obs から毎回すべてを読み直し、**自分側の量を一切キャッシュしない**:

      - 弱点/抵抗 … `players[自分].active[0].id` → カードDB（交代で変わる）
      - 残HP      … `players[自分].active[0].hp`（交代で変わる）
      - どうぐ    … `players[自分].active[0].tools`（交代で変わる）
      - 相手側の量（handCount・場のエネ・ダメカン）は交代で変わらないが、
        **同じく毎回読み直す**（片方だけキャッシュする実装にすると差分が壊れる）

    反実仮想盤面の生成（`obs_with_my_active`）は **C1 の所有**（D28）で、ここでは作らない。
    逃げ信号は呼び出し側が `threat_bound(obs)` と `threat_bound(obs_with_my_active(obs, i))`
    の差分を取って判断する。

    返り値:
      max_now      … 今すぐ撃てる技だけでの最大打点（**逃げ判断の主信号**）
      max_gap1     … あと1枚で撃てる技も含めた最大打点（次ターンの脅威）
      ko_now       … max_now が自分のバトル場の残HPに届くか
      per_attack   … 技ごとの内訳（層・打点・準備状態）
      layer_summary… exact / empirical / unknown の件数（未知が混じるかの可視化）
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return {"max_now": None, "max_gap1": None, "ko_now": False,
                "per_attack": [], "layer_summary": {}}
    me = int(cur.get("yourIndex", 0)) if my_side is None else int(my_side)
    opp = 1 - me
    o_arr = players[opp].get("active") or []
    o_act = o_arr[0] if o_arr else None
    m_arr = players[me].get("active") or []
    m_act = m_arr[0] if m_arr else None
    cards, attacks = _tables()
    out: list[dict] = []
    if o_act is not None:
        ocd = cards.get(int(o_act.get("id", 0)))
        for aid in ((ocd.attacks or []) if ocd else []):
            atk = attacks.get(int(aid))
            if atk is None:
                continue
            rdy = readiness(o_act, list(atk.energies or []))
            t = threat_damage(obs, opp, int(aid), flags=flags)
            if t.get("layer") == "unknown":
                # 弱点倍率は**この盤面から**読む（交代後の仮想盤面でも正しく効く）
                mult, _res = weakness_factors(obs, opp)
                eb = empirical_bound(int(aid), int(atk.damage or 0),
                                     weakness_mult=mult)
                dmg = eb.get("bound")
                layer = eb["layer"]
                extra = {"emp_n": eb.get("n")}
            else:
                dmg = t.get("main_bound", t.get("main"))
                layer = "exact"
                extra = {"base": t.get("base"), "add": t.get("add_bound"),
                         "bench": t.get("bench"), "kind": t.get("kind"),
                         "expected": t.get("main_expected")}
            out.append({"attack_id": int(aid), "name": atk.name,
                        "layer": layer, "damage": dmg,
                        "readiness": rdy, **extra})
    # **ワザをコピーするポケモン**は「そのカードが持つ技」だけでは脅威を列挙できない。
    # 数値を出せないので `unknown` を1本足して `has_unknown` を立てる（保守化）。
    if o_act is not None and int(o_act.get("id", 0)) in COPY_ATTACK_CARDS:
        out.append({"attack_id": -1, "name": "copies_attacks",
                    "layer": "unknown", "damage": None,
                    "readiness": {"usable_now": False, "gap_1": False,
                                  "gap_k": 4, "color_need": {},
                                  "colorless_need": 0, "cost_reduced": 0},
                    "copy_source": int(o_act.get("id", 0))})
    def _mx(pred):
        vals = [r["damage"] for r in out
                if r["damage"] is not None and pred(r["readiness"])]
        return max(vals) if vals else 0
    max_now = _mx(lambda r: r["usable_now"])
    max_gap1 = _mx(lambda r: r["usable_now"] or r["gap_k"] <= 1)
    my_hp = int(m_act.get("hp") or 0) if m_act else 0
    import collections as _c
    return {"max_now": max_now, "max_gap1": max_gap1,
            "my_active_hp": my_hp,
            "ko_now": bool(my_hp > 0 and max_now >= my_hp),
            "ko_gap1": bool(my_hp > 0 and max_gap1 >= my_hp),
            "has_unknown": any(r["layer"] == "unknown" for r in out),
            "layer_summary": dict(_c.Counter(r["layer"] for r in out)),
            "per_attack": out}
