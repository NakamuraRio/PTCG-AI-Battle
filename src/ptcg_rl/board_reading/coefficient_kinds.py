"""REV8-T8: 技テキストから「打点が何でスケールするか」を**決定的に**分類する。

裁定 Q-C3-004=A: C3 は係数**種別**の one-hot のみ持ち、係数**値の評価式**は
C6 の formula に一本化する。ここは推測モデルではなく、カードテキストの
パターンマッチによる分類（同じテキストからは常に同じ種別が出る）。

なぜ種別が要るか（REV6-T7 §7.1 の実測）: 係数の元になる量が**既に特徴にあっても**
モデルは大きく外していた（Resentful Refrain −117 / Do the Wave −60）。
主軸が印刷打点なので、印刷0の技は「脅威ゼロ」の側に置かれ、
「この技ではその量が係数になる」という結び付けを木が学習できない。
種別フラグを与えると「種別 × 量」の交互作用が使えるようになる。

**アポストロフィの罠**: カード名とテキストで `'`(ASCII) と `’`(U+2019) が混在する
（`Iono’s Voltorb` は U+2019・`Cynthia's Spiritomb` は ASCII）。正規化しないと
所有者タグの抽出が静かに失敗する（実測: Iono 系を全て取りこぼした）。
"""
from __future__ import annotations

import re
from functools import lru_cache

# 係数種別（順序＝特徴の列順の正典。並べ替え禁止）
COEF_KINDS = (
    "hand_attacker",      # 攻撃側の手札枚数（Powerful Hand: 全攻撃の25.6%）
    "hand_defender",      # 防御側＝自分の手札枚数（Resentful Refrain）
    "field_pokemon_tag",  # 攻撃側の場の <所有者> ポケモン数（Rocket Rush）
    "field_energy_tag",   # 攻撃側の <所有者> ポケモンの特定色エネ数（Voltaic Chain）
    "field_energy_all",   # 攻撃側の全ポケモンのエネ数（Syrup Storm ← カミツオロチ）
    "energy_both_active", # 両アクティブのエネ合計（Myriad Leaf Shower）
    "energy_self_active", # 攻撃側アクティブ自身のエネ数
    "damage_on_self",     # 攻撃ポケモン自身のダメカン数（Raging Hammer）
    "damage_on_bench",    # 攻撃側ベンチのダメカン総数（Raging Curse）
    "bench_count_self",   # 攻撃側のベンチ数（Do the Wave）
    "bench_count_both",   # 両者のベンチ数（Full Moon Rondo）
    "coin",               # コイン（Rapid-Fire Combo）＝盤面から決まらない
    "discard_from_deck",  # 山札から捨てて数える（Hammer-lanche）
    "discard_energy_opt", # 任意でエネを捨てて数える（Erasure Ball）
    "ko_last_turn",       # 直前ターンのKO有無で加算（Horrifying Revenge・履歴依存）
    "discard_pile",       # トラッシュの枚数で加算（Riptide 型）
    "prize_count",        # サイド枚数で条件分岐（Fickle Spitting 型）
)
KIND_INDEX = {k: i for i, k in enumerate(COEF_KINDS)}
N_KINDS = len(COEF_KINDS)


def _norm(s: str | None) -> str:
    """アポストロフィを ASCII に正規化する（U+2019 混在対策）。"""
    return (s or "").replace("’", "'")


# パターンは「係数句を含む」ことを前提に、より具体的なものを先に評価する。
_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("coin", re.compile(r"flip a coin|for each heads", re.I)),
    ("discard_from_deck", re.compile(
        r"discard the top \d+ cards? of your deck.*for each", re.I | re.S)),
    ("discard_energy_opt", re.compile(
        r"discard up to \d+ energy.*for each card you discarded", re.I | re.S)),
    ("ko_last_turn", re.compile(
        r"were knocked out.*during your opponent'?s last turn", re.I | re.S)),
    ("hand_defender", re.compile(
        r"for each card in your opponent'?s hand", re.I)),
    ("hand_attacker", re.compile(r"for each card in your hand", re.I)),
    ("field_energy_tag", re.compile(
        r"for each \{?\w\}? ?energy attached to all of your [A-Z][A-Za-z ]*'s", re.I)),
    ("field_energy_all", re.compile(
        r"for each \{?\w?\}? ?energy attached to all of your pok", re.I)),
    ("energy_both_active", re.compile(
        r"for each energy attached to both active", re.I)),
    ("energy_self_active", re.compile(
        r"for each energy attached to this pok", re.I)),
    ("damage_on_bench", re.compile(
        r"for each damage counter on all of your benched", re.I)),
    ("damage_on_self", re.compile(
        r"for each damage counter on this pok", re.I)),
    ("field_pokemon_tag", re.compile(
        r"for each of your [A-Z][A-Za-z ]*'s pok", re.I)),
    ("bench_count_both", re.compile(
        r"for each benched pok[^.]*both yours and your opponent", re.I)),
    ("bench_count_self", re.compile(
        r"for each of your benched pok", re.I)),
    ("discard_pile", re.compile(
        r"for each [^.]*in your discard pile", re.I)),
    ("prize_count", re.compile(
        r"prize cards? remaining|for each prize card", re.I)),
)

_OWNER_RE = re.compile(r"(?:all of )?your ([A-Z][A-Za-z ]*?)'s Pok")


def classify_text(text: str | None) -> tuple[str, ...]:
    """技テキスト → 係数種別のタプル（該当なしは空）。決定的。"""
    t = _norm(text)
    if not t:
        return ()
    out: list[str] = []
    for kind, pat in _PATTERNS:
        if pat.search(t):
            out.append(kind)
    return tuple(out)


def owner_tag_of_text(text: str | None) -> str | None:
    """テキストが参照する所有者タグ（Team Rocket / Iono / Hop / Cynthia ...）。"""
    m = _OWNER_RE.search(_norm(text))
    return m.group(1) if m else None


@lru_cache(maxsize=1)
def attack_kind_table() -> dict[int, tuple[str, ...]]:
    """attackId -> 係数種別。SDK の全技に対して一度だけ構築する。"""
    from ..envs import sdk_adapter
    return {
        int(aid): classify_text(getattr(a, "text", None))
        for aid, a in sdk_adapter.attack_table().items()
    }


# 所有者タグ（Q-C3-005=A: 5タグ × {ポケモン数, エネ数} = 10列）。
# 実データで係数句に出るのは Team Rocket 6.12% / Hop 5.46% / Iono 0.36% / Cynthia 0.24%。
# Marnie は係数句には出ないが対面（bc_marnies_grimmsnarl）に実在するため将来用に持つ。
OWNER_TAGS = ("Team Rocket", "Hop", "Iono", "Cynthia", "Marnie")


@lru_cache(maxsize=4096)
def owner_tag_of_card(card_id: int) -> str | None:
    """cardId -> 所有者タグ（`<Owner>'s ...` の接頭辞）。無ければ None。"""
    from ..envs import sdk_adapter
    cd = sdk_adapter.card_table().get(int(card_id))
    if cd is None:
        return None
    name = _norm(cd.name)
    for tag in OWNER_TAGS:
        if name.startswith(f"{tag}'s "):
            return tag
    return None
