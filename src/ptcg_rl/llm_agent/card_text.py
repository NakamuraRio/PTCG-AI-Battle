"""カード効果文レイヤ（`data/raw/EN_Card_Data.csv` → LLM向け英語テキスト）。

設計上の要点:
  - CSVは **1カード=複数行**（ワザ/特性ごとに1行）。Card ID でグルーピングして
    1枚のカードにまとめる。
  - 自デッキのカードは system プロンプトに固定配置して **prefix cache** に載せる。
    相手の場/トラッシュに現れたカードだけ user 側へ動的に追記する（§4.1/4.2）。
  - SDK非依存。CSVだけで完結するのでGPU・SDKなしにテストできる。
"""
from __future__ import annotations

import csv
import functools
from dataclasses import dataclass
from pathlib import Path

_NA = {"n/a", "", "-"}


def _repo_root() -> Path:
    # src/ptcg_rl/llm_agent/card_text.py -> repo root
    return Path(__file__).resolve().parents[3]


def _clean(v: str | None) -> str | None:
    """CSVの 'n/a' / 空文字 を None に正規化する。"""
    if v is None:
        return None
    s = v.strip()
    return None if s.lower() in _NA else s


@dataclass(frozen=True)
class Move:
    """ワザまたは特性。特性は Move Name が '[Ability] ...' 形式で入る。"""

    name: str
    cost: str | None
    damage: str | None
    effect: str | None

    @property
    def is_ability(self) -> bool:
        return self.name.startswith("[Ability]")


@dataclass(frozen=True)
class CardText:
    card_id: int
    name: str
    kind: str                 # "Stage 2 Pokémon" / "Item" / "Supporter" / "Basic Energy" ...
    rule: str | None          # "Pokémon ex" 等のルールボックス
    category: str | None
    previous_stage: str | None
    hp: str | None
    poke_type: str | None
    weakness: str | None
    resistance: str | None
    retreat: str | None
    moves: tuple[Move, ...]

    @property
    def is_pokemon(self) -> bool:
        return "Pokémon" in self.kind and "Energy" not in self.kind

    def render(self) -> str:
        """LLMに渡す1カード分のテキスト。トークン節約のため空フィールドは省く。"""
        head = f"- {self.name} [id={self.card_id}] ({self.kind}"
        if self.rule:
            head += f", {self.rule}"
        head += ")"
        lines = [head]
        if self.is_pokemon:
            stats = []
            if self.hp:
                stats.append(f"HP {self.hp}")
            if self.poke_type:
                stats.append(f"Type {self.poke_type}")
            if self.weakness:
                stats.append(f"Weakness {self.weakness}")
            if self.resistance:
                stats.append(f"Resistance {self.resistance}")
            if self.retreat:
                stats.append(f"Retreat {self.retreat}")
            if self.previous_stage:
                stats.append(f"Evolves from {self.previous_stage}")
            if stats:
                lines.append("    " + " | ".join(stats))
        for m in self.moves:
            parts = [f"    {m.name}"]
            if m.cost:
                parts.append(f"cost {m.cost}")
            if m.damage:
                parts.append(f"damage {m.damage}")
            lines.append(" | ".join(parts))
            if m.effect:
                lines.append(f"      {m.effect}")
        return "\n".join(lines)


def card_csv_path() -> Path:
    return _repo_root() / "data" / "raw" / "EN_Card_Data.csv"


@functools.lru_cache(maxsize=1)
def load_card_texts() -> dict[int, CardText]:
    """cardId -> CardText。CSVの複数行を1カードへ畳む。"""
    path = card_csv_path()
    if not path.is_file():
        raise FileNotFoundError(f"カードCSVが見つかりません: {path}")
    grouped: dict[int, list[dict]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                cid = int(row["Card ID"])
            except (KeyError, TypeError, ValueError):
                continue
            grouped.setdefault(cid, []).append(row)

    out: dict[int, CardText] = {}
    for cid, rows in grouped.items():
        head = rows[0]
        moves: list[Move] = []
        for r in rows:
            name = _clean(r.get("Move Name"))
            if name is None:
                continue
            moves.append(
                Move(
                    name=name,
                    cost=_clean(r.get("Cost")),
                    damage=_clean(r.get("Damage")),
                    effect=_clean(r.get("Effect Explanation")),
                )
            )
        out[cid] = CardText(
            card_id=cid,
            name=_clean(head.get("Card Name")) or f"Card#{cid}",
            kind=_clean(head.get("Stage (Pokémon)/Type (Energy and Trainer)")) or "Unknown",
            rule=_clean(head.get("Rule")),
            category=_clean(head.get("Category")),
            previous_stage=_clean(head.get("Previous stage")),
            hp=_clean(head.get("HP")),
            poke_type=_clean(head.get("Type")),
            weakness=_clean(head.get("Weakness")),
            resistance=_clean(head.get("Resistance (Type)")),
            retreat=_clean(head.get("Retreat")),
            moves=tuple(moves),
        )
    return out


def card_name(card_id: int | None) -> str:
    """cardId -> カード名。未知IDでも落とさない（探索/ログ表示で使うため）。"""
    if not card_id:
        return "Unknown"
    c = load_card_texts().get(int(card_id))
    return c.name if c else f"Card#{card_id}"


@functools.lru_cache(maxsize=8)
def deck_card_ids(deck_csv: str) -> tuple[int, ...]:
    """デッキCSV（1行1枚のcardId）→ 出現順ユニークな cardId タプル。"""
    path = Path(deck_csv)
    if not path.is_absolute():
        path = _repo_root() / path
    ids: list[int] = []
    seen: set[int] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                cid = int(s.split(",")[0])
            except ValueError:
                continue  # ヘッダ行など
            if cid not in seen:
                seen.add(cid)
                ids.append(cid)
    return tuple(ids)


def render_card_reference(card_ids: tuple[int, ...] | list[int], title: str) -> str:
    """カード効果文ブロックを描画する（system固定部・user動的追記の両方で使う）。"""
    table = load_card_texts()
    lines = [title]
    for cid in card_ids:
        c = table.get(int(cid))
        if c is not None:
            lines.append(c.render())
    return "\n".join(lines)
