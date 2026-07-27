"""開始状態プール — HSD-RC（人間介入ライン）の restart 分布素材。

human_play_cli / LLMデモ対局の記録（decisions.jsonl）から、`search_begin` で
復元可能な盤面スナップショットを収穫し、逆カリキュラムPPOのエピソード開始
状態プールを作る（docs/人間介入学習ライン設計案.md Phase 0/1）。

エントリ形式（1行JSON）:
  obs         : 生観測（search_begin_input込み・行動者視点）
  seat        : 行動者のプレイヤー番号（学習者はこの席から再開する）
  decks       : {player0, player1} 60枚リスト（決定化の真値）
  turn        : グローバルターン
  remaining   : この決定から終局までの残り決定数（層タグの一次キー）
  layer       : 残り決定数の分位層 0(終盤寄り)〜K-1(序盤寄り)
  tags        : コンボ状況フラグ（munki_armed / own_damage / adrena_ready 等）
  source      : human / llm / policy / opponent（この決定の実行者）
  match       : 由来対局ディレクトリ名
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

CID_MUNKIDORI = 112
CID_DARK_ENERGY = 7

SCHEMA = "start_pool_v1"


# ---------- 盤面タグ ----------

def board_tags(obs: dict, seat: int) -> list[str]:
    """コンボ準備状況の汎用フラグ（カリキュラム層/選別に使う）。"""
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if seat >= len(players):
        return []
    me = players[seat]
    tags: list[str] = []
    mons = [m for m in ((me.get("active") or []) + (me.get("bench") or [])) if m]
    munki = [m for m in mons if int(m.get("id", 0)) == CID_MUNKIDORI]
    if munki:
        tags.append("munki_in_play")
        if any(CID_DARK_ENERGY in (m.get("energies") or []) for m in munki):
            tags.append("munki_armed")  # 悪エネ付き=アドレナブレイン可
    if any((m.get("hp") or 0) < (m.get("maxHp") or 0) for m in mons):
        tags.append("own_damage")  # 自分の場にダメカン（移動元がある）
    if "munki_armed" in tags and "own_damage" in tags:
        tags.append("adrena_ready")  # 発動条件が完全に揃った状態
    opp = players[1 - seat] if len(players) > 1 else {}
    opp_mons = [m for m in ((opp.get("active") or []) + (opp.get("bench") or []))
                if m]
    if any(0 < (m.get("hp") or 999) <= 30 for m in opp_mons):
        tags.append("opp_low_hp")  # 3個のせ替えで即KO圏
    return tags


# ---------- 収穫 ----------

def _fingerprint(obs: dict) -> str:
    """重複除去用の軽量盤面署名。"""
    cur = obs.get("current") or {}
    parts = [str(cur.get("turn", -1)), str(cur.get("yourIndex", -1))]
    for ps in cur.get("players") or []:
        mons = [m for m in ((ps.get("active") or []) + (ps.get("bench") or []))
                if m]
        parts.append(",".join(
            f"{m.get('id')}:{m.get('hp')}:{len(m.get('energies') or [])}"
            for m in mons))
        parts.append(f"h{ps.get('handCount')}d{ps.get('deckCount')}"
                     f"p{len(ps.get('prize') or [])}")
    return "|".join(parts)


def iter_match_entries(match_dir: Path,
                       min_turn: int = 1,
                       history_max: int = 96) -> Iterator[dict]:
    """1対局の記録から復元可能スナップショットを列挙する。

    history: その席がこの決定までに観測した (turn, logs) 列。復元時に
    HistoryTracker へ順に observe させると、ライブ対局と同じ履歴文脈で
    方策のGRUを再開できる（イベント数は末尾 history_max 件に切り詰め）。
    """
    dec = match_dir / "decisions.jsonl"
    meta_p = match_dir / "meta.json"
    if not dec.exists() or not meta_p.exists():
        return
    meta = json.loads(meta_p.read_text())
    rows = [json.loads(line) for line in dec.open(encoding="utf-8")]
    total = len(rows)
    hist: dict[int, list[dict]] = {0: [], 1: []}
    for row in rows:
        obs = row.get("obs") or {}
        cur = obs.get("current") or {}
        seat = int(row["player"])
        entry_hist = list(hist[seat])  # この決定「前」までの履歴
        logs = obs.get("logs") or []
        if logs:
            hist[seat].append({"turn": int(cur.get("turn", 0)), "logs": logs})
            n_ev = sum(len(h["logs"]) for h in hist[seat])
            while len(hist[seat]) > 1 and n_ev > history_max:
                n_ev -= len(hist[seat][0]["logs"])
                hist[seat].pop(0)
        if not obs.get("search_begin_input"):
            continue
        if int(cur.get("turn", 0)) < min_turn:
            continue
        yield {
            "obs": obs,
            "seat": seat,
            "decks": meta.get("decks"),
            "opponent": meta.get("opponent"),
            "history": entry_hist,
            "turn": int(cur.get("turn", 0)),
            "remaining": total - int(row["i"]),
            "tags": board_tags(obs, seat),
            "source": row.get("source"),
            "match": match_dir.name if match_dir.parent.name == "."
                     else f"{match_dir.parent.name}/{match_dir.name}",
        }


def build_pool(session_dirs: list[Path], out_path: Path,
               min_turn: int = 1, layers: int = 4,
               only_tags: Optional[set[str]] = None) -> dict:
    """セッション群からプールを構築し JSONL + manifest を書く。"""
    entries: list[dict] = []
    seen: set[str] = set()
    dup = 0
    for sdir in session_dirs:
        for mdir in sorted(Path(sdir).glob("game*")):
            for e in iter_match_entries(mdir, min_turn=min_turn):
                if only_tags and not (only_tags & set(e["tags"])):
                    continue
                fp = _fingerprint(e["obs"])
                if fp in seen:
                    dup += 1
                    continue
                seen.add(fp)
                entries.append(e)
    if not entries:
        raise SystemExit("プール対象のスナップショットが0件です")

    # 層タグ: 残り決定数の分位（0=終局に近い層。逆カリキュラムはここから開始）
    order = sorted(e["remaining"] for e in entries)
    bounds = [order[int(len(order) * (k + 1) / layers) - 1]
              for k in range(layers)]
    for e in entries:
        e["layer"] = next(k for k, b in enumerate(bounds) if e["remaining"] <= b)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    manifest = {
        "schema": SCHEMA,
        "entries": len(entries),
        "duplicates_skipped": dup,
        "layers": layers,
        "layer_bounds_remaining": bounds,
        "by_layer": dict(Counter(e["layer"] for e in entries)),
        "by_source": dict(Counter(e["source"] for e in entries)),
        "by_tag": dict(Counter(t for e in entries for t in e["tags"])),
        "sessions": [str(s) for s in session_dirs],
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest
