#!/usr/bin/env python
"""T1(REV5): 次の相手ターンの自アクティブ被ダメ/KOラベル抽出（3ソース共通コア）。

ラベル（各 MAIN 決定時点 t につき）:
  has_next_opp_turn   … 決定後に相手の TURN_START が来たか（False=打ち切り・学習除外）
  dmg_at_t / ko_at_t  … 決定時のアクティブ個体(serial)が「次の相手ターン窓」に受けた
                        HPロス合計 / トラッシュ送り（ベンチ退避後の狙撃被弾も追う）
  dmg_spot / ko_spot  … 相手ターン開始時点のアクティブ在位者が同窓で受けたHPロス/KO
  switched_out        … 決定時アクティブ ≠ 相手ターン開始時アクティブ
  active_hp_at_t      … 決定時アクティブの残りHP（would_die 検算・特徴用）

窓の定義: 決定後最初の相手 TURN_START から、次の自分 TURN_START の直前まで
（相手ターン本体＋ターン間チェックアップの毒等を含む。自ターン内の反動は含めない）。

イベント意味論（battery 900試合の決定毎 active_serial 真値で実測確認済み）:
  - 占有者変更: MOVE(6) toArea=4 → serial / SWITCH(8) → serialBench /
    CHANGE(9) serialBefore==occ → serialAfter / EVOLVE(12) serialTarget==occ → serial /
    DEVOLVE(13) serial==occ → serialTarget
  - KO: 対象 serial の MOVE(6) toArea=3（KOはトラッシュ送りとして現れる）
  - ダメージ: HP_CHANGE(16) value<0 の |value| 合計（putDamageCounter 両方含む）

自己検定: 各決定点で追跡中の占有者と観測の active serial を照合。不一致は
カウントして観測値でリセット（リセット後の決定はラベル有効・不一致率を報告）。

ソース:
  corpus  data/episodes/.../_topband_stage + _palsystem_stage（両視点・(game_id,side,main_index)）
  battery results/board_reading/battery_dataset/games/*.pkl.gz（(game_key,pos)）
  prod    data/board_reading/prod_eval/raw/*.json（collect.json の my_index / self_play=両視点）
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import glob
import gzip
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_reading_pretrain import fresh_obs_stream  # noqa: E402  (自作・フェーズ1)

T_TURN_START, T_MOVE, T_SWITCH, T_CHANGE, T_EVOLVE, T_DEVOLVE, T_HP = \
    2, 6, 8, 9, 12, 13, 16


# --------------------------------------------------------------------- コア

@dataclass
class DecisionPoint:
    key: dict            # ソース固有の結合キー
    pos: int             # events 内の位置（pos より前が既発生）
    turn: int
    active_serial: int | None
    active_hp: int | None


def _lineage_step(s: int | None, ev: dict, me: int) -> int | None:
    """個体系譜の追跡: 進化/退化で serial を付け替える（KO会計の同一個体化）。"""
    if s is None or ev.get("playerIndex") != me:
        return s
    t = ev.get("type")
    if t == T_EVOLVE and ev.get("serialTarget") == s:
        return ev.get("serial")
    if t == T_DEVOLVE and ev.get("serial") == s:
        return ev.get("serialTarget")
    return s


def _occupant_step(occ: int | None, ev: dict, me: int) -> int | None:
    """自分側の占有者遷移。関与しないイベントは素通し。"""
    if ev.get("playerIndex") != me:
        return occ
    t = ev.get("type")
    if t == T_MOVE:
        if ev.get("toArea") == 4:
            return ev.get("serial")
        if ev.get("fromArea") == 4 and ev.get("serial") == occ:
            return None
    elif t == T_SWITCH:
        return ev.get("serialBench")
    elif t == T_CHANGE and ev.get("serialBefore") == occ:
        return ev.get("serialAfter")
    elif t == T_EVOLVE and ev.get("serialTarget") == occ:
        return ev.get("serial")
    elif t == T_DEVOLVE and ev.get("serial") == occ:
        return ev.get("serialTarget")
    return occ


def extract_game_labels(
    events: list[dict],
    decisions: list[DecisionPoint],
    me: int,
) -> tuple[list[dict], Counter]:
    """1試合ぶんのラベル。(rows, qc_counter) を返す。"""
    qc: Counter = Counter()
    n = len(events)
    # 前計算: 各位置の「次の相手TURN_START位置」「その窓の終端（次の自TURN_START）」
    opp = 1 - me
    rows: list[dict] = []

    occ: int | None = None
    occ_at: list[int | None] = [None] * (n + 1)   # 位置 p 直前の占有者
    for p, ev in enumerate(events):
        occ_at[p] = occ
        occ = _occupant_step(occ, ev, me)
    occ_at[n] = occ

    for dec in decisions:
        pos = dec.pos
        # 自己検定: 追跡占有者 vs 観測の active serial
        tracked = occ_at[min(pos, n)]
        truth = dec.active_serial
        if truth is not None:
            if tracked is None:
                # セットアップの face-down 配置(type7・serial無し)は追跡不能。
                # 最初の決定の観測値で同期する（不一致ではない）
                qc["occ_init_sync"] += 1
            else:
                qc["occ_checked"] += 1
            if tracked != truth:
                if tracked is not None:
                    qc["occ_mismatch"] += 1
                # 以降の追跡を観測値で補正（この決定のラベルは truth 基準で有効）
                occ2 = truth
                for p in range(min(pos, n), n):
                    occ_at[p] = occ2
                    occ2 = _occupant_step(occ2, events[p], me)
                occ_at[n] = occ2
        serial_t = truth if truth is not None else tracked
        # 窓探索
        w_start = w_end = None
        for p in range(pos, n):
            ev = events[p]
            if ev.get("type") == T_TURN_START:
                if w_start is None and ev.get("playerIndex") == opp:
                    w_start = p
                elif w_start is not None and ev.get("playerIndex") == me:
                    w_end = p
                    break
        if w_start is None:
            rows.append({**dec.key, "has_next_opp_turn": False,
                         "active_hp_at_t": dec.active_hp})
            qc["censored_no_opp_turn"] += 1
            continue
        w_end = w_end if w_end is not None else n
        # 「個体」は進化系譜を追う: 決定時アクティブが後で進化しても同一個体として
        # 追跡する（EVOLVE/DEVOLVE で serial を付け替え）。これをしないと
        # 「進化後にKOされた個体」が dmg=0/KO=True に割れる（battery実測413件）
        unit = serial_t
        for p in range(pos, w_start):
            unit = _lineage_step(unit, events[p], me)
        spot_serial = occ_at[w_start]
        spot = spot_serial
        dmg_t = dmg_spot = 0
        ko_t = ko_spot = False
        atk_ids: list[int] = []
        for p in range(w_start, w_end):
            ev = events[p]
            # 窓内で相手が使った技ID（REV6-T7: 残差の技別集計に使う）
            if ev.get("playerIndex") == opp and ev.get("type") == 15:
                a = ev.get("attackId")
                if a is not None:
                    atk_ids.append(int(a))
            if ev.get("playerIndex") != me:
                continue
            t = ev.get("type")
            s = ev.get("serial")
            if t == T_HP and (ev.get("value") or 0) < 0:
                loss = -int(ev["value"])
                if s == unit:
                    dmg_t += loss
                if s == spot:
                    dmg_spot += loss
            elif t == T_MOVE and ev.get("toArea") == 3:
                if s == unit:
                    ko_t = True
                if s == spot:
                    ko_spot = True
            unit = _lineage_step(unit, ev, me)
            spot = _lineage_step(spot, ev, me)
        rows.append({
            **dec.key,
            "has_next_opp_turn": True,
            "dmg_at_t": dmg_t, "ko_at_t": ko_t,
            "dmg_spot": dmg_spot, "ko_spot": ko_spot,
            "switched_out": (unit is not None and spot_serial is not None
                             and unit != spot_serial),
            "spot_known": spot_serial is not None,
            # REV9-① 反実仮想検証用: 相手ターン開始時の在位者 serial
            # （実際にどのベンチへ交代したかの同定に使う）
            "spot_serial": spot_serial,
            "unit_serial": unit,
            "active_hp_at_t": dec.active_hp,
            "turn": dec.turn,
            "opp_attack_ids": atk_ids,
        })
        qc["labelled"] += 1
        if ko_t:
            qc["ko_at_t"] += 1
            if dmg_t == 0:
                qc["ko_without_damage"] += 1   # 効果KO/どく等。少数のはず
        if ko_spot:
            qc["ko_spot"] += 1
    return rows, qc


# ------------------------------------------------------------- アダプタ

def _obs_active(obs: dict, me: int) -> tuple[int | None, int | None]:
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if me >= len(players):
        return None, None
    act = players[me].get("active") or []
    if not act or not act[0]:
        return None, None
    return act[0].get("serial"), act[0].get("hp")


def from_replay(path: str, sides: tuple[int, ...] = (0, 1),
                game_id: int | None = None):
    """corpus/prod 共通: 生リプレイ → (side ごとの events, decisions)。"""
    with open(path, encoding="utf-8") as f:
        ep = json.load(f)
    steps = ep.get("steps") or []
    if len(steps) < 3:
        return
    if game_id is None:
        game_id = int((ep.get("info") or {}).get("EpisodeId", 0) or 0)
    for me in sides:
        events: list[dict] = []
        decisions: list[DecisionPoint] = []
        main_index = 0
        for t, obs, _fin in fresh_obs_stream(steps, me):
            events.extend(obs.get("logs") or [])
            sel = obs.get("select")
            if not sel:
                continue
            ctx = sel.get("context", -1)
            if int(ctx if ctx is not None else 0) != 0:
                continue
            serial, hp = _obs_active(obs, me)
            cur = obs.get("current") or {}
            decisions.append(DecisionPoint(
                key={"game_id": game_id, "side": me, "main_index": main_index},
                # このobsのlogsは決定より過去 → extend後の長さが「既発生」位置
                pos=len(events),
                turn=int(cur.get("turn", 0) or 0),
                active_serial=serial, active_hp=hp,
            ))
            main_index += 1
        yield me, events, decisions


def from_battery(path: str):
    with gzip.open(path, "rb") as f:
        d = pickle.load(f)
    me = int(d["meta"]["side"])
    events = [
        (pair[me] if pair[me] is not None else pair[1 - me]) or {}
        for pair in d["timeline"]
    ]
    decisions = []
    for x in d["decisions"]:
        if int(x.get("context", -1) or 0) != 0:
            continue
        decisions.append(DecisionPoint(
            key={"game_key": d["meta"]["game_key"], "pos": int(x["pos"])},
            pos=int(x["pos"]),
            turn=int(x.get("turn", 0) or 0),
            active_serial=x.get("active_serial"),
            active_hp=x.get("active_hp"),
        ))
    return me, events, decisions, d["meta"]


# ------------------------------------------------------------- 実行

def _work_replay(args_tuple):
    path, sides, gid = args_tuple
    out = []
    qc = Counter()
    try:
        for me, events, decisions, in from_replay(path, sides, gid):
            rows, q = extract_game_labels(events, decisions, me)
            out.extend(rows)
            qc.update(q)
        qc["games_ok"] += 1
    except Exception as e:  # noqa: BLE001  破損1件で全体を止めない
        qc[f"game_fail:{type(e).__name__}"] += 1
    return out, qc


def run_corpus(out_dir: Path, workers: int, limit: int | None) -> None:
    base = _REPO / "data/episodes/pokemon-tcg-ai-battle"
    files = sorted((base / "_topband_stage").glob("*.json"))
    pal = [p for p in sorted((base / "_palsystem_stage").glob("*.json"))
           if p.resolve().exists()]
    tasks = [(str(p), (0, 1), None) for p in files[:limit] + pal[:limit and max(2, limit // 10) or None]]
    _run(tasks, out_dir / "corpus.jsonl.gz", out_dir / "corpus_qc.json", workers)


def run_prod(out_dir: Path, workers: int) -> None:
    pe = _REPO / "data/board_reading/prod_eval"
    collect = json.loads((pe / "collect.json").read_text())
    side_of: dict[int, tuple[int, ...]] = {}
    for rows in collect["tables"].values():
        for r in rows:
            gid = int(r["id"])
            if r.get("self_play"):
                side_of[gid] = (0, 1)
            elif r.get("my_index") is not None:
                side_of[gid] = (int(r["my_index"]),)
    tasks = []
    for p in sorted((pe / "raw").glob("*.json")):
        gid = int(p.stem)
        if gid in side_of:
            tasks.append((str(p), side_of[gid], gid))
    _run(tasks, out_dir / "prod.jsonl.gz", out_dir / "prod_qc.json", workers)


def run_battery(out_dir: Path, workers: int, limit: int | None) -> None:
    files = sorted(glob.glob(str(
        _REPO / "results/board_reading/battery_dataset/games/*.pkl.gz")))[:limit]
    all_rows: list[dict] = []
    qc = Counter()
    for path in files:
        try:
            me, events, decisions, meta = from_battery(path)
            rows, q = extract_game_labels(events, decisions, me)
            all_rows.extend(rows)
            qc.update(q)
            qc["games_ok"] += 1
        except Exception as e:  # noqa: BLE001
            qc[f"game_fail:{type(e).__name__}"] += 1
    _write(all_rows, qc, out_dir / "battery.jsonl.gz",
           out_dir / "battery_qc.json")


def _run(tasks, out_path: Path, qc_path: Path, workers: int) -> None:
    all_rows: list[dict] = []
    qc = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows, q in pool.map(_work_replay, tasks, chunksize=8):
            all_rows.extend(rows)
            qc.update(q)
    _write(all_rows, qc, out_path, qc_path)


def _write(rows: list[dict], qc: Counter, out_path: Path, qc_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    labelled = qc.get("labelled", 0)
    summary = {
        "rows": len(rows),
        "labelled": labelled,
        "qc": dict(qc),
        "occ_mismatch_rate": (
            qc.get("occ_mismatch", 0) / max(qc.get("occ_checked", 1), 1)),
        "ko_at_t_rate": qc.get("ko_at_t", 0) / max(labelled, 1),
        "ko_spot_rate": qc.get("ko_spot", 0) / max(labelled, 1),
        "ko_without_damage": qc.get("ko_without_damage", 0),
    }
    qc_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[threat] {out_path.name}: rows={len(rows)} labelled={labelled} "
          f"occ_mismatch={summary['occ_mismatch_rate']:.4f} "
          f"ko_at_t={summary['ko_at_t_rate']:.3f} "
          f"ko_spot={summary['ko_spot_rate']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("corpus", "battery", "prod", "all"),
                    default="all")
    ap.add_argument("--out-dir",
                    default=str(_REPO / "data/board_reading/threat_labels"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="スモーク: 各ソース先頭n試合")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.source in ("battery", "all"):
        run_battery(out, args.workers, args.limit)
    if args.source in ("prod", "all"):
        run_prod(out, args.workers)
    if args.source in ("corpus", "all"):
        run_corpus(out, args.workers, args.limit)


if __name__ == "__main__":
    main()
