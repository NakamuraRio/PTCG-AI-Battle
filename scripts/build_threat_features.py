#!/usr/bin/env python
"""REV5-T2: 3ソースの決定時観測 → 特徴行列（ラベルと同一キーで結合可能）。

`build_threat_labels.py` と**同じ走査規約**（fresh観測列・MAIN決定のみ・
同じ main_index / pos の採番）で歩き、各決定点の
`board_reading.threat_features.build_features` を1行として出す。

出力: data/board_reading/threat_labels/{src}_X.npz
  keys  … "<game_id>:<side>:<main_index>"（corpus/prod）/ "<game_key>:<pos>"（battery）
  X     … float32 [N, D]
  names … 列名（feature_names() の正典順）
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
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from build_reading_pretrain import fresh_obs_stream  # noqa: E402
from ptcg_rl.board_reading.threat_features import (  # noqa: E402
    build_features, feature_names, features_to_array,
)

T_TURN_START, T_MOVE, T_HP = 2, 6, 16


class HistoryScan:
    """イベント列を歩き、決定時点の履歴由来量を返す（REV8-T8 第1段）。

    my_ko_last_turn     … 直前の相手ターンに自分のポケモンがKOされたか
    opp_ko_last_my_turn … 直前の自分のターンに相手のポケモンがKOされたか
                          （Horrifying Revenge = 攻撃側が「自分のポケモンが
                          相手の前ターンにKOされた」時に+100 する技の条件）
    my_dmg_last_turn    … 直前の相手ターンに自分側が受けた総ダメージ

    ターン境界は TURN_START(2) の playerIndex で判定する。窓の定義は
    build_threat_labels.py と同一規約（同じイベント意味論を共有）。
    """

    def __init__(self, me: int) -> None:
        self.me = me
        self.cur_owner: int | None = None
        # 現在ターンの集計
        self._ko_me = self._ko_opp = 0
        self._dmg_me = 0.0
        # 直前ターン（所有者別）に確定した集計
        self.last = {"my_ko_in_opp_turn": 0.0, "opp_ko_in_my_turn": 0.0,
                     "my_dmg_in_opp_turn": 0.0}

    def _flush(self) -> None:
        if self.cur_owner is None:
            return
        if self.cur_owner != self.me:      # 相手のターンが終わった
            self.last["my_ko_in_opp_turn"] = float(self._ko_me)
            self.last["my_dmg_in_opp_turn"] = float(self._dmg_me)
        else:                              # 自分のターンが終わった
            self.last["opp_ko_in_my_turn"] = float(self._ko_opp)
        self._ko_me = self._ko_opp = 0
        self._dmg_me = 0.0

    def feed(self, events: list[dict]) -> None:
        for ev in events:
            t = ev.get("type")
            if t == T_TURN_START:
                self._flush()
                self.cur_owner = ev.get("playerIndex")
                continue
            pi = ev.get("playerIndex")
            if (t == T_MOVE and ev.get("toArea") == 3
                    and ev.get("fromArea") in (4, 5)):
                # KO はトラッシュ送りとして現れる（labels と同一規約）。
                # **fromArea を場(4=アクティブ/5=ベンチ)に限る**こと:
                # 限らないと手札/エネのトラッシュも数え、さらに KO 時に一緒に
                # 落ちる preEvolution(area=10) で1体が複数カウントされる
                # （実測: 1ターンあたり最大8という物理的にあり得ない値になった）
                if pi == self.me:
                    self._ko_me += 1
                else:
                    self._ko_opp += 1
            elif t == T_HP and (ev.get("value") or 0) < 0 and pi == self.me:
                self._dmg_me += -int(ev["value"])

    def snapshot(self) -> dict[str, float]:
        return {
            "my_ko_last_turn": self.last["my_ko_in_opp_turn"],
            "opp_ko_last_my_turn": self.last["opp_ko_in_my_turn"],
            "my_dmg_last_turn": self.last["my_dmg_in_opp_turn"],
        }


def _replay_rows(path: str, sides: tuple[int, ...], gid: int | None):
    with open(path, encoding="utf-8") as f:
        ep = json.load(f)
    steps = ep.get("steps") or []
    if len(steps) < 3:
        return [], []
    if gid is None:
        gid = int((ep.get("info") or {}).get("EpisodeId", 0) or 0)
    keys, rows = [], []
    for me in sides:
        main_index = 0
        hist = HistoryScan(me)
        for _t, obs, _fin in fresh_obs_stream(steps, me):
            hist.feed(obs.get("logs") or [])
            sel = obs.get("select")
            if not sel:
                continue
            ctx = sel.get("context", -1)
            if int(ctx if ctx is not None else 0) != 0:
                continue
            keys.append(f"{gid}:{me}:{main_index}")
            rows.append(features_to_array(
                build_features(obs, me, hist.snapshot())))
            main_index += 1
    return keys, rows


def _work(args_tuple):
    path, sides, gid = args_tuple
    try:
        keys, rows = _replay_rows(path, sides, gid)
        return keys, rows, Counter({"games_ok": 1})
    except Exception as e:  # noqa: BLE001
        return [], [], Counter({f"fail:{type(e).__name__}": 1})


def _save(keys, rows, qc, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    X = (np.stack(rows).astype(np.float32) if rows
         else np.zeros((0, len(feature_names())), dtype=np.float32))
    np.savez_compressed(out_path, keys=np.asarray(keys, dtype=object),
                        X=X, names=np.asarray(feature_names(), dtype=object))
    nan_rate = float(np.isnan(X).mean()) if X.size else 0.0
    print(f"[feat] {out_path.name}: rows={len(keys)} dim={X.shape[1]} "
          f"NaN率={nan_rate:.3f} qc={dict(qc)}", flush=True)


def run_corpus(out: Path, workers: int, limit: int | None) -> None:
    base = _REPO / "data/episodes/pokemon-tcg-ai-battle"
    files = sorted((base / "_topband_stage").glob("*.json"))
    pal = [p for p in sorted((base / "_palsystem_stage").glob("*.json"))
           if p.resolve().exists()]
    sel = files[:limit] + (pal[:max(2, limit // 10)] if limit else pal)
    tasks = [(str(p), (0, 1), None) for p in sel]
    keys, rows, qc = [], [], Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, r, q in pool.map(_work, tasks, chunksize=8):
            keys.extend(k)
            rows.extend(r)
            qc.update(q)
    _save(keys, rows, qc, out / "corpus_X.npz")


def run_prod(out: Path, workers: int) -> None:
    pe = _REPO / "data/board_reading/prod_eval"
    collect = json.loads((pe / "collect.json").read_text())
    side_of: dict[int, tuple[int, ...]] = {}
    for rows_ in collect["tables"].values():
        for r in rows_:
            gid = int(r["id"])
            if r.get("self_play"):
                side_of[gid] = (0, 1)
            elif r.get("my_index") is not None:
                side_of[gid] = (int(r["my_index"]),)
    tasks = [(str(p), side_of[int(p.stem)], int(p.stem))
             for p in sorted((pe / "raw").glob("*.json"))
             if int(p.stem) in side_of]
    keys, rows, qc = [], [], Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, r, q in pool.map(_work, tasks, chunksize=4):
            keys.extend(k)
            rows.extend(r)
            qc.update(q)
    _save(keys, rows, qc, out / "prod_X.npz")


def run_battery(out: Path, limit: int | None) -> None:
    files = sorted(glob.glob(str(
        _REPO / "results/board_reading/battery_dataset/games/*.pkl.gz")))[:limit]
    keys, rows, qc = [], [], Counter()
    for path in files:
        try:
            with gzip.open(path, "rb") as f:
                d = pickle.load(f)
            me = int(d["meta"]["side"])
            gk = d["meta"]["game_key"]
            # battery は両視点タイムラインを持つ。自視点の版を優先して歩く
            tl = [(pair[me] if pair[me] is not None else pair[1 - me]) or {}
                  for pair in d["timeline"]]
            hist = HistoryScan(me)
            fed = 0
            for x in d["decisions"]:
                pos = int(x["pos"])
                if pos > fed:
                    hist.feed(tl[fed:pos])
                    fed = pos
                if int(x.get("context", -1) or 0) != 0:
                    continue
                keys.append(f"{gk}:{pos}")
                rows.append(features_to_array(
                    build_features(x["obs"], me, hist.snapshot())))
            qc["games_ok"] += 1
        except Exception as e:  # noqa: BLE001
            qc[f"fail:{type(e).__name__}"] += 1
    _save(keys, rows, qc, out / "battery_X.npz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("corpus", "battery", "prod", "all"),
                    default="all")
    ap.add_argument("--out-dir",
                    default=str(_REPO / "data/board_reading/threat_labels"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.source in ("battery", "all"):
        run_battery(out, args.limit)
    if args.source in ("prod", "all"):
        run_prod(out, args.workers)
    if args.source in ("corpus", "all"):
        run_corpus(out, args.workers, args.limit)


if __name__ == "__main__":
    main()
