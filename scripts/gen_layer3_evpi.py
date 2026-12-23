#!/usr/bin/env python
"""EVPI（読みの価値）の測定 — 診断ラウンド項目5（orders REV:4/REV:5・D10）。

現行ラベルは決定化を1本ずつ引いて平均するので、隠れ情報がならされて
**構造上「読み」を教えられない**（読み無しの公開情報最適化になっている）。
そこで同じ決定の上で、**手札 h を固定した条件付き Q(c|h)** を作り

    EVPI = E_h[max_c Q(c|h)] − max_c E_h[Q(c|h)]

を測る。「読みが完璧なら取れる追加利得の上限」の推定である。

近似の位置づけ（レポート必須）: h の分布は決定化＝未観測カードの真のマルチセット
からの一様標本であり、**相手の打ち回しから履歴推論した事後ではない**。よって
本EVPIは「履歴推論なし情報集合に対する完全情報価値」の近似。既存のQラベルも
同じ決定化を使っているので、**測定系としては一貫**している。

対象は既存 v1 ラベルの決定を層化抽出（boss を厚めに）。生 obs は v1 に
`search_begin_input` を落として保存してあるためフォークに使えないので、
**キャリア対局を同じシードで再走**して同じ決定点に戻る（G1で決定論は実証済み）。
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

SCHEMA = "layer3_evpi_v1"
_W: dict = {}


def build_targets(label_dir: str, n_target: int, boss_weight: float,
                  seed: int) -> dict:
    """v1ラベルから (試合 -> 対象decision_index集合) を層化抽出する。

    boss を厚めに採る。試合単位でまとめるのは、1試合の再走で複数の決定を
    まかなえるため（再走コストを decision 数で割れる）。
    """
    rows = []
    for f in sorted(glob.glob(str(Path(label_dir) / "labels" / "*.pkl.gz"))):
        d = pickle.load(gzip.open(f, "rb"))
        for r in d["records"]:
            rows.append((r["opponent"], r["seed"], r["side"],
                         r["decision_index"], r["cls"]))
    rng = random.Random(seed)
    by_cls = defaultdict(list)
    for row in rows:
        by_cls[row[4]].append(row)
    for v in by_cls.values():
        rng.shuffle(v)
    # boss を boss_weight 倍の比率まで厚くする
    quota = {}
    n_boss = min(len(by_cls.get("boss", [])), int(n_target * boss_weight))
    quota["boss"] = n_boss
    rest = n_target - n_boss
    others = [c for c in by_cls if c != "boss"]
    tot = sum(len(by_cls[c]) for c in others) or 1
    for c in others:
        quota[c] = min(len(by_cls[c]), int(rest * len(by_cls[c]) / tot))
    picked = []
    for c, q in quota.items():
        picked.extend(by_cls[c][:q])
    games = defaultdict(list)
    for opp, sd, side, di, cls in picked:
        games[(opp, sd, side)].append(di)
    return {"games": {f"{k[0]}|{k[1]}|{k[2]}": sorted(v)
                      for k, v in games.items()},
            "n_decisions": len(picked),
            "by_class": {c: quota[c] for c in quota}}


def _init_worker(cfg: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.board_reading.layer3.carrier import teacher_deck
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    ct, rt = load_teacher_instances("HydrapplePathA/rulebase", n=2)
    _W.update({"cfg": cfg, "deck": teacher_deck(), "carrier_teacher": ct,
               "rollout_teacher": rt, "copps": {}, "ropps": {}, "odecks": {}})


def _opps(name: str):
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    pool = str(_REPO / "configs/opponent_pool.yaml")
    if name not in _W["copps"]:
        deck, pol = load_any_opponent(name, pool_path=pool)
        _W["copps"][name] = pol
        _W["odecks"][name] = list(deck)
        _, rp = load_any_opponent(name, pool_path=pool)
        _W["ropps"][name] = rp
    return _W["copps"][name], _W["ropps"][name], _W["odecks"][name]


def _run_game(task: tuple[str, list[int]]) -> dict:
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3.carrier import run_carrier

    key, want = task
    opp_name, sd, side = key.split("|")
    sd, side = int(sd), int(side)
    cfg = _W["cfg"]
    cpol, rpol, odeck = _opps(opp_name)
    stats = FK.ForkStats()
    want_set = set(want)
    recs: list[dict] = []
    t0 = time.perf_counter()

    def hook(view):
        if view.index not in want_set:
            return None
        res = FK.evpi_decision(
            view, my_deck=_W["deck"], opp_deck=odeck,
            rollout_teacher=_W["rollout_teacher"], opp_factory=lambda: rpol,
            k=cfg["k"], n_hands=cfg["n_hands"],
            rollouts_per_hand=cfg["rollouts_per_hand"],
            seed=(sd * 1_000_003 + view.index * 9_176 + cfg["label_seed"]),
            max_decisions=cfg["max_playout_decisions"], stats=stats,
            carrier_opp=(cpol if cfg["carry_opp_state"] else None))
        if res is None:
            return None
        recs.append({
            "schema": SCHEMA, "opponent": opp_name, "seed": sd, "side": side,
            "decision_index": view.index, "turn": view.turn,
            "context": view.context, "n_options": view.n_options,
            "scores": list(view.scores), "chosen": list(view.chosen),
            **res,
        })
        return None

    run_carrier(opp_name, sd, side, _W["carrier_teacher"], deck=_W["deck"],
                hook=hook, trace=False,
                opponent_cache={opp_name: (odeck, cpol)})
    out_dir = Path(cfg["out_dir"]) / "evpi"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{opp_name}_{sd}_{side}.pkl.gz"
    tmp = path.with_suffix(".tmp")
    summary = {"opponent": opp_name, "seed": sd, "side": side,
               "n_records": len(recs), "n_wanted": len(want),
               "elapsed_sec": round(time.perf_counter() - t0, 2),
               "stats": asdict(stats)}
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        pickle.dump({"schema": SCHEMA, "summary": summary, "records": recs},
                    fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/board_reading/rollout_labels/v1")
    ap.add_argument("--out-dir", default="data/board_reading/rollout_labels/evpi_v1")
    ap.add_argument("--n-target", type=int, default=2000)
    ap.add_argument("--boss-weight", type=float, default=0.40,
                    help="対象決定に占める boss の比率（層化・厚め）")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-hands", type=int, default=8)
    ap.add_argument("--rollouts-per-hand", type=int, default=8)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-playout-decisions", type=int, default=600)
    ap.add_argument("--label-seed", type=int, default=7)
    ap.add_argument("--seed", type=int, default=20260810)
    args = ap.parse_args()

    tg = build_targets(args.labels, args.n_target, args.boss_weight, args.seed)
    cfg = {"k": args.k, "n_hands": args.n_hands,
           "rollouts_per_hand": args.rollouts_per_hand,
           "max_playout_decisions": args.max_playout_decisions,
           "label_seed": args.label_seed, "carry_opp_state": True,
           "out_dir": args.out_dir}
    out = Path(args.out_dir)
    (out / "evpi").mkdir(parents=True, exist_ok=True)
    (out / "targets.json").write_text(json.dumps(
        {"config": cfg, **tg}, ensure_ascii=False, indent=1))

    todo = [(k, v) for k, v in tg["games"].items()
            if not (out / "evpi" / f"{k.replace('|','_')}.pkl.gz").exists()]
    print(f"=== EVPI 測定 ===")
    print(f"  対象 {tg['n_decisions']}決定 / {len(tg['games'])}試合 "
          f"（残り {len(todo)}）/ {args.workers}ワーカ")
    print(f"  内訳 {tg['by_class']}")
    print(f"  H={args.n_hands} 手札 × r={args.rollouts_per_hand} 本 × k={args.k}"
          f" = {args.n_hands*args.rollouts_per_hand*args.k} プレイアウト/決定",
          flush=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    done = 0
    tot = 0
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(cfg,)) as ex:
        for s in ex.map(_run_game, todo):
            done += 1
            tot += s["n_records"]
            if done % max(1, len(todo) // 30) == 0 or done == len(todo):
                el = time.time() - t0
                print(f"  [{done}/{len(todo)}] {tot}決定 {el:.0f}s", flush=True)
    print(f"完了 {tot}決定 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
