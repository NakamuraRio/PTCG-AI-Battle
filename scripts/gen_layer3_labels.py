#!/usr/bin/env python
"""層3: ロールアウト実測ラベルの生成（C5・D9）。

1決定 = 1レコード。1試合 = 1ファイル（`labels/<opponent>_<seed>_<side>.pkl.gz`）で
**ファイルの有無だけで再開できる**。生成中は自己検査（同一決定化・同一候補での
プレイアウト再現性）を回し続け、manifest に記録する。

  # センサス（フォークせず対象決定の分布だけ数える。設計値を決めるのに使う）
  .venv/bin/python scripts/gen_layer3_labels.py --census --games 20 \
      --out results/board_reading/layer3_census.json

  # 本生成
  OMP_NUM_THREADS=1 nohup .venv/bin/python scripts/gen_layer3_labels.py \
      --games 60 --k 4 --m 32 --workers 16 \
      --out-dir data/board_reading/rollout_labels/v1 \
      > decks/HydrapplePathA/logs/reading_C5_gen_v1.log 2>&1 &

`gen_rollout_labels.py`（別ライン §8.8.13・Alakazam のプラン単位MCラベル）とは
別物なので名前を分けている。あちらは「ターン開始からK本のプランを打つ」、
こちらは「1決定の上位k候補を1手だけ強制する」。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

SCHEMA = "layer3_rollout_label_v1"


def build_entries(opponents: list[str], games: int, base_seed: int) -> list[dict]:
    """(相手, シード, 先後) の決定的リスト。`paired_eval.build_battery` と同じ規約。"""
    out = []
    for oi, opp in enumerate(opponents):
        for i in range(games):
            out.append({"opponent": opp, "seed": base_seed + oi * 10_000 + i,
                        "side": i % 2})
    return out


def _strip_obs(obs: dict) -> dict:
    """保存用 obs。`search_begin_input`（数十KBの探索blob・実時計依存）は落とす。"""
    import copy
    return copy.deepcopy({k: v for k, v in obs.items() if k != "search_begin_input"})


# ---------------------------------------------------------------- ワーカ

_W: dict = {}


def _init_worker(cfg: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.board_reading.layer3.carrier import teacher_deck
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    # 2体: キャリア対局用と、サンドボックス内プレイアウト用。**必ず別インスタンス**。
    carrier_t, rollout_t = load_teacher_instances("HydrapplePathA/rulebase", n=2)
    _W.update({
        "cfg": cfg, "deck": teacher_deck(),
        "carrier_teacher": carrier_t, "rollout_teacher": rollout_t,
        "carrier_opps": {}, "rollout_opps": {}, "opp_decks": {},
    })


def _opponents_for(name: str):
    """(キャリア用policy, ロールアウト用policy, 相手デッキ) を worker 内で使い回す。

    キャリア用とロールアウト用は**別インスタンス**。同じものを使うと、
    サンドボックス内のプレイアウトが本物の対局の簿記を壊す。
    """
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    pool = str(_REPO / "configs/opponent_pool.yaml")
    if name not in _W["carrier_opps"]:
        deck, pol = load_any_opponent(name, pool_path=pool)
        _W["carrier_opps"][name] = pol
        _W["opp_decks"][name] = list(deck)
        _, rpol = load_any_opponent(name, pool_path=pool)
        _W["rollout_opps"][name] = rpol
    return (_W["carrier_opps"][name], _W["rollout_opps"][name],
            _W["opp_decks"][name])


def _run_game(entry: dict) -> dict:
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import select as SEL
    from ptcg_rl.board_reading.layer3.carrier import run_carrier

    cfg = _W["cfg"]
    opp_name, seed, side = entry["opponent"], int(entry["seed"]), int(entry["side"])
    carrier_pol, rollout_pol, opp_deck = _opponents_for(opp_name)
    classes = tuple(cfg["classes"])
    stats = FK.ForkStats()
    records: list[dict] = []
    census: Counter = Counter()
    gaps: dict[str, list[float]] = defaultdict(list)
    sc = [0, 0]
    t0 = time.perf_counter()

    def hook(view):
        cls = SEL.classify(view, cfg["threshold"], cfg["select_metric"])
        census[cls or "not_labelable"] += 1
        if cls:
            gaps[cls].append(SEL.gap_top2(view.scores))
            if cfg["census"]:
                # Δ が越えるべき正規化後のロジット差。センサス時のみ計算する
                # （torch を毎決定叩くので本生成では回さない）
                gaps["margin_" + cls].append(SEL.logit_margin(view.scores))
        if cfg["census"] or cls not in classes:
            return None
        if cfg["max_per_game"] and len(records) >= cfg["max_per_game"]:
            return None
        res = FK.label_decision(
            view, my_deck=_W["deck"], opp_deck=opp_deck,
            rollout_teacher=_W["rollout_teacher"],
            opp_factory=lambda: rollout_pol,
            k=cfg["k"], m=cfg["m"],
            seed=(seed * 1_000_003 + view.index * 9_176 + cfg["label_seed"]),
            max_decisions=cfg["max_playout_decisions"], stats=stats,
            selfcheck=cfg["selfcheck"],
            carrier_opp=(carrier_pol if cfg["carry_opp_state"] else None),
        )
        if res is None:
            return None
        sc[0] += res["selfcheck_same"]
        sc[1] += res["selfcheck_total"]
        records.append({
            "schema": SCHEMA,
            "opponent": opp_name, "seed": seed, "side": side,
            "decision_index": view.index, "step": view.step, "turn": view.turn,
            "context": view.context, "n_options": view.n_options,
            "min_count": view.min_count, "max_count": view.max_count,
            "cls": cls,
            "scores": list(view.scores), "chosen": list(view.chosen),
            "history_events": [dict(e) for e in view.history_events],
            "obs": _strip_obs(view.obs),
            "k": res["k"], "m": res["n_playouts_requested"],
            "candidates": [asdict(c) for c in res["candidates"]],
        })
        return None            # 強制しない（キャリアは教師の on-policy 軌跡のまま）

    # キャリア対局の相手インスタンスは run_carrier 内で reset される
    result = run_carrier(opp_name, seed, side, _W["carrier_teacher"],
                         deck=_W["deck"], hook=hook, trace=False,
                         opponent_cache={opp_name: (opp_deck, carrier_pol)})
    elapsed = time.perf_counter() - t0
    # キャリア対局の実結果は、サンドボックスのプレイアウトが本物の続きを
    # どれだけ写せているかを測る唯一の外部基準（analyze 側で較正を見る）。
    real = 0.5 if result.winner < 0 else float(result.winner == side)
    for rec in records:
        rec["carrier_outcome"] = real
    summary = {
        "opponent": opp_name, "seed": seed, "side": side,
        "winner": result.winner, "turns": result.turns,
        "n_decisions": result.n_decisions, "n_labels": len(records),
        "elapsed_sec": round(elapsed, 2),
        "census": dict(census),
        "gap_samples": {k: v for k, v in gaps.items()},
        "stats": asdict(stats),
        "selfcheck_same": sc[0], "selfcheck_total": sc[1],
    }
    if cfg["census"]:
        return {"summary": summary, "path": None}

    out_dir = Path(cfg["out_dir"]) / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{opp_name}_{seed}_{side}.pkl.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        pickle.dump({"schema": SCHEMA, "summary": summary, "records": records},
                    fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return {"summary": summary, "path": str(path)}


# ---------------------------------------------------------------- main

def _quantiles(xs: list[float], ps=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {f"p{int(100*p)}": s[min(len(s) - 1, int(p * len(s)))] for p in ps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", default="@legacy9")
    ap.add_argument("--games", type=int, default=20, help="相手あたりの試合数")
    ap.add_argument("--base-seed", type=int, default=20260810)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=4, help="候補数（教師スコア上位k）")
    ap.add_argument("--m", type=int, default=32, help="候補あたりプレイアウト数")
    ap.add_argument("--select-metric", choices=["margin", "raw"], default="margin",
                    help="「迷い所」の測り方。margin=正規化後のロジット差"
                         "（＝Δが越えるべき量・推奨） / raw=教師の生スコア差")
    ap.add_argument("--threshold", type=float, default=2.0,
                    help="迷い所判定の上限。--select-metric margin なら 2.0 前後、"
                         "raw なら 2000 前後が目安")
    ap.add_argument("--classes", default="boss,main_close",
                    help="ラベル対象クラス（カンマ区切り）")
    ap.add_argument("--max-per-game", type=int, default=0,
                    help="1試合あたりのラベル上限（0=無制限）")
    ap.add_argument("--max-playout-decisions", type=int, default=600)
    ap.add_argument("--selfcheck", type=int, default=1,
                    help="1決定あたり、順位0候補を2度打って再現性を見るプレイアウト数")
    ap.add_argument("--label-seed", type=int, default=7)
    ap.add_argument("--no-carry-opp-state", action="store_true",
                    help="プレイアウト用の相手役へキャリア対局の試合内状態を写さない"
                         "（BC相手の履歴GRUが空のまま＝相手が素になる。対照実験用）")
    ap.add_argument("--census", action="store_true",
                    help="フォークせず対象決定の分布だけ数える")
    ap.add_argument("--out-dir", default="data/board_reading/rollout_labels/v1")
    ap.add_argument("--out", default=None, help="集計jsonの保存先（centsus時に有用）")
    args = ap.parse_args()

    if args.opponents.startswith("@"):
        from ptcg_rl.eval.opponent_pool import load_pool_set
        opponents = load_pool_set(str(_REPO / "configs/opponent_pool.yaml"),
                                  args.opponents[1:])
    else:
        opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]

    cfg = {
        "census": bool(args.census), "k": args.k, "m": args.m,
        "threshold": args.threshold, "select_metric": args.select_metric,
        "classes": [s.strip() for s in args.classes.split(",") if s.strip()],
        "max_per_game": args.max_per_game,
        "max_playout_decisions": args.max_playout_decisions,
        "selfcheck": args.selfcheck, "label_seed": args.label_seed,
        "carry_opp_state": not args.no_carry_opp_state,
        "out_dir": args.out_dir,
    }
    entries = build_entries(opponents, args.games, args.base_seed)
    if not args.census:
        out_dir = Path(args.out_dir)
        (out_dir / "labels").mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(
            {"schema": SCHEMA, "config": cfg, "opponents": opponents,
             "games_per_opponent": args.games, "base_seed": args.base_seed},
            ensure_ascii=False, indent=1))
        todo = [e for e in entries
                if not (out_dir / "labels"
                        / f"{e['opponent']}_{e['seed']}_{e['side']}.pkl.gz").exists()]
    else:
        todo = entries

    mode = "センサス" if args.census else "本生成"
    print(f"=== 層3ラベル{mode} ===")
    print(f"  {len(opponents)}相手 × {args.games}試合 = {len(entries)}試合 "
          f"（残り {len(todo)}）/ {args.workers}ワーカ")
    if not args.census:
        print(f"  k={args.k} m={args.m} {args.select_metric}<={args.threshold} "
              f"classes={cfg['classes']} out={args.out_dir}", flush=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    summaries: list[dict] = []
    tot_labels = 0
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(cfg,)) as ex:
        futs = [ex.submit(_run_game, e) for e in todo]
        for i, f in enumerate(futs):
            r = f.result()
            summaries.append(r["summary"])
            tot_labels += r["summary"]["n_labels"]
            if (i + 1) % max(1, len(futs) // 40) == 0 or i + 1 == len(futs):
                el = time.time() - t0
                sc_t = sum(s["selfcheck_total"] for s in summaries)
                sc_s = sum(s["selfcheck_same"] for s in summaries)
                print(f"  [{i+1}/{len(futs)}] ラベル{tot_labels}件 "
                      f"{el:.0f}s ({el/max(1,i+1):.1f}s/試合) "
                      f"自己検査一致 {sc_s}/{sc_t}", flush=True)

    census: Counter = Counter()
    gaps: dict[str, list[float]] = defaultdict(list)
    stats: Counter = Counter()
    for s in summaries:
        census.update(s["census"])
        for k, v in s["gap_samples"].items():
            gaps[k].extend(v)
        stats.update(s["stats"])
    n_dec = sum(s["n_decisions"] for s in summaries)
    report = {
        "meta": {"opponents": opponents, "games_per_opponent": args.games,
                 "base_seed": args.base_seed, "config": cfg,
                 "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "elapsed_sec": round(time.time() - t0, 1)},
        "games": len(summaries), "decisions": n_dec, "labels": tot_labels,
        "decisions_per_game": n_dec / max(1, len(summaries)),
        "class_census": dict(census.most_common()),
        "class_share": {k: v / max(1, n_dec) for k, v in census.items()},
        "gap_quantiles": {k: _quantiles(v) for k, v in gaps.items()},
        "fork_stats": dict(stats),
        "selfcheck": {"same": sum(s["selfcheck_same"] for s in summaries),
                      "total": sum(s["selfcheck_total"] for s in summaries)},
        "sec_per_label": ((time.time() - t0) * args.workers / tot_labels
                          if tot_labels else None),
        "per_game": summaries if args.census else None,
    }
    out = args.out or (str(Path(args.out_dir) / "report.json")
                       if not args.census else None)
    if out and not summaries and not args.census:
        # 再開したが未処理が0件だった場合。ここで書くと本走の report.json を
        # 「0試合の集計」で上書きしてしまう（実際に踏んだ）。触らずに抜ける。
        print(f"\n未処理0件のため {out} は更新しない（既存の集計を保持）")
        out = None
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=1,
                                        default=str))
    print("\n=== 集計 ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_game"},
                     ensure_ascii=False, indent=1, default=str))
    if out:
        print(f"保存: {out}")


if __name__ == "__main__":
    main()
