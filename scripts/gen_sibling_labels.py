#!/usr/bin/env python
"""G1a: 兄弟ターン終端盤面の生成とロールアウトラベル付け（L2評価器の学習データ工場）。

設計: docs/全体設計案_評価器中心.md §5-G1 / docs/ターン単位学習_設計案.md §8-5「生き残るもの」
車台: scripts/turn_advantage_labels.py（G0）の部品を import して使う。

兄弟の定義（ランキング葉で実績のある形）:
    根 = 人間ログの「真の手番」の開始観測（G0 と同じ 774 個）
    第一手 = 教師スコア上位 K 個の相異なる行動（先頭は教師自身の選択）
    完成   = 第一手を固定し、残りの番は教師 greedy で打ち切る
    終端   = 最初の相手手番ノード（sandbox の観測をそのまま保存 ＝ 配備分布と一致）
    ラベル = 終端から m 本のプレイアウト勝率

G0 との決定的な違い（運の非対称の排除）:
    K 兄弟は同一 (根, 決定化) セッション内で打ち分ける。全兄弟が
    **同じ山札順・同じ相手手札のサンプル**を共有する対称なシミュレーション比較であり、
    「実現した1回の番」対「m回平均」という G0 の死因が構造的に存在しない。

出力（1試合1ファイル・再開可能）:
    data/turn_eval/siblings/games/<gid>.jsonl.gz
    1行 = 1 (根, 決定化, 兄弟)。終端観測の生 JSON と outcomes を持つ。

使い方:
    .venv/bin/python scripts/gen_sibling_labels.py label --k 4 --dets 4 --m 8 --workers 8
    .venv/bin/python scripts/gen_sibling_labels.py report
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

import advantage_labels as AL            # noqa: E402
import turn_advantage_labels as TA       # noqa: E402

OUT_DIR = _REPO / "data/turn_eval/siblings"


def strip_obs(obs: dict) -> dict:
    """保存用に終端観測を軽くする。`search_begin_input`（重い blob・sandbox では
    どうせ空）と logs を落とす。盤面・手札・カウントは全て残す。"""
    out = dict(obs)
    out.pop("search_begin_input", None)
    out.pop("logs", None)
    return out


def candidate_first_actions(sel: dict, scores: list[float], k: int) -> list[list[int]]:
    """教師スコア上位 K 個の相異なる単一選択行動。先頭は教師の選択（安定ソート）。

    min/max_count != 1 の決定（複数選択）は分岐しない（呼び元で除外）。
    """
    n = len(sel.get("option") or [])
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i)) if n else []
    return [[i] for i in order[:k]]


def complete_turn(api, FK, TS, state, obs, me: int, rollout_teacher,
                  max_steps: int = 200):
    """現在ノードから番の終わり（最初の相手手番ノード or 終局）まで教師 greedy。

    返り値: ("node", 終端state, 終端obs) | ("ended", 符号付き結果) | ("fail", 理由)
    """
    from dataclasses import asdict
    for _ in range(max_steps):
        cur = obs.get("current") or {}
        res = int(cur.get("result", -1))
        if res >= 0:
            return ("ended", 0 if res == 2 else (1 if res == me else -1), None)
        if int(cur.get("yourIndex", me)) != me:
            return ("node", state, obs)
        sel = obs.get("select")
        if sel is None:
            return ("fail", "no_select", None)
        try:
            idx = [int(x) for x in rollout_teacher.agent(obs)]
        except Exception:                               # noqa: BLE001
            idx = FK._minimal_action(sel)
        try:
            state = api.search_step(state.searchId, idx)
        except Exception as e:                          # noqa: BLE001
            return ("fail", f"step:{type(e).__name__}", None)
        obs = asdict(state.observation)
    return ("fail", "max_steps", None)


def _prepare_game_band2(path, seat: int):
    """帯II 用の _prepare_game: 自席は manifest の seat・デッキはその席の実60枚。

    PathA 教師で全決定をスコアする（帯IIスモーク: 例外 0/237 決定・2026-08-13）。
    """
    import json as _json
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    ep = _json.load(open(path, encoding="utf-8"))
    mm = episode_meta(ep)
    me = int(seat)
    decisions = list(iter_decisions(ep, me))
    rows = AL._decision_rows(ep, me, decisions)
    teacher = AL.load_rulebase_fresh()
    pre_snaps = []
    for d, r in zip(decisions, rows):
        pre_snaps.append(TS.snapshot(teacher))
        try:
            out = [int(x) for x in teacher.agent(d.observation)]
            r["teacher_scores"] = [float(x) for x in teacher.last_option_scores]
        except Exception:                               # noqa: BLE001
            out = []
            r["teacher_scores"] = [0.0] * r["n_options"]
        r["teacher_action"] = out
        r["disagree"] = (out != r["human_action"])
        r["step"] = int(d.step)
    return ep, mm, me, decisions, rows, pre_snaps, teacher


def label_game(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    import torch
    torch.set_num_threads(1)
    from dataclasses import asdict

    from ptcg_rl.envs import sdk_adapter
    api, _ = sdk_adapter.load_sdk()
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    gid, opp_key, path = int(job["game_id"]), job["opponent"], Path(job["path"])
    K, D, m = int(job["k"]), int(job["dets"]), int(job["m"])
    d_off = int(job.get("det_offset", 0))
    seed0 = int(job["seed0"])
    max_dec = int(job.get("max_decisions", 600))
    deck = AL.my_deck()
    t_start = time.time()

    if job.get("band2"):
        ep, mm, me, decisions, rows, pre_snaps, teacher = _prepare_game_band2(
            path, int(job["seat"]))
        deck = list(mm.decks[me])                       # 帯IIは自席の実60枚
        pol_name = job["policy"]
        opp_deck_real = list(mm.decks[1 - me])
    else:
        ep, mm, me, decisions, rows, pre_snaps, teacher = AL._prepare_game(path, deck)
        opp_deck_real = list(mm.decks[1 - me])
        pol_name, want_overlap = AL.OPP_POLICY[opp_key]
        pool_deck, _probe = load_any_opponent(pol_name, pool_path=str(AL.POOL_YAML))
        overlap = len(list((Counter(pool_deck) & Counter(opp_deck_real)).elements()))
        if overlap != want_overlap:
            raise RuntimeError(f"{path.name}: 相手デッキ重なり {overlap} != {want_overlap}")
    turns, anomalies = TA.build_turns(ep, me, decisions, rows)
    _d2, _p2 = load_any_opponent(pol_name, pool_path=str(AL.POOL_YAML))
    opp = AL._MaskedPolicy(_p2)
    rollout_teacher = AL._MaskedTeacher(AL.load_rulebase_fresh())

    out_rows: list[dict] = []
    skipped = Counter()
    for t_i, T in enumerate(turns):
        i_first = T["i_first"]
        r0 = rows[i_first]
        if r0["min_count"] != 1 or r0["max_count"] != 1:
            skipped["multi_select_root"] += 1          # 複数選択の第一手は分岐しない
            continue
        if len(candidate_first_actions(
                {"option": [0] * r0["n_options"]}, r0["teacher_scores"], K)) < 2:
            skipped["single_option_root"] += 1
            continue
        ts_obs = decisions[i_first].observation
        snap_T = pre_snaps[i_first]
        carrier_T = AL._OppCarrier(
            AL._opponent_history(ep, 1 - me, int(r0["step"])))
        cands = candidate_first_actions(
            ts_obs["select"], r0["teacher_scores"], K)
        base = seed0 + t_i * 7919
        st = FK.ForkStats()

        for d_raw in range(D):
            d_i = d_off + d_raw
            det, _unk, prefix_ok = TA.det_for_T(
                ts_obs, me, deck, opp_deck_real,
                T["known_hand_opp"], T["draw_prefix"],
                random.Random(base + d_i))
            try:
                root = api.search_begin(api.to_observation_class(ts_obs),
                                        **det.search_kwargs())
            except Exception:                           # noqa: BLE001
                st.begin_failures += 1
                try:
                    api.search_end()
                except Exception:                       # noqa: BLE001
                    pass
                continue
            st.forks += 1
            try:
                root_obs_sb = asdict(root.observation)
                for c_i, act in enumerate(cands):
                    TA.AL_reset(FK, rollout_teacher, snap_T, opp, carrier_T)
                    # 教師は**全決定で呼ぶ**（簿記が呼び出し列に依存する・orders/R4 地雷3）。
                    # 第一手を強制する場合も、根の観測を教師に一度読ませてから act を打つ
                    try:
                        rollout_teacher.agent(root_obs_sb)
                    except Exception:                   # noqa: BLE001
                        pass
                    try:
                        child = api.search_step(root.searchId, act)
                    except Exception:                   # noqa: BLE001
                        st.step_errors += 1
                        continue
                    # 第一手を打った直後の教師簿記を先に進めるため、
                    # complete_turn は同じ teacher で greedy 続行する
                    kind, a, b = complete_turn(
                        api, FK, TS, child, asdict(child.observation),
                        me, rollout_teacher)
                    rec = {
                        "game_id": gid, "opponent": opp_key, "policy": pol_name,
                        "turn": T["turn"], "root_index": t_i, "det": d_i,
                        "sibling": c_i, "first_action": act,
                        "first_is_teacher": c_i == 0,
                        "n_dec_human": T["n_dec"], "prefix_applied": prefix_ok,
                    }
                    if kind == "ended":
                        rec.update({"ended_in_turn": True,
                                    "outcomes": [a] * m, "end_obs": None})
                        out_rows.append(rec)
                        continue
                    if kind == "fail":
                        skipped[f"complete_{a}"] += 1
                        continue
                    node_e, end_obs = a, b
                    snap_after = TS.snapshot(rollout_teacher)
                    outs: list[int | None] = []
                    for _j in range(m):
                        TA.AL_reset(FK, rollout_teacher, snap_after, opp, carrier_T)
                        st.playouts += 1
                        outs.append(FK.playout(api, node_e, me, rollout_teacher,
                                               opp, max_dec, st,
                                               root_id=node_e.searchId))
                    rec.update({"ended_in_turn": False, "outcomes": outs,
                                "end_obs": strip_obs(end_obs),
                                "end_turn": int((end_obs.get("current") or {})
                                                .get("turn", -1))})
                    out_rows.append(rec)
            finally:
                try:
                    api.search_end()
                except Exception:                       # noqa: BLE001
                    pass
    out_dir = OUT_DIR / ("band2_games" if job.get("band2") else "games")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_o{d_off}" if d_off else ""
    if job.get("band2"):
        suffix = f"_s{int(job['seat'])}" + suffix      # ミラー戦は両席が帯II（衝突防止）
    with gzip.open(out_dir / f"{gid}{suffix}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"game_id": gid, "opponent": opp_key, "rows": len(out_rows),
            "skipped": dict(skipped), "anomalies": anomalies,
            "seconds": round(time.time() - t_start, 1)}


def label(args) -> None:
    from concurrent.futures import ProcessPoolExecutor
    if args.band2:
        man = json.load(open(_REPO / "data/turn_eval/band2_manifest.json"))
        rows = man["rows"]
        if args.games:
            rows = rows[: args.games]
        jobs = []
        for r in rows:
            gid = r["episode_id"]
            suffix = f"_s{r['seat']}" + (f"_o{args.det_offset}" if args.det_offset else "")
            if (OUT_DIR / "band2_games" / f"{gid}{suffix}.jsonl.gz").exists() \
                    and not args.overwrite:
                continue
            jobs.append({"game_id": gid, "opponent": r["policy"],
                         "path": r["path"], "band2": True, "seat": r["seat"],
                         "policy": r["policy"],
                         "k": args.k, "dets": args.dets, "m": args.m,
                         "det_offset": args.det_offset,
                         "seed0": args.seed0, "max_decisions": args.max_decisions})
        print(f"帯II 対象 {len(jobs)} 席（スキップ {len(rows) - len(jobs)}）"
              f" K={args.k} D={args.dets} m={args.m}")
        _run_jobs(jobs, args.workers)
        return
    games = [g for g in AL.list_games() if g[1] in AL.OPP_POLICY]
    if args.games:
        games = games[: args.games]
    jobs = []
    for gid, opp_key, path in games:
        suffix = f"_o{args.det_offset}" if args.det_offset else ""
        if (OUT_DIR / "games" / f"{gid}{suffix}.jsonl.gz").exists() and not args.overwrite:
            continue
        jobs.append({"game_id": gid, "opponent": opp_key, "path": str(path),
                     "k": args.k, "dets": args.dets, "m": args.m,
                     "det_offset": args.det_offset,
                     "seed0": args.seed0, "max_decisions": args.max_decisions})
    print(f"対象 {len(jobs)} 試合（スキップ {len(games) - len(jobs)}）"
          f" K={args.k} D={args.dets} m={args.m}")
    _run_jobs(jobs, args.workers)


def _run_jobs(jobs: list[dict], workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(label_game, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] game={res['game_id']} opp={res['opponent']}"
                  f" rows={res['rows']} {res['seconds']}s"
                  + (f" skipped={res['skipped']}" if res["skipped"] else ""))
    print(f"総所要 {time.time() - t0:.0f}s")


def report(args) -> None:
    """G1a 関門: 兄弟ペア順位の分割半再現性。学習の前にラベル自体を検定する。"""
    rows = []
    for p in sorted((OUT_DIR / "games").glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    print(f"兄弟行 {len(rows)}")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["game_id"], r["root_index"], r["det"])].append(r)

    def wr(outs):
        v = [o for o in outs if o is not None]
        return (sum(v) / len(v) if v else None), len(v)

    n_pairs = n_deg = 0
    agree = total = 0                                  # 偶奇分割の順位一致
    sim_agree, sim_total = [0], [0]                    # ended_in_turn を含まないペア
    diffs = []
    shuffle_agree = shuffle_total = 0
    rng = random.Random(0)
    for key, sibs in groups.items():
        if len(sibs) < 2:
            continue
        for i in range(len(sibs)):
            for j in range(i + 1, len(sibs)):
                a, b = sibs[i], sibs[j]
                da = [x for x in a["outcomes"] if x is not None]
                db = [x for x in b["outcomes"] if x is not None]
                if len(da) < 4 or len(db) < 4:
                    continue
                n_pairs += 1
                wa, _ = wr(da)
                wb, _ = wr(db)
                diffs.append(abs(wa - wb) / 2)
                if wa == wb:
                    n_deg += 1
                    continue
                ea = sum(da[::2]) / len(da[::2])
                oa = sum(da[1::2]) / len(da[1::2])
                eb = sum(db[::2]) / len(db[::2])
                ob = sum(db[1::2]) / len(db[1::2])
                if ea != eb and oa != ob:
                    total += 1
                    ok = int((ea > eb) == (oa > ob))
                    agree += ok
                    if not (a.get("ended_in_turn") or b.get("ended_in_turn")):
                        sim_total[0] += 1
                        sim_agree[0] += ok
                # シャッフルヌル: 兄弟の outcomes を混ぜて2群に分け直す
                mix = da + db
                rng.shuffle(mix)
                xa, xb = mix[:len(da)], mix[len(da):]
                xea = sum(xa[::2]) / max(1, len(xa[::2]))
                xeb = sum(xb[::2]) / max(1, len(xb[::2]))
                xoa = sum(xa[1::2]) / max(1, len(xa[1::2]))
                xob = sum(xb[1::2]) / max(1, len(xb[1::2]))
                if xea != xeb and xoa != xob:
                    shuffle_total += 1
                    shuffle_agree += int((xea > xeb) == (xoa > xob))
    out = {
        "n_groups": len(groups), "n_pairs": n_pairs,
        "degenerate_pair_rate": round(n_deg / n_pairs, 4) if n_pairs else None,
        "abs_diff_mean": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "order_split_agree": round(agree / total, 4) if total else None,
        "order_split_n": total,
        "order_split_agree_sim_only": round(sim_agree[0] / sim_total[0], 4)
        if sim_total[0] else None,
        "order_split_sim_n": sim_total[0],
        "shuffle_null_agree": round(shuffle_agree / shuffle_total, 4)
        if shuffle_total else None,
        "shuffle_null_n": shuffle_total,
        "ended_in_turn_rows": sum(1 for r in rows if r.get("ended_in_turn")),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"→ {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    lp = sp.add_parser("label")
    lp.add_argument("--k", type=int, default=4)
    lp.add_argument("--dets", type=int, default=4)
    lp.add_argument("--m", type=int, default=8)
    lp.add_argument("--workers", type=int, default=8)
    lp.add_argument("--band2", action="store_true",
                    help="帯II（上位の近縁デッキ席）を根にする。manifest 必須")
    lp.add_argument("--det-offset", type=int, default=0,
                    help="決定化番号の開始（既存根へ追加生成するとき 4 等）")
    lp.add_argument("--seed0", type=int, default=20260814)
    lp.add_argument("--games", type=int, default=0)
    lp.add_argument("--max-decisions", type=int, default=600)
    lp.add_argument("--overwrite", action="store_true")
    rp = sp.add_parser("report")
    rp.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "label":
        label(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
