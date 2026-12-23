"""段2: 「確実に落ちる」場面の**ロールアウト正解付け**（計測のみ・学習はしない）。

why（ユーザー裁定 2026-08-12「まず段2の計測だけを行って」）
-----------------------------------------------------------
段1で分かったのは「何が起きたか」だけで、**それが良かったか**は未測定である。
とくに**身代わりなら落ちて正解**なので、`actually_ko` を見ても
「教師の失敗」と「正しい犠牲」を区別できない。区別する手段はロールアウトしかない。

    Q(s,a) ≈ 「a を1手だけ強制 → 以降は両席とも教師」の実測勝率

本スクリプトが答える問いは**1つだけ**:

    **教師が選んだ手より良い手が、実際にどれだけ存在するか**（型別）

ここが小さければ逃げの線は閉じる（リーサルと同じ結末）。大きければ、
そのときに初めて NN の設計（どこに何を入れるか）を決める。**学習はしない。**

なぜ `candidate_actions`（教師上位k）を使わないか
--------------------------------------------------
逃げの選択肢は教師スコアで上位4の外にあることが多い。層3は「Δが届く範囲」に
候補を限っていたが、段2の問いは「**Δが届くか**」ではなく
「**そもそも逃げが得か**」なので、順位に関わらず打ち分ける必要がある。
`fork.label_decision(..., cands=...)` に明示指定の口を開けて使う。

出力: results/board_reading/escape_rollout.{json,md}
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))

OUT = _REPO / "results/board_reading"
OPT_RETREAT = 12
_W: dict = {}


# ------------------------------------------------------------------ 層別抽出

def strata_of(row: dict) -> str | None:
    """段1の分解に対応する4層。ここに無い場面は対象外。"""
    if row["act_id"] == 96 and row["escapable"]:
        return "ogerpon_escapable"          # 逃げれば助かるオーガポン（701の89%）
    if row["act_id"] == 150 and not row["escapable"]:
        return "hydrapple_trapped"          # 逃げられない主力アタッカー
    if not row["escapable"] and row["cheap_bench"] > 0:
        return "sacrifice_available"        # 逃げられないが身代わり候補が居る
    if row["escapable"] and not row["actually_ko"]:
        return "escapable_not_realized"     # 逃げられるが実際は落ちなかった（空振り帯）
    return None


def _init_worker(cfg: dict) -> None:
    """gen_layer3_labels.py と同じ流儀。教師も相手も**キャリア用とロールアウト用で別インスタンス**。

    同じものを使うとサンドボックスのプレイアウトが本物の対局の簿記を壊す
    （ルールベースはモジュール全域変数で状態を持つ）。
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.board_reading.layer3.carrier import teacher_deck
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    carrier_t, rollout_t = load_teacher_instances("HydrapplePathA/rulebase", n=2)
    _W.update({"cfg": cfg, "deck": teacher_deck(),
               "carrier_teacher": carrier_t, "rollout_teacher": rollout_t,
               "carrier_opps": {}, "rollout_opps": {}, "opp_decks": {}})


def _opponents_for(name: str):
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


def _run_scene(task: dict) -> dict | None:
    """1場面: キャリア対局を該当決定まで進め、そこで候補を打ち分ける。"""
    from ptcg_rl.board_reading import attack_table as AT
    from ptcg_rl.board_reading import tier2_lethal as T2
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.board_reading.layer3.carrier import run_carrier

    cfg = _W["cfg"]
    opp_name, seed, side = task["opponent"], int(task["seed"]), int(task["side"])
    target_turn = int(task["turn"])
    carrier_pol, rollout_pol, opp_deck = _opponents_for(opp_name)
    carrier_teacher = _W["carrier_teacher"]
    rollout_teacher = _W["rollout_teacher"]

    result_box: dict = {}

    def hook(view):
        if result_box or view.turn != target_turn or view.context != 0:
            return None
        obs = view.obs
        cur = obs.get("current") or {}
        if not cur.get("players"):
            return None
        try:
            b0 = AT.threat_bound(obs)
        except Exception:                                   # noqa: BLE001
            return None
        if not b0.get("ko_now"):
            return None

        opts = (obs.get("select") or {}).get("option") or []
        teacher_idx = int(view.chosen[0]) if view.chosen else None
        if teacher_idx is None:
            return None

        # 候補を組む: [0]=教師の実選択、以降=逃げ／身代わりの選択肢
        cands = [(0, [teacher_idx], float(view.scores[teacher_idx]))]
        labels = ["teacher"]
        ok, _why = T2.can_retreat(obs)
        if ok:
            for i, o in enumerate(opts):
                if int(o.get("type", -1)) != OPT_RETREAT or i == teacher_idx:
                    continue
                cands.append((len(cands), [i], float(view.scores[i])))
                labels.append("retreat")
                break                                      # にげるは1つで足りる
        # 教師が攻撃を選んでいるなら「ターンを終える」も対照に入れる
        # （＝攻撃を捨てて盤面を残す選択の価値）
        for i, o in enumerate(opts):
            if int(o.get("type", -1)) == 14 and i != teacher_idx:
                cands.append((len(cands), [i], float(view.scores[i])))
                labels.append("end")
                break
        if len(cands) < 2:
            return None

        res = FK.label_decision(
            view, my_deck=_W["deck"], opp_deck=opp_deck,
            rollout_teacher=rollout_teacher,
            opp_factory=lambda: rollout_pol,
            k=len(cands), m=cfg["m"],
            seed=seed * 1_000_003 + view.index * 9_176 + 17,
            max_decisions=cfg["max_playout_decisions"],
            carrier_opp=carrier_pol, cands=cands)
        if res is None:
            return None
        result_box["res"] = res
        result_box["labels"] = labels
        order = TS.stable_rank(view.scores)
        result_box["teacher_rank"] = order.index(teacher_idx) if teacher_idx in order else None
        # 逃げの選択肢が教師スコアで何位にあるか（Δが届くかの材料・段2の副産物）
        if "retreat" in labels:
            ridx = cands[labels.index("retreat")][1][0]
            result_box["retreat_rank"] = order.index(ridx) if ridx in order else None
        result_box["n_options"] = view.n_options
        return None

    try:
        run_carrier(opp_name, seed, side, carrier_teacher, deck=_W["deck"],
                    hook=hook, trace=False,
                    opponent_cache={opp_name: (opp_deck, carrier_pol)})
    except Exception as ex:                                 # noqa: BLE001
        return {"error": f"{type(ex).__name__}: {ex}", **task}
    if not result_box:
        return None

    res = result_box["res"]
    qs = []
    for c, lab in zip(res["candidates"], result_box["labels"]):
        # **生のプレイアウト結果を保存する**。平均だけだと
        # 「最善候補を選んでから差を取る」勝者の呪い（上振れ）を後から補正できない。
        # プレイアウト番号 j は候補間で共通乱数なので、添字を保ったまま残す。
        qs.append({"label": lab, "outcomes": list(c.outcomes),
                   "n": sum(1 for o in c.outcomes if o is not None),
                   "q": (sum(o for o in c.outcomes if o is not None)
                         / max(1, sum(1 for o in c.outcomes if o is not None)))
                   if any(o is not None for o in c.outcomes) else None})
    q_t = qs[0]["q"]
    best = max((x for x in qs if x["q"] is not None),
               key=lambda x: x["q"], default=None)
    return {**task, "q": qs, "q_teacher": q_t,
            "q_best": best["q"] if best else None,
            "best_label": best["label"] if best else None,
            "regret": (best["q"] - q_t) if (best and q_t is not None) else None,
            "teacher_rank": result_box.get("teacher_rank"),
            "retreat_rank": result_box.get("retreat_rank"),
            "n_options": result_box.get("n_options")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-stratum", type=int, default=40)
    ap.add_argument("--m", type=int, default=24, help="1候補あたりのプレイアウト数")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-playout-decisions", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20260812)
    args = ap.parse_args()

    rows = json.load(open(OUT / "escape_scene_census.json"))["rows"]
    by: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        s = strata_of(r)
        if s:
            by[s].append(r)
    rng = random.Random(args.seed)
    tasks = []
    for s, lst in sorted(by.items()):
        pick = lst if len(lst) <= args.per_stratum else rng.sample(lst, args.per_stratum)
        for r in pick:
            opp, seed, side = r["game"].rsplit("_", 2)[0], *r["game"].rsplit("_", 2)[1:]
            tasks.append({"stratum": s, "opponent": opp, "seed": int(seed),
                          "side": int(side), "turn": r["turn"],
                          "act_id": r["act_id"], "escapable": r["escapable"],
                          "actually_ko": r["actually_ko"], "lost_game": r["lost_game"]})
        print(f"  {s:24s} 母数{len(lst):5d} → 抽出{len(pick)}")
    print(f"\n合計 {len(tasks)} 場面 × 候補2〜3 × {args.m}プレイアウト / {args.workers}ワーカ",
          flush=True)

    cfg = {"m": args.m, "max_playout_decisions": args.max_playout_decisions}
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker, initargs=(cfg,)) as ex:
        for i, r in enumerate(ex.map(_run_scene, tasks), 1):
            if r:
                out.append(r)
            if i % 20 == 0:
                print(f"  {i}/{len(tasks)} ({time.time()-t0:.0f}秒)", flush=True)

    payload = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "per_stratum": args.per_stratum, "m": args.m,
               "requested": len(tasks), "labeled": len(out),
               "elapsed_sec": round(time.time() - t0, 1), "rows": out}
    (OUT / "escape_rollout.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(f"\n{len(out)}/{len(tasks)} 場面をラベル化 / {time.time()-t0:.0f}秒 "
          f"→ results/board_reading/escape_rollout.json")


if __name__ == "__main__":
    main()
