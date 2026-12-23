"""フェーズ5b T18: 確定リーサル・オーバーライドの検証関門。

1エントリ（相手・シード・先後）ごとに**同一シードで3本**回す:

  none … hook 無し（素の教師）
  off  … hook を差すが `enabled=False`
  on   … hook を差して `enabled=True`

検査するもの:

  (1) **不変条件**: none と off が完全同一（分岐0）。hook を差すこと自体が
      教師の簿記や乱数を動かしていないことの証明
  (2) **分岐点の性質**: off と on が分岐した試合の**全件**で、最初に分岐した決定が
      オーバーライドの介入記録と一致すること（＝確定リーサル決定以外では分岐しない）
  (3) **反転負け 0件**: off が勝った試合を on が落としていないこと。
      1件でも出たら偽陽性か実行バグなので、機構分類のために全件を記録する

`layer3/carrier.py`（C5 所有）は読み取り専用で import する。
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading"
OUT_NAME = os.environ.get("OVERRIDE_OUT", "lethal_override_gate.json")


def _binom_two_sided(k: int, n: int) -> float:
    """p=0.5 の二項検定（両側・厳密）。n が0なら 1.0。"""
    if n <= 0:
        return 1.0
    from math import comb
    pk = comb(n, k) * 0.5 ** n
    tot = 0.0
    for i in range(n + 1):
        p = comb(n, i) * 0.5 ** n
        if p <= pk + 1e-15:
            tot += p
    return round(min(1.0, tot), 6)
LETHAL_KINDS = {"a_attack_now", "b_closure_step", "c_retreat",
                "c_discard", "c_promote", "d_boss_target",
                "e_retreat"}          # 逃げオーバーライド（T25）


def _sig(res) -> list[tuple]:
    """試合の軌跡を比較可能な列にする（盤面ダイジェスト＋実際に打った手）。"""
    return [(r["digest"], tuple(r["played"])) for r in res.trace]


def _first_diff(a: list[tuple], b: list[tuple]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def run_shard(entries: list[dict]) -> dict:
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.board_reading import layer3
    from ptcg_rl.board_reading.layer3 import carrier as C
        # 逃げ側を測るときは環境変数で差し替える（同じ装置で不変条件を検査するため）
    if os.environ.get("OVERRIDE_KIND") == "escape":
        from ptcg_rl.board_reading.escape_override import EscapeOverride \
            as LethalOverride
    else:
        from ptcg_rl.board_reading.lethal_override import LethalOverride
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    _ = layer3

    agg = {"games": 0, "off_identity_branched": 0,
           "on_branched": 0, "on_bad_branch": 0,
           "flipped_win": 0, "flipped_loss": 0, "same_result": 0,
           "off_wins": 0, "on_wins": 0, "oracle_errors": 0,
           "interventions": {}, "bad_examples": [], "loss_examples": [],
           "win_examples": [], "intervened_lost_examples": [],
           "intervened_games": 0,
           "intervened_but_lost": 0, "intervened_same_turn": 0,
           "intervened_faster_win": 0, "intervened_other": 0,
           "by_opponent": {}}
    for e in entries:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        cache: dict = {}
        try:
            t0 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            r_none = C.run_carrier(opp, seed, side, t0, opponent_cache=cache)
            t1 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            h_off = LethalOverride(enabled=False)
            r_off = C.run_carrier(opp, seed, side, t1, hook=h_off,
                                  opponent_cache=cache)
            t2 = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            h_on = LethalOverride(enabled=True)
            r_on = C.run_carrier(opp, seed, side, t2, hook=h_on,
                                 opponent_cache=cache)
        except Exception as exc:                       # noqa: BLE001
            agg["bad_examples"].append({"opponent": opp, "seed": seed,
                                        "side": side, "driver_error":
                                        f"{type(exc).__name__}: {exc}"})
            continue

        agg["games"] += 1
        bo = agg["by_opponent"].setdefault(
            opp, {"games": 0, "off_wins": 0, "on_wins": 0, "flipped_win": 0,
                  "flipped_loss": 0, "intervened": 0, "branched": 0})
        bo["games"] += 1
        s_none, s_off, s_on = _sig(r_none), _sig(r_off), _sig(r_on)

        # (1) 不変条件
        if s_none != s_off or r_none.winner != r_off.winner:
            agg["off_identity_branched"] += 1

        # 介入の記録
        acts = [r for r in h_on.log if r["kind"] in LETHAL_KINDS]
        errs = [r for r in h_on.log if r["kind"] == "error"]
        agg["oracle_errors"] += len(errs)
        for r in acts:
            agg["interventions"][r["kind"]] = \
                agg["interventions"].get(r["kind"], 0) + 1
        if acts:
            agg["intervened_games"] += 1
            bo["intervened"] += 1

        # (2) 分岐点の性質
        d = _first_diff(s_off, s_on)
        if d != -1:
            agg["on_branched"] += 1
            bo["branched"] += 1
            forced_at = {r["decision"] for r in acts}
            if d not in forced_at:
                agg["on_bad_branch"] += 1
                if len(agg["bad_examples"]) < 20:
                    agg["bad_examples"].append({
                        "opponent": opp, "seed": seed, "side": side,
                        "first_diff_decision": d,
                        "forced_decisions": sorted(forced_at)[:12],
                        "off_played": list(s_off[d][1]) if d < len(s_off) else None,
                        "on_played": list(s_on[d][1]) if d < len(s_on) else None,
                    })

        # (3) 勝敗の対照
        off_win = int(r_off.winner == side)
        on_win = int(r_on.winner == side)
        agg["off_wins"] += off_win
        agg["on_wins"] += on_win
        bo["off_wins"] += off_win
        bo["on_wins"] += on_win
        if off_win and not on_win:
            agg["flipped_loss"] += 1
            bo["flipped_loss"] += 1
            if len(agg["loss_examples"]) < 20:
                agg["loss_examples"].append({
                    "opponent": opp, "seed": seed, "side": side,
                    "first_diff_decision": d,
                    "interventions": [{"turn": r["turn"], "kind": r["kind"],
                                       "detail": r["detail"]} for r in acts][:8],
                    "off_turns": r_off.turns, "on_turns": r_on.turns})
        elif on_win and not off_win:
            agg["flipped_win"] += 1
            bo["flipped_win"] += 1
            # 救えた試合は代表リプレイの母集団になるので**全件**残す
            agg["win_examples"].append({
                "opponent": opp, "seed": seed, "side": side,
                "first_diff_decision": d,
                "kinds": sorted({r["kind"] for r in acts}),
                "interventions": [{"turn": r["turn"], "kind": r["kind"],
                                   "detail": r["detail"]} for r in acts],
                "off_turns": r_off.turns, "on_turns": r_on.turns})
        else:
            agg["same_result"] += 1
        if acts:
            # 介入が「勝敗」ではなく「勝ち方」だけを変えたのかを見る指標。
            # 決着ターンが同じなら、同一ターン内で攻撃を前倒ししただけ。
            if r_off.turns == r_on.turns:
                agg["intervened_same_turn"] += 1
            elif on_win and r_on.turns < r_off.turns:
                agg["intervened_faster_win"] += 1
            else:
                agg["intervened_other"] += 1
        if acts and not on_win:
            agg["intervened_but_lost"] += 1
            # 「勝てるはずの手を打ったのに勝てなかった」＝偽陽性か実行バグの候補。
            # 反転負けでなくても機構分類のために全件残す。
            if len(agg["intervened_lost_examples"]) < 20:
                agg["intervened_lost_examples"].append({
                    "opponent": opp, "seed": seed, "side": side,
                    "off_won": off_win, "on_turns": r_on.turns,
                    "interventions": [{"turn": r["turn"], "kind": r["kind"],
                                       "detail": r["detail"]} for r in acts]})
    return agg


def main() -> None:
    from ptcg_rl.board_reading.rollout import LEGACY9

    per = int(sys.argv[1]) if len(sys.argv) > 1 else 50       # 9体 × 50 = 450ペア
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    base_seed = 20260812
    entries = []
    for oi, opp in enumerate(LEGACY9):
        for i in range(per):
            entries.append({"opponent": opp, "seed": base_seed + oi * per + i,
                            "side": i % 2})
    print(f"オーバーライド関門: {len(entries)}ペア × 3本 / {workers}ワーカ",
          flush=True)
    shards = [entries[i::workers] for i in range(workers)]
    t0 = time.time()
    agg = {"games": 0, "off_identity_branched": 0, "on_branched": 0,
           "on_bad_branch": 0, "flipped_win": 0, "flipped_loss": 0,
           "same_result": 0, "off_wins": 0, "on_wins": 0, "oracle_errors": 0,
           "intervened_games": 0, "intervened_but_lost": 0, "intervened_same_turn": 0, "intervened_faster_win": 0, "intervened_other": 0,
           "interventions": {}, "bad_examples": [], "loss_examples": [],
           "win_examples": [], "intervened_lost_examples": [],
           "by_opponent": {}}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_shard, shards):
            for k, v in r.items():
                if isinstance(v, int):
                    agg[k] += v
                elif k == "interventions":
                    for kk, vv in v.items():
                        agg["interventions"][kk] = \
                            agg["interventions"].get(kk, 0) + vv
                elif k == "by_opponent":
                    for kk, vv in v.items():
                        tgt = agg["by_opponent"].setdefault(
                            kk, {m: 0 for m in vv})
                        for m, x in vv.items():
                            tgt[m] = tgt.get(m, 0) + x
                else:
                    agg[k].extend(v)
    # McNemar（ペア設計なので、食い違ったペアだけで二項検定）
    b, c = agg["flipped_loss"], agg["flipped_win"]
    agg["mcnemar"] = {"off_win_on_loss": b, "on_win_off_loss": c,
                      "discordant": b + c,
                      "p_two_sided": _binom_two_sided(c, b + c)}
    agg["elapsed_sec"] = round(time.time() - t0, 1)
    agg["base_seed"] = base_seed
    agg["pairs"] = len(entries)
    (OUT / OUT_NAME).write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))

    n = max(1, agg["games"])
    print(f"\n=== (1) 不変条件（hook OFF ≡ hook 無し）===")
    print(f"  分岐試合数: {agg['off_identity_branched']}/{agg['games']}")
    print(f"=== (2) 分岐点の性質 ===")
    print(f"  分岐した試合: {agg['on_branched']}/{agg['games']}")
    print(f"  **介入以外での分岐**: {agg['on_bad_branch']}  （0であるべき）")
    print(f"  オラクル例外: {agg['oracle_errors']}")
    print(f"=== (3) 勝敗 ===")
    print(f"  教師 {agg['off_wins']}/{agg['games']} = {agg['off_wins']/n:.4f}")
    print(f"  +リーサル {agg['on_wins']}/{agg['games']} = {agg['on_wins']/n:.4f}")
    print(f"  救えた（反転勝ち）: {agg['flipped_win']}")
    print(f"  **落とした（反転負け）**: {agg['flipped_loss']}  （0であるべき）")
    print(f"=== 介入の内訳 ===")
    print(f"  介入した試合: {agg['intervened_games']}  "
          f"（うち勝てなかった {agg['intervened_but_lost']}）")
    print(f"  決着ターンが同じ: {agg['intervened_same_turn']}  "
          f"／ 早く勝った: {agg['intervened_faster_win']}  "
          f"／ その他: {agg['intervened_other']}")
    for k, v in sorted(agg["interventions"].items()):
        print(f"  {k}: {v}")
    m = agg["mcnemar"]
    print(f"=== McNemar（食い違ったペアのみ）===")
    print(f"  教師勝ち→負け {m['off_win_on_loss']} / 負け→勝ち "
          f"{m['on_win_off_loss']}  p={m['p_two_sided']}")
    print(f"=== 対面別 ===")
    for k in sorted(agg["by_opponent"]):
        o = agg["by_opponent"][k]
        print(f"  {k:24s} n={o['games']:5d} 教師{o['off_wins']/max(1,o['games']):.4f} "
              f"→ +L{o['on_wins']/max(1,o['games']):.4f}  "
              f"救{o['flipped_win']} 失{o['flipped_loss']} 介入{o['intervened']}")
    print(f"\n  {agg['elapsed_sec']}s  保存: {OUT / OUT_NAME}")


if __name__ == "__main__":
    main()
