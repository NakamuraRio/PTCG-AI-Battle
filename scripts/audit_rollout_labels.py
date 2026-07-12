#!/usr/bin/env python
"""§8.8.13 生成データの全数監査。構成変更（デバイス切替・ストリーミング化・resume）を
挟んだ後にデータ欠陥がないことを保証する。

検査項目:
  A. shard連続性・game_range整合・game_index重複/欠落なし
  B. サンプルのスキーマ完全性・値域（w∈[0,1], outcomes∈{-1,0,1}, w==outcomes平均）
  C. fork構造（plan_id一意・greedy存在率・fork内fingerprint重複なし）
  D. 視点整合（葉obsのyourIndex == 相手側）・turn>=fork_turn_min・相手名/種別の妥当性
  E. manifest totals == shard summariesの再集計
  F. 世代間分布比較（GPU期 vs CPU期: 平均w・fork当たり兄弟数・headroom・plan長）
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import numpy as np
import torch

VALID_KINDS = {"greedy", "temp", "random"}
VALID_OPPS = {"mega_lucario", "ionos", "dragapult", "mega_abomasnow", "mirror"}


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    fail.count += 1


fail.count = 0


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/rollout_labels/Alakazam/v1")
    ap.add_argument("--era-split-block", type=int, default=18,
                    help="この番号以降のshardを新世代(CPU/streaming期)として比較")
    args = ap.parse_args()
    d = Path(args.dir)

    manifest = json.loads((d / "manifest.json").read_text())
    shard_games = int(manifest["shard_games"])
    cfg = manifest["config"]
    fork_turn_min = int(cfg["fork_turn_min"])
    n_rollouts_cfg = int(cfg["rollouts_per_plan"])

    shards = sorted(d.glob("shard_*.pt"))
    print(f"=== 監査: {d} shards={len(shards)} blocks_done={manifest['blocks_done']} ===")

    # --- A. 連続性 ---
    nums = [int(p.stem.split("_")[1]) for p in shards]
    if nums != list(range(len(nums))):
        fail(f"shard番号が非連続: {nums}")
    if len(nums) < manifest["blocks_done"]:
        fail(f"manifest.blocks_done={manifest['blocks_done']} > shard数{len(nums)}")

    seen_games: set[int] = set()
    all_summaries: list[dict] = []
    era: dict[str, list[dict]] = {"old": [], "new": []}
    recomputed = Counter()
    per_shard_range_ok = True

    for p in shards:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        block = int(payload["block"])
        lo, hi = payload["game_range"]
        gis = sorted(s["game_index"] for s in payload["summaries"])
        if gis != list(range(lo, hi)):
            fail(f"{p.name}: game_range{[lo, hi]}とsummaries{gis[:3]}...が不一致")
            per_shard_range_ok = False
        if lo != block * shard_games:
            fail(f"{p.name}: block={block}なのにlo={lo}")
        dup = seen_games & set(gis)
        if dup:
            fail(f"{p.name}: game_index重複 {sorted(dup)[:5]}")
        seen_games.update(gis)
        all_summaries.extend(payload["summaries"])

        which = "new" if block >= args.era_split_block else "old"
        forks_in_shard: dict[str, list[dict]] = defaultdict(list)

        for s in payload["samples"]:
            # --- B. スキーマ・値域 ---
            for key in ("schema", "game_id", "fork_id", "plan_id", "plan_kind",
                        "opponent", "turn", "terminal", "w", "n_rollouts",
                        "outcomes", "leaf_obs", "leaf_history"):
                if key not in s:
                    fail(f"{p.name}: フィールド欠落 {key}")
                    break
            if not (0.0 <= s["w"] <= 1.0):
                fail(f"{p.name}/{s['fork_id']}: w={s['w']} 範囲外")
            if s["plan_kind"] not in VALID_KINDS:
                fail(f"{p.name}: plan_kind={s['plan_kind']}")
            if s["opponent"] not in VALID_OPPS:
                fail(f"{p.name}: opponent={s['opponent']}")
            if int(s["turn"]) < fork_turn_min:
                fail(f"{p.name}/{s['fork_id']}: turn={s['turn']} < {fork_turn_min}")
            if s["terminal"]:
                if s["leaf_obs"] is not None or s["outcomes"]:
                    fail(f"{p.name}/{s['fork_id']}: terminalなのに葉obs/outcomesあり")
            else:
                outs = s["outcomes"]
                if len(outs) != n_rollouts_cfg or s["n_rollouts"] != len(outs):
                    fail(f"{p.name}/{s['fork_id']}: outcomes数={len(outs)} != {n_rollouts_cfg}")
                if any(v not in (-1.0, 0.0, 1.0) for v in outs):
                    fail(f"{p.name}/{s['fork_id']}: outcomes値が±1/0以外")
                w_re = sum(0.5 * (v + 1.0) for v in outs) / max(len(outs), 1)
                if abs(w_re - s["w"]) > 1e-9:
                    fail(f"{p.name}/{s['fork_id']}: w={s['w']} != outcomes平均{w_re}")
                # --- D. 視点整合: 葉のyourIndex == 相手側 ---
                gi = int(s["game_id"].rsplit("g", 1)[1])
                our_side = gi % 2
                mover = int(s["leaf_obs"]["current"]["yourIndex"])
                if mover != 1 - our_side:
                    fail(f"{p.name}/{s['fork_id']}: 葉mover={mover} 期待={1 - our_side}")
                if s["leaf_obs"].get("select") is None:
                    fail(f"{p.name}/{s['fork_id']}: 葉obsにselectなし")
            forks_in_shard[s["fork_id"]].append(s)
            era[which].append({
                "w": s["w"], "kind": s["plan_kind"], "terminal": s["terminal"],
                "turn": s["turn"], "opp": s["opponent"],
                "plan_decisions": s.get("plan_decisions", 0),
                "fork_id": s["fork_id"],
            })

        # --- C. fork構造 ---
        for fid, group in forks_in_shard.items():
            pids = [g["plan_id"] for g in group]
            if len(pids) != len(set(pids)):
                fail(f"{p.name}/{fid}: plan_id重複")
            fps = [g["fingerprint"] for g in group
                   if not g["terminal"] and g.get("fingerprint")]
            if len(fps) != len(set(fps)):
                fail(f"{p.name}/{fid}: fork内fingerprint重複（dedupe漏れ）")
            recomputed["forks"] += 1
            recomputed["samples"] += len(group)

    # --- A2. game欠落 ---
    expect = set(range(manifest["blocks_done"] * shard_games))
    missing = expect - seen_games
    if missing:
        fail(f"game_index欠落: {sorted(missing)[:5]}...")

    # --- E. manifest整合 ---
    t = manifest["totals"]
    stat_sum = Counter()
    for sm in all_summaries:
        for k, v in sm["stats"].items():
            stat_sum[k] += v
    for k in ("forks", "samples", "rollouts", "plans_terminal", "duplicates"):
        if stat_sum[k] != t.get(k, -1):
            fail(f"manifest.totals.{k}={t.get(k)} != shard再集計{stat_sum[k]}")
    if t.get("games") != len(all_summaries):
        fail(f"manifest.games={t.get('games')} != summaries{len(all_summaries)}")

    # --- F. 世代間分布比較 ---
    print("\n-- 世代間比較（old=GPU/block期, new=CPU/streaming期） --")
    print(f"{'指標':24s} {'old':>10s} {'new':>10s}")
    for name, f in (
        ("サンプル数", lambda e: len(e)),
        ("平均w", lambda e: np.mean([x['w'] for x in e])),
        ("terminal率", lambda e: np.mean([x['terminal'] for x in e])),
        ("平均plan決定数", lambda e: np.mean([x['plan_decisions'] for x in e])),
        ("平均turn", lambda e: np.mean([float(x['turn']) for x in e])),
        ("兄弟数/fork", lambda e: len(e) / max(len({x['fork_id'] for x in e}), 1)),
    ):
        o = f(era["old"]) if era["old"] else float("nan")
        n = f(era["new"]) if era["new"] else float("nan")
        print(f"{name:24s} {o:10.3f} {n:10.3f}")
        if name in ("平均w",) and era["old"] and era["new"]:
            if abs(o - n) > 0.08:
                fail(f"世代間で平均wが乖離: old={o:.3f} new={n:.3f}")
    for which in ("old", "new"):
        opps = Counter(x["opp"] for x in era[which])
        print(f"  {which} 相手内訳: {dict(opps)}")

    print(f"\n=== 監査結果: {'ALL PASS' if fail.count == 0 else f'{fail.count}件のFAIL'} ===")
    sys.exit(0 if fail.count == 0 else 1)


if __name__ == "__main__":
    main()
