#!/usr/bin/env python
"""M3 / G1-2: HydrappleMeta 教師エピソード → soft_distill_v3 互換 shard。

**凍結コードを一切改変しない**: 席の選び方だけを自前で決め、符号化は凍結側の
`episode_convert.convert_episode(episode, agent_indices=(seat,))` に丸投げする。
`convert_dir` は使わない（ファイル名 `<id>.json` 決め打ち・重なり閾値が無い・
`deck_fp` 単位の制約を持つ経路と混ざるため）。

席の同定は **二重化**（G0 §2 の設計）:
  (a) `ListEpisodes` の `agents[].submissionId` == 教師提出ID  … 権威
  (b) 60枚デッキと代表構築の重なり >= --min-overlap（既定50）  … kaihara 方式
(a) を採用しつつ (b) で検査し、**食い違いの件数を manifest に必ず残す**
（プレイブック §6: 承認提出が別デッキで出た試合は Alakazam で290件あった）。

出力（M3 サンドボックス内のみ）:
  decks/HydrappleMeta/data/shards/shard_*.pt   （schema=human_replay_v1）
  decks/HydrappleMeta/data/shards/manifest.json

使い方:
  .venv/bin/python scripts/m3_convert_meta.py
  .venv/bin/python scripts/m3_convert_meta.py --exclude-submission 55483185 \
      --out-dir decks/HydrappleMeta/data/shards_holdout41
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

DECK_DIR = REPO / "decks" / "HydrappleMeta"
INDEX = DECK_DIR / "data" / "episode_index.json"
SANDBOX_EPI = DECK_DIR / "data" / "episodes"


def ref_deck() -> Counter:
    return Counter(int(x) for x in (DECK_DIR / "deck.csv").read_text().split())


def local_map() -> dict[int, str]:
    from m3_collect_meta import build_local_map  # 同じ探索規則を共有する
    return build_local_map()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-overlap", type=int, default=50)
    ap.add_argument("--index", default=str(INDEX),
                    help="エピソード台帳。既定は本収集の episode_index.json。"
                         "smoke test では episode_index_dryrun.json を指す")
    ap.add_argument("--out-dir", default=str(DECK_DIR / "data" / "shards"))
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--exclude-submission", type=int, default=None,
                    help="この提出を丸ごと外す（提出単位ホールドアウト用）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import torch
    from ptcg_rl.data.episode_convert import (SCHEMA_VERSION_HUMAN,
                                              convert_episode, episode_meta)

    sys.path.insert(0, str(REPO / "scripts"))
    ref = ref_deck()
    state = json.loads(Path(args.index).read_text())
    lmap = local_map()

    out = Path(args.out_dir)
    existing = sorted(out.glob("shard_*.pt")) if out.exists() else []
    if existing and not args.overwrite:
        raise SystemExit(f"{out} に既存 shard があります。--overwrite を明示してください。")
    out.mkdir(parents=True, exist_ok=True)
    for p in existing:
        p.unlink()

    stats = {
        "episodes_seen": 0, "episodes_missing": 0, "episodes_failed": 0,
        "seat_ok": 0, "seat_deck_mismatch": 0, "mirror_both_match": 0,
        "convert_failed": 0,
    }
    per_sub: dict[str, dict] = {}
    overlap_hist: Counter = Counter()
    mismatch_examples: list[dict] = []

    buffer: list[dict] = []
    shard_index = 0
    n_samples = 0
    used_episodes: list[int] = []

    def flush() -> None:
        nonlocal buffer, shard_index, n_samples
        if not buffer:
            return
        path = out / f"shard_{shard_index:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": buffer}, tmp)
        tmp.rename(path)
        print(f"[convert] {path.name} samples={len(buffer)}", flush=True)
        n_samples += len(buffer)
        shard_index += 1
        buffer = []

    for sid_s, info in sorted(state["submissions"].items(),
                              key=lambda kv: kv[1]["rank"]):
        # 台帳のキーは submissionId（ListEpisodes 経由）か **チーム名**
        # （デッキ重なり＋レートで選抜した台帳）のどちらか。後者は int にできない。
        try:
            sid = int(sid_s)
        except ValueError:
            sid = sid_s
        if args.exclude_submission is not None and sid == args.exclude_submission:
            print(f"[skip] sub {sid} ({info['rank']}位 {info['team']}) を除外", flush=True)
            continue
        rec = per_sub.setdefault(sid_s, {
            "team": info["team"], "rank": info["rank"], "mu": info["mu"],
            "seats_listed": len(info["seats"]), "seats_used": 0,
            "decisions": 0, "deck_mismatch": 0, "missing": 0, "wins": 0,
        })
        for seat_rec in info["seats"]:
            eid = int(seat_rec["episode_id"])
            seat = int(seat_rec["seat"])
            path = SANDBOX_EPI / f"{eid}.json"
            src = str(path) if path.exists() else lmap.get(eid)
            if src is None:
                stats["episodes_missing"] += 1
                rec["missing"] += 1
                continue
            stats["episodes_seen"] += 1
            try:
                with open(src, encoding="utf-8") as f:
                    ep = json.load(f)
                meta = episode_meta(ep)
            except Exception:
                stats["episodes_failed"] += 1
                continue
            decks = meta.decks
            ovs = [0 if d is None else sum((Counter(int(c) for c in d) & ref).values())
                   for d in decks]
            overlap_hist[ovs[seat]] += 1
            if ovs[seat] < args.min_overlap:
                stats["seat_deck_mismatch"] += 1
                rec["deck_mismatch"] += 1
                if len(mismatch_examples) < 20:
                    mismatch_examples.append({
                        "episode_id": eid, "seat": seat, "sub": sid,
                        "team": meta.teams[seat], "overlap": ovs[seat]})
                continue
            if ovs[1 - seat] >= args.min_overlap:
                stats["mirror_both_match"] += 1
            try:
                samples = convert_episode(ep, agent_indices=(seat,),
                                          history_events=args.history_events)
            except Exception:
                stats["convert_failed"] += 1
                continue
            for s in samples:
                s["submission_id"] = sid
                s["mu"] = info["mu"]
                s["rank"] = info["rank"]
                s["deck_overlap"] = ovs[seat]
            buffer.extend(samples)
            used_episodes.append(eid)
            stats["seat_ok"] += 1
            rec["seats_used"] += 1
            rec["decisions"] += len(samples)
            rec["wins"] += int(meta.won(seat))
            if len(buffer) >= args.shard_size:
                flush()
    flush()

    manifest = {
        "schema": SCHEMA_VERSION_HUMAN,
        "line": "HydrappleMeta (M3)",
        "deck_csv": "decks/HydrappleMeta/deck.csv",
        "min_overlap": args.min_overlap,
        "excluded_submission": args.exclude_submission,
        "samples": n_samples,
        "shards": shard_index,
        "episodes_used": len(used_episodes),
        "episode_ids_sha256": hashlib.sha256(
            json.dumps(sorted(used_episodes)).encode()).hexdigest(),
        "stats": stats,
        "per_submission": per_sub,
        "seat_overlap_histogram": dict(sorted(overlap_hist.items(), reverse=True)),
        "deck_mismatch_examples": mismatch_examples,
        "NOTE": ("席は ListEpisodes の submissionId で決め、重なり>=min_overlap で検査した。"
                 "seat_deck_mismatch は「提出は合うが別デッキで出た試合」の件数。"),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))

    print("\n== 変換サマリ ==")
    print(f"  席 採用 {stats['seat_ok']} / デッキ不一致で除外 {stats['seat_deck_mismatch']}"
          f" / 未取得 {stats['episodes_missing']} / 変換失敗 {stats['convert_failed']}")
    print(f"  ミラー（両席とも閾値超え） {stats['mirror_both_match']}")
    print(f"  総決定数 {n_samples:,} / shard {shard_index}")
    print("\n  提出別:")
    for k, v in sorted(per_sub.items(), key=lambda kv: kv[1]["rank"]):
        d = v["decisions"]
        u = v["seats_used"]
        print(f"   {v['rank']:>3}位 μ={v['mu']:>7.1f} 席{u:>3}/{v['seats_listed']:>3} "
              f"決定{d:>6,} ({d/max(u,1):.1f}/試合) 勝率{v['wins']/max(u,1):.3f} "
              f"不一致{v['deck_mismatch']} 未取得{v['missing']} {v['team']}")


if __name__ == "__main__":
    main()
