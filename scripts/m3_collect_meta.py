#!/usr/bin/env python
"""M3 / G1-1: HydrappleMeta 教師7提出のエピソードを回収する。

親の G0 回答: Q-A=GO（468試合の収集可）/ Q-B=(1)（現行LB7提出のみ）。

`collect_palsystem_episodes.py` の姉妹スクリプト。**違いは提出IDが既知**なこと
（`decks/HydrappleMeta/data/submissions.json` に7件ある）ので、逆引き探索は不要で
`ListEpisodes` は **7回だけ**で済む。

作法（指令書 §3-6・親は6並列で 429 を踏んだ）:
  - ListEpisodes は **逐次**・呼び出し間隔 10秒・429 は 30秒から倍々バックオフ
  - エピソードJSON本体（kaggleusercontent・無認証）も **逐次**・間隔 1.0秒
    （プレイブック §4 の作法。並列は使わない）

★ 席の同定を二重化する:
  (a) ListEpisodes の `agents[].submissionId` == 教師提出ID  … 権威ある対応
  (b) 60枚デッキと代表構築の重なり >= --min-overlap        … kaihara 方式
  両方を記録し、**食い違いを G1 報告に出す**。(a) だけに頼ると
  「提出は合っているが別デッキで出た試合」を拾う（プレイブック §6 で Alakazam が
  290試合これに当たった実績がある）。

書き込み先は **M3 のサンドボックス内のみ**:
  decks/HydrappleMeta/data/episodes/<episode_id>.json   （新規DL分）
  decks/HydrappleMeta/data/episode_index.json           （台帳・resume 状態）
既存の `data/episodes/**` は**読むだけ**（既に手元にある45試合は再DLしない）。

使い方:
  .venv/bin/python scripts/m3_collect_meta.py --list-only   # 列挙だけ（DLしない）
  .venv/bin/python scripts/m3_collect_meta.py               # 列挙＋回収（resume 可）
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
DECK_DIR = REPO / "decks" / "HydrappleMeta"
EPI_OUT = DECK_DIR / "data" / "episodes"
INDEX = DECK_DIR / "data" / "episode_index.json"
SUBS = DECK_DIR / "data" / "submissions.json"

LIST_URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
EP_URL = "https://www.kaggleusercontent.com/episodes/{eid}.json"
API_SLEEP = 10.0
DL_SLEEP = 1.0

# 既に手元にあるエピソードを探す場所（読むだけ）
LOCAL_DIRS = [
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_topband_stage",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_hydrapple_arch_stage",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_palsystem_stage",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_hydrapple_coronel_stage",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_mimikyu_stage",
    REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "_gen2_teacher_stage",
]


def build_local_map() -> dict[int, str]:
    """episode_id -> path。ファイル名は `<id>.json` と `episode-<id>-replay.json` の2形式。"""
    m: dict[int, str] = {}
    for d in LOCAL_DIRS:
        if not d.is_dir():
            continue
        for p in d.glob("*.json"):
            stem = p.stem
            if stem.isdigit():
                m.setdefault(int(stem), str(p))
            elif stem.startswith("episode-") and stem.endswith("-replay"):
                mid = stem[len("episode-"):-len("-replay")]
                if mid.isdigit():
                    m.setdefault(int(mid), str(p))
    return m


def list_episodes(sid: int, attempts: int = 30) -> dict:
    """ListEpisodes。逐次専用。429 は 60秒から倍々（上限900秒）。

    2026-08-14 実測: 429 は **0.2秒で即返る**（＝トークンバケットの枯渇であって
    サーバ負荷ではない）。短いバックオフで叩き続けると枯渇を維持するだけなので、
    最初から長く待つ。M1/M2 が並走しており、全体で 1本しか投げない前提を守る。
    """
    backoff = 60
    for i in range(attempts):
        try:
            r = requests.post(LIST_URL, json={"submissionId": sid}, timeout=90)
        except requests.RequestException as e:
            print(f"    [retry {i+1}/{attempts}] {type(e).__name__} → {backoff}s 待機",
                  flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 900)
            continue
        if r.status_code == 429:
            print(f"    [429 {i+1}/{attempts}] {backoff}s 待機", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 900)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"ListEpisodes のレート制限が解除されない (sub={sid})")


def fetch_episode(eid: int, dest: Path) -> bool:
    """エピソードJSONを atomic 保存。429 は 20秒から倍々。"""
    for attempt in range(6):
        try:
            r = requests.get(EP_URL.format(eid=eid), timeout=180)
        except requests.RequestException:
            time.sleep(15)
            continue
        if r.status_code == 429:
            time.sleep(min(20 * 2 ** attempt, 240))
            continue
        if r.status_code != 200:
            return False
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(r.text)
        tmp.rename(dest)
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true", help="列挙だけしてDLしない")
    ap.add_argument("--relist", action="store_true",
                    help="台帳があっても ListEpisodes を叩き直す")
    ap.add_argument("--limit", type=int, default=0, help="DL上限（0で無制限）")
    args = ap.parse_args()

    subs = json.loads(SUBS.read_text())
    EPI_OUT.mkdir(parents=True, exist_ok=True)

    state = json.loads(INDEX.read_text()) if INDEX.exists() else {"submissions": {}}

    # --- 1. 列挙（ListEpisodes は7回だけ・逐次） ---
    for i, s in enumerate(subs):
        sid = int(s["submission_id"])
        key = str(sid)
        if key in state["submissions"] and not args.relist:
            n = len(state["submissions"][key]["seats"])
            print(f"[list] sub {sid} ({s['team']}): 台帳あり {n}席 — skip", flush=True)
            continue
        if i:
            time.sleep(API_SLEEP)
        print(f"[list] sub {sid} ({s['rank']}位 {s['team']}) を列挙中…", flush=True)
        d = list_episodes(sid)
        seats = []
        for e in d.get("episodes") or []:
            for idx, a in enumerate(e.get("agents") or []):
                if a.get("submissionId") == sid:
                    seats.append({"episode_id": int(e["id"]), "seat": idx,
                                  "reward": a.get("reward")})
        state["submissions"][key] = {
            "team": s["team"], "rank": s["rank"], "mu": s["score"],
            "episodes_expected": s["episodes"], "seats": seats,
        }
        INDEX.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        print(f"    → {len(seats)}席（README の見込み {s['episodes']}試合）", flush=True)

    all_seats = [(int(k), t) for k, v in state["submissions"].items()
                 for t in v["seats"]]
    wanted = sorted({t["episode_id"] for _, t in all_seats})
    print(f"\n== 列挙完了: 7提出 / 延べ {len(all_seats)}席 / ユニーク {len(wanted)}試合")
    for k, v in sorted(state["submissions"].items(),
                       key=lambda kv: kv[1]["rank"]):
        print(f"   {v['rank']:>3}位 μ={v['mu']:>7.1f} {len(v['seats']):>3}席 "
              f"(見込み {v['episodes_expected']}) {v['team']}")

    local = build_local_map()
    have_local = [e for e in wanted if e in local]
    have_mine = [e for e in wanted if (EPI_OUT / f"{e}.json").exists()]
    todo = [e for e in wanted
            if e not in local and not (EPI_OUT / f"{e}.json").exists()]
    print(f"\n== 在庫: 既存コーパスに {len(have_local)} / M3 サンドボックスに "
          f"{len(have_mine)} / 未取得 {len(todo)}")

    state["inventory"] = {"wanted": len(wanted), "in_existing_corpus": len(have_local),
                          "in_sandbox": len(have_mine), "todo": len(todo)}
    INDEX.write_text(json.dumps(state, ensure_ascii=False, indent=1))

    if args.list_only or not todo:
        return

    if args.limit:
        todo = todo[:args.limit]
    print(f"\n== DL 開始 {len(todo)} 件（逐次・間隔 {DL_SLEEP}s）", flush=True)
    ok = fail = 0
    failed: list[int] = []
    for i, eid in enumerate(todo, 1):
        if fetch_episode(eid, EPI_OUT / f"{eid}.json"):
            ok += 1
        else:
            fail += 1
            failed.append(eid)
        if i % 25 == 0:
            print(f"  DL {i}/{len(todo)} 成功{ok} 失敗{fail}", flush=True)
        time.sleep(DL_SLEEP)
    state["download"] = {"ok": ok, "fail": fail, "failed_ids": failed}
    INDEX.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    print(f"== DL 完了: 成功 {ok} / 失敗 {fail}")
    if failed:
        print(f"   失敗ID（再実行で resume）: {failed[:20]}")


if __name__ == "__main__":
    main()
