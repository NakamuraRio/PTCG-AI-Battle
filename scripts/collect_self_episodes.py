"""自チーム（kk.13kk / team 16604480）のライブ提出エピソード回収（v8/v9…汎用）。

collect_coronel_episodes.py と同じ ListEpisodes API・レート制限バックオフ・冪等。
違いは「自チームの提出」を対象にすること。

やること:
  1. 既知SIDに対する ListEpisodes 応答から **自チームの publicLeaderboardSubmissionId** を読み、
     未知の自提出があれば自動で対象に追加（新しい提出をアップロードした翌日でも追随できる）
  2. 各SIDの全エピソードを列挙し、未取得の episode JSON を raw/ へ atomic 保存
  3. 解析用の対戦表 results/self_kaggle_eps_table_<SID>.json を生成
     （analyze_v8_kaggle_losses.py が期待する id/my_index/self_play/opp_score/t 形式）
  4. episode→submission 対応表 meta/episode_agents_self.csv を生成
     （自手番の厳密特定に使う。Coronel CSVフィルタのバグ教訓: index列でなくSubmissionIdで引く）

使い方:
  .venv/bin/python scripts/collect_self_episodes.py                 # 既知SID＋自動発見
  .venv/bin/python scripts/collect_self_episodes.py --subs 55295888 # 特定SIDのみ
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import requests

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
RAW = BASE / "raw"
RESULTS = Path("results")
URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
EP_URL = "https://www.kaggleusercontent.com/episodes/{eid}.json"

TEAM_ID = 16604480          # kk.13kk（自チーム）
KNOWN_SUBS = [55275412,     # v8_hydv31-port-q（rulebase・V31デッキ・2026-08-05 16:16 UTC）
              55295888]     # v9plan4_plan4-actionseq（プランナー案4・V31デッキ・2026-08-06 10:22 UTC。指紋同定100%/721手＝NN s501ではない）


def call(payload: dict) -> dict:
    """429 は指数バックオフ（collect_coronel_episodes.py と同じ待ち方）。"""
    backoff = 30
    for _ in range(8):
        r = requests.post(URL, json=payload, timeout=60)
        if r.status_code == 429:
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("APIレート制限が解除されない")


def discover_subs(seed: int) -> list[int]:
    """seed SID の応答に載る自チーム entry から現行LB提出IDを拾う。"""
    d = call({"submissionId": seed})
    found = set()
    for t in d.get("teams") or []:
        if t.get("id") == TEAM_ID and t.get("publicLeaderboardSubmissionId"):
            found.add(int(t["publicLeaderboardSubmissionId"]))
    for s in d.get("submissions") or []:
        if s.get("teamId") == TEAM_ID and s.get("id"):
            found.add(int(s["id"]))
    return sorted(found)


def build_table(eps: list[dict], sid: int) -> list[dict]:
    """ListEpisodes の episodes 配列 → 解析用の対戦表行。"""
    rows = []
    for e in eps:
        agents = e.get("agents") or []
        mine = [(i, a) for i, a in enumerate(agents) if a.get("submissionId") == sid]
        others = [(i, a) for i, a in enumerate(agents) if a.get("submissionId") != sid]
        if not mine:
            continue
        # 自己対戦（提出直後のバリデーション戦）は両席が自SID
        self_play = len(mine) == 2
        i, a = mine[0]
        opp = others[0][1] if others else None
        rows.append({
            "id": e["id"],
            "t": (e.get("createTime") or "")[:19],
            "self_play": self_play,
            "my_index": None if self_play else a.get("index", i),
            "my_reward": None if self_play else a.get("reward"),
            "my_before": a.get("initialScore"),
            "my_after": a.get("updatedScore"),
            "opp_sub": (opp or {}).get("submissionId"),
            "opp_team": (opp or {}).get("teamId"),
            "opp_score": (opp or {}).get("initialScore"),
            "state": e.get("state"),
        })
    rows.sort(key=lambda r: r["t"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", type=int, nargs="*", default=None,
                    help="対象SubmissionId（省略時は既知SID＋自動発見）")
    ap.add_argument("--no-discover", action="store_true")
    ap.add_argument("--out-prefix", default="results/self_kaggle_eps_table")
    args = ap.parse_args()

    subs = list(args.subs) if args.subs else list(KNOWN_SUBS)
    if not args.subs and not args.no_discover:
        try:
            for s in discover_subs(subs[0]):
                if s not in subs:
                    print(f"[discover] 未知の自提出を検出: {s}")
                    subs.append(s)
            time.sleep(6)
        except Exception as e:  # 発見は補助機能。失敗しても既知SIDで続行
            print(f"[discover] 失敗（既知SIDで続行）: {type(e).__name__} {e}")

    agent_rows: set[tuple] = set()
    to_fetch: list[int] = []
    summary = {}
    raw_resp = {}

    for sid in subs:
        d = call({"submissionId": sid})
        eps = d.get("episodes") or []
        raw_resp[str(sid)] = d
        rows = build_table(eps, sid)
        for e in eps:
            for i, a in enumerate(e.get("agents") or []):
                if a.get("submissionId") is not None:
                    agent_rows.add((e["id"], a.get("index", i), a["submissionId"]))
            if not (RAW / f"{e['id']}.json").exists():
                to_fetch.append(e["id"])
        w = sum(1 for r in rows if not r["self_play"] and (r["my_reward"] or 0) > 0)
        l = sum(1 for r in rows if not r["self_play"] and (r["my_reward"] or 0) < 0)
        scored = [r for r in rows if r.get("my_after") is not None]
        summary[sid] = {"episodes": len(rows), "wins": w, "losses": l,
                        "score": scored[-1]["my_after"] if scored else None}
        out = Path(f"{args.out_prefix}_{sid}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"sub {sid}: {len(rows)}戦 {w}W{l}L  μ={summary[sid]['score']}  -> {out}")
        time.sleep(6)

    print(f"新規DL対象: {len(set(to_fetch))}件")
    dl = fail = 0
    for eid in sorted(set(to_fetch)):
        try:
            r = requests.get(EP_URL.format(eid=eid), timeout=120)
            if r.status_code == 200:
                tmp = (RAW / f"{eid}.json").with_suffix(".tmp")
                tmp.write_text(r.text)
                tmp.rename(RAW / f"{eid}.json")
                dl += 1
            else:
                fail += 1
                if r.status_code == 429:
                    time.sleep(60)
        except Exception:
            fail += 1
        time.sleep(0.8)

    out_csv = BASE / "meta" / "episode_agents_self.csv"
    with open(out_csv, "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["EpisodeId", "Index", "SubmissionId"])
        for eid, idx, sub in sorted(agent_rows):
            wtr.writerow([eid, idx, sub])

    (RESULTS / "self_kaggle_episodes_list.json").write_text(
        json.dumps(raw_resp, ensure_ascii=False, indent=1))

    print(f"DL {dl} / 失敗 {fail}")
    print(f"対応表: {out_csv}")


if __name__ == "__main__":
    main()
