"""Jose Coronel（team 16374614）現行ビルド2提出の日次差分収集。

やること:
  1. ListEpisodes API で対象提出の全エピソードを列挙（レート制限は自動バックオフ）
  2. 未取得の episode JSON を data/episodes/pokemon-tcg-ai-battle/raw/ へ atomic 保存
  3. episode→submission 対応表 meta/episode_agents_coronel.csv を再生成
     （7/23版 meta/episode_agents.csv には 7/24 以降の試合が無いため、
      convert_episodes.py --agents-csv にはこのファイルを渡すこと）
  4. 教師提出ファイル top100_hydrapple_coronel.json の episodes 数を更新

使い方:
  .venv/bin/python scripts/collect_coronel_episodes.py
  （日次で回す場合は cron 等から同コマンドを実行するだけ。冪等・resume対応）

BC変換（Step5）を行う時（まだ実行しない場合は参考）:
  .venv/bin/python scripts/convert_episodes.py \
      --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_hydrapple_coronel.json \
      --agents-csv data/episodes/pokemon-tcg-ai-battle/meta/episode_agents_coronel.csv \
      --deck-card "カミツオロチ" \
      --out-dir data/human_replay/hydrapple_coronel
"""
import csv
import json
import time
from pathlib import Path

import requests

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
RAW = BASE / "raw"
URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
SUBS = [54941043, 55095738]  # 現行ビルド（全224+試合で同一60枚を実測確認済み）
TEAM = "Jose Coronel"


def call(sid: int) -> dict:
    backoff = 30
    for _ in range(8):
        r = requests.post(URL, json={"submissionId": sid}, timeout=60)
        if r.status_code == 429:
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("APIレート制限が解除されない")


def main() -> None:
    rows = []           # episode_agents_coronel.csv 行
    summary = {}
    to_fetch = []
    for sid in SUBS:
        d = call(sid)
        eps = d.get("episodes") or []
        w = l = 0
        for e in eps:
            for i, a in enumerate(e.get("agents") or []):
                sub = a.get("submissionId")
                if sub is not None:
                    rows.append((e["id"], i, sub))
                if sub == sid:
                    rw = a.get("reward")
                    if rw is not None and rw > 0:
                        w += 1
                    elif rw is not None and rw < 0:
                        l += 1
            if not (RAW / f"{e['id']}.json").exists():
                to_fetch.append(e["id"])
        summary[sid] = {"episodes": len(eps), "wins": w, "losses": l}
        time.sleep(6)

    print(f"対象エピソード: {sum(s['episodes'] for s in summary.values())} / 新規DL対象: {len(to_fetch)}")
    dl = fail = 0
    for eid in sorted(to_fetch):
        try:
            r = requests.get(f"https://www.kaggleusercontent.com/episodes/{eid}.json", timeout=120)
            if r.status_code == 200:
                tmp = (RAW / f"{eid}.json").with_suffix(".tmp")
                tmp.write_text(r.text)
                tmp.rename(RAW / f"{eid}.json")
                dl += 1
            else:
                fail += 1
        except Exception:
            fail += 1
        time.sleep(0.8)

    # episode→submission 対応表（毎回全再生成=冪等）
    out_csv = BASE / "meta" / "episode_agents_coronel.csv"
    with open(out_csv, "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["EpisodeId", "Index", "SubmissionId"])
        for eid, idx, sub in sorted(set(rows)):
            wtr.writerow([eid, idx, sub])

    # 教師提出ファイル更新
    top = {"top100_hydrapple_coronel": [
        {"submission": sid, "team": TEAM,
         "mu": {54941043: 959.4, 55095738: 979.9}.get(sid),
         "episodes": summary[sid]["episodes"],
         "win_rate": round(summary[sid]["wins"] / max(1, summary[sid]["wins"] + summary[sid]["losses"]), 4)}
        for sid in SUBS]}
    (BASE / "top100_hydrapple_coronel.json").write_text(
        json.dumps(top, ensure_ascii=False, indent=1))

    total = sum(s["episodes"] for s in summary.values())
    have = sum(1 for sid in SUBS for _ in ())  # placeholder
    missing_after = [eid for eid, _, _ in set(rows) if not (RAW / f"{eid}.json").exists()]
    print(f"DL {dl} / 失敗 {fail}")
    for sid in SUBS:
        s = summary[sid]
        print(f"  sub {sid}: {s['episodes']}試合 {s['wins']}W{s['losses']}L")
    print(f"合計 {total}試合 / ローカル未取得 {len(set(missing_after))}件")
    print(f"対応表: {out_csv} / 教師ファイル: {BASE / 'top100_hydrapple_coronel.json'}")


if __name__ == "__main__":
    main()
