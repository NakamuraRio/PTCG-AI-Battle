#!/usr/bin/env python
"""MB0c: 同アーキ提出（μ650以上・hydrapple_arch_subs.json）の全エピソードをDLする。

collect_coronel_episodes.py と同じ ListEpisodes API・レート制限バックオフ・冪等。
"""
import json
import time
from pathlib import Path

import requests

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
RAW = BASE / "raw"
URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
MU_MIN = 650.0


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
    subs = json.loads((BASE / "hydrapple_arch_subs.json").read_text())["rows"]
    targets = [r for r in subs if (r["mu"] or 0) >= MU_MIN]
    print(f"対象 {len(targets)} 提出 (μ>={MU_MIN})")
    got = skipped = 0
    mapping = []
    for r in targets:
        sid = int(r["submission"])
        data = call(sid)
        eps = data.get("episodes", [])
        print(f"  sub {sid} (μ={r['mu']}): {len(eps)} episodes")
        for ep in eps:
            eid = ep.get("id")
            if eid is None:
                continue
            # プレイヤーindex特定
            idx = None
            for i, ag in enumerate(ep.get("agents", [])):
                if (ag.get("submissionId") or ag.get("submission", {}).get("id")) == sid:
                    idx = i
            mapping.append({"episode": eid, "submission": sid, "index": idx})
            dst = RAW / f"{eid}.json"
            if dst.exists():
                skipped += 1
                continue
            for attempt in range(4):
                try:
                    rr = requests.get(
                        f"https://www.kaggleusercontent.com/episodes/{eid}.json",
                        timeout=120)
                    rr.raise_for_status()
                    tmp = dst.with_suffix(".tmp")
                    tmp.write_bytes(rr.content)
                    tmp.rename(dst)
                    got += 1
                    break
                except Exception as e:
                    time.sleep(15 * (attempt + 1))
            time.sleep(0.6)
    (BASE / "meta/episode_agents_hydarch.json").write_text(
        json.dumps(mapping, ensure_ascii=False))
    print(f"新規DL {got} / 既存 {skipped} / 対応表 meta/episode_agents_hydarch.json")


if __name__ == "__main__":
    main()
