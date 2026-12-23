#!/usr/bin/env python
"""M3 / G1-1b: Kaggle の**日次エピソード公開データセット**から教師試合を拾う。

`ListEpisodes`（内部API）がボット判定で塞がったため、代替経路として
公開データセット `kaggle/pokemon-tcg-ai-battle-episodes-<YYYY-MM-DD>` を使う。
**認証不要**で `https://www.kaggle.com/api/v1/datasets/download/...` から取れる
（2026-08-14 実測。`/api/i/` の内部APIとは別系統で、こちらは 200 が返る）。

日次データセットの性質（公式 description・実測）:
  - 「平均エージェントレート順に選抜、1日あたり 20GiB 上限」
  - 2026-08-05 の実例: 4,743試合 / 20.0GiB / avg_score 1247.2〜992.5・min_score 856〜
    → 我々の教師7提出（μ 1049.7〜1204.1）は**十分に収録域の内側**
  - `manifest.csv` に episode_id / create_time / avg_score / min_score / size_bytes

★ 席の同定は**デッキの重なりだけ**で行う（submissionId が無いため）。
  G0 の実測で、現行LB top100 のうち代表構築に8番目に近い提出は **32/60** であり、
  50 と 32 の間が完全に空＝ **閾値 50 は汚染ゼロの平坦域**。よって重なり判定だけで足りる。
  拾ったチーム名の内訳は必ず出力し、**教師7チーム以外が混ざっていないかを目視できる**ようにする。

★ 帯域とディスクを節約する仕組み:
  zip の各メンバの**先頭48KBだけ**を伸長してデッキを判定する（実測 12/12 で両席取得可）。
  20GiB/日のうち実際に伸長するのは約 0.2GiB/日。該当試合だけを完全展開する。
  zip 本体は処理後に削除する（`--keep-zip` で保持）。

使い方:
  .venv/bin/python scripts/m3_daily_datasets.py --days 2026-08-03:2026-08-12
  .venv/bin/python scripts/m3_daily_datasets.py --list-days      # 公開日を一覧
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
DECK_DIR = REPO / "decks" / "HydrappleMeta"
EPI_OUT = DECK_DIR / "data" / "episodes"
ZIP_DIR = DECK_DIR / "data" / "dl"
SCAN_OUT = DECK_DIR / "data" / "daily_scan.json"

API = "https://www.kaggle.com/api/v1/datasets"
SLUG = "kaggle/pokemon-tcg-ai-battle-episodes-{day}"
DECK_RE = re.compile(r"\[(?:\s*\d{1,4}\s*,){59}\s*\d{1,4}\s*\]")
TEAMS_RE = re.compile(r'"TeamNames":\s*\[(.{0,300}?)\]', re.S)
HEAD_BYTES = 48 * 1024


def ref_deck() -> Counter:
    return Counter(int(x) for x in (DECK_DIR / "deck.csv").read_text().split())


def list_days(session: requests.Session) -> list[str]:
    days: set[str] = set()
    for page in range(1, 6):
        r = session.get(f"{API}/list",
                        params={"search": "pokemon-tcg-ai-battle-episodes",
                                "page": page}, timeout=60)
        rows = r.json()
        if not rows:
            break
        for x in rows:
            m = re.search(r"episodes-(\d{4}-\d{2}-\d{2})$", x["ref"])
            if m:
                days.add(m.group(1))
    return sorted(days)


def download(session: requests.Session, url: str, dest: Path,
             label: str) -> bool:
    """ストリーム保存。429 は 60秒から倍々。"""
    backoff = 60
    for attempt in range(6):
        try:
            r = session.get(url, stream=True, timeout=300)
        except requests.RequestException as e:
            print(f"    [retry] {type(e).__name__} → {backoff}s", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)
            continue
        if r.status_code == 429:
            print(f"    [429] {backoff}s 待機", flush=True)
            r.close()
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)
            continue
        if r.status_code != 200:
            print(f"    [{label}] HTTP {r.status_code}", flush=True)
            r.close()
            return False
        total = int(r.headers.get("Content-Length") or 0)
        tmp = dest.with_suffix(dest.suffix + ".part")
        got = 0
        t0 = time.time()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total and got % (100 << 20) < (1 << 20):
                    print(f"      {got/2**20:.0f}/{total/2**20:.0f} MiB "
                          f"({got/max(time.time()-t0,1e-9)/2**20:.1f} MiB/s)",
                          flush=True)
        r.close()
        tmp.rename(dest)
        print(f"    [{label}] {got/2**20:.0f} MiB "
              f"({time.time()-t0:.0f}s)", flush=True)
        return True
    return False


def scan_zip(path: Path, ref: Counter, min_overlap: int,
             day: str) -> list[dict]:
    """zip 内の各リプレイの先頭だけ伸長し、該当試合のみ完全展開する。"""
    hits: list[dict] = []
    EPI_OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".json")]
        for i, name in enumerate(names, 1):
            try:
                with zf.open(name) as fh:
                    head = fh.read(HEAD_BYTES)
            except Exception:
                continue
            text = head.decode("utf-8", "ignore")
            decks = DECK_RE.findall(text)
            if len(decks) < 2:
                continue
            ovs = []
            for dtxt in decks[:2]:
                try:
                    c = Counter(int(v) for v in json.loads(dtxt))
                except Exception:
                    c = Counter()
                ovs.append(sum((c & ref).values()))
            if max(ovs) < min_overlap:
                continue
            tm = TEAMS_RE.search(text)
            try:
                teams = json.loads("[" + tm.group(1) + "]") if tm else ["?", "?"]
            except Exception:
                teams = ["?", "?"]
            eid = int(Path(name).stem)
            dest = EPI_OUT / f"{eid}.json"
            if not dest.exists():
                with zf.open(name) as fh, open(dest.with_suffix(".tmp"), "wb") as out:
                    while True:
                        b = fh.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
                dest.with_suffix(".tmp").rename(dest)
            hits.append({"episode_id": eid, "day": day, "teams": teams,
                         "overlaps": ovs})
            if len(hits) % 25 == 0:
                print(f"      該当 {len(hits)} 件 ({i}/{len(names)} 走査)", flush=True)
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default=None,
                    help="YYYY-MM-DD:YYYY-MM-DD の範囲、またはカンマ区切り")
    ap.add_argument("--list-days", action="store_true")
    ap.add_argument("--min-overlap", type=int, default=50)
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    s = requests.Session()
    if args.list_days:
        for d in list_days(s):
            print(d)
        return

    if not args.days:
        raise SystemExit("--days を指定してください")
    if ":" in args.days:
        a, b = args.days.split(":")
        d0 = date.fromisoformat(a)
        d1 = date.fromisoformat(b)
        days = [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]
    else:
        days = [x.strip() for x in args.days.split(",") if x.strip()]

    available = set(list_days(s))
    missing = [d for d in days if d not in available]
    if missing:
        print(f"[warn] 公開されていない日: {missing}", flush=True)
    days = [d for d in days if d in available]

    ref = ref_deck()
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    state = json.loads(SCAN_OUT.read_text()) if SCAN_OUT.exists() else {
        "days_done": [], "hits": []}

    for day in days:
        if day in state["days_done"]:
            print(f"[{day}] 走査済み — skip", flush=True)
            continue
        slug = SLUG.format(day=day)
        print(f"\n[{day}] {slug}", flush=True)
        # manifest.csv は単体で取れる（391KB）。episode_id ごとの avg/min スコアが入っており、
        # 「同じチームでも提出が違えば強さが違う」問題を後から絞る材料になるので必ず保存する。
        mpath = ZIP_DIR.parent / "manifests" / f"{day}.csv"
        if not mpath.exists():
            mpath.parent.mkdir(parents=True, exist_ok=True)
            try:
                rm = s.get(f"{API}/download/{slug}/manifest.csv", timeout=120)
                if rm.status_code == 200:
                    mpath.write_text(rm.text)
                    print(f"    manifest.csv 保存 ({len(rm.text)/1024:.0f} KB)", flush=True)
            except requests.RequestException as e:
                print(f"    manifest.csv 取得失敗: {type(e).__name__}", flush=True)
        zpath = ZIP_DIR / f"{day}.zip"
        if not zpath.exists():
            if not download(s, f"{API}/download/{slug}", zpath, day):
                print(f"[{day}] DL 失敗 — 次の日へ", flush=True)
                continue
        t0 = time.time()
        hits = scan_zip(zpath, ref, args.min_overlap, day)
        state["hits"] += hits
        state["days_done"].append(day)
        SCAN_OUT.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        teams = Counter(t for h in hits for i, t in enumerate(h["teams"])
                        if h["overlaps"][i] >= args.min_overlap)
        print(f"[{day}] 該当 {len(hits)} 試合 ({time.time()-t0:.0f}s) "
              f"チーム内訳={dict(teams.most_common(10))}", flush=True)
        if not args.keep_zip:
            zpath.unlink(missing_ok=True)

    # 総括
    hits = state["hits"]
    teams = Counter(t for h in hits for i, t in enumerate(h["teams"])
                    if h["overlaps"][i] >= args.min_overlap)
    print(f"\n== 総計: {len(hits)} 試合 / 日数 {len(state['days_done'])}")
    print("   チーム別（重なり>=%d の席）:" % args.min_overlap)
    for k, v in teams.most_common():
        print(f"     {v:>4}  {k}")


if __name__ == "__main__":
    main()
