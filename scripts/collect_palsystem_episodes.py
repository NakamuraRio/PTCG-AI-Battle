"""palsystem（team 16375635 / LB7位・score1121.9）のカミツオロチ提出を全回収する。

collect_coronel_episodes.py の姉妹スクリプト。違いは「提出IDが未知」なこと。
palsystem は 2026-07-26 以降にカミツオロチへ乗り換えたため submissions.csv
(7/26スナップショット)には該当提出が1つも無く、ListEpisodes API も teamId 検索を
受け付けない（400 error 3）。そこで対戦相手経由の逆引きで提出IDを掘り出す。

やること:
  A. 提出ID発見: 既知SIDの ListEpisodes 応答 submissions[] は {id, teamId} を持つ。
     palsystem の対戦相手の提出を順に叩き、その応答から teamId==16375635 の提出を
     すべて拾う（相手は前日の palsystem 旧提出とも当たっているので過去提出も出る）。
  B. デッキ判定: 各提出の1エピソードだけリプレイ先頭48KBをストリーム取得し、
     60要素デッキ配列（出現順=agent index順）から カミツオロチex(150) の有無を見る。
     4MB級の全DLを回避するのが要点。
  C. 全回収: カミツオロチ提出の全エピソードJSONを raw/ へ atomic 保存（冪等・resume）。
  D. 台帳生成: meta/episode_agents_palsystem.csv と top100_hydrapple_palsystem.json。

使い方:
  .venv/bin/python scripts/collect_palsystem_episodes.py            # 発見＋回収
  .venv/bin/python scripts/collect_palsystem_episodes.py --probe 40 # 逆引き探索を増やす
  .venv/bin/python scripts/collect_palsystem_episodes.py --no-discover  # 既知提出のみ差分回収

BC変換（回収後）:
  .venv/bin/python scripts/convert_episodes.py \
      --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_hydrapple_palsystem.json \
      --agents-csv data/episodes/pokemon-tcg-ai-battle/meta/episode_agents_palsystem.csv \
      --deck-card "カミツオロチ" \
      --out-dir data/human_replay/hydrapple_palsystem
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = Path("data/episodes/pokemon-tcg-ai-battle")
RAW = BASE / "raw"
STATE = BASE / "palsystem_state.json"
URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
EP_URL = "https://www.kaggleusercontent.com/episodes/{eid}.json"

TEAM_ID = 16375635
TEAM = "palsystem"
SEED_SUB = 55312013           # 2026-08-07 02:17 UTC 提出（LB7位の現行ビルド）
HYDRAPPLE_EX = 150
DECK_RE = re.compile(r"\[(?:\s*\d{1,4}\s*,){59}\s*\d{1,4}\s*\]")
API_SLEEP = 10.0              # ListEpisodes は 429 が出やすい。10秒間隔で回す


def call(sid: int) -> dict:
    """ListEpisodes。429 は指数バックオフ（60→300秒）。"""
    backoff = 60
    for _ in range(8):
        try:
            r = requests.post(URL, json={"submissionId": sid}, timeout=60)
        except requests.RequestException:
            time.sleep(backoff)
            continue
        if r.status_code == 429:
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"APIレート制限が解除されない (sub={sid})")


def head_deck(eid: int, index: int) -> list[int] | None:
    """リプレイ先頭48KBだけ読んで agent index 側の60枚デッキを返す。

    kaggleusercontent 側も 429 を返す（本文 "Too many requests"）。取得失敗を
    「デッキに無い」と誤判定すると提出をまるごと取りこぼすので、必ず None を返し
    呼び出し側で未判定として扱う。
    """
    for attempt in range(5):
        try:
            resp = requests.get(EP_URL.format(eid=eid), stream=True, timeout=90)
            if resp.status_code == 429:
                resp.close()
                time.sleep(20 * (attempt + 1))
                continue
            if resp.status_code != 200:
                resp.close()
                return None
            buf = b""
            for chunk in resp.iter_content(16384):
                buf += chunk
                if len(buf) >= 49152:
                    break
            resp.close()
        except requests.RequestException:
            time.sleep(10)
            continue
        found = DECK_RE.findall(buf.decode("utf-8", "ignore"))
        if len(found) <= index:
            return None
        return sorted(int(c) for c in json.loads(found[index]))
    return None


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"subs": {}, "probed": [], "opponents": []}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))


def discover(st: dict, probe: int) -> None:
    """相手提出を逆引きして palsystem の提出IDを集める（過去方向へチェーン）。

    1コール3分級のスロットルがかかるので、無駄打ちを避ける2つの工夫を入れる:
      * 候補は「palsystem と実際に対戦した相手のうち提出IDが小さいもの」。
        古い提出のまま今も稼働しているチーム＝**長寿提出**で、その応答は最大
        1000エピソード・3週間分の窓を返す。実測では AlphaStarmie(7/17提出)級を
        1回叩くだけで palsystem の旧提出が3〜8件まとめて出た。
        逆に「提出直後の相手」を叩くと窓が当日だけで何も出ない（実測でmiss）。
      * 連続 miss が続いたら打ち切る（それ以上遡っても新提出は出ない）。
    """
    known = set(int(s) for s in st["subs"])
    probed = set(st["probed"])
    miss = 0

    n = 0
    while n < probe:
        if SEED_SUB not in probed:
            sid = SEED_SUB
        else:
            cand = [s for s in st["opponents"] if s not in probed]
            if not cand:
                break
            sid = min(cand)   # 長寿提出＝履歴窓が最大
        d = call(sid)
        probed.add(sid)
        n += 1
        sub2team = {int(s["id"]): s.get("teamId") for s in d.get("submissions") or []}
        new = [s for s, t in sub2team.items() if t == TEAM_ID and s not in known]
        for s in new:
            known.add(s)
            st["subs"].setdefault(str(s), {"episodes": None, "hydrapple": None})
            print(f"  [discover] palsystem 提出を発見: {s}", flush=True)
        miss = 0 if new else miss + 1
        opp = [s for s, t in sub2team.items() if t != TEAM_ID and s not in probed]
        st["opponents"] = sorted(set(st["opponents"]) | set(opp))
        st["probed"] = sorted(probed)
        save_state(st)
        print(f"  [discover] probe {n}/{probe} sub={sid} "
              f"palsystem提出={len(known)} 連続miss={miss} 候補={len(st['opponents'])}",
              flush=True)
        if miss >= 3 and SEED_SUB in probed:
            print("  [discover] 連続3回 miss のため打ち切り", flush=True)
            break
        time.sleep(API_SLEEP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=25, help="逆引きで叩く相手提出の数")
    ap.add_argument("--no-discover", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="リプレイDLの並列数")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    st = load_state()
    st["subs"].setdefault(str(SEED_SUB), {"episodes": None, "hydrapple": None})

    if not args.no_discover:
        print(f"== A. 提出ID発見（既知 {len(st['subs'])} 件から開始）")
        discover(st, args.probe)

    # --- B/C: 各提出のエピソード列挙 → デッキ判定 → 全回収 ---
    print(f"== B. デッキ判定＋エピソード列挙（提出 {len(st['subs'])} 件）")
    rows: list[tuple[int, int, int]] = []
    summary: dict[int, dict] = {}
    to_fetch: list[int] = []

    for sid_s in sorted(st["subs"], key=int):
        sid = int(sid_s)
        # 別デッキと判定済みの提出はエピソード列挙も不要（1コール3分級なので効く）
        if st["subs"][sid_s].get("hydrapple") is False:
            print(f"  sub {sid}: skip [別デッキ・判定済み]", flush=True)
            continue
        d = call(sid)
        eps = d.get("episodes") or []
        w = l = 0
        my_eps: list[tuple[int, int]] = []
        # この提出と同時期に稼働していた相手＝次回の逆引き候補として蓄積
        st["opponents"] = sorted(set(st["opponents"]) | {
            int(s["id"]) for s in d.get("submissions") or []
            if s.get("teamId") != TEAM_ID})
        for e in eps:
            for i, a in enumerate(e.get("agents") or []):
                sub = a.get("submissionId")
                if sub is not None:
                    rows.append((e["id"], i, sub))
                if sub == sid:
                    my_eps.append((e["id"], i))
                    rw = a.get("reward")
                    if rw is not None and rw > 0:
                        w += 1
                    elif rw is not None and rw < 0:
                        l += 1
        hyd = st["subs"][sid_s].get("hydrapple")
        if hyd is None and my_eps:
            # 取得失敗(None)は未判定のまま残す。別エピソードで最大3回まで試す。
            for eid, idx in my_eps[:3]:
                deck = head_deck(eid, idx)
                if deck:
                    hyd = HYDRAPPLE_EX in deck
                    st["subs"][sid_s]["hydrapple"] = hyd
                    st["subs"][sid_s]["deck"] = deck
                    break
                time.sleep(5)
        st["subs"][sid_s]["episodes"] = len(my_eps)
        st["subs"][sid_s]["wins"] = w
        st["subs"][sid_s]["losses"] = l
        summary[sid] = {"episodes": len(my_eps), "wins": w, "losses": l, "hydrapple": hyd}
        mark = "カミツオロチ" if hyd else ("判定不能(再実行で再試行)" if hyd is None else "別デッキ")
        print(f"  sub {sid}: {len(my_eps)}試合 {w}W{l}L [{mark}]", flush=True)
        if hyd:
            to_fetch += [eid for eid, _ in my_eps if not (RAW / f"{eid}.json").exists()]
        save_state(st)
        time.sleep(API_SLEEP)

    to_fetch = sorted(set(to_fetch))
    print(f"== C. 新規DL対象 {len(to_fetch)} 件")

    def fetch(eid: int) -> bool:
        """kaggleusercontent も 429 を返すので指数バックオフ付きで粘る。"""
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
            tmp = (RAW / f"{eid}.json").with_suffix(".tmp")
            tmp.write_text(r.text)
            tmp.rename(RAW / f"{eid}.json")
            return True
        return False

    dl = fail = 0
    if to_fetch:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, ok in enumerate(ex.map(fetch, to_fetch), 1):
                dl += ok
                fail += not ok
                if i % 25 == 0:
                    print(f"  DL {i}/{len(to_fetch)} 成功{dl} 失敗{fail}", flush=True)

    # --- D: 台帳 ---
    out_csv = BASE / "meta" / "episode_agents_palsystem.csv"
    prev: set[tuple[int, int, int]] = set()
    if out_csv.exists():
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                prev.add((int(r["EpisodeId"]), int(r["Index"]), int(r["SubmissionId"])))
    allrows = sorted(prev | set(rows))
    with open(out_csv, "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["EpisodeId", "Index", "SubmissionId"])
        wtr.writerows(allrows)

    hyd_subs = [int(s) for s, v in st["subs"].items() if v.get("hydrapple")]
    top = {"top100_hydrapple_palsystem": [
        {"submission": sid, "team": TEAM,
         "episodes": summary.get(sid, {}).get("episodes", st["subs"][str(sid)]["episodes"]),
         "win_rate": round(summary.get(sid, {}).get("wins", 0)
                           / max(1, summary.get(sid, {}).get("wins", 0)
                                 + summary.get(sid, {}).get("losses", 0)), 4)}
        for sid in sorted(hyd_subs)]}
    (BASE / "top100_hydrapple_palsystem.json").write_text(
        json.dumps(top, ensure_ascii=False, indent=1))

    total = sum(summary.get(s, {}).get("episodes", 0) for s in hyd_subs)
    on_disk = sum(1 for eid, _, sub in allrows if sub in hyd_subs and (RAW / f"{eid}.json").exists())
    print(f"== 完了: DL {dl} / 失敗 {fail}")
    print(f"  カミツオロチ提出 {len(hyd_subs)}件 / 合計 {total}試合 / ローカル保有 {on_disk}件")
    print(f"  対応表: {out_csv}")
    print(f"  教師ファイル: {BASE / 'top100_hydrapple_palsystem.json'}")


if __name__ == "__main__":
    main()
