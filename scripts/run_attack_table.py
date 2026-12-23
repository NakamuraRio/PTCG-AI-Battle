"""C6 T7（orders REV:4 / D22）: 技の使用率センサスと被覆曲線。

「相手の脅威を束縛する」ための三層テーブル（T8）の設計根拠を出す。
**1パスで2つ集める**（67GB を2回読むのは無駄なので）:

  (a) **使用率**: ATTACK イベント（LogType=15）の技ID別出現数 → 被覆曲線
      「上位N技で全攻撃イベントの何%か」。被覆95%になる N を実測で確定する。
  (b) **実現ダメージ**: その ATTACK の直後に相手側ポケモンへ入った HP_CHANGE の合計
      → T8 の尾部「経験上界」の材料（技ごとの最大・分位点・観測n）

データ源（指令の指定どおり2系統を分けて集計する）:
  - コーパス: `data/episodes/pokemon-tcg-ai-battle/_topband_stage`（上位帯の人間リプレイ）
    ＋ `_palsystem_stage`（LB7位）。`data/board_reading/pretrain/manifest.json` の
    `sources` がこの2つを指しているので、pretrain 全分割の生の出所と同一
  - 本番: `data/board_reading/prod_eval/`（自分の配備エピソード）

**分割の扱い**: 被覆曲線は「どの技を厳密式にするか」の設計判断に使うので、
`pretrain` の train/val/test 分割とは独立に**全件**で出す（設計に test を使わない、
という規律は T9 の検証側で守る＝厳密式の照合は分割を分けて報告する）。
"""
from __future__ import annotations

import collections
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
EP = _HERE / "data/episodes/pokemon-tcg-ai-battle"
SOURCES = {
    "topband": EP / "_topband_stage",
    "palsystem": EP / "_palsystem_stage",
}
PROD = _HERE / "data/board_reading/prod_eval"

T_ATTACK, T_HP_CHANGE, T_TURN_END, T_RESULT = 15, 16, 3, 23


def _fresh_events(steps: list, agent: int) -> list[dict]:
    """C3 の `fresh_obs_stream` 規則で1視点のイベント列を復元する。

    **重要（自分で踏んだ罠）**: `steps[i][agent].observation` は
    status==INACTIVE の間**直前のコピーが載る**ので、全ステップを素朴に連結すると
    同じイベントを何度も数える（実測: ある試合で ATTACK 24件のうち十数件が重複）。
    C3 は同じコーパス 16,888試合を変換する際にこの規則を確立している
    （最終ステップだけは「残りイベントを含む新鮮な観測」と「直前の完全コピー」の
    両方が実在するので、logs が同一なら除外する）。**自分で発明せず読み取り参照する。**
    """
    from importlib.machinery import SourceFileLoader
    global _C3
    try:
        _C3
    except NameError:
        _C3 = SourceFileLoader(
            "_c3_pretrain", str(_HERE / "scripts/build_reading_pretrain.py")
        ).load_module()
    out: list[dict] = []
    for _t, obs, _final in _C3.fresh_obs_stream(steps, agent):
        for ev in (obs.get("logs") or []):
            if isinstance(ev, dict):
                out.append(ev)
    return out


def _merged_events(steps: list) -> tuple[list[dict], int, int, int]:
    """**両視点を位置合わせして統合**したイベント列。

    片方の視点だけでは取りこぼす（各視点は「自分が観測を受け取った時点までの増分」しか
    持たないので、終盤に手番が来なかった側は末尾を欠く。実測で両視点の ATTACK 件数が
    一致したのは 13% だけだった）。C1 `rollout.TimelineRecorder` は同じ問題のために
    `pos[viewer]` で位置合わせして統合する器具なので、**それを読み取り参照で使う**。

    返り値: (統合イベント列, 穴の数, 視点0のATTACK数, 視点1のATTACK数)
    穴 = どちらの視点も埋めなかった位置。0 でなければ統合が不完全な合図。
    """
    from ptcg_rl.board_reading.rollout import TimelineRecorder
    rec = TimelineRecorder()
    stream: list[tuple[int, dict]] = []
    n_atk = [0, 0]
    for agent in (0, 1):
        evs = _fresh_events(steps, agent)
        n_atk[agent] = sum(1 for e in evs if int(e.get("type", -1)) == T_ATTACK)
        from importlib.machinery import SourceFileLoader   # noqa: F401
        for t, obs, _f in _C3.fresh_obs_stream(steps, agent):
            stream.append((t, obs))
    stream.sort(key=lambda x: x[0])
    for _t, obs in stream:
        rec.ingest(obs)
    out: list[dict] = []
    gaps = 0
    for pair in rec.timeline:
        ev = pair[0] if pair[0] is not None else pair[1]
        if ev is None:
            gaps += 1
            continue
        out.append(ev)
    return out, gaps, n_atk[0], n_atk[1]


def scan_episode(path: Path) -> dict:
    """1エピソードから (技ID -> 出現数) と (技ID -> 実現ダメージ列) を取る。

    抽出は C3 の `fresh_obs_stream` 規則（上記）。ATTACK は公開情報なので
    **両視点で同数になるはず**で、それを自己検査として毎試合突き合わせる
    （食い違ったら抽出が壊れている合図なので率を報告する）。
    """
    use = collections.Counter()
    dmg: dict[int, list[int]] = collections.defaultdict(list)
    main: dict[int, list[int]] = collections.defaultdict(list)
    bench: dict[int, list[int]] = collections.defaultdict(list)
    ntgt: dict[int, list[int]] = collections.defaultdict(list)
    n_steps = 0
    empty = {"use": use, "dmg": dmg, "main": main, "bench": bench,
             "ntgt": ntgt, "steps": 0, "failed": 1,
             "view_agree": 0, "view_checked": 0, "gaps": 0}
    try:
        d = json.loads(path.read_text())
    except Exception:                                   # noqa: BLE001
        return empty
    steps = d.get("steps") or []
    if len(steps) < 3 or not isinstance(steps[0], list) or len(steps[0]) < 2:
        return dict(empty, steps=len(steps))
    n_steps = len(steps)
    events, gaps, n0, n1 = _merged_events(steps)
    # 片視点だけでは取りこぼす（実測: 両視点の ATTACK 件数が一致するのは13%だけ）。
    # 統合後は max(n0,n1) 以上になっているはずで、そこを自己検査にする。
    view_agree = int(len(
        [e for e in events if int(e.get("type", -1)) == T_ATTACK]) >= max(n0, n1))
    # ATTACK ごとに「次の ATTACK / TURN_END / RESULT まで」の相手側 HP_CHANGE を集める。
    #
    # **本体成分とベンチ成分を分ける**（指令 REV:4「複合技は本体成分を先に」/ REV:5 追加要求3）。
    # 分離規則: **相手側で最初に HP が減ったポケモンを本体対象**とし、その serial への
    # 減少を本体、それ以外の serial への減少をベンチ成分とする。
    # 規則の妥当性はテキストが既知の複合技で検証する（`--verify-split` 参照）:
    #   937 Shadow Bullet  本体180 ＋「ベンチ1体に30」
    #   1487 Jetting Blow  本体120 ＋「ベンチ1体に50」
    #   154 Phantom Dive   本体200 ＋「ベンチにダメカン6個」= 60
    # ベンチは弱点・抵抗を適用しないので、ベンチ成分は印刷値どおりの定数になるはず。
    for i, ev in enumerate(events):
        if int(ev.get("type", -1)) != T_ATTACK:
            continue
        aid = int(ev.get("attackId") or 0)
        if aid <= 0:
            continue
        use[aid] += 1
        attacker = ev.get("playerIndex")
        main_serial = None
        main_v = 0
        bench_v = 0
        targets: set = set()
        for ev2 in events[i + 1:]:
            t2 = int(ev2.get("type", -1))
            if t2 in (T_ATTACK, T_TURN_END, T_RESULT):
                break
            if t2 != T_HP_CHANGE:
                continue
            v = int(ev2.get("value", 0) or 0)
            pi = ev2.get("playerIndex")
            if v >= 0 or pi is None or attacker is None or int(pi) == int(attacker):
                continue                      # 回復・自傷・自分側は数えない
            sr = ev2.get("serial")
            sr = int(sr) if sr is not None else -1
            targets.add(sr)
            if main_serial is None:
                main_serial = sr
            if sr == main_serial:
                main_v += -v
            else:
                bench_v += -v
        dmg[aid].append(main_v + bench_v)
        main[aid].append(main_v)
        bench[aid].append(bench_v)
        ntgt[aid].append(len(targets))
    return {"use": use, "dmg": dmg, "main": main, "bench": bench,
            "ntgt": ntgt, "steps": n_steps, "failed": 0,
            "view_agree": view_agree, "view_checked": 1, "gaps": gaps}


def scan_shard(paths: list[str]) -> dict:
    use = collections.Counter()
    acc = {k: collections.defaultdict(list) for k in ("dmg", "main", "bench", "ntgt")}
    n = failed = agree = checked = gaps = 0
    for p in paths:
        r = scan_episode(Path(p))
        use.update(r["use"])
        for key in acc:
            for k, v in (r.get(key) or {}).items():
                acc[key][k].extend(v)
        n += 1
        failed += r["failed"]
        agree += r.get("view_agree", 0)
        checked += r.get("view_checked", 0)
        gaps += r.get("gaps", 0)
    return {"use": dict(use),
            **{k: {kk: vv for kk, vv in acc[k].items()} for k in acc},
            "games": n, "failed": failed, "view_agree": agree,
            "view_checked": checked, "gaps": gaps}


def merge(parts: list[dict]) -> dict:
    use = collections.Counter()
    acc = {k: collections.defaultdict(list) for k in ("dmg", "main", "bench", "ntgt")}
    games = failed = agree = checked = gaps = 0
    for p in parts:
        use.update(p["use"])
        for key in acc:
            for k, v in (p.get(key) or {}).items():
                acc[key][int(k)].extend(v)
        games += p["games"]
        failed += p["failed"]
        agree += p.get("view_agree", 0)
        checked += p.get("view_checked", 0)
        gaps += p.get("gaps", 0)
    return {"use": use, "dmg": acc["dmg"], "main": acc["main"],
            "bench": acc["bench"], "ntgt": acc["ntgt"],
            "games": games, "failed": failed,
            "view_agree": agree, "view_checked": checked, "gaps": gaps}


def coverage_curve(use: collections.Counter) -> dict:
    """上位N技の累積被覆率。95% / 99% に必要な N を返す。"""
    tot = sum(use.values())
    ranked = use.most_common()
    cum = 0
    curve = []
    n95 = n99 = n999 = None
    for i, (aid, c) in enumerate(ranked, 1):
        cum += c
        frac = cum / tot if tot else 0.0
        if n95 is None and frac >= 0.95:
            n95 = i
        if n99 is None and frac >= 0.99:
            n99 = i
        if n999 is None and frac >= 0.999:
            n999 = i
        if i <= 60 or i % 25 == 0 or frac >= 0.999:
            curve.append({"n": i, "attack_id": aid, "count": c,
                          "cum_frac": round(frac, 6)})
    return {"n_events": tot, "n_distinct": len(ranked),
            "n_for_95pct": n95, "n_for_99pct": n99, "n_for_999pct": n999,
            "curve": curve}


def _stats(xs: list[int]) -> dict:
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    def q(f):
        return xs[min(len(xs) - 1, int(f * len(xs)))]
    import statistics as st
    return {"n": len(xs), "max": xs[-1], "p50": q(0.5), "p90": q(0.9),
            "p99": q(0.99), "mean": round(st.fmean(xs), 2),
            "zero_rate": round(sum(1 for x in xs if x == 0) / len(xs), 4)}


def damage_stats(m: dict, aid: int) -> dict:
    """技1本の実現ダメージ統計。**本体成分とベンチ成分を分けて返す**。

    `total` は従来の合計（後方互換）。`main` が層1の厳密式の照合対象で、
    `bench` は複合技の追加成分（弱点・抵抗を適用しないので定数になるはず）。
    """
    out = {"total": _stats(m["dmg"].get(aid) or []),
           "main": _stats(m["main"].get(aid) or []),
           "bench": _stats(m["bench"].get(aid) or []),
           "n_targets": _stats(m["ntgt"].get(aid) or [])}
    b = m["bench"].get(aid) or []
    out["is_composite"] = bool(b and sum(1 for x in b if x > 0) / len(b) > 0.5)
    # 後方互換（既存レポートが参照している平坦なキー）
    out.update({k: out["total"].get(k) for k in ("n", "max", "p50", "p90",
                                                 "p99", "zero_rate")})
    return out


def main() -> None:
    from ptcg_rl.envs import sdk_adapter
    cards, attacks = sdk_adapter.card_table(), sdk_adapter.attack_table()

    workers = int(os.environ.get("ATK_WORKERS", "8"))
    limit = int(os.environ.get("ATK_LIMIT", "0"))     # 0 = 全件
    report: dict = {"sources": {}, "workers": workers}
    t0 = time.time()
    merged_all: dict[str, dict] = {}

    targets: dict[str, list[str]] = {}
    for name, d in SOURCES.items():
        if not d.exists():
            report["sources"][name] = {"available": False, "path": str(d)}
            continue
        fs = sorted(str(p) for p in d.glob("*.json"))
        targets[name] = fs[:limit] if limit else fs
    # 本番エピソード（形式が違う可能性があるので別扱い・存在すれば拾う）
    if PROD.exists():
        fs = sorted(str(p) for p in PROD.rglob("*.json"))
        fs = [f for f in fs if "manifest" not in f and "quarantine" not in f
              and "collect" not in f]
        if fs:
            targets["prod"] = fs[:limit] if limit else fs

    for name, fs in targets.items():
        print(f"[{name}] {len(fs)} ファイルを {workers} ワーカで走査", flush=True)
        shards = [fs[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(scan_shard, shards))
        m = merge(parts)
        merged_all[name] = m
        cov = coverage_curve(m["use"])
        report["sources"][name] = {
            "available": True, "games": m["games"], "failed": m["failed"],
            "merge_selfcheck": {"ok": m["view_agree"],
                                "checked": m["view_checked"],
                                "rate": round(m["view_agree"]
                                              / max(1, m["view_checked"]), 4),
                                "timeline_gaps": m["gaps"]},
            "coverage": cov,
            "top60": [{
                "rank": i + 1, "attack_id": aid, "count": c,
                "name": attacks[aid].name if aid in attacks else "?",
                "printed": int(attacks[aid].damage) if aid in attacks else None,
                "cost": list(attacks[aid].energies or []) if aid in attacks else None,
                "realized": damage_stats(m, aid),
            } for i, (aid, c) in enumerate(m["use"].most_common(60))],
        }
        print(f"  技 {cov['n_distinct']} 種 / 攻撃 {cov['n_events']} 件 / "
              f"95%被覆 N={cov['n_for_95pct']} / 99% N={cov['n_for_99pct']}",
              flush=True)

    # コーパス（topband + palsystem）の合算＝T8 のテーブル母集団
    comb_use = collections.Counter()
    comb = {k: collections.defaultdict(list) for k in ("dmg", "main", "bench", "ntgt")}
    for name in ("topband", "palsystem"):
        m = merged_all.get(name)
        if not m:
            continue
        comb_use.update(m["use"])
        for key in comb:
            for k, v in (m.get(key) or {}).items():
                comb[key][k].extend(v)
    comb = {k: dict(v) for k, v in comb.items()}
    if comb_use:
        comb_dmg = comb["dmg"]
        comb2 = comb_use
        cov = coverage_curve(comb_use)
        report["corpus_combined"] = {
            "coverage": cov,
            "top": [{
                "rank": i + 1, "attack_id": aid, "count": c,
                "name": attacks[aid].name if aid in attacks else "?",
                "printed": int(attacks[aid].damage) if aid in attacks else None,
                "text": (attacks[aid].text or "")[:160] if aid in attacks else "",
                "realized": damage_stats(comb, aid),
            } for i, (aid, c) in enumerate(comb_use.most_common(
                max(cov["n_for_95pct"] or 0, 60)))],
        }
        # 尾部（95%被覆の外）の経験上界の材料
        tail = comb_use.most_common()[(cov["n_for_95pct"] or 0):]
        report["tail_summary"] = {
            "n_attacks": len(tail),
            "n_events": sum(c for _a, c in tail),
            "max_realized_overall": max(
                (damage_stats(comb, a)["total"].get("max", 0) for a, _c in tail),
                default=0),
            "examples": [{"attack_id": a, "count": c,
                          "realized": damage_stats(comb, a)}
                         for a, c in tail[:40]],
        }
        # --- 分離規則の検証（テキストが既知の複合技で確かめる）---
        KNOWN = {937: ("Shadow Bullet", 180, 30), 1487: ("Jetting Blow", 120, 50),
                 154: ("Phantom Dive", 200, 60), 183: ("Cruel Arrow", 0, None)}
        ver = []
        for aid, (nm, main_printed, bench_printed) in KNOWN.items():
            st = damage_stats(comb, aid)
            mn, bn = st["main"], st["bench"]
            row = {"attack_id": aid, "name": nm,
                   "printed_main": main_printed, "printed_bench": bench_printed,
                   "main": {k: mn.get(k) for k in ("n", "p50", "max", "zero_rate")},
                   "bench": {k: bn.get(k) for k in ("n", "p50", "max", "zero_rate")},
                   "is_composite": st["is_composite"]}
            if bench_printed is not None and bn.get("n"):
                bs = sorted(set(comb["bench"].get(aid) or []))
                row["bench_distinct_values"] = bs[:8]
                row["bench_matches_printed"] = (
                    bench_printed in bs and max(bs) <= bench_printed * 2)
            if main_printed:
                row["main_is_printed_or_double"] = mn.get("p50") in (
                    main_printed, main_printed * 2)
            ver.append(row)
        report["split_rule_verification"] = ver
    report["elapsed_sec"] = round(time.time() - t0, 1)
    p = OUT / "attack_table_census.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(f"\n所要 {report['elapsed_sec']}s / 保存: {p}")


if __name__ == "__main__":
    main()
