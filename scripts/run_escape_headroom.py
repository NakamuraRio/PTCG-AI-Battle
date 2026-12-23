"""フェーズ7 T25 前段: 逃げの**伸び代センサス**（orders REV:24 §4・D31 の申し送り）。

C5 の層3が「決定単位22.4%を伸び代と読んで学習を回したが、ターン単位では教師が
既に98.6%取り切っていた」という失敗をしたため、**A/B を回す前に伸び代をターン単位で
測る**ことが必須条件になった。C1 側でも同じ罠を一度踏んでいる
（f4r の見逃し率が決定単位で 97.6%、ターン単位に直したら 0.0%）。

数え方（**ターン単位**。同一ターンに MAIN が何度出ても1件）:

    逃げ機会のあるターン ⇔ そのターンのどこかの MAIN 決定で
        (a) 束縛で「今のバトル場は確実に落ちる」  … threat_bound(obs).ko_now
        (b) ベンチのどれかへ交代すれば確実には落ちない
            … threat_bound(obs_with_my_active(obs, i)).ko_now が False
        (c) 保守化ゲートを通る … (a)(b) の評価に has_unknown が混じらない
        (d) 損失が閾値以上 … 失うサイド価値・積んだエネ（閾値は事前登録で決める。
            ここでは**閾値なし**の上限値と、代表的な閾値での件数を両方出す）

    「教師が取った」⇔ そのターンに教師が実際に にげる(type=12) を選んだ

保守化ゲートの発火率（REV:24 条件2）も同時に出す:
    has_unknown で逃げ判定を見送った回数 / 逃げ候補場面の総数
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
OPT_RETREAT = 12


def _wilson(k: int, n: int) -> dict:
    if n <= 0:
        return {"k": k, "n": n, "rate": None, "ci95": [None, None]}
    from math import sqrt
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": round(p, 4),
            "ci95": [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]}


def run_shard(files: list[str]) -> dict:
    from ptcg_rl.board_reading import battery, attack_table as AT
    from ptcg_rl.board_reading import tier2_lethal as T2, lethal_oracle as LO

    agg = {"games": 0, "turns": 0,
           "cand_turns": 0,          # (a) 確実に落ちるターン
           "gate_skipped": 0,        # (c) 保守化ゲートで見送った
           "opp_turns": 0,           # (a)(b)(c) を満たす＝逃げ機会
           "taken": 0, "missed": 0, "missed_in_lost": 0,
           "realized_ko": 0, "not_ko": 0, "killed_threat": 0,
           "missed_and_ko": 0, "missed_and_ko_in_lost": 0,
           "real_by_loss": collections.Counter(),
           "by_loss": collections.Counter(),      # 損失閾値ごとの機会数
           "by_loss_missed": collections.Counter(),
           "examples": []}
    for f in files:
        rec = battery.load_game(f)
        side = rec["meta"]["side"]
        lost = rec["meta"]["winner"] != side
        agg["games"] += 1
        # ターンごとに決定をまとめる
        by_turn: dict[int, list] = collections.defaultdict(list)
        for dec in rec["decisions"]:
            by_turn[int(dec["turn"])].append(dec)
        for turn, decs in sorted(by_turn.items()):
            agg["turns"] += 1
            retreated = False
            opportunity = None
            gate_hit = False
            for dec in decs:
                opts = (dec["obs"].get("select") or {}).get("option") or []
                if any(i < len(opts) and int(opts[i].get("type", -1)) == OPT_RETREAT
                       for i in (dec.get("chosen") or [])):
                    retreated = True
                if dec["context"] != 0 or opportunity is not None:
                    continue
                obs = dec["obs"]
                cur = obs.get("current") or {}
                if not cur.get("players"):
                    continue
                ok, _why = T2.can_retreat(obs)
                if not ok:
                    continue
                try:
                    b0 = AT.threat_bound(obs)
                except Exception:      # noqa: BLE001
                    continue
                if not b0.get("ko_now"):
                    continue
                agg["cand_turns"] += 1
                if b0.get("has_unknown"):
                    gate_hit = True
                    continue
                me = int(cur["yourIndex"])
                ps = cur["players"][me]
                bench = [b for b in (ps.get("bench") or []) if b]
                safe = None
                unknown_seen = False
                for bi in range(len(bench)):
                    nxt = T2.obs_with_my_active(obs, bi)
                    try:
                        bb = AT.threat_bound(nxt)
                    except Exception:      # noqa: BLE001
                        continue
                    if bb.get("has_unknown"):
                        unknown_seen = True
                        continue
                    if not bb.get("ko_now"):
                        safe = bi
                        break
                if safe is None:
                    if unknown_seen:
                        gate_hit = True
                    continue
                act = (ps.get("active") or [None])[0]
                loss_prize = LO.prize_value(int((act or {}).get("id", 0)))
                loss_energy = len((act or {}).get("energies") or [])
                opp_act = (cur["players"][1 - me].get("active") or [None])[0]
                opportunity = {"turn": turn, "bench": safe,
                               "serial": int((act or {}).get("serial", -1)),
                               "threat_serial": (int(opp_act.get("serial", -1))
                                                 if opp_act else None),
                               "loss_prize": loss_prize,
                               "loss_energy": loss_energy,
                               "threat": b0.get("max_now"),
                               "hp": b0.get("my_active_hp")}
            if gate_hit:
                agg["gate_skipped"] += 1
            if opportunity is None:
                continue
            # ---- **実現の確認**（f4r で学んだ過大計上対策）----
            # 「束縛で確実に落ちる」は相手の番が来る前提。教師がそのターンに
            # 脅威をKOしてしまえば逃げる必要は無い。オラクルの言い分ではなく
            # **実際にその子が落ちたか**で見逃しを数え直す。
            my_serial = opportunity.get("serial")
            actually_ko = False
            killed_threat = False
            for t2 in range(turn + 1, turn + 3):
                for d2 in by_turn.get(t2, []):
                    c2 = d2["obs"].get("current") or {}
                    if not c2.get("players"):
                        continue
                    m2 = int(c2["yourIndex"])
                    alive = {int(p.get("serial", -1)) for z in ("active", "bench")
                             for p in (c2["players"][m2].get(z) or []) if p}
                    if my_serial is not None and my_serial not in alive:
                        actually_ko = True
                    break
                if actually_ko:
                    break
            # 教師が脅威（相手アクティブ）をこのターンに落としたか
            if opportunity.get("threat_serial") is not None:
                for t2 in range(turn + 1, turn + 2):
                    for d2 in by_turn.get(t2, []):
                        c2 = d2["obs"].get("current") or {}
                        if not c2.get("players"):
                            continue
                        m2 = int(c2["yourIndex"])
                        oalive = {int(p.get("serial", -1))
                                  for z in ("active", "bench")
                                  for p in (c2["players"][1 - m2].get(z) or []) if p}
                        if opportunity["threat_serial"] not in oalive:
                            killed_threat = True
                        break
                    break
            agg["realized_ko" if actually_ko else "not_ko"] += 1
            if killed_threat:
                agg["killed_threat"] += 1
            agg["opp_turns"] += 1
            agg["taken" if retreated else "missed"] += 1
            # **真の伸び代**: 逃げなかった かつ 実際に落ちた（＝逃げれば救えた）
            if not retreated and actually_ko:
                agg["missed_and_ko"] += 1
                if lost:
                    agg["missed_and_ko_in_lost"] += 1
                for thr in (0, 2, 3, 4, 6):
                    if opportunity["loss_energy"] >= thr:
                        agg["real_by_loss"][thr] += 1
            if not retreated and lost:
                agg["missed_in_lost"] += 1
            # 損失閾値ごとの件数（事前登録で閾値を選ぶための材料）
            for thr in (0, 1, 2, 3, 4, 6):
                if opportunity["loss_energy"] >= thr:
                    agg["by_loss"][thr] += 1
                    if not retreated:
                        agg["by_loss_missed"][thr] += 1
            if not retreated and len(agg["examples"]) < 20:
                agg["examples"].append(
                    {"game": rec["meta"]["game_key"], **opportunity,
                     "lost_game": lost})
    return agg


def main() -> None:
    from ptcg_rl.board_reading import battery
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = [str(p) for p in battery.game_files(
        str(OUT / "battery_dataset"))][:n_games]
    print(f"逃げの伸び代センサス: {len(files)}試合 / {workers}ワーカ", flush=True)
    t0 = time.time()
    shards = [files[i::workers] for i in range(workers)]
    agg = {"games": 0, "turns": 0, "cand_turns": 0, "gate_skipped": 0,
           "opp_turns": 0, "taken": 0, "missed": 0, "missed_in_lost": 0,
           "realized_ko": 0, "not_ko": 0, "killed_threat": 0,
           "missed_and_ko": 0, "missed_and_ko_in_lost": 0,
           "real_by_loss": collections.Counter(),
           "by_loss": collections.Counter(),
           "by_loss_missed": collections.Counter(), "examples": []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_shard, shards):
            for k, v in r.items():
                if isinstance(v, int):
                    agg[k] += v
                elif isinstance(v, collections.Counter):
                    agg[k].update(v)
                else:
                    agg[k].extend(v)
    agg["missed_rate"] = _wilson(agg["missed"], agg["opp_turns"])
    agg["gate_rate"] = _wilson(agg["gate_skipped"],
                               max(agg["cand_turns"], 1))
    agg["real_by_loss"] = dict(agg["real_by_loss"])
    agg["by_loss"] = dict(agg["by_loss"])
    agg["by_loss_missed"] = dict(agg["by_loss_missed"])
    agg["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "escape_headroom.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))

    print(f"\n=== 逃げの伸び代（**ターン単位**・{agg['games']}試合 "
          f"{agg['turns']}ターン）===")
    print(f"  束縛で確実に落ちるターン: {agg['cand_turns']}")
    print(f"  **保守化ゲートで見送り**: {agg['gate_skipped']} "
          f"（発火率 {agg['gate_rate']['rate']} {agg['gate_rate']['ci95']}）")
    print(f"  逃げ機会（交代で助かる）: {agg['opp_turns']}")
    print(f"    教師が逃げた: {agg['taken']}")
    print(f"    **見逃し**: {agg['missed']} "
          f"（{agg['missed_rate']['rate']} {agg['missed_rate']['ci95']}）")
    print(f"    うち負け試合での見逃し: {agg['missed_in_lost']}")
    print(f"  === 実現の確認（オラクルの言い分ではなく実際に落ちたか）===")
    print(f"    実際にKOされた: {agg['realized_ko']} / "
          f"落ちなかった: {agg['not_ko']}")
    print(f"    教師が脅威を先にKOした: {agg['killed_threat']} "
          f"（＝逃げる必要が無かった場面）")
    print(f"  ★**真の伸び代**（逃げなかった かつ 実際に落ちた）: "
          f"{agg['missed_and_ko']} / {agg['turns']}ターン"
          f"（うち負け試合 {agg['missed_and_ko_in_lost']}）")
    print(f"    損失閾値ごとの真の伸び代: "
          + " / ".join(f"エネ≧{t}:{agg['real_by_loss'].get(t,0)}"
                       for t in sorted(agg['real_by_loss'])))
    print(f"  === 損失閾値（積んだエネ枚数）ごとの機会/見逃し ===")
    for thr in sorted(agg["by_loss"]):
        print(f"    エネ≧{thr}: 機会 {agg['by_loss'][thr]:4d} / "
              f"見逃し {agg['by_loss_missed'].get(thr, 0):4d}")
    print(f"\n  {agg['elapsed_sec']}s  保存: {OUT / 'escape_headroom.json'}")


if __name__ == "__main__":
    main()
