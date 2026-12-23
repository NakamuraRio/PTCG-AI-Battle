"""フェーズ7 段1: **「確実に落ちる」5,222ターンの場面分解センサス**。

why（ユーザー指摘・2026-08-12）
------------------------------
逃げオーバーライド(②-a)は 8,100ペアで **−1.74pt** と有害だった。しかし
伸び代センサスを読み直すと、束縛が「確実に落ちる」と言ったターンは **5,222**
あり、そのうち**逃げれば助かる場面は 701（13.4%）しかない**。
残る 4,521（86.6%）＝「逃げても助からない」場面では、現行ルールは何もしない。

ユーザーが挙げた実戦的な手筋は、すべてこの 4,521 の側にある:

  1. **身代わり**   … 安い駒を能動的に落として高価な駒を守る（「落ちる＝悪」の逆）
  2. **KO圏内に入れる** … 低打点で削り、次ターンに確定KOを作る（＝攻撃の選択）
  3. **エネ運搬役の保護** … オーガポンのような資源の器を失わない（役割の概念）

したがって決定の単位が違っていた:

    現行 … 「このポケモンは今ターン落ちるか？」   = 1ターンの事実
    本来 … 「ターン終了時に誰を前に置き、何を差し出すか」= 複数ターンの交換

本スクリプトは**試合を回さない**（記録済みバッテリーの再走査のみ）。
5,222ターンを「何が懸かっているか」で分解し、段2（ロールアウト正解付け）で
どの型を対象にするかを決める材料を作る。

**閾値は一切置かない。** 分布を出すだけ（閾値を先に置いて失敗したのが ②-a）。

出力: results/board_reading/escape_scene_census.{json,md}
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
OPT_RETREAT, OPT_ATTACK, OPT_END_TURN = 12, 13, 14


def _teacher_action(decs: list) -> str:
    """そのターンに教師が最終的に何をしたか（にげる > 攻撃 > 終了 の優先で1つ）。"""
    kinds = set()
    for dec in decs:
        opts = (dec["obs"].get("select") or {}).get("option") or []
        for i in (dec.get("chosen") or []):
            if i < len(opts):
                t = int(opts[i].get("type", -1))
                if t in (OPT_RETREAT, OPT_ATTACK, OPT_END_TURN):
                    kinds.add(t)
    if OPT_RETREAT in kinds:
        return "retreat"
    if OPT_ATTACK in kinds:
        return "attack"
    if OPT_END_TURN in kinds:
        return "end"
    return "other"


def run_shard(files: list[str]) -> list[dict]:
    from ptcg_rl.board_reading import battery, attack_table as AT
    from ptcg_rl.board_reading import tier2_lethal as T2, lethal_oracle as LO

    rows: list[dict] = []
    for f in files:
        rec = battery.load_game(f)
        meta = rec["meta"]
        side = meta["side"]
        lost = meta["winner"] != side
        by_turn: dict[int, list] = collections.defaultdict(list)
        for dec in rec["decisions"]:
            by_turn[int(dec["turn"])].append(dec)

        for turn, decs in sorted(by_turn.items()):
            row = None
            # 逃げの可否は**ターン内のどの決定でも**成立しうる（装着・特性で状況が動く）。
            # 盤面のスナップショットは「最初に落ちると判定された決定」で取り、
            # escapable だけはターン内の全決定を走査して OR を取る（伸び代センサスと同義に揃える）。
            escapable_any, unknown_any = False, False
            for dec in decs:
                if dec["context"] != 0:
                    continue
                obs = dec["obs"]
                cur = obs.get("current") or {}
                if not cur.get("players"):
                    continue
                try:
                    b0 = AT.threat_bound(obs)
                except Exception:                      # noqa: BLE001
                    continue
                if not b0.get("ko_now"):
                    continue

                me0 = int(cur["yourIndex"])
                bench0 = [b for b in (cur["players"][me0].get("bench") or []) if b]
                ok0, _w0 = T2.can_retreat(obs)
                if ok0:
                    for bi in range(len(bench0)):
                        try:
                            bb = AT.threat_bound(T2.obs_with_my_active(obs, bi))
                        except Exception:              # noqa: BLE001
                            continue
                        if bb.get("has_unknown"):
                            unknown_any = True
                            continue
                        if not bb.get("ko_now"):
                            escapable_any = True
                            break
                if row is not None:
                    continue

                me = int(cur["yourIndex"])
                ps, po = cur["players"][me], cur["players"][1 - me]
                act = (ps.get("active") or [None])[0] or {}
                bench = [b for b in (ps.get("bench") or []) if b]

                # ---- 逃げれば助かるか（701 と 4,521 の切り分け）----
                can_ret, _why = T2.can_retreat(obs)
                safe_bench, unknown_seen = None, bool(b0.get("has_unknown"))
                if can_ret:
                    for bi in range(len(bench)):
                        try:
                            bb = AT.threat_bound(T2.obs_with_my_active(obs, bi))
                        except Exception:              # noqa: BLE001
                            continue
                        if bb.get("has_unknown"):
                            unknown_seen = True
                            continue
                        if not bb.get("ko_now"):
                            safe_bench = bi
                            break

                # ---- 自分の攻撃力（役割の判別に使う）----
                try:
                    dmg = LO.damage_now(obs).get("max_vs_active", 0)
                except Exception:                      # noqa: BLE001
                    dmg = None

                # ---- 身代わり候補（安い駒＝サイド1・エネ0）----
                cheap = sum(1 for b in bench
                            if LO.prize_value(int(b.get("id", 0))) == 1
                            and not (b.get("energies") or []))
                bench_energy = sum(len(b.get("energies") or []) for b in bench)

                hp = act.get("hp")
                mx = act.get("maxHp")
                threat = b0.get("max_now")
                row = {
                    "game": meta["game_key"], "opponent": meta["opponent"],
                    "turn": turn, "lost_game": lost,
                    # 落ちる駒
                    "act_id": int(act.get("id", 0)),
                    "act_serial": int(act.get("serial", -1)),
                    "prize": LO.prize_value(int(act.get("id", 0))),
                    "energy": len(act.get("energies") or []),
                    "hp": hp, "max_hp": mx,
                    "hp_frac": round(hp / mx, 3) if hp and mx else None,
                    "my_damage": dmg,
                    # 脅威
                    "threat": threat,
                    "overkill": round(threat / hp, 2) if hp and threat else None,
                    # 逃げの可否
                    "can_retreat": bool(can_ret),
                    "safe_bench": safe_bench,
                    "escapable": safe_bench is not None,
                    "unknown": unknown_seen,
                    # 盤面
                    "bench_n": len(bench), "cheap_bench": cheap,
                    "bench_energy": bench_energy,
                    "my_prize_left": len(ps.get("prize") or []),
                    "opp_prize_left": len(po.get("prize") or []),
                    "deck": ps.get("deckCount"),
                }
            if row is None:
                continue

            # ターン内 OR で取り直した版（伸び代センサスの opp_turns と同義）
            row["escapable"] = escapable_any
            row["unknown"] = row["unknown"] or unknown_any
            row["teacher"] = _teacher_action(decs)
            # ---- 実現（オラクルの言い分ではなく実際に落ちたか）----
            actually_ko = False
            for t2 in range(turn + 1, turn + 3):
                hit = False
                for d2 in by_turn.get(t2, []):
                    c2 = d2["obs"].get("current") or {}
                    if not c2.get("players"):
                        continue
                    m2 = int(c2["yourIndex"])
                    alive = {int(p.get("serial", -1)) for z in ("active", "bench")
                             for p in (c2["players"][m2].get(z) or []) if p}
                    if row["act_serial"] not in alive:
                        actually_ko = True
                    hit = True
                    break
                if hit and actually_ko:
                    break
            row["actually_ko"] = actually_ko
            rows.append(row)
    return rows


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:6.1%}" if n else f"{k}/0"


def main() -> None:
    from ptcg_rl.board_reading import battery
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    files = [str(p) for p in battery.game_files(
        str(OUT / "battery_dataset"))][:n_games]
    print(f"場面分解センサス: {len(files)}試合 / {workers}ワーカ", flush=True)
    t0 = time.time()
    shards = [files[i::workers] for i in range(workers)]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(run_shard, shards):
            rows.extend(part)
    rows.sort(key=lambda r: (r["game"], r["turn"]))

    payload = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "games": len(files), "scenes": len(rows),
               "elapsed_sec": round(time.time() - t0, 1), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "escape_scene_census.json").write_text(
        json.dumps(payload, ensure_ascii=False))
    print(f"\n{len(rows)} 場面 / {time.time() - t0:.0f}秒 "
          f"→ results/board_reading/escape_scene_census.json")


if __name__ == "__main__":
    main()
