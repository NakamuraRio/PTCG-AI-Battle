"""REV:12 追加分析: min/max 区間の意思決定較正。

**新規対局なし**（既存 900試合データセットを1パス読み直すだけ）・
オラクル本体（lethal_oracle.py）は不改変。

出す数字（orders/C1.md REV:12）:
 1. 床の信頼性 P(実現打点 ≥ min) — violation は全件機構分類
 2. 天井の信頼性 P(実現打点 ≤ max)
 3. KO判定の3帯較正（確実 HP≤min / リスク min<HP≤max / 圏外 HP>max）と
    リスク帯の較正曲線（相対位置 r=(HP−min)/(max−min) のビン別実KO率・単調性）← 主眼
 4. 区間幅の分布（ターン帯別）＝判定が情報を持つか
 5. 攻撃直前版（damage_now・精度100%）との比較

親の補足（REV:12 承認時）: ターン中に対象が入れ替わって累積が止まった件は
**「対象消失」として別掲**する（実KO率の低さが「打点不足」か「対象がいなくなった」かを
読み分けるため）。
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"

T_TURN_START, T_TURN_END, T_HP_CHANGE, T_ATTACK = 2, 3, 16, 15
RISK_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def _rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": _wilson(k, n)}


def turn_band(t: int) -> str:
    return "T1-3" if t <= 3 else ("T4-8" if t <= 8 else "T9+")


def dump_rows(n_games: int, log=print) -> list[dict]:
    """ターン単位の生行をダンプする（既存データの読み直しのみ）。"""
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import lethal_oracle as LO
    from run_lethal_oracle_eval import (first_main_decision, realized_turn_damage,
                                        turn_index)
    from run_lethal_oracle_gate import _ev, chosen_attack_id, realized_hits

    files = battery.game_files(DATA)[:n_games]
    rows: list[dict] = []
    atk_rows: list[dict] = []
    for gi, f in enumerate(files):
        rec = battery.load_game(f)
        side = rec["meta"]["side"]
        tl = rec["timeline"]
        tracker = LO.SelfShieldTracker(side)
        fed = 0
        for tno, lo, hi in turn_index(rec):
            while fed < min(lo, len(tl)):
                tracker.feed(_ev(tl[fed], side))
                fed += 1
            dec = first_main_decision(rec, lo, hi)
            if dec is None:
                continue
            cur = dec["obs"].get("current") or {}
            if not cur or not (cur.get("players") or []):
                continue
            me = int(cur["yourIndex"])
            ps, op = cur["players"][me], cur["players"][1 - me]
            arr = ps.get("active") or []
            if not (arr and arr[0]):
                continue
            oa = (op.get("active") or [None])[0]
            if not oa:
                continue
            td = LO.damage_turn(dec["obs"])
            actual = realized_turn_damage(rec, lo, hi)

            # ターン開始時アクティブへの累積ダメージと「対象消失」判定
            serial = int(oa.get("serial", -1))
            hp0 = int(oa.get("hp") or 0)
            cum = 0
            koed = False
            target_left = False      # 自ターン中に対象が場から居なくなった
            for p in range(lo, min(hi + 1, len(tl))):
                ev = _ev(tl[p], side)
                if ev is None:
                    continue
                t = int(ev.get("type", -1))
                if t == T_HP_CHANGE and int(ev.get("serial", -2)) == serial:
                    v = int(ev.get("value", 0) or 0)
                    if v < 0:
                        cum += -v
                        if cum >= hp0:
                            koed = True
            if not koed:
                # 対象が自分の攻撃前に場から消えた/入れ替わったか（最終盤面で確認）
                last = None
                for d2 in rec["decisions"]:
                    if lo <= d2["pos"] <= hi:
                        last = d2
                if last is not None:
                    c2 = last["obs"].get("current") or {}
                    if c2.get("players"):
                        op2 = c2["players"][1 - int(c2["yourIndex"])]
                        still = any(int((p or {}).get("serial", -1)) == serial
                                    for p in ((op2.get("active") or [])
                                              + (op2.get("bench") or [])) if p)
                        active_now = (op2.get("active") or [None])[0]
                        if still and active_now is not None \
                                and int(active_now.get("serial", -1)) != serial:
                            target_left = True     # ベンチへ下げられた（＝対象消失）
            shield_txt = LO._defensive_shield(oa, int(arr[0].get("id", 0)), hp0)
            rows.append({
                "coin_guard": int(bool(shield_txt and "coin_guard" in shield_txt)),
                "shield": shield_txt or "",
                "game": rec["meta"]["game_key"], "opponent": rec["meta"]["opponent"],
                "turn": tno, "band": turn_band(tno),
                "min": td["min"], "point": td["point"], "max": td["max"],
                "actual": actual, "opp_hp": hp0, "opp_id": int(oa.get("id", 0)),
                "koed": int(koed), "target_left": int(target_left),
                "attacked": int(any(chosen_attack_id(d2) is not None
                                    for d2 in rec["decisions"]
                                    if lo <= d2["pos"] <= hi)),
            })

            # --- 項目5: 攻撃直前版 ---
            for d2 in rec["decisions"]:
                if not (lo <= d2["pos"] <= hi):
                    continue
                aid = chosen_attack_id(d2)
                if aid is None:
                    continue
                c3 = d2["obs"].get("current") or {}
                if not c3.get("players"):
                    continue
                me3 = int(c3["yourIndex"])
                op3 = c3["players"][1 - me3]
                da = (op3.get("active") or [None])[0]
                if not da:
                    continue
                sh = tracker.reduction_for(int(da.get("serial", -1)))
                pred = LO.damage_against(aid, d2["obs"], da, False, shield=sh)
                hits = realized_hits(rec, d2)
                got = max((v for s, v in hits
                           if s == int(da.get("serial", -1))), default=0)
                atk_rows.append({
                    "band": turn_band(d2["turn"]),
                    "pred": pred, "hp": int(da.get("hp") or 0),
                    "pred_ko": int(pred >= int(da.get("hp") or 0)),
                    "actual_ko": int(got >= int(da.get("hp") or 0)),
                })
        if (gi + 1) % 300 == 0:
            log(f"  {gi+1}/{len(files)} 試合  行数={len(rows)}")
    return rows, atk_rows


def analyze(rows: list[dict], atk_rows: list[dict]) -> dict:
    out: dict = {"n_turns": len(rows)}

    # --- 1/2: 床と天井 ---
    scored = [r for r in rows if r["actual"] > 0]
    floor_ok = sum(1 for r in scored if r["actual"] >= r["min"])
    ceil_ok = sum(1 for r in scored if r["actual"] <= r["max"])
    out["floor"] = {"overall": _rate(floor_ok, len(scored)),
                    "by_band": {b: _rate(
                        sum(1 for r in scored if r["band"] == b
                            and r["actual"] >= r["min"]),
                        sum(1 for r in scored if r["band"] == b))
                        for b in ("T1-3", "T4-8", "T9+")}}
    out["ceiling"] = {"overall": _rate(ceil_ok, len(scored)),
                      "by_band": {b: _rate(
                          sum(1 for r in scored if r["band"] == b
                              and r["actual"] <= r["max"]),
                          sum(1 for r in scored if r["band"] == b))
                          for b in ("T1-3", "T4-8", "T9+")}}
    # 床 violation の機構分類
    viol = [r for r in scored if r["actual"] < r["min"]]
    vb = collections.Counter()
    for r in viol:
        gap = r["min"] - r["actual"]
        if r.get("coin_guard"):
            vb["相手のコイン護り（Splashing Dodge 等）で無効化"] += 1
        elif r["target_left"]:
            vb["対象消失（ベンチへ下げられ累積が止まった）"] += 1
        elif not r["attacked"]:
            vb["その番に攻撃しなかった（min は『撃てば出る』値）"] += 1
        elif gap % 30 == 0:
            vb["30の倍数ぶん不足（相手側の軽減/対象変更）"] += 1
        else:
            vb["未分類"] += 1
    out["floor_violations"] = {"n": len(viol), "mechanisms": dict(vb.most_common()),
                               "examples": viol[:8]}

    # --- 3: KO 3帯較正 ---
    def band_of(r) -> str:
        if r["opp_hp"] <= r["min"]:
            return "確実帯(HP<=min)"
        if r["opp_hp"] <= r["max"]:
            return "リスク帯(min<HP<=max)"
        return "圏外帯(HP>max)"

    bands = collections.defaultdict(list)
    for r in rows:
        bands[band_of(r)].append(r)
    out["ko_bands"] = {}
    for b, rs in bands.items():
        alive = [r for r in rs if not r["target_left"] and not r.get("coin_guard")]
        out["ko_bands"][b] = {
            "all": _rate(sum(r["koed"] for r in rs), len(rs)),
            "target_left": _rate(sum(r["target_left"] for r in rs), len(rs)),
            "coin_guard": _rate(sum(r.get("coin_guard", 0) for r in rs), len(rs)),
            "clean": _rate(sum(r["koed"] for r in alive), len(alive)),
            "attacked_rate": _rate(sum(r["attacked"] for r in rs), len(rs)),
        }

    # --- 3b: リスク帯の較正曲線 ---
    risk = bands.get("リスク帯(min<HP<=max)", [])
    curve = []
    for i in range(len(RISK_BINS) - 1):
        loB, hiB = RISK_BINS[i], RISK_BINS[i + 1]
        sel = [r for r in risk
               if r["max"] > r["min"]
               and loB <= (r["opp_hp"] - r["min"]) / (r["max"] - r["min"]) <= hiB
               and (i == 0 or (r["opp_hp"] - r["min"]) / (r["max"] - r["min"]) > loB)]
        alive = [r for r in sel if not r["target_left"] and not r.get("coin_guard")]
        curve.append({
            "bin": f"{loB:.1f}-{hiB:.1f}",
            "ko_rate": _rate(sum(r["koed"] for r in sel), len(sel)),
            "ko_rate_excl_target_left": _rate(
                sum(r["koed"] for r in alive), len(alive)),
            "target_left_rate": _rate(sum(r["target_left"] for r in sel), len(sel)),
            "coin_guard_rate": _rate(sum(r.get("coin_guard", 0) for r in sel), len(sel)),
        })
    rates = [c["ko_rate_excl_target_left"]["rate"] for c in curve
             if c["ko_rate_excl_target_left"]["rate"] is not None]
    out["risk_calibration_curve"] = {
        "bins": curve,
        "monotone_decreasing": all(rates[i] >= rates[i + 1]
                                   for i in range(len(rates) - 1)),
        "rates": rates,
    }

    # --- 4: 区間幅 ---
    import numpy as np
    out["interval_width"] = {}
    for b in ("T1-3", "T4-8", "T9+", "ALL"):
        rs = rows if b == "ALL" else [r for r in rows if r["band"] == b]
        if not rs:
            continue
        w = np.array([r["max"] - r["min"] for r in rs], dtype=float)
        mn = np.array([r["min"] for r in rs], dtype=float)
        out["interval_width"][b] = {
            "n": len(rs),
            "median_width": float(np.median(w)),
            "p25": float(np.percentile(w, 25)), "p75": float(np.percentile(w, 75)),
            "frac_zero_width": round(float((w == 0).mean()), 4),
            "frac_min_zero": round(float((mn == 0).mean()), 4),
            "median_min": float(np.median(mn)),
            "median_max": float(np.median([r["max"] for r in rs])),
        }

    # --- 5: 攻撃直前版 ---
    if atk_rows:
        n = len(atk_rows)
        agree = sum(1 for r in atk_rows if r["pred_ko"] == r["actual_ko"])
        out["attack_time"] = {
            "n": n,
            "ko_prediction_accuracy": _rate(agree, n),
            "pred_ko_precision": _rate(
                sum(1 for r in atk_rows if r["pred_ko"] and r["actual_ko"]),
                sum(1 for r in atk_rows if r["pred_ko"])),
            "pred_ko_recall": _rate(
                sum(1 for r in atk_rows if r["pred_ko"] and r["actual_ko"]),
                sum(1 for r in atk_rows if r["actual_ko"])),
        }
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    print(f"区間較正: {n}試合を再集計（新規対局なし）", flush=True)
    rows, atk_rows = dump_rows(n)
    print(f"ターン行 {len(rows)} / 攻撃行 {len(atk_rows)}", flush=True)
    res = analyze(rows, atk_rows)
    (OUT / "lethal_interval_calibration.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=str))
    (OUT / "lethal_interval_rows.json").write_text(
        json.dumps(rows[:2000], ensure_ascii=False, default=str))
    print(f"床 P(実現>=min) = {res['floor']['overall']['rate']} "
          f"{res['floor']['overall']['ci95']}")
    print(f"天井 P(実現<=max) = {res['ceiling']['overall']['rate']} "
          f"{res['ceiling']['overall']['ci95']}")
    for b, v in res["ko_bands"].items():
        print(f"  {b}: 実KO {v['all']['rate']} (清浄 {v['clean']['rate']}) "
              f"n={v['all']['n']} 対象消失={v['target_left']['rate']} コイン護り={v['coin_guard']['rate']}")
    print("リスク帯 較正曲線:",
          [(c["bin"], c["ko_rate_excl_target_left"]["rate"]) for c in
           res["risk_calibration_curve"]["bins"]],
          "単調減少:", res["risk_calibration_curve"]["monotone_decreasing"])
    print("保存: results/board_reading/lethal_interval_calibration.json")


if __name__ == "__main__":
    main()
