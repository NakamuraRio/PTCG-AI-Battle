"""フェーズ3【関門】用: 算術ラベルの「実現との突き合わせ」。

指令 REV:9 の関門2に対応する。ラベルは**仮定つきの算術**（A1: 印刷打点のみ・
A2: 弱点なし）なので、それが実戦でどれだけ当たるかを**実測して報告する**のが目的。
ラベル定義を実測に合わせて変えることはしない（仕様はユーザー確定）。

測る3つ:

1. **L-B=1 の実現率** — L-B=1 の決定で教師が実際に ATTACK を選んだ場合、
   相手アクティブが実際にきぜつしたか／その手番で試合が終わったか
2. **L-B=0 なのに勝ってしまった率**（見落とし側） — 教師が攻撃してKO＋試合終了した
   決定のうち、ラベルが 0 だったもの
3. **弱点適用版の感度**（A2の妥当性チェック・診断のみ）
"""
from __future__ import annotations

import math

from .arithmetic_labels import (INF_TURNS, max_usable_damage, prize_value,
                                _active_of, _tables)

_T_TURN_START, _T_TURN_END = 2, 3
_T_HP_CHANGE, _T_ATTACK, _T_RESULT = 16, 15, 23
OPT_ATTACK = 13


def _ev(pair: list, prefer: int):
    return pair[prefer] if pair[prefer] is not None else pair[1 - prefer]


def _teacher_attacked(dec: dict) -> bool:
    """その決定で教師が ATTACK 選択肢を選んだか。"""
    opts = ((dec["obs"].get("select") or {}).get("option") or [])
    for i in dec.get("chosen") or []:
        if 0 <= i < len(opts) and int(opts[i].get("type", -1)) == OPT_ATTACK:
            return True
    return False


def _ko_and_win_after(rec: dict, dec: dict, target_serial: int,
                      target_hp: int) -> tuple[bool, bool]:
    """決定位置から自分のターン終了までに target がきぜつしたか／試合が終わったか。"""
    side = rec["meta"]["side"]
    tl = rec["timeline"]
    hp = target_hp
    ko = False
    won = False
    for p in range(dec["pos"], len(tl)):
        ev = _ev(tl[p], prefer=side)
        if ev is None:
            continue
        t = int(ev.get("type", -1))
        if t == _T_TURN_END and int(ev.get("playerIndex", -1)) == side:
            break
        if t == _T_TURN_START and int(ev.get("playerIndex", -1)) != side:
            break
        if t == _T_HP_CHANGE and int(ev.get("serial", -2)) == target_serial:
            hp += int(ev.get("value", 0) or 0)
            if hp <= 0:
                ko = True
        if t == _T_RESULT:
            won = int(ev.get("result", -1)) == side
            break
    return ko, won


def verify_lethal(recs: list[dict], draws_per_turn: float) -> dict:
    """L-B の実現照合（関門2）。"""
    from .arithmetic_labels import labels_for_obs

    n_lb1 = n_lb1_attacked = n_lb1_ko = n_lb1_won = 0
    n_attack_win = n_attack_win_lb0 = 0
    # 弱点適用版との差分（診断）
    n_weak_diff = n_scored = 0
    examples: list[dict] = []

    for rec in recs:
        for dec in rec["decisions"]:
            obs = dec["obs"]
            cur = obs.get("current") or {}
            if not cur or not (cur.get("players") or []):
                continue
            me = int(cur.get("yourIndex", 0))
            my_act = _active_of(cur, me)
            op_act = _active_of(cur, 1 - me)
            if my_act is None or op_act is None:
                continue
            lab = labels_for_obs(obs, draws_per_turn)
            lb = lab["lb_lethal"]
            attacked = _teacher_attacked(dec)

            # 弱点適用版の L-B（診断のみ）
            n_scored += 1
            dmg_w = max_usable_damage(my_act, apply_weakness_vs=op_act)
            my_prizes = len(cur["players"][me].get("prize") or [])
            lb_w = int(dmg_w >= int(op_act["hp"])
                       and prize_value(op_act) >= my_prizes)
            if lb_w != lb:
                n_weak_diff += 1

            ko = won = False
            if attacked:
                ko, won = _ko_and_win_after(
                    rec, dec, int(op_act["serial"]), int(op_act["hp"]))
                if won:
                    n_attack_win += 1
                    if lb == 0:
                        n_attack_win_lb0 += 1
            if lb == 1:
                n_lb1 += 1
                if attacked:
                    n_lb1_attacked += 1
                    n_lb1_ko += int(ko)
                    n_lb1_won += int(won)
                    if len(examples) < 8:
                        examples.append({
                            "game": rec["meta"]["game_key"], "turn": dec["turn"],
                            "my_dmg": max_usable_damage(my_act),
                            "opp_hp": int(op_act["hp"]),
                            "my_prizes": my_prizes,
                            "prize_gain": prize_value(op_act),
                            "actual_ko": ko, "actual_win": won})
    return {
        "n_lb1": n_lb1,
        "n_lb1_teacher_attacked": n_lb1_attacked,
        "lb1_ko_rate": round(n_lb1_ko / n_lb1_attacked, 4) if n_lb1_attacked else None,
        "lb1_win_rate": round(n_lb1_won / n_lb1_attacked, 4) if n_lb1_attacked else None,
        "n_attack_win_total": n_attack_win,
        "n_attack_win_missed_by_label": n_attack_win_lb0,
        "label_miss_rate_on_actual_wins": (
            round(n_attack_win_lb0 / n_attack_win, 4) if n_attack_win else None),
        "n_scored": n_scored,
        "weakness_variant_disagree": n_weak_diff,
        "weakness_variant_disagree_rate": (
            round(n_weak_diff / n_scored, 4) if n_scored else None),
        "examples": examples,
    }


def verify_damage_realism(recs: list[dict]) -> dict:
    """A1（印刷打点のみ）の乖離を実測する。

    教師が ATTACK を選んだ決定で、ラベル側の想定打点（印刷値の最大）と、
    実際にその手番で相手アクティブへ入ったダメージを比べる。
    """
    rows = []
    for rec in recs:
        side = rec["meta"]["side"]
        tl = rec["timeline"]
        for dec in rec["decisions"]:
            if not _teacher_attacked(dec):
                continue
            cur = dec["obs"].get("current") or {}
            if not cur or not (cur.get("players") or []):
                continue
            me = int(cur.get("yourIndex", 0))
            my_act = _active_of(cur, me)
            op_act = _active_of(cur, 1 - me)
            if my_act is None or op_act is None:
                continue
            assumed = max_usable_damage(my_act)
            serial = int(op_act["serial"])
            dealt = 0
            for p in range(dec["pos"], len(tl)):
                ev = _ev(tl[p], prefer=side)
                if ev is None:
                    continue
                t = int(ev.get("type", -1))
                if t == _T_TURN_END and int(ev.get("playerIndex", -1)) == side:
                    break
                if t == _T_HP_CHANGE and int(ev.get("serial", -2)) == serial:
                    v = int(ev.get("value", 0) or 0)
                    if v < 0:
                        dealt += -v
            rows.append((assumed, dealt))
    if not rows:
        return {"n": 0}
    import numpy as np
    a = np.array([r[0] for r in rows], dtype=float)
    d = np.array([r[1] for r in rows], dtype=float)
    nz = d > 0
    return {
        "n": len(rows),
        "mean_assumed_damage": round(float(a.mean()), 2),
        "mean_actual_damage": round(float(d.mean()), 2),
        "median_ratio_actual_over_assumed": round(float(
            np.median(d[nz & (a > 0)] / a[nz & (a > 0)])), 3) if (nz & (a > 0)).any() else None,
        "frac_actual_gt_assumed": round(float((d > a).mean()), 4),
        "frac_exact_match": round(float((d == a).mean()), 4),
    }


def sample_table(recs: list[dict], draws_per_turn: float, n: int = 10) -> str:
    """目視用: 盤面 → 6ラベル の対応表（関門3）。"""
    from .arithmetic_labels import (DECK_CLOCK_CLASSES, PREP_CLASSES,
                                    RACE_CLASSES, TURN_CLASSES, labels_for_obs)
    cards, _ = _tables()
    lines = ["# 算術ラベル 目視サンプル（盤面 → L-A〜L-F）", "",
             "打点は**印刷値のみ**（A1）・弱点なし（A2）。`使用可能`＝装着エネで支払える技。", ""]
    taken = 0
    # 同じ試合・同じターンに固まると目視の意味が無いので、1試合1件・
    # ターン帯（T1-3 / T4-8 / T9+）が散るように選ぶ
    want_bands = [0, 1, 2] * ((n // 3) + 1)
    for gi, rec in enumerate(recs):
        if taken >= n:
            break
        band = want_bands[taken]
        picked = False
        for dec in rec["decisions"]:
            if picked or taken >= n:
                break
            if dec["context"] != 0 or dec["turn"] < 2:
                continue
            t = dec["turn"]
            b = 0 if t <= 3 else (1 if t <= 8 else 2)
            if b != band:
                continue
            picked = True
            obs = dec["obs"]
            cur = obs["current"]
            me = int(cur["yourIndex"])
            my_act = _active_of(cur, me)
            op_act = _active_of(cur, 1 - me)
            if my_act is None or op_act is None:
                continue
            lab = labels_for_obs(obs, draws_per_turn)
            mcd = cards.get(int(my_act["id"]))
            ocd = cards.get(int(op_act["id"]))
            P = cur["players"]
            taken += 1
            lines += [
                f"## {taken}. {rec['meta']['game_key']} T{dec['turn']}",
                "",
                f"- 自アクティブ: **{mcd.name}** HP {my_act['hp']}/{my_act.get('maxHp')} "
                f"エネ{my_act.get('energies')} → 使用可能最大打点 **{max_usable_damage(my_act)}**",
                f"- 相手アクティブ: **{ocd.name}** HP {op_act['hp']}/{op_act.get('maxHp')} "
                f"エネ{op_act.get('energies')} → 使用可能最大打点 **{max_usable_damage(op_act)}**"
                f"（サイド {prize_value(op_act)}枚）",
                f"- サイド 自{len(P[me].get('prize') or [])} / 相手"
                f"{len(P[1-me].get('prize') or [])} ・ 自山札 {P[me].get('deckCount')} ・"
                f" 自ベンチ {len([b for b in (P[me].get('bench') or []) if b])}体",
                "",
                f"| L-A 残存 | L-B リーサル | L-C KOまで | L-D レース | L-E ベンチ準備 | L-F 山札時計 |",
                "|---|---|---|---|---|---|",
                f"| {_fmt(lab['la_survive_turns'], TURN_CLASSES)} "
                f"| {lab['lb_lethal']} "
                f"| {_fmt(lab['lc_ko_turns'], TURN_CLASSES)} "
                f"| {_fmt(lab['ld_race_sign'], RACE_CLASSES)} (差{lab['ld_race_diff']}) "
                f"| {_fmt(lab['le_bench_prep'], PREP_CLASSES)} "
                f"| {_fmt(lab['lf_deck_clock'], DECK_CLOCK_CLASSES)}"
                f"（{lab['lf_deck_clock_turns']}T） |",
                "",
            ]
    return "\n".join(lines)


def _fmt(idx: int, classes) -> str:
    return "欠測" if idx < 0 else f"{classes[idx]}"
