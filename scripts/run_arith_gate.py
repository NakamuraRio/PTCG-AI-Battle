"""フェーズ3【関門】の提出物を生成する（本測定ではない・CPUのみ）。

1. 定数の実測（draws/turn）
2. ラベル分布と欠測率（仕様どおりの A1「印刷打点のみ」版）
3. 実現照合（L-B=1 → 教師が攻撃 → 実KO/実勝利）＋打点リアリズム＋弱点感度
4. 目視サンプル10決定の対応表
5. 診断: 経験打点表（attackId→実現ダメージ中央値）を使った場合の分布
   ※ 仕様変更ではない。退化の原因を切り分けてユーザー裁定に供するための材料
"""
from __future__ import annotations

import collections
import json
import os
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"


def empirical_damage_table(recs, min_obs: int = 3) -> dict[int, int]:
    """attackId -> その技が実際に与えたダメージの中央値（診断用）。"""
    dmg = collections.defaultdict(list)
    for rec in recs:
        tl = rec["timeline"]
        for p, pair in enumerate(tl):
            ev = pair[0] if pair[0] is not None else pair[1]
            if ev is None or int(ev.get("type", -1)) != 15:
                continue
            aid = int(ev.get("attackId") or 0)
            if not aid:
                continue
            tot = 0
            for q in range(p + 1, min(p + 6, len(tl))):
                e2 = tl[q][0] if tl[q][0] is not None else tl[q][1]
                if e2 is None:
                    continue
                t2 = int(e2.get("type", -1))
                if t2 == 15:
                    break
                if t2 == 16:
                    v = int(e2.get("value", 0) or 0)
                    if v < 0:
                        tot += -v
            dmg[aid].append(tot)
    return {a: int(statistics.median(v)) for a, v in dmg.items()
            if len(v) >= min_obs}


def label_distribution(recs, dpt, AL) -> dict:
    cnt = {k: collections.Counter() for k in AL.LABEL_KEYS}
    for r in recs:
        for l in AL.compute_arithmetic_labels(r, dpt):
            for k in AL.LABEL_KEYS:
                cnt[k][l[k]] += 1
    tot = sum(cnt[AL.LABEL_KEYS[0]].values())
    out = {"n_decisions": tot, "labels": {}}
    for k in AL.LABEL_KEYS:
        c = cnt[k]
        miss = c.get(-1, 0)
        valid = max(1, tot - miss)
        dist = {str(i): round(c.get(i, 0) / valid, 4)
                for i in range(AL.N_CLASSES[k])}
        # 事前エントロピー（bit）
        import math
        h = -sum(p * math.log2(p) for p in dist.values() if p > 0)
        out["labels"][k] = {"missing": miss, "missing_rate": round(miss / tot, 4),
                            "n_valid": tot - miss, "dist": dist,
                            "prior_entropy_bits": round(h, 4),
                            "max_entropy_bits": round(
                                math.log2(AL.N_CLASSES[k]), 4)}
    return out


def main() -> None:
    from ptcg_rl.board_reading import arithmetic_labels as AL
    from ptcg_rl.board_reading import arithmetic_verify as AV
    from ptcg_rl.board_reading import battery
    from ptcg_rl.envs import sdk_adapter

    files = battery.game_files(DATA)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(files)
    print(f"読み込み: {n}/{len(files)} 試合", flush=True)
    recs = [battery.load_game(f) for f in files[:n]]

    report: dict = {"n_games": len(recs)}

    print("[1] 定数の実測", flush=True)
    report["draws_per_turn"] = AL.measure_draws_per_turn(recs)
    report["draws_per_turn"]["frozen_constant_used"] = AL.MEASURED_DRAWS_PER_TURN
    dpt = AL.MEASURED_DRAWS_PER_TURN

    print("[2] ラベル分布（仕様どおり: 印刷打点のみ）", flush=True)
    report["spec_distribution"] = label_distribution(recs, dpt, AL)

    print("[3] 実現照合", flush=True)
    report["lethal_verification"] = AV.verify_lethal(recs, dpt)
    report["damage_realism"] = AV.verify_damage_realism(recs)

    print("[4] 目視サンプル", flush=True)
    (OUT / "arithmetic_sample_table.md").write_text(
        AV.sample_table(recs, dpt, n=10))

    print("[5] 診断: 経験打点表版", flush=True)
    table = empirical_damage_table(recs)
    at = sdk_adapter.attack_table()
    report["empirical_damage_table"] = {
        "n_attacks": len(table),
        "top": [{"attack_id": a, "name": at[a].name if a in at else "?",
                 "printed": int(at[a].damage) if a in at else None,
                 "empirical_median": table[a]}
                for a in sorted(table, key=lambda x: -table[x])[:12]],
    }
    orig = AL.max_usable_damage

    def emp(card, apply_weakness_vs=None):
        if not card:
            return 0
        cards, attacks = AL._tables()
        cd = cards.get(int(card.get("id", 0)))
        if cd is None:
            return 0
        att = [int(e) for e in (card.get("energies") or [])]
        best = 0
        for aid in (cd.attacks or []):
            a = attacks.get(int(aid))
            if a is None:
                continue
            d = table.get(int(aid), int(a.damage))
            if d <= 0 or not AL.can_pay([int(e) for e in (a.energies or [])], att):
                continue
            best = max(best, d)
        return best

    AL.max_usable_damage = emp
    try:
        report["empirical_distribution"] = label_distribution(recs, dpt, AL)
        report["empirical_lethal_verification"] = AV.verify_lethal(recs, dpt)
    finally:
        AL.max_usable_damage = orig

    p = OUT / "arithmetic_gate.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"保存: {p}")


if __name__ == "__main__":
    main()
