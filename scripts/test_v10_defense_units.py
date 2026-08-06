#!/usr/bin/env python
"""v10 防御判定のカードID単位ユニット確認（案1報告§7のリスク緩和「回帰テスト化」）。

`_defense_eval` は agent() 内のクロージャなので直接は呼べない。ここでは
モジュール直下の純粋関数（`_scan_shield_attacks` / `_defense_rules` /
`_prevent_applies` / `_less_applies`）を、**9体プールに実在する防御札と
我々の全アタッカーの組み合わせ**について期待値と突き合わせる。

意図: 「prevent文の解釈ミスで自分の打点を過小評価する」副作用（案1報告§7-7b）を
コードで固定する。仕様が変わったらここが落ちる。

  .venv/bin/python scripts/test_v10_defense_units.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from ptcg_rl.envs import sdk_adapter  # noqa: E402

sdk_adapter.load_sdk()

AGENT = REPO / "decks/HydrappleV31/plan_probes/v10_candidate/rulebase_port"


def load_mod():
    old = os.getcwd()
    os.chdir(AGENT)
    try:
        spec = importlib.util.spec_from_file_location(
            "_v10_unit", AGENT / "rule_agent_hydrapple_v31.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        os.chdir(old)
    return m


def main() -> int:
    m = load_mod()
    ct = m.card_table
    fails: list[str] = []

    def check(name: str, got, want):
        if got != want:
            fails.append(f"{name}: got={got!r} want={want!r}")

    # --- 1. ワザ効果シールド表 -------------------------------------------------
    sh = m.SHIELD_ATTACKS
    check("shield_count_prevent", sum(1 for v in sh.values() if v[0] == "prevent"), 21)
    check("shield_count_less", sum(1 for v in sh.values() if v[0] == "less"), 17)
    # 9体プールに実在する4件（案1は 244/1266 の2件しか見ていなかった）
    check("Dunsparce65_atk75", sh.get(75), ("prevent", 0, True, sh[75][3]))
    check("HopPhantump878_atk1266_coin", sh[1266][2], True)
    check("MegaAbomasnow723_atk1047", (sh[1047][0], sh[1047][1], sh[1047][2]),
          ("less", 30, False))
    check("Archaludon840_atk1212_nocoin", (sh[1212][0], sh[1212][2]), ("prevent", False))
    # 「N以下のダメージのみ無効」の上限を拾えているか
    check("Metapod253_atk349_max60", sh[349][1], 60)
    check("Roggenrola599_atk860_max40", sh[860][1], 40)
    # ダメカン設置を止めるだけの文はシールドではない
    check("no_damage_counter_rule", 1264 in sh, False)

    # --- 2. カード側の防御テキスト（9体プールの実在札） ------------------------
    OUR = {"カミツオロチex": 150, "オーガポンex": 96, "メガニウム": 710,
           "カミッチュ": 93, "ベイリーフ": 709, "セレビィ": 655,
           "キチキギスex": 140}

    def prevent_hits(blocker_id: int, attacker_id: int, damage: int = 200,
                     target_is_bench: bool = False, src: str = "self",
                     target_id: int | None = None) -> bool:
        """blocker の無効化文が attacker のワザに適用されるか。"""
        tcd = ct.get(target_id if target_id is not None else blocker_id)
        for rule in m._defense_rules(blocker_id):
            if rule[0] != "prevent":
                continue
            if m._prevent_applies(rule[2], rule[1], damage, target_is_bench,
                                  ct.get(attacker_id), tcd, src):
                return True
        return False

    # イワパレス345: 「相手のexポケモンのワザのダメージを無効」
    #   → 我々のex（150/96/140）は通らない・非ex（710/93/709/655）は通る
    for nm, cid in OUR.items():
        want = bool(ct[cid].ex or ct[cid].megaEx)
        check(f"Crustle345_vs_{nm}", prevent_hits(345, cid), want)

    # いしずえのめんオーガポンex117: 「特性を持つポケモンのワザのダメージを無効」
    #   → 特性持ち（カミツオロチex/オーガポンex/メガニウム/キチキギスex）が塞がれ、
    #     カミッチュ/ベイリーフ/セレビィ（特性なし）だけが通る＝本番-84.9ptの正解経路
    for nm, cid in OUR.items():
        want = bool(ct[cid].skills)
        check(f"Cornerstone117_vs_{nm}", prevent_hits(117, cid), want)

    # シェイミ343: 「ルールボックスを持たない自分のベンチポケモンへのダメージを無効」
    #   → 対象がベンチの非exのときだけ成立（ally=他個体が持つ特性）
    check("Shaymin343_bench_nonex", prevent_hits(343, 150, target_is_bench=True,
                                                 src="ally", target_id=65), True)
    check("Shaymin343_bench_ex", prevent_hits(343, 150, target_is_bench=True,
                                              src="ally", target_id=723), False)
    check("Shaymin343_active", prevent_hits(343, 150, target_is_bench=False,
                                            src="ally", target_id=65), False)

    # フルメタルラボ1244: {M}ポケモンが30軽減（スタジアム＝両者に効く）
    less = [r for r in m._defense_rules(1244) if r[0] == "less"]
    check("FullMetalLab1244_less30", [(r[1]) for r in less], [30])
    #   対象が{M}（Archaludon840）なら適用・草(オーガポン96)には非適用
    check("FullMetalLab_vs_metal", m._less_applies(less[0][2], less[0][3],
                                                   ct[150], ct[840]), True)
    check("FullMetalLab_vs_grass", m._less_applies(less[0][2], less[0][3],
                                                   ct[150], ct[96]), False)

    # --- 3. LOOスイッチ --------------------------------------------------------
    check("A2_default_on", m._v10("A2"), True)
    check("A2C_default_on", m._v10("A2C"), True)
    check("A3_default_off_不採用", m._v10("A3"), False)
    check("two_step_default_off", m.PLAN_TWO_STEP, False)

    if fails:
        print("FAIL (%d):" % len(fails))
        for f in fails:
            print("  -", f)
        return 1
    print("PASS: v10 防御判定ユニット確認（シールド表38件・イワパレス/いしずえ/"
          "シェイミ/フルメタルラボ × 全アタッカー・LOOスイッチ）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
