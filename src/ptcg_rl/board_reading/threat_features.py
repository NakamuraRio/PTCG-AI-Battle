"""REV5-T2: 次ターン被ダメ/KO予測の入力特徴（公開情報のみ・決定的関数）。

中核は**エネ充足の準備状態ベクトル**（ユーザー必須要件・D22）:
相手の各技について「今撃てるか(usable_now)」「あと何枚エネが要るか(gap_k)」
「コストの色内訳」を出す。支払い可能性の規約（無色は任意/RAINBOW は全色/
TEAM_ROCKET は超・悪）は C1 `arithmetic_labels._can_pay_one` を **import して再利用**し、
判定は最大二部マッチングで厳密に行う（貪欲だと取りこぼす）。

gap_k = len(cost) − 最大マッチングサイズ。エネ装着は1枚/ターンなので
**gap_k=1 は「次の相手ターンに撃てるようになる技」**を意味する。この1列が
「今は安全だが1枚で急に危険になる」局面を表現する（束縛だけでは出せない情報）。

ラベル側（arithmetic_labels）は A2 で弱点を適用しないが、こちらは**予測**なので
弱点適用打点も別列で持つ（実現ダメージと相関するため）。

C6 の技テーブル（並行構築中）が納品されたら `table_max_damage` 列を足した v2 を
学習する。列追加のみで再学習は安価（設計上の連結口）。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .arithmetic_labels import _can_pay_one, _tables, can_pay
from .coefficient_kinds import COEF_KINDS, OWNER_TAGS, attack_kind_table, owner_tag_of_card

N_ATTACK_SLOTS = 2      # 打点降順の上位2技を明示スロットで持つ
N_BENCH_SLOTS = 2       # 脅威度降順の上位2体
NAN = float("nan")


def matching_size(cost: list[int], attached: list[int]) -> int:
    """コストのうち装着エネで支払える最大個数（最大二部マッチング）。

    `arithmetic_labels.can_pay` と同じ augmenting-path 法。あちらは全コストを
    払えるかの bool を返して途中で打ち切るが、こちらは払えないコストを飛ばして
    最大マッチングサイズまで数える（gap_k を出すため）。
    """
    if not cost:
        return 0
    match_of_attached: dict[int, int] = {}

    def augment(ci: int, seen: set[int]) -> bool:
        for ai, a in enumerate(attached):
            if ai in seen or not _can_pay_one(int(a), int(cost[ci])):
                continue
            seen.add(ai)
            if ai not in match_of_attached or augment(match_of_attached[ai], seen):
                match_of_attached[ai] = ci
                return True
        return False

    size = 0
    for ci in range(len(cost)):
        if augment(ci, set()):
            size += 1
    return size


@lru_cache(maxsize=4096)
def _attack_specs(card_id: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """cardId -> ((damage, cost), ...) を打点降順で（カードデータのみ・キャッシュ）。"""
    cards, attacks = _tables()
    cd = cards.get(int(card_id))
    if cd is None:
        return ()
    out = []
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None:
            continue
        out.append((int(atk.damage), tuple(int(e) for e in (atk.energies or []))))
    out.sort(key=lambda x: -x[0])
    return tuple(out)


@lru_cache(maxsize=4096)
def _card_meta(card_id: int) -> tuple[int, int, int, int, int]:
    """cardId -> (energyType, weakness, resistance, retreatCost, prize枚数)。"""
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    if cd is None:
        return (-1, -1, -1, 0, 1)
    prize = 3 if getattr(cd, "megaEx", False) else (2 if getattr(cd, "ex", False) else 1)
    return (
        int(cd.energyType) if cd.energyType is not None else -1,
        int(cd.weakness) if cd.weakness is not None else -1,
        int(cd.resistance) if cd.resistance is not None else -1,
        int(cd.retreatCost or 0),
        prize,
    )


def _weakness_mult(attacker_id: int, defender_id: int) -> tuple[float, int]:
    """(倍率, 減算) を返す。弱点×2 / 抵抗−30（arithmetic_labels._with_weakness と同規約）。"""
    a_type = _card_meta(attacker_id)[0]
    _, d_weak, d_res, _, _ = _card_meta(defender_id)
    if d_weak >= 0 and d_weak == a_type:
        return 2.0, 0
    if d_res >= 0 and d_res == a_type:
        return 1.0, 30
    return 1.0, 0


def readiness(card: dict | None, defender: dict | None = None) -> dict:
    """1体ぶんのエネ充足準備状態。

    Returns 集約値 + 上位2技のスロット値。defender を渡すと弱点適用版も出す。
    """
    out: dict[str, float] = {
        "n_energy": NAN, "n_attacks": NAN, "min_gap": NAN,
        "max_dmg_now": NAN, "max_dmg_gap1": NAN, "max_dmg_any": NAN,
        "max_dmg_now_weak": NAN, "max_dmg_gap1_weak": NAN,
        "hp": NAN, "maxhp": NAN, "hp_ratio": NAN, "prize": NAN,
        "retreat": NAN, "n_tools": NAN,
    }
    for s in range(N_ATTACK_SLOTS):
        out.update({f"a{s}_dmg": NAN, f"a{s}_usable": NAN, f"a{s}_gap": NAN,
                    f"a{s}_cost_len": NAN, f"a{s}_colorless": NAN})
    if not card:
        return out
    cid = int(card.get("id", 0) or 0)
    attached = [int(e) for e in (card.get("energies") or [])]
    specs = _attack_specs(cid)
    e_type, _, _, retreat, prize = _card_meta(cid)
    hp = card.get("hp")
    maxhp = card.get("maxHp")
    mult, sub = (1.0, 0)
    if defender:
        mult, sub = _weakness_mult(cid, int(defender.get("id", 0) or 0))

    out["n_energy"] = float(len(attached))
    out["n_attacks"] = float(len(specs))
    out["hp"] = float(hp) if hp is not None else NAN
    out["maxhp"] = float(maxhp) if maxhp is not None else NAN
    out["hp_ratio"] = (float(hp) / float(maxhp)
                       if hp is not None and maxhp else NAN)
    out["prize"] = float(prize)
    out["retreat"] = float(retreat)
    out["n_tools"] = float(len(card.get("tools") or []))

    best_now = best_gap1 = best_any = 0.0
    best_now_w = best_gap1_w = 0.0
    min_gap = 99.0
    for i, (dmg, cost) in enumerate(specs):
        gap = len(cost) - matching_size(list(cost), attached)
        dmg_w = max(0.0, dmg * mult - sub)
        if dmg > 0:
            min_gap = min(min_gap, float(gap))
            best_any = max(best_any, float(dmg))
            if gap == 0:
                best_now = max(best_now, float(dmg))
                best_now_w = max(best_now_w, dmg_w)
            if gap <= 1:
                best_gap1 = max(best_gap1, float(dmg))
                best_gap1_w = max(best_gap1_w, dmg_w)
        if i < N_ATTACK_SLOTS:
            out[f"a{i}_dmg"] = float(dmg)
            out[f"a{i}_usable"] = 1.0 if gap == 0 else 0.0
            out[f"a{i}_gap"] = float(gap)
            out[f"a{i}_cost_len"] = float(len(cost))
            out[f"a{i}_colorless"] = float(sum(1 for c in cost if int(c) == 0))
    out["max_dmg_now"] = best_now
    out["max_dmg_gap1"] = best_gap1
    out["max_dmg_any"] = best_any
    out["max_dmg_now_weak"] = best_now_w
    out["max_dmg_gap1_weak"] = best_gap1_w
    out["min_gap"] = min_gap if min_gap < 99.0 else NAN
    return out


def _active(cur: dict, pi: int) -> dict | None:
    ps = (cur.get("players") or [{}, {}])[pi]
    arr = ps.get("active") or []
    card = arr[0] if arr else None
    if not card or card.get("hp") is None or int(card.get("hp") or 0) <= 0:
        return None
    return card


# --------------------------------------------------------------------------
# v1.1（REV8-T8 第1段）: 係数の元になる盤面量・所有者タグ・係数種別・履歴
# --------------------------------------------------------------------------

N_ENERGY_TYPES = 12   # EnergyType 0..11（features.NUM_ENERGY_TYPES と一致）


def _all_pokemon(ps: dict) -> list[dict]:
    """そのプレイヤーの場のポケモン（アクティブ＋ベンチ）。"""
    out = [c for c in (ps.get("active") or []) if c]
    out += [c for c in (ps.get("bench") or []) if c]
    return out


def _field_aggregates(ps: dict, prefix: str, out: dict[str, float]) -> None:
    """場の集計量: エネ総数・色別・ダメカン総数・ポケモン数・所有者タグ別。

    REV6-T7 で欠落と判明した量（Syrup Storm=全ポケの草エネ / Raging Curse=
    ベンチのダメカン総数 / Rocket Rush=タグ別ポケモン数 など）をここで埋める。
    """
    mons = _all_pokemon(ps)
    bench = [c for c in (ps.get("bench") or []) if c]
    energy_by_type = [0.0] * N_ENERGY_TYPES
    total_energy = dmg_total = 0.0
    for c in mons:
        for e in (c.get("energies") or []):
            ei = int(e)
            total_energy += 1.0
            if 0 <= ei < N_ENERGY_TYPES:
                energy_by_type[ei] += 1.0
        hp, mx = c.get("hp"), c.get("maxHp")
        if hp is not None and mx:
            dmg_total += max(0.0, float(mx) - float(hp))
    out[f"{prefix}_field_energy_total"] = total_energy
    for i in range(N_ENERGY_TYPES):
        out[f"{prefix}_field_energy_t{i}"] = energy_by_type[i]
    out[f"{prefix}_field_damage_total"] = dmg_total
    out[f"{prefix}_field_pokemon_n"] = float(len(mons))
    out[f"{prefix}_bench_energy_total"] = float(sum(
        len(c.get("energies") or []) for c in bench))
    out[f"{prefix}_bench_damage_total"] = float(sum(
        max(0.0, float(c.get("maxHp") or 0) - float(c.get("hp") or 0))
        for c in bench if c.get("maxHp")))
    # 所有者タグ別（Q-C3-005=A: 5タグ × {ポケモン数, エネ数}）
    for tag in OWNER_TAGS:
        key = tag.replace(" ", "")
        n = e_n = 0.0
        for c in mons:
            if owner_tag_of_card(int(c.get("id", 0) or 0)) == tag:
                n += 1.0
                e_n += len(c.get("energies") or [])
        out[f"{prefix}_tag_{key}_n"] = n
        out[f"{prefix}_tag_{key}_energy"] = e_n
    # トラッシュのエネ枚数（discard_pile 型: Riptide 等）
    disc = ps.get("discard") or []
    d_by_type = [0.0] * N_ENERGY_TYPES
    for c in disc:
        if not c:
            continue
        cid = int(c.get("id", 0) or 0)
        et = _energy_card_type(cid)
        if et is not None and 0 <= et < N_ENERGY_TYPES:
            d_by_type[et] += 1.0
    out[f"{prefix}_discard_energy_total"] = float(sum(d_by_type))
    for i in range(N_ENERGY_TYPES):
        out[f"{prefix}_discard_energy_t{i}"] = d_by_type[i]


@lru_cache(maxsize=4096)
def _energy_card_type(card_id: int) -> int | None:
    """エネルギーカードなら供給する EnergyType、そうでなければ None。"""
    cards, _ = _tables()
    cd = cards.get(int(card_id))
    if cd is None or int(getattr(cd, "cardType", -1)) != 5:   # 5 = Energy
        return None
    return int(cd.energyType) if cd.energyType is not None else None


def _coefficient_flags(card: dict | None, attached: list[int],
                       out: dict[str, float], prefix: str) -> None:
    """係数種別フラグ（Q-C3-004=A: 種別のみ・評価式は C6 formula に一本化）。

    値は順序尺度 0/1/2 = 持たない / 持つが今は撃てない / 今撃てる。
    REV6-T7 §7.1（量があっても結び付けを学べない）への対処で、
    木が「係数種別 × 量」の交互作用を使えるようにするのが狙い。
    """
    for k in COEF_KINDS:
        out[f"{prefix}_coef_{k}"] = 0.0
    if not card:
        for k in COEF_KINDS:
            out[f"{prefix}_coef_{k}"] = NAN
        return
    cid = int(card.get("id", 0) or 0)
    kinds = attack_kind_table()
    cards, attacks = _tables()
    cd = cards.get(cid)
    if cd is None:
        return
    for aid in (cd.attacks or []):
        atk = attacks.get(int(aid))
        if atk is None:
            continue
        ks = kinds.get(int(aid)) or ()
        if not ks:
            continue
        usable = can_pay([int(e) for e in (atk.energies or [])], attached)
        val = 2.0 if usable else 1.0
        for k in ks:
            key = f"{prefix}_coef_{k}"
            out[key] = max(out.get(key, 0.0), val)


def attack_table_features(obs: dict, me: int,
                          flags: dict | None = None) -> dict[str, float]:
    """v1.2（REV8-T8 第2段）: C7 の技テーブルで**評価済みの打点**を特徴にする。

    C7 納品物 `attack_table.py`（`results/board_reading/attack_table_schema.md`）:
      - `threat_bound(obs)` … 束縛側（`main_bound` ベース）の最大打点・KO判定・層内訳
      - `threat_damage(obs, side, attack_id)` … `main`=点推定（**期待値側**）/
        `main_bound`=上界。C3 は誤警報を減らしたいので **main を主に使う**（REV10）
      - `SUB_MODIFIERS` … 軽減39枚。**layer1 では適用されていない**ので、
        期待値側は 1.8% の決定で 30〜60 過大になる。防御側の軽減を別列で補う

    `has_unknown=True` の行は「既知の技だけでの最大」であり真の最大を下回りうるので、
    そのフラグ自体を列として持ち「この行の束縛は不完全」とモデルに伝える（schema §1）。
    """
    from . import attack_table as AT

    out: dict[str, float] = {}
    opp = 1 - me
    try:
        b = AT.threat_bound(obs, my_side=me, flags=flags)
    except Exception:      # noqa: BLE001  テーブル側の想定外は特徴欠測に落とす
        for k in ("at_max_now", "at_max_gap1", "at_ko_now", "at_ko_gap1",
                  "at_has_unknown", "at_n_exact", "at_n_empirical",
                  "at_n_unknown", "at_margin_now", "at_margin_gap1",
                  "at_expected_now", "at_expected_gap1",
                  "at_expected_margin_now", "at_bound_minus_expected",
                  "at_bench_max", "at_min_gap", "at_n_copy"):
            out[k] = NAN
        out["at_defender_reduction"] = NAN
        return out

    hp = float(b.get("my_active_hp") or 0)
    out["at_max_now"] = float(b.get("max_now") or 0)
    out["at_max_gap1"] = float(b.get("max_gap1") or 0)
    out["at_ko_now"] = 1.0 if b.get("ko_now") else 0.0
    out["at_ko_gap1"] = 1.0 if b.get("ko_gap1") else 0.0
    out["at_has_unknown"] = 1.0 if b.get("has_unknown") else 0.0
    ls = b.get("layer_summary") or {}
    out["at_n_exact"] = float(ls.get("exact", 0))
    out["at_n_empirical"] = float(ls.get("empirical", 0))
    out["at_n_unknown"] = float(ls.get("unknown", 0))
    out["at_margin_now"] = out["at_max_now"] - hp
    out["at_margin_gap1"] = out["at_max_gap1"] - hp

    # 期待値側・ベンチ成分・最小 gap・コピー技の有無。
    # **schema 2026-08-11 更新版**: per_attack[].expected が `main_expected`
    # （＝軽減を引いた期待値・親裁定 Q-C7-001=B）として直接載るようになったので、
    # 技ごとに threat_damage を呼ぶ必要がなくなった（呼び出しが 100分の1 になり、
    # かつ「軽減を引いていない main」を使っていた誤りも同時に消える）。
    exp_now = exp_gap1 = 0.0
    bench_max = 0.0
    min_gap = NAN
    n_copy = 0
    for pa in (b.get("per_attack") or []):
        r = (pa.get("readiness") or {})
        gap = r.get("gap_k")
        if gap is not None:
            g = float(gap)
            min_gap = g if min_gap != min_gap else min(min_gap, g)
        if pa.get("copy_source") is not None:
            n_copy += 1
        exp = pa.get("expected")
        if exp is not None:
            if r.get("usable_now"):
                exp_now = max(exp_now, float(exp))
            if r.get("usable_now") or r.get("gap_1"):
                exp_gap1 = max(exp_gap1, float(exp))
        bench = pa.get("bench")
        if bench is not None:
            bench_max = max(bench_max, float(bench))
    out["at_expected_now"] = exp_now
    out["at_expected_gap1"] = exp_gap1
    out["at_expected_margin_now"] = exp_now - hp
    # 上界と期待値の乖離＝「上振れ余地」。コイン技や条件付き加算で開く
    out["at_bound_minus_expected"] = out["at_max_now"] - exp_now
    out["at_bench_max"] = bench_max
    out["at_min_gap"] = min_gap
    # コピー技（ワザをコピーするポケモン）は attack_id=-1 / layer=unknown で
    # 1本足されて来る（schema §6-6）。束縛が不完全であることの別信号として持つ。
    out["at_n_copy"] = float(n_copy)

    # 軽減（schema §5: main は軽減を含まないので期待値側が過大になる）。
    # 防御側＝自分の場/どうぐにある軽減札の最大値を別列で持つ。
    red = 0.0
    ps_me = (obs.get("current", {}).get("players") or [{}, {}])[me]
    act = (ps_me.get("active") or [None])[0]
    cards_here: list[dict] = []
    if act:
        cards_here.append(act)
        cards_here += [t for t in (act.get("tools") or []) if t]
    for c in [x for x in (ps_me.get("bench") or []) if x]:
        cards_here.append(c)
    for c in cards_here:
        mod = AT.SUB_MODIFIERS.get(int(c.get("id", 0) or 0))
        if mod:
            red = max(red, float(mod.get("n", 0)))
    out["at_defender_reduction"] = red
    return out


def build_features(obs: dict, me: int,
                   history: dict[str, float] | None = None) -> dict[str, float]:
    """決定時観測 → 特徴 dict（公開情報のみ）。欠測は NaN（HGBTがネイティブ処理）。

    history は観測に含まれない履歴由来の量（前ターンのKO有無など）。
    呼び出し側（build_threat_features）がイベント列から決定的に計算して渡す。
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or [{}, {}]
    opp = 1 - me
    my_act = _active(cur, me)
    op_act = _active(cur, opp)

    f: dict[str, float] = {}
    # --- 相手アクティブ（脅威の主源）: 自アクティブへの弱点適用込み ---
    for k, v in readiness(op_act, my_act).items():
        f[f"opp_act_{k}"] = v
    # --- 相手ベンチ上位2体（脅威度=撃てる打点→印刷打点の順） ---
    bench = [c for c in (players[opp].get("bench") or []) if c]
    scored = []
    for c in bench:
        r = readiness(c, my_act)
        scored.append((r["max_dmg_now"] or 0.0, r["max_dmg_any"] or 0.0, r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    for s in range(N_BENCH_SLOTS):
        r = scored[s][2] if s < len(scored) else readiness(None)
        for k in ("n_energy", "min_gap", "max_dmg_now", "max_dmg_gap1",
                  "max_dmg_any", "max_dmg_now_weak", "hp", "prize"):
            f[f"opp_bench{s}_{k}"] = r[k]
    f["opp_bench_n"] = float(len(bench))
    f["opp_bench_max_now"] = max((s[0] for s in scored), default=0.0)
    # v1.1: ベンチ被覆の拡張（REV6-T7 §7.2 Nebula Beam の疑い＝3体目以降の交代攻撃）
    f["opp_bench_max_gap1"] = max(
        (s[2]["max_dmg_gap1"] for s in scored
         if s[2]["max_dmg_gap1"] == s[2]["max_dmg_gap1"]), default=0.0)
    f["opp_bench_max_now_weak"] = max(
        (s[2]["max_dmg_now_weak"] for s in scored
         if s[2]["max_dmg_now_weak"] == s[2]["max_dmg_now_weak"]), default=0.0)
    f["opp_bench_max_any"] = max(
        (s[1] for s in scored), default=0.0)
    f["opp_bench_min_gap"] = min(
        (s[2]["min_gap"] for s in scored
         if s[2]["min_gap"] == s[2]["min_gap"]), default=NAN)

    # --- 自アクティブ（受け手）---
    for k, v in readiness(my_act, op_act).items():
        f[f"my_act_{k}"] = v
    ps_me = players[me]
    for st in ("poisoned", "burned", "asleep", "paralyzed", "confused"):
        f[f"my_{st}"] = 1.0 if ps_me.get(st) else 0.0
    f["my_status_any"] = float(any(
        ps_me.get(s) for s in ("poisoned", "burned", "asleep", "paralyzed", "confused")))
    f["my_appeared_this_turn"] = (
        1.0 if (my_act or {}).get("appearThisTurn") else 0.0)
    f["my_evolved_depth"] = float(len((my_act or {}).get("preEvolution") or []))

    # --- 束縛の直接量（最悪ケース束縛の代理・T3-3の比較対象そのもの）---
    hp = f.get("my_act_hp", NAN)
    for src in ("opp_act_max_dmg_now", "opp_act_max_dmg_now_weak",
                "opp_act_max_dmg_gap1", "opp_bench_max_now"):
        d = f.get(src, NAN)
        f[f"margin_{src}"] = (d - hp) if (d == d and hp == hp) else NAN
    f["would_die_now"] = (
        1.0 if (f.get("opp_act_max_dmg_now", NAN) == f.get("opp_act_max_dmg_now", NAN)
                and hp == hp and f["opp_act_max_dmg_now"] >= hp) else 0.0)
    f["would_die_now_weak"] = (
        1.0 if (f.get("opp_act_max_dmg_now_weak", NAN) == f.get("opp_act_max_dmg_now_weak", NAN)
                and hp == hp and f["opp_act_max_dmg_now_weak"] >= hp) else 0.0)

    # --- 盤面大勢 ---
    f["turn"] = float(cur.get("turn", 0) or 0)
    f["my_prize"] = float(len(ps_me.get("prize") or []))
    f["opp_prize"] = float(len(players[opp].get("prize") or []))
    f["prize_diff"] = f["my_prize"] - f["opp_prize"]
    f["opp_hand_count"] = float(players[opp].get("handCount") or 0)
    f["my_hand_count"] = float(len(ps_me.get("hand") or []))
    f["opp_deck_count"] = float(players[opp].get("deckCount") or 0)
    f["my_deck_count"] = float(ps_me.get("deckCount") or 0)
    f["my_bench_n"] = float(len([c for c in (ps_me.get("bench") or []) if c]))
    f["opp_discard_n"] = float(len(players[opp].get("discard") or []))
    f["first_player"] = float(cur.get("firstPlayer", -1) if cur.get("firstPlayer") is not None else -1)
    f["i_am_first"] = 1.0 if cur.get("firstPlayer") == me else 0.0
    f["stadium"] = 1.0 if (cur.get("stadium") or []) else 0.0

    # ---- v1.1（REV8-T8 第1段）: 係数の元になる量・タグ・種別・履歴 ----
    _field_aggregates(players[opp], "opp", f)
    _field_aggregates(ps_me, "my", f)
    f["opp_act_damage_counters"] = (
        f["opp_act_maxhp"] - f["opp_act_hp"]
        if f["opp_act_maxhp"] == f["opp_act_maxhp"]
        and f["opp_act_hp"] == f["opp_act_hp"] else NAN)
    f["my_act_damage_counters"] = (
        f["my_act_maxhp"] - f["my_act_hp"]
        if f["my_act_maxhp"] == f["my_act_maxhp"]
        and f["my_act_hp"] == f["my_act_hp"] else NAN)
    # DERIVABLE だった合計量を明示列化（木が導出を学ぶ保証はないため）
    f["both_bench_n"] = f["opp_bench_n"] + f["my_bench_n"]
    f["both_active_energy"] = (
        f["opp_act_n_energy"] + f["my_act_n_energy"]
        if f["opp_act_n_energy"] == f["opp_act_n_energy"]
        and f["my_act_n_energy"] == f["my_act_n_energy"] else NAN)
    _coefficient_flags(
        op_act, [int(e) for e in ((op_act or {}).get("energies") or [])],
        f, "opp_act")
    # 相手の場全体（ベンチ含む）で、その係数種別を撃てる個体がいるか
    for k in COEF_KINDS:
        f[f"opp_field_coef_{k}"] = 0.0
    for c in ([op_act] if op_act else []) + bench:
        tmp: dict[str, float] = {}
        _coefficient_flags(c, [int(e) for e in (c.get("energies") or [])],
                           tmp, "x")
        for k in COEF_KINDS:
            v = tmp.get(f"x_coef_{k}", 0.0)
            if v == v:
                f[f"opp_field_coef_{k}"] = max(f[f"opp_field_coef_{k}"], v)
    # 履歴依存（観測に無いので呼び出し側が渡す。無ければ NaN）
    h = history or {}
    for k in ("my_ko_last_turn", "opp_ko_last_my_turn", "my_dmg_last_turn"):
        f[k] = float(h[k]) if k in h else NAN

    # ---- v1.2（REV8-T8 第2段 / REV10）: C7 技テーブルの評価済み打点 ----
    # flags の attacker_ko_last_turn は「攻撃側(相手)のポケモンが直前の私のターンに
    # KOされたか」= 1267 ホラーリベンジの条件。私の履歴特徴からそのまま渡せる。
    flags = None
    if "opp_ko_last_my_turn" in h:
        flags = {"attacker_ko_last_turn": bool(h["opp_ko_last_my_turn"])}
    f.update(attack_table_features(obs, me, flags))
    return f


@lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """列順の正典（学習・推論で共有）。空観測から決定的に生成する。"""
    dummy = {"current": {"players": [
        {"active": [], "bench": [], "hand": [], "prize": [], "deckCount": 0,
         "discard": []},
        {"active": [], "bench": [], "hand": [], "prize": [], "deckCount": 0,
         "discard": []},
    ], "turn": 0}}
    return tuple(build_features(
        dummy, 0, {"my_ko_last_turn": 0, "opp_ko_last_my_turn": 0,
                   "my_dmg_last_turn": 0}).keys())


# v1.1 で追加した列（ablation の群分けに使う正典）
V11_GROUPS = {
    "field_quantities": lambda n: (
        "_field_energy" in n or "_field_damage" in n or "_field_pokemon" in n
        or "_bench_energy_total" in n or "_bench_damage_total" in n
        or "_discard_energy" in n or "damage_counters" in n
        or n in ("both_bench_n", "both_active_energy")),
    "owner_tags": lambda n: "_tag_" in n,
    "coef_kinds": lambda n: "_coef_" in n,
    "history": lambda n: n in ("my_ko_last_turn", "opp_ko_last_my_turn",
                               "my_dmg_last_turn"),
    "bench_extension": lambda n: n in (
        "opp_bench_max_gap1", "opp_bench_max_now_weak",
        "opp_bench_max_any", "opp_bench_min_gap"),
    # v1.2（第2段）: C7 技テーブルの評価済み打点
    "attack_table": lambda n: n.startswith("at_"),
}


def features_to_array(f: dict[str, float]) -> np.ndarray:
    names = feature_names()
    return np.asarray([f.get(n, NAN) for n in names], dtype=np.float32)
