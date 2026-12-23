#!/usr/bin/env python
"""案6: プラン教師検証（Coronel 393試合のターン集合diff＋プラン分類）。

`mine_coronel_disagreements.py` は**1決定ごと**の一致を見るため、同じターンに同じ
行動を別の順序で打っただけでも不一致になる（kaihara知見: 不一致の68%はターン内
打ち順）。本スクリプトは同じ再生ループを**ターン単位の行動集合**に集約し、

  1) 打ち順ノイズを除いた「真の行動差」（集合差）
  2) 各ターンのプラン分類（SETUP / RACE / CLOSE / DISRUPT・案2と同じ4分類）
  3) 彼のプラン vs 我々のプランの混同行列と、不一致クラスタの頻度順リスト

を出力する。エージェントは一切変更しない（分析基盤・勝率測定なし）。

【方法の限界（読む側が必ず知っておくこと）】
我々の側は「彼の軌跡上の各決定点で我々なら何を選ぶか」の**影（shadow）**でしかない。
我々が別の手を選べば以降の盤面は変わるので、我々のターン集合は「同じ盤面から始めた
我々のターン」ではない。プラン分類の突き合わせは**傾向の比較**であって、
行動列の再現ではない（この用途は要件書 §1案6 の「機構仮説の材料」に一致する）。

使い方:
  .venv/bin/python scripts/mine_coronel_plan_teacher.py \
      --out results/coronel_plan_teacher.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

from ptcg_rl.envs import sdk_adapter  # noqa: E402

sdk_adapter.load_sdk()
from cg.api import (  # noqa: E402
    AreaType, OptionType, SelectContext, all_attack, all_card_data,
)

sys.path.insert(0, str(_HERE / "scripts"))
from analyze_v31_decisions import _load_rulebase  # noqa: E402

BASE = _HERE / "data/episodes/pokemon-tcg-ai-battle"
CORONEL_SUBS = {"54941043", "55095738"}

CARD = {c.cardId: c for c in all_card_data()}
CARDNAME = {cid: c.name for cid, c in CARD.items()}
ATK = {a.attackId: a for a in all_attack()}

# 自デッキ（構築差の判定に使う。判定規則は mine_coronel_disagreements.py と同一:
# 「彼側のカードで、その名前が我々の60枚に無い」＝構築差）
_OUR_DECK_IDS = [int(x) for x in
                 (_HERE / "decks/HydrappleV31/deck.csv").read_text().split()
                 if x.strip()][:60]
OUR_NAMES = {CARDNAME.get(i) for i in _OUR_DECK_IDS} - {None}

MAIN = int(SelectContext.MAIN)
GRASS = 1
EX_IMMUNE = {345, 158, 207, 330}          # ex完封壁
SYRUP, MYRIAD = 195, 120                  # みつあめストーム / まんようしぐれ
BOSS = 1182
DISRUPT_CARDS = {1213, 1080, 1197}        # ジャッジ / アンフェアスタンプ / サザレの計略
SEARCH_CARDS = {1094, 1121, 1152, 1127, 1097, 1188, 1122}  # むしとり/ハイボ/パッド/テラオーブ/夜/暗号/ギア
DRAW_SUPPORTERS = {1227, 1231, 1184}      # リーリエ / ヒカリ / スイレン
EVO_LINE = {92, 149, 93, 150, 917, 709, 710}


def _enum_names(cls) -> dict:
    out = {}
    for name in dir(cls):
        if name.startswith("_"):
            continue
        try:
            out[int(getattr(cls, name))] = name
        except (TypeError, ValueError):
            pass
    return out


CTX_NAMES = _enum_names(SelectContext)
OT_NAMES = _enum_names(OptionType)
AREA_NAMES = _enum_names(AreaType)


def opt_card_id(o: dict, obs: dict):
    """選択肢が参照する実カードID: (card_id|None, 'own'/'opp'|None)。"""
    ot = OT_NAMES.get(o.get("type"), str(o.get("type")))
    cur = obs.get("current", {})
    pi = cur.get("yourIndex", 0)
    ps = cur.get("players", [{}, {}])
    idx = o.get("index")
    if ot == "PLAY":
        arr, target_pi = ps[pi].get("hand") or [], pi
    elif ot in ("CARD", "EVOLVE", "ATTACH", "ABILITY"):
        area_name = AREA_NAMES.get(o.get("area"), "?")
        target_pi = pi if ot == "ABILITY" else o.get("playerIndex", pi)
        key = ({"ACTIVE": "active", "BENCH": "bench"} if ot == "ABILITY" else
               {"HAND": "hand", "ACTIVE": "active", "BENCH": "bench",
                "DISCARD": "discard"}).get(area_name)
        arr = (ps[target_pi].get(key)
               if (key and target_pi is not None and target_pi < len(ps)) else None)
    else:
        return (None, None)
    if arr is None or idx is None or idx >= len(arr) or not arr[idx]:
        return (None, None)
    return (arr[idx].get("id"),
            None if ot in ("PLAY", "ABILITY") else ("own" if target_pi == pi else "opp"))


def opt_desc(o: dict, obs: dict) -> tuple:
    """(種別, カード名/ワザID) の意味記述子。indexの揺れを吸収する。"""
    ot = OT_NAMES.get(o.get("type"), str(o.get("type")))
    if o.get("attackId"):
        return (ot, f"atk:{o['attackId']}")
    cid, side = opt_card_id(o, obs)
    if cid is None:
        return (ot, None)
    nm = CARDNAME.get(cid, cid)
    return (ot, f"{side}:{nm}" if side else f"{nm}")


def is_構築差(opts, obs) -> bool:
    for o in opts:
        cid, side = opt_card_id(o, obs)
        if cid is None or side == "opp":
            continue
        nm = CARDNAME.get(cid)
        if nm is not None and nm not in OUR_NAMES:
            return True
    return False


# --------------------------------------------------------------------------
# 打点算術（analyze_v31_decisions.py と同源。弱点2倍・ex完封壁・おいしげる倍化）
# --------------------------------------------------------------------------
def grass_entries(p: dict) -> int:
    n = 0
    for e in (p.get("energies") or []):
        try:
            if int(e) == GRASS:
                n += 1
        except (TypeError, ValueError):
            pass
    return n


def prize_value(cid: int) -> int:
    c = CARD.get(cid)
    if c is None:
        return 1
    return 3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1


def attack_damage(aid: int, me: dict, target: dict, my_mons: list) -> int:
    """このワザで target に通る実効打点。未知ワザは attack_table の基礎damage。"""
    if target is None:
        return 0
    a = ATK.get(aid)
    if aid == SYRUP:
        base = 30 + 30 * sum(grass_entries(p) for p in my_mons)
        attacker_ex = True
    elif aid == MYRIAD:
        act = next((p for p in (me.get("active") or []) if p), None)
        base = 30 + 30 * (len((act or {}).get("energies") or [])
                          + len(target.get("energies") or []))
        attacker_ex = True
    else:
        base = int((a.damage if a is not None else 0) or 0)
        act = next((p for p in (me.get("active") or []) if p), None)
        attacker_ex = bool(act and getattr(CARD.get(act.get("id")), "ex", False))
    if base <= 0:
        return 0
    tid = target.get("id", 0)
    if attacker_ex and tid in EX_IMMUNE:
        return 0
    tc = CARD.get(tid)
    if tc is not None and (tc.weakness or 0) == GRASS:
        base *= 2
    return base


# --------------------------------------------------------------------------
# プラン分類器（案2と同じ4分類・優先順位 CLOSE > RACE > DISRUPT > SETUP）
#
#   CLOSE   : このターンの攻撃で**取り切り**が成立する（KO打点が届き、
#             かつ自分の残サイド <= そのKOで取れるサイド枚数）
#   RACE    : 取り切りではないが KO を取りに行っている（KO打点が届く攻撃 or
#             ボスの指令で引きずり出している）＝サイドレースのターン
#   DISRUPT : KOを取らず、妨害札（ジャッジ/アンフェアスタンプ/サザレ）を切った
#   SETUP   : それ以外（展開・進化・サーチ・エネ加速が主目的のターン）
#
# 判定は**行動集合＋その決定時点の盤面算術**のみ。実際の結果ログは使わない
# （＝「彼が何を狙ったか」の推定であって「何が起きたか」ではない）。
# --------------------------------------------------------------------------
#
# 【影(shadow)のバイアスと終端シャドウ】
# 我々の影は「彼の決定点で我々なら何を選ぶか」でしかない。我々のスコア表は
# 展開/特性(30000-70000帯)を攻撃(800帯)より必ず先に処理するので、彼が攻撃した
# 決定点で我々は「まだ特性が残っている」と答えがちで、影の側だけ構造的に
# SETUPへ倒れる（＝ターンを完走できないことによる見かけの不一致）。
# そこで攻撃系の特徴だけは**そのターンの最後のMAIN決定点の選択肢集合**から
# 「展開を撃ち終えて攻撃段階に来たなら我々は何を撃つか」を算術で決める
# （我々のATTACKスコアはKO成立850 > 非KO800 なので「通る最大打点」で近似できる）。
# strict影（argmaxのみ）も併記し、差分＝タイミング由来の見かけ不一致として報告する。
#
PLANS = ("CLOSE", "RACE", "DISRUPT", "SETUP")


def classify_plan(feat: dict) -> str:
    if feat["lethal"]:
        return "CLOSE"
    if feat["ko_attack"] or feat["boss"]:
        return "RACE"
    if feat["disrupt"]:
        return "DISRUPT"
    return "SETUP"


def new_feat() -> dict:
    return {"lethal": False, "ko_attack": False, "boss": False, "disrupt": False,
            "attack": False, "develop": 0, "search": 0, "attach": 0, "evolve": 0}


def update_feat(feat: dict, opts: list, obs: dict) -> None:
    """選ばれた選択肢群からプラン特徴を更新する。"""
    cur = obs["current"]
    pi = cur["yourIndex"]
    me = cur["players"][pi]
    op = cur["players"][1 - pi]
    my_mons = [p for p in (me.get("active") or []) if p] + \
              [p for p in (me.get("bench") or []) if p]
    opp_active = next((p for p in (op.get("active") or []) if p), None)
    my_prize_left = len(me.get("prize") or [])

    for o in opts:
        ot = OT_NAMES.get(o.get("type"), str(o.get("type")))
        cid, side = opt_card_id(o, obs)
        if ot == "ATTACK" and o.get("attackId"):
            feat["attack"] = True
            dmg = attack_damage(int(o["attackId"]), me, opp_active, my_mons)
            if opp_active is not None and dmg >= opp_active.get("hp", 999) and dmg > 0:
                feat["ko_attack"] = True
                if my_prize_left <= prize_value(opp_active.get("id", 0)):
                    feat["lethal"] = True
        elif ot == "PLAY" and cid is not None:
            if cid == BOSS:
                feat["boss"] = True
            elif cid in DISRUPT_CARDS:
                feat["disrupt"] = True
            elif cid in SEARCH_CARDS or cid in DRAW_SUPPORTERS:
                feat["search"] += 1
            else:
                feat["develop"] += 1
        elif ot == "EVOLVE":
            feat["evolve"] += 1
        elif ot == "ATTACH":
            feat["attach"] += 1
        elif ot == "ABILITY":
            feat["develop"] += 1


def terminal_attack_feat(feat: dict, opts: list, obs: dict) -> None:
    """終端シャドウ: そのターン最後のMAIN選択肢集合から我々の攻撃結果を算術で決める。"""
    cur = obs["current"]
    pi = cur["yourIndex"]
    me = cur["players"][pi]
    op = cur["players"][1 - pi]
    my_mons = [p for p in (me.get("active") or []) if p] + \
              [p for p in (me.get("bench") or []) if p]
    opp_active = next((p for p in (op.get("active") or []) if p), None)
    my_prize_left = len(me.get("prize") or [])
    best = 0
    for o in opts:
        if OT_NAMES.get(o.get("type")) == "ATTACK" and o.get("attackId"):
            feat["attack"] = True
            best = max(best, attack_damage(int(o["attackId"]), me, opp_active, my_mons))
    if opp_active is not None and best > 0 and best >= opp_active.get("hp", 999):
        feat["ko_attack"] = True
        if my_prize_left <= prize_value(opp_active.get("id", 0)):
            feat["lethal"] = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--rulebase-dir", default="rulebase_port")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()

    _, my_policy = _load_rulebase(args.deck, args.rulebase_dir)

    episodes = {}
    with open(BASE / "meta/episode_agents_coronel.csv") as f:
        for row in csv.DictReader(f):
            if row["SubmissionId"] in CORONEL_SUBS:
                episodes[int(row["EpisodeId"])] = int(row["Index"])
    ep_ids = sorted(episodes)
    if args.max_episodes:
        ep_ids = ep_ids[:args.max_episodes]

    # 集計器
    step_agree = [0, 0]                     # 決定単位の一致（比較用の再掲）
    step_agree_main = [0, 0]                # 同・MAIN文脈のみ（被覆率と同じ母集団）
    turn_agree = [0, 0]                     # ターン集合単位の一致
    turn_agree_main = [0, 0]                # MAIN行動集合のみでの一致
    only_his = Counter()                    # 集合差: 彼だけが打った行動
    only_ours = Counter()                   # 集合差: 我々だけが打つはずだった行動
    cover_his = [0, 0]                      # 彼の行動が我々の同ターン集合に現れた割合
    cover_ours = [0, 0]                     # その逆
    jaccard_sum = [0.0, 0]                  # ターン集合のJaccard平均
    confusion = Counter()                   # (彼のプラン, 我々のプラン・終端シャドウ)
    confusion_strict = Counter()            # (彼のプラン, 我々のプラン・strict影)
    plan_his = Counter()
    plan_ours = Counter()
    plan_ours_strict = Counter()
    plan_his_win = Counter()
    cluster = defaultdict(Counter)          # (彼P, 我々P) -> 差分行動の頻度
    cluster_samples = defaultdict(list)
    plan_by_turnno = defaultdict(Counter)   # 自ターン番号 -> 彼のプラン分布
    skipped_turns = 0
    games = 0

    for ep_id in ep_ids:
        pi = episodes[ep_id]
        path = BASE / "raw" / f"{ep_id}.json"
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        rewards = d.get("rewards") or [0, 0]
        he_won = (rewards[pi] or 0) > (rewards[1 - pi] or 0)
        steps = d.get("steps", [])
        games += 1

        turns: dict = {}     # turn -> {"his": [...], "ours": [...], "hf":, "of":, "dirty":}

        for t in range(len(steps) - 1):
            a = steps[t][pi] if pi < len(steps[t]) else None
            if not a:
                continue
            obs = a.get("observation", {})
            sel = obs.get("select")
            if not sel or not obs.get("current") or sel.get("context") is None:
                continue
            opts = sel.get("option") or []
            his_action = steps[t + 1][pi].get("action") or []
            if not opts or not his_action:
                continue
            try:
                ours = my_policy(obs)
            except Exception:
                continue

            his_opts = [opts[i] for i in his_action if i < len(opts)]
            our_opts = [opts[i] for i in ours if i < len(opts)]
            his_descs = [opt_desc(o, obs) for o in his_opts]
            our_descs = [opt_desc(o, obs) for o in our_opts]

            turn_no = obs["current"].get("turn", 0)
            rec = turns.setdefault(turn_no, {"his": [], "ours": [],
                                             "hf": new_feat(), "of": new_feat(),
                                             "of_term": new_feat(),
                                             "his_main": [], "ours_main": [],
                                             "last_main": None, "dirty": False})
            if is_構築差(his_opts, obs) or is_構築差(our_opts, obs):
                # 構築差が絡むターンは分類・集合diffの両方から落とす
                rec["dirty"] = True
                continue

            step_agree[1] += 1
            same_step = set(his_descs) == set(our_descs)
            if same_step:
                step_agree[0] += 1
            if sel.get("context") == MAIN:
                step_agree_main[1] += 1
                step_agree_main[0] += 1 if same_step else 0

            rec["his"].extend(his_descs)
            rec["ours"].extend(our_descs)
            if sel.get("context") == MAIN:
                rec["his_main"].extend(his_descs)
                rec["ours_main"].extend(our_descs)
                update_feat(rec["hf"], his_opts, obs)
                update_feat(rec["of"], our_opts, obs)
                update_feat(rec["of_term"], our_opts, obs)
                rec["last_main"] = (opts, obs)

        # ---- ターン単位の集約 ----
        for turn_no, rec in sorted(turns.items()):
            if rec["dirty"] or not rec["his_main"]:
                skipped_turns += 1
                continue
            hs, os_ = Counter(rec["his"]), Counter(rec["ours"])
            turn_agree[1] += 1
            if hs == os_:
                turn_agree[0] += 1
            hm, om = Counter(rec["his_main"]), Counter(rec["ours_main"])
            turn_agree_main[1] += 1
            if hm == om:
                turn_agree_main[0] += 1
            # 打ち順非依存の被覆（彼の1行動が、我々の同ターン集合のどこかに現れるか）
            inter = sum((hm & om).values())
            cover_his[0] += inter
            cover_his[1] += sum(hm.values())
            cover_ours[0] += inter
            cover_ours[1] += sum(om.values())
            union = sum((hm | om).values())
            if union:
                jaccard_sum[0] += inter / union
                jaccard_sum[1] += 1
            dh = hm - om          # 彼だけ
            do = om - hm          # 我々だけ
            for k, n in dh.items():
                only_his[k] += n
            for k, n in do.items():
                only_ours[k] += n

            if rec["last_main"] is not None:
                terminal_attack_feat(rec["of_term"], *rec["last_main"])
            hp = classify_plan(rec["hf"])
            op_strict = classify_plan(rec["of"])
            op_ = classify_plan(rec["of_term"])      # 主指標は終端シャドウ
            plan_his[hp] += 1
            plan_ours[op_] += 1
            plan_ours_strict[op_strict] += 1
            confusion_strict[(hp, op_strict)] += 1
            if he_won:
                plan_his_win[hp] += 1
            confusion[(hp, op_)] += 1
            plan_by_turnno[(turn_no + 1) // 2][hp] += 1
            if hp != op_:
                key = (hp, op_)
                for k, n in dh.items():
                    cluster[key][f"彼のみ {k[0]}:{k[1]}"] += n
                for k, n in do.items():
                    cluster[key][f"我々のみ {k[0]}:{k[1]}"] += n
                if len(cluster_samples[key]) < 8:
                    cluster_samples[key].append({
                        "episode": ep_id, "turn": turn_no,
                        "he_won_game": he_won,
                        "his_actions": [f"{a}:{b}" for a, b in sorted(set(rec["his_main"]))],
                        "our_actions": [f"{a}:{b}" for a, b in sorted(set(rec["ours_main"]))],
                        "his_feat": {k: v for k, v in rec["hf"].items() if v},
                        "our_feat": {k: v for k, v in rec["of"].items() if v},
                    })

    n_turn = max(1, turn_agree[1])
    report = {
        "meta": {"games": games, "turns_scored": turn_agree[1],
                 "turns_skipped_構築差": skipped_turns,
                 "decisions_scored": step_agree[1]},
        "agreement": {
            # 決定単位: 彼のその1手と我々のargmaxが一致
            "step_level": step_agree[0] / max(1, step_agree[1]),
            "step_level_MAINのみ": step_agree_main[0] / max(1, step_agree_main[1]),
            # 打ち順非依存: 彼の1手が「我々も同ターンのどこかで打つ手」に含まれる
            "turn_set_coverage_his": cover_his[0] / max(1, cover_his[1]),
            "turn_set_coverage_ours": cover_ours[0] / max(1, cover_ours[1]),
            "turn_set_jaccard": jaccard_sum[0] / max(1, jaccard_sum[1]),
            # ターン集合が完全一致（参考・分母がターン数なので厳しい合接指標）
            "turn_set_exact": turn_agree[0] / n_turn,
            "turn_set_exact_MAINのみ": turn_agree_main[0] / max(1, turn_agree_main[1]),
            # 打ち順ノイズ寄与は同一母集団(MAIN)同士で比較する
            "打ち順ノイズ寄与": (cover_his[0] / max(1, cover_his[1])
                          - step_agree_main[0] / max(1, step_agree_main[1])),
        },
        "plan_distribution": {
            "coronel": {p: plan_his[p] / n_turn for p in PLANS},
            "ours_shadow_terminal": {p: plan_ours[p] / n_turn for p in PLANS},
            "ours_shadow_strict": {p: plan_ours_strict[p] / n_turn for p in PLANS},
            "coronel_counts": dict(plan_his), "ours_counts": dict(plan_ours),
            "coronel_win_share": {p: (plan_his_win[p] / plan_his[p]) if plan_his[p] else None
                                  for p in PLANS},
        },
        "confusion_strict": [{"his": k[0], "ours": k[1], "n": n, "share": n / n_turn}
                             for k, n in confusion_strict.most_common()],
        "plan_agreement": {
            "terminal_shadow": sum(confusion[(p, p)] for p in PLANS) / n_turn,
            "strict_shadow": sum(confusion_strict[(p, p)] for p in PLANS) / n_turn,
        },
        "plan_by_my_turn_no": {str(k): dict(v) for k, v in sorted(plan_by_turnno.items())
                               if k <= 12},
        "confusion": [{"his": k[0], "ours": k[1], "n": n,
                       "share": n / n_turn}
                      for k, n in confusion.most_common()],
        "plan_mismatch_clusters": [
            {"his_plan": k[0], "ours_plan": k[1],
             "n_turns": confusion[k],
             "top_action_diffs": [{"action": a, "n": n}
                                  for a, n in cluster[k].most_common(12)],
             "samples": cluster_samples[k][:4]}
            for k in sorted(cluster, key=lambda x: -confusion[x])
        ],
        "turn_set_diff_top": {
            "only_his": [{"action": f"{k[0]}:{k[1]}", "n": n}
                         for k, n in only_his.most_common(25)],
            "only_ours": [{"action": f"{k[0]}:{k[1]}", "n": n}
                          for k, n in only_ours.most_common(25)],
        },
    }

    a = report["agreement"]
    print(f"=== 試合{games} / 採点ターン{turn_agree[1]}（構築差で除外 {skipped_turns}） ===")
    print(f"  決定単位の一致率        {a['step_level']:.1%}"
          f"（MAINのみ {a['step_level_MAINのみ']:.1%}＝被覆率と同じ母集団）")
    print(f"  打ち順非依存の被覆(彼→我々) {a['turn_set_coverage_his']:.1%}"
          f" / (我々→彼) {a['turn_set_coverage_ours']:.1%}")
    print(f"  → 打ち順ノイズ寄与      {a['打ち順ノイズ寄与']:+.1%}"
          f"  （ターン集合Jaccard {a['turn_set_jaccard']:.1%} / 完全一致 {a['turn_set_exact']:.1%}）")
    print("\n=== プラン分布（ターン比率） ===")
    for p in PLANS:
        print(f"  {p:8s} 彼 {plan_his[p]/n_turn:6.1%}  我々(終端) {plan_ours[p]/n_turn:6.1%}"
              f"  我々(strict) {plan_ours_strict[p]/n_turn:6.1%}")
    pa = report["plan_agreement"]
    print(f"  プラン一致率: 終端シャドウ {pa['terminal_shadow']:.1%} / strict影 {pa['strict_shadow']:.1%}")
    print("\n=== プラン混同（彼→我々・上位） ===")
    for c in report["confusion"][:10]:
        mark = "  " if c["his"] == c["ours"] else "≠ "
        print(f"  {mark}{c['his']:8s} → {c['ours']:8s} {c['n']:5d} ({c['share']:5.1%})")
    print("\n=== プラン不一致クラスタ（頻度順） ===")
    for cl in report["plan_mismatch_clusters"][:8]:
        print(f"  [{cl['n_turns']:4d}ターン] 彼={cl['his_plan']} / 我々={cl['ours_plan']}")
        for d in cl["top_action_diffs"][:5]:
            print(f"        {d['n']:4d} {d['action']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"\n保存: {args.out}")


if __name__ == "__main__":
    main()
