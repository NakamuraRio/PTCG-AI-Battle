#!/usr/bin/env python
"""A5: 上位者Coronelの実選択 vs V31移植ルールベースの選択の不一致マイニング。

Coronelの実対戦エピソード（同アーキタイプ・デッキ54/60一致）を1手ずつ再生し、
同じ観測を我々のエージェントに与えて選択を比較する。決定種別ごとの一致率と、
頻出の不一致パターン（彼は何をし、我々は何をするか）を抽出し、次のルール候補の
根拠にする（本家の最大の単発改良K=+1.4ptは人間レビュー由来という前例に倣う）。

注意: 彼のデッキ固有カード（92カジッチュ/920カプブルル/1231ヒカリ等）が絡む
決定は構築差なので集計から分離する。deck.csv差により我々のエージェントの
山札推定は彼の試合では不正確だが、傾向プロファイル用途では許容。

使い方:
  .venv/bin/python scripts/mine_coronel_disagreements.py --out results/coronel_disagreements.json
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
from cg.api import OptionType, SelectContext, all_card_data  # noqa: E402

sys.path.insert(0, str(_HERE / "scripts"))
from analyze_v31_decisions import _load_rulebase  # noqa: E402

BASE = _HERE / "data/episodes/pokemon-tcg-ai-battle"
# 彼の構築固有（我々のV31に無い）。実測した彼の60枚: 92カジッチュ/920カプブルル/
# 1231ヒカリ/1197サザレの計略/1122ポケギア（1122は現行リストには不在だが歴史的に保持）
HIS_ONLY = {92, 920, 1231, 1197, 1122}
MAIN = int(SelectContext.MAIN)

CARDNAME = {c.cardId: c.name for c in all_card_data()}

# ---------------------------------------------------------------------------
# HIS_ONLY 判定の修正（2026-08-06・子1／要件書 §0・§5-4）
#
# 旧実装は opt_desc が返す**カード名**文字列の末尾を int() して ID集合 HIS_ONLY と
# 突き合わせていたため、名前が数字でない限り決して真にならず一度も発火していない
# （出力の skipped_his_only=0 が証跡）。カード名ベースの照合に改める。
#
# ID集合をそのまま名前化してはいけない: 92 Applin は彼の構築のIDだが、我々も
# 149 Applin を採用している（同一カードの別ID刷り）。ID由来の名前で弾くと
# Applin 絡みの決定を全部捨ててしまう。「構築差の決定だけを分離する」という
# 本来の意図は **我々の60枚に同名カードが無いか** でしか表現できないので、
# 我々のデッキ名集合の補集合で判定する（HIS_ONLY は明示の保険として和集合）。
# ---------------------------------------------------------------------------
_OUR_DECK_IDS = [int(x) for x in
                 (_HERE / "decks/HydrappleV31/deck.csv").read_text().split()
                 if x.strip()][:60]
OUR_NAMES = {CARDNAME.get(i) for i in _OUR_DECK_IDS} - {None}
HIS_ONLY_NAMES = ({CARDNAME.get(i) for i in HIS_ONLY} - {None}) - OUR_NAMES
skipped_names: Counter = Counter()


def _enum_names(cls) -> dict:
    """C++バインディングの定数クラスから {int値: 名前} を作る。"""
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


from cg.api import AreaType  # noqa: E402

AREA_NAMES = _enum_names(AreaType)


def opt_card_id(o: dict, obs: dict):
    """選択肢が参照する実カードID（と自他）を返す: (card_id|None, 'own'/'opp'|None)。

    HIS_ONLY 判定はここで得た**ID**で行う（記述子は表示用のカード名なので、
    名前をintに変換する旧実装では一度も発火していなかった=2026-08-06修正）。
    """
    t = o.get("type")
    ot = OT_NAMES.get(t, str(t))
    cur = obs.get("current", {})
    pi = cur.get("yourIndex", 0)
    ps = cur.get("players", [{}, {}])
    idx = o.get("index")
    if ot == "PLAY":
        arr, target_pi = ps[pi].get("hand") or [], pi
    elif ot in ("CARD", "EVOLVE", "ATTACH", "ABILITY"):
        area_name = AREA_NAMES.get(o.get("area"), "?")
        key = {"HAND": "hand", "ACTIVE": "active", "BENCH": "bench",
               "DISCARD": "discard"}.get(area_name)
        target_pi = o.get("playerIndex", pi)
        if ot == "ABILITY":            # 特性は自分の場のみ（旧実装踏襲）
            target_pi = pi
            key = {"ACTIVE": "active", "BENCH": "bench"}.get(area_name)
        arr = (ps[target_pi].get(key)
               if (key and target_pi is not None and target_pi < len(ps)) else None)
    else:
        return (None, None)
    if arr is None or idx is None or idx >= len(arr) or not arr[idx]:
        return (None, None)
    return (arr[idx].get("id"),
            None if ot in ("PLAY", "ABILITY") else ("own" if target_pi == pi else "opp"))


def opt_desc(o: dict, obs: dict) -> tuple:
    """選択肢の「意味」記述子: (種別, カード名/ワザID)。indexの揺れを吸収する。"""
    ot = OT_NAMES.get(o.get("type"), str(o.get("type")))
    if o.get("attackId"):
        return (ot, f"atk:{o['attackId']}")
    cid, side = opt_card_id(o, obs)
    if cid is None:
        return (ot, None)
    name = CARDNAME.get(cid, cid)
    return (ot, f"{side}:{name}" if side else f"{name}")


def involves_his_only(opts_selected, obs: dict) -> bool:
    """選択肢が「彼の構築にしか無いカード」に触れているか（名前ベース照合）。

    curated ID集合の直突き合わせにしない理由: **92 Applin は彼の刷り・149 Applin は
    我々の刷りで同一カード**。ID集合で弾くと彼の主力ライン(カジッチュ)絡みの決定を
    丸ごと捨ててしまい、「構築差だけを分離する」という目的から外れる。
    判定基準は「彼側のカードで、その名前が我々の60枚に存在しない」＝構築差そのもの。
    相手側('opp')のカードは相手の構築なので対象外（彼我の差ではない）。
    """
    for o in opts_selected:
        cid, side = opt_card_id(o, obs)
        if cid is None or side == "opp":
            continue
        name = CARDNAME.get(cid)
        if name is not None and name not in OUR_NAMES:
            skipped_names[name] += 1
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="HydrappleV31")
    ap.add_argument("--rulebase-dir", default="rulebase_port")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-samples", type=int, default=400)
    args = ap.parse_args()

    _, my_policy = _load_rulebase(args.deck, args.rulebase_dir)

    CORONEL_SUBS = {"54941043", "55095738"}  # collect_coronel_episodes.py の SUBS
    episodes = {}
    with open(BASE / "meta/episode_agents_coronel.csv") as f:
        for row in csv.DictReader(f):
            # CSVは両プレイヤーの行を含む。Coronelの提出IDの行だけ採用しないと
            # 相手側の手番が「彼の選択」として混入する（2026-08-05に実際に混入を検出）
            if row["SubmissionId"] in CORONEL_SUBS:
                episodes[int(row["EpisodeId"])] = int(row["Index"])

    agree = defaultdict(lambda: [0, 0])       # ctx/type key -> [agree, total]
    mismatch_pairs = Counter()
    mismatch_pairs_win = Counter()
    attack_pairs = Counter()                  # (彼のワザ, 我々の選択) 詳細
    discard_pairs = Counter()                 # (彼の捨て札, 我々の捨て札) 詳細
    promote_pairs = Counter()                 # 前出し選択 (彼, 我々)
    samples = defaultdict(list)
    skipped_his_only = 0

    for ep_id, pi in episodes.items():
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

        for t in range(len(steps) - 1):
            a = steps[t][pi] if pi < len(steps[t]) else None
            if not a:
                continue
            obs = a.get("observation", {})
            sel = obs.get("select")
            if not sel or not obs.get("current"):
                continue
            his_action = steps[t + 1][pi].get("action") or []
            opts = sel.get("option") or []
            if not opts or not his_action:
                continue
            # 初手のデッキ提出等はスキップ
            if sel.get("context") is None:
                continue
            try:
                ours = my_policy(obs)
            except Exception:
                continue

            his_opts = [opts[i] for i in his_action if i < len(opts)]
            our_opts = [opts[i] for i in ours if i < len(opts)]
            his_descs = [opt_desc(o, obs) for o in his_opts]
            our_descs = [opt_desc(o, obs) for o in our_opts]
            if involves_his_only(his_opts, obs) or involves_his_only(our_opts, obs):
                skipped_his_only += 1
                continue

            ctx = sel.get("context")
            # キー: 文脈 + (MAINなら選んだ行動種別で細分化)
            if ctx == MAIN:
                key = f"MAIN/{his_descs[0][0] if his_descs else '?'}"
            else:
                key = CTX_NAMES.get(ctx, str(ctx))

            same = set(his_descs) == set(our_descs)
            agree[key][1] += 1
            if not same:
                # クラスタ詳細（要素設計用）
                h0 = his_descs[0] if his_descs else ("?", None)
                o0 = our_descs[0] if our_descs else ("?", None)
                if ctx == MAIN and h0[0] == "ATTACK":
                    attack_pairs[(h0[1], f"{o0[0]}:{o0[1]}")] += 1
                ctx_name = CTX_NAMES.get(ctx, str(ctx))
                if ctx_name == "DISCARD":
                    discard_pairs[(str([d for _, d in his_descs]),
                                   str([d for _, d in our_descs]))] += 1
                elif ctx_name in ("TO_ACTIVE", "SWITCH"):
                    promote_pairs[(h0[1], o0[1])] += 1
            if same:
                agree[key][0] += 1
            else:
                pair = (key, str(his_descs[:2]), str(our_descs[:2]))
                mismatch_pairs[pair] += 1
                if he_won:
                    mismatch_pairs_win[pair] += 1
                if len(samples[key]) < 6:
                    cur = obs["current"]
                    me = cur["players"][pi]
                    samples[key].append({
                        "episode": ep_id, "turn": cur.get("turn"),
                        "my_prize": len(me.get("prize") or []),
                        "he_won_game": he_won,
                        "his": his_descs[:3], "ours": our_descs[:3],
                    })

    report = {
        "agreement_by_key": {
            k: {"agree": v[0], "total": v[1], "rate": v[0] / v[1]}
            for k, v in sorted(agree.items(), key=lambda x: -x[1][1]) if v[1] >= 20
        },
        "top_mismatches": [
            {"key": k[0], "his": k[1], "ours": k[2], "n": n,
             "n_in_his_wins": mismatch_pairs_win.get(k, 0)}
            for k, n in mismatch_pairs.most_common(30)
        ],
        "skipped_his_only": skipped_his_only,
        # どの構築差カードで弾いたかの内訳（修正が効いている証跡・子1 2026-08-06）
        "skipped_his_only_by_name": dict(skipped_names.most_common()),
        "attack_pairs": [{"his_atk": k[0], "ours": k[1], "n": n}
                         for k, n in attack_pairs.most_common(25)],
        "discard_pairs": [{"his": k[0], "ours": k[1], "n": n}
                          for k, n in discard_pairs.most_common(25)],
        "promote_pairs": [{"his": k[0], "ours": k[1], "n": n}
                          for k, n in promote_pairs.most_common(25)],
        "samples": {k: v for k, v in samples.items()},
    }
    print("\n=== 攻撃選択の不一致詳細（彼のワザ vs 我々の選択） ===")
    for m in report["attack_pairs"][:12]:
        print(f"  [{m['n']:3d}] 彼=atk:{m['his_atk']}  我々={m['ours']}")
    print("\n=== 捨て札の不一致詳細 ===")
    for m in report["discard_pairs"][:10]:
        print(f"  [{m['n']:3d}] 彼={m['his']}  我々={m['ours']}")
    print("\n=== 前出し選択の不一致詳細 ===")
    for m in report["promote_pairs"][:10]:
        print(f"  [{m['n']:3d}] 彼={m['his']}  我々={m['ours']}")
    print(f"\n=== 構築差で除外した決定: {skipped_his_only}件 ===")
    for nm, n in skipped_names.most_common(12):
        print(f"  [{n:4d}] {nm}")
    print("=== 決定種別ごとの一致率（n>=20） ===")
    for k, v in report["agreement_by_key"].items():
        print(f"  {k:28s} {v['rate']:6.1%}  (n={v['total']})")
    print("\n=== 頻出の不一致（上位15・彼の勝ち試合内の件数付き） ===")
    for m in report["top_mismatches"][:15]:
        print(f"  [{m['n']:3d}件/勝内{m['n_in_his_wins']:3d}] {m['key']}: 彼={m['his']} 我々={m['ours']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
        print(f"\n保存: {args.out}")


if __name__ == "__main__":
    main()
