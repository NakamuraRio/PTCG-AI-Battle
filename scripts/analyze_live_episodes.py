"""ライブ実測ライン: 自チーム提出のKaggle本番エピソードを総合分析する。

analyze_v8_kaggle_losses.py（敗因分解）を土台に、ライブ検証で必要な3点を追加した:
  1. **相手アーキタイプの機械分類** — 相手の60枚デッキは提出stepのaction（長さ60）に
     そのまま入っているので、deck_archetype_census.archetype_of で命名まで機械化できる。
     これで「対面分布」「対面別勝率」が出て、9体プールの対面別勝率と突き合わせられる
  2. **ボス誤ターゲット検出のライブ適用** — analyze_boss_target_pattern.py の
     KO可能判定の算術をそのまま記録リプレイに適用する（シミュレータ不要）
  3. **行動対応の1ステップずれ修正** — 下記【重要】

【重要・2026-08-07に実測で確定した罠】
  エピソードJSONでは **行動は観測の1ステップ後ろ** に記録される。
  kaggle_environments が次状態を作る過程で `state[i].action = actions[i]` を書くため、
  steps[N][idx].observation への応答は **steps[N+1][idx].action** になる。
  同一ステップで対にすると行動再現率が18%（≒偶然）まで落ちることを
  fingerprint_live_agent.py の対照実験で確認済み（正しい対応なら100.00%）。
  analyze_v8_kaggle_losses.py のベンチ機会監査はこのずれを踏んでいたため、
  本スクリプトの bench_declines が正しい値。

使い方:
  .venv/bin/python scripts/analyze_live_episodes.py \
      --table results/self_kaggle_eps_table_55275412.json \
      --label v8 --out results/live_v8_analysis_20260807.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

from ptcg_rl.envs import sdk_adapter  # noqa: E402
from deck_archetype_census import archetype_of, load_card_meta  # noqa: E402

C = sdk_adapter.card_table()
A = sdk_adapter.attack_table()

# --- ボス誤ターゲット検出の定数（analyze_boss_target_pattern.py と同一） ---
BOSS = 1182
SYRUP, MYRIAD, SOLAR_BEAM, PUSH_DOWN = 195, 120, 1028, 1027
EX_IMMUNE = {345, 158, 207, 330}
GRASS = 1
# cg.api の OptionType / SelectContext の実値（起動時に照合する）
OT_PLAY, OT_ATTACK, OT_END = 7, 13, 14
CTX_MAIN = 0


def _assert_enums() -> None:
    """定数の取り違えは検出器を静かに0件にするので起動時に必ず照合する。

    実際に OT_ATTACK=12(RETREAT) / CTX_MAIN=1(SETUP_ACTIVE_POKEMON) と誤って
    ボス検出が45戦で0件になった（2026-08-07）。
    """
    sdk_adapter.load_sdk()
    from cg.api import OptionType, SelectContext
    assert (int(OptionType.PLAY), int(OptionType.ATTACK), int(OptionType.END)) \
        == (OT_PLAY, OT_ATTACK, OT_END), "OptionType の実値が変わっている"
    assert int(SelectContext.MAIN) == CTX_MAIN, "SelectContext.MAIN の実値が変わっている"


def nm(cid):
    c = C.get(int(cid)) if cid else None
    return getattr(c, "name", f"#{cid}") if c else f"#{cid}"


def anm(aid):
    a = A.get(int(aid)) if aid else None
    return getattr(a, "name", f"atk#{aid}") if a else f"atk#{aid}"


def hp_of(cid):
    c = C.get(int(cid)) if cid else None
    return (getattr(c, "hp", 0) or 0) if c else 0


def weakness_of(cid):
    c = C.get(int(cid)) if cid else None
    return (getattr(c, "weakness", 0) or 0) if c else 0


def is_basic_pokemon(cid):
    c = C.get(int(cid)) if cid else None
    if not c or not (getattr(c, "hp", 0) or 0):
        return False
    return not getattr(c, "evolvesFrom", None)


def g_entries(p):
    return sum(1 for e in (p.get("energies") or []) if str(e) == str(GRASS))


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z, ph = 1.96, k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (round((c - m) / d, 4), round((c + m) / d, 4))


def decisions_of(steps: list, my_index: int):
    """自手番の (step番号, 観測, 記録された行動) を時系列で返す（1ステップずれ補正済み）。"""
    for n, st in enumerate(steps[:-1]):
        ag = st[my_index] if my_index < len(st) else None
        if not ag or ag.get("status") != "ACTIVE":
            continue
        obs = ag.get("observation") or {}
        if not obs.get("current") or not obs.get("select"):
            continue
        nxt = steps[n + 1]
        act = (nxt[my_index] if my_index < len(nxt) else {}).get("action")
        if isinstance(act, list):
            yield n, obs, act


def boss_audit(steps: list, my_index: int) -> dict:
    """記録リプレイに対するボス誤ターゲット検出（自手番のみ・ターン単位）。"""
    boss_turns = suspect = suspect_conv = 0
    events = []
    cur_turn, t_boss, t_koable, t_active, prize_start = -1, False, False, None, 6
    last_prize = 6

    def close(prize_now, game_over_won):
        nonlocal boss_turns, suspect, suspect_conv, t_boss, t_koable, t_active
        if t_boss:
            boss_turns += 1
            conv = prize_now < prize_start
            if t_koable and not game_over_won:
                suspect += 1
                suspect_conv += 1 if conv else 0
                events.append({"turn": cur_turn, "active_id": t_active,
                               "active_name": nm(t_active), "converted": conv})
        t_boss, t_koable, t_active = False, False, None

    for _, obs, act in decisions_of(steps, my_index):
        cur, sel = obs["current"], obs["select"]
        me = cur["players"][my_index]
        op = cur["players"][1 - my_index]
        prize_left = len(me.get("prize") or [])
        last_prize = prize_left
        turn = cur.get("turn") or 0
        if turn != cur_turn:
            close(prize_left, False)
            cur_turn, prize_start = turn, prize_left
        if sel.get("context") != CTX_MAIN:
            continue
        opts = sel.get("option") or []
        hand = me.get("hand") or []
        boss_chosen = any(
            i < len(opts) and opts[i].get("type") == OT_PLAY
            and opts[i].get("index") is not None and opts[i]["index"] < len(hand)
            and (hand[opts[i]["index"]] or {}).get("id") == BOSS
            for i in act if isinstance(i, int))
        if not boss_chosen or t_boss:
            continue
        t_boss = True
        opp_active = next((p for p in (op.get("active") or []) if p), None)
        if opp_active is None:
            continue
        cid, hp = opp_active.get("id", 0), opp_active.get("hp", 999)
        t_active = cid
        atk_ids = {o.get("attackId") for o in opts
                   if o.get("type") == OT_ATTACK and o.get("attackId")}
        my_mons = [p for p in (me.get("active") or []) if p] + \
                  [p for p in (me.get("bench") or []) if p]
        grass_all = sum(g_entries(p) for p in my_mons)
        w2 = (lambda d: d * 2) if weakness_of(cid) == GRASS else (lambda d: d)
        koable = False
        if cid not in EX_IMMUNE:
            if SYRUP in atk_ids and w2(30 + 30 * grass_all) >= hp:
                koable = True
            if MYRIAD in atk_ids:
                mine = next((p for p in (me.get("active") or []) if p), None)
                d = 30 + 30 * (len((mine or {}).get("energies") or [])
                               + len(opp_active.get("energies") or []))
                if w2(d) >= hp:
                    koable = True
        if SOLAR_BEAM in atk_ids and w2(140) >= hp:
            koable = True
        if PUSH_DOWN in atk_ids and w2(50) >= hp:
            koable = True
        t_koable = koable
    close(last_prize, False)
    return {"boss_turns": boss_turns, "suspect_turns": suspect,
            "suspect_converted": suspect_conv, "events": events[:5]}


def analyze(path: Path, my_index: int, cards) -> dict:
    d = json.loads(path.read_text())
    steps = d.get("steps") or []
    rewards = d.get("rewards") or [None, None]
    my_reward = rewards[my_index]

    # --- 相手デッキ（提出stepのaction長60） → アーキタイプ ---
    opp_deck = None
    for st in steps[:5]:
        a = (st[1 - my_index] if 1 - my_index < len(st) else {}).get("action")
        if isinstance(a, list) and len(a) == 60:
            opp_deck = tuple(sorted(int(c) for c in a))
            break
    if opp_deck:
        primary, pair, detail = archetype_of(opp_deck, cards)
    else:
        primary, pair, detail = "unknown", "unknown", []

    # --- 盤面スナップショット（stale反復のデデュープは (current+logs+select)） ---
    last_key = [None, None]
    snaps, my_events, final_logs = [], [], [None, None]
    first_actor_turn1 = None
    for st in steps:
        for idx, ag in enumerate(st):
            obs = (ag or {}).get("observation") or {}
            cur = obs.get("current")
            if not cur:
                continue
            key = json.dumps({"c": cur, "l": obs.get("logs"), "s": obs.get("select")},
                             sort_keys=True)
            if key == last_key[idx]:
                continue
            last_key[idx] = key
            turn = cur.get("turn") or 0
            logs = obs.get("logs") or []
            final_logs[idx] = (turn, logs)
            if turn == 1 and first_actor_turn1 is None and obs.get("select"):
                first_actor_turn1 = idx
            players = cur.get("players") or []
            if len(players) == 2 and turn >= 1:
                mine, opp = players[my_index], players[1 - my_index]
                snaps.append({
                    "turn": turn,
                    "my_taken": 6 - len(mine.get("prize") or []),
                    "opp_taken": 6 - len(opp.get("prize") or []),
                    "my_deck": mine.get("deckCount"), "opp_deck": opp.get("deckCount"),
                    "my_board": len((mine.get("active") or [])) + len(mine.get("bench") or []),
                    "my_bench": len(mine.get("bench") or []),
                    "opp_board": len((opp.get("active") or [])) + len(opp.get("bench") or []),
                })
            if idx == my_index:
                my_events.extend((turn, lg) for lg in logs)

    # --- 自分の決定に対する監査（1ステップずれ補正済み） ---
    bench_declines, my_decisions, zero_dmg_atk, my_atk_turns = 0, 0, 0, []
    for _, obs, act in decisions_of(steps, my_index):
        my_decisions += 1
        cur, sel = obs["current"], obs["select"]
        mine = cur["players"][my_index]
        opts, hand = sel.get("option") or [], mine.get("hand") or []
        if len(mine.get("bench") or []) == 0 and any(o.get("type") == OT_END for o in opts):
            playable = [o for o in opts if o.get("type") == OT_PLAY
                        and o.get("index") is not None and o["index"] < len(hand)
                        and is_basic_pokemon((hand[o["index"]] or {}).get("id"))]
            if playable and act and isinstance(act[0], int) and act[0] < len(opts) \
                    and opts[act[0]].get("type") == OT_END:
                bench_declines += 1

    # --- ワザ使用と0ダメージ連打（対ストール検知） ---
    my_atk = [(t, lg.get("attackId")) for t, lg in my_events
              if int(lg.get("type", -1)) == 15 and lg.get("playerIndex") == my_index]
    opp_atk = [(t, lg.get("attackId")) for t, lg in my_events
               if int(lg.get("type", -1)) == 15 and lg.get("playerIndex") != my_index]
    # 相手バトル場の「居座り」= 自分が攻撃を選んだ局面で最も長く前に居たカード。
    # ex無効壁（いしずえのめんオーガポンex等）の同定をカードID決め打ちではなく
    # 実測で行う（EX_IMMUNE の定数は本家プールの壁しか列挙していないため）。
    opp_active_seen = Counter()
    for _, obs, _ in decisions_of(steps, my_index):
        op = obs["current"]["players"][1 - my_index]
        a = next((p for p in (op.get("active") or []) if p), None)
        if a and a.get("id"):
            opp_active_seen[a["id"]] += 1
    wall_id = opp_active_seen.most_common(1)[0][0] if opp_active_seen else None
    wall_share = (opp_active_seen[wall_id] / sum(opp_active_seen.values())
                  if opp_active_seen else 0.0)

    fin = snaps[-1] if snaps else {}
    max_turn = max((s["turn"] for s in snaps), default=0)
    my_first = (first_actor_turn1 == my_index) if first_actor_turn1 is not None else None
    first_my_turn = 1 if my_first else 2
    bench_after_t1 = None
    for s in snaps:
        if s["turn"] > first_my_turn:
            break
        bench_after_t1 = s["my_bench"]
    solo_start = max((s["my_board"] for s in snaps if s["turn"] <= 2), default=None)

    all_final = []
    for fl in final_logs:
        if fl:
            all_final.extend(fl[1])
    my_died = any(int(lg.get("type", -1)) == 6 and lg.get("playerIndex") == my_index
                  and lg.get("fromArea") == 4 and lg.get("toArea") in (3, 6) for lg in all_final)
    opp_died = any(int(lg.get("type", -1)) == 6 and lg.get("playerIndex") != my_index
                   and lg.get("fromArea") == 4 and lg.get("toArea") in (3, 6) for lg in all_final)

    lost = (my_reward or 0) < 0
    # ストール敗け＝「相手はKOを1つも取らずに（サイド0-1枚）自分の山だけ尽きた」。
    # 自分のサイドが進んでいても成立する（実例: 自分3枚取得・相手0枚のまま山切れ）。
    stalled = len(my_atk) >= 8 and (fin.get("opp_taken") or 0) <= 1
    if lost:
        if fin.get("my_deck") == 0:
            reason = "対ストール山切れ(0ダメ連打)" if stalled else "デッキ切れ"
        elif my_died and fin.get("my_board", 9) <= 1:
            reason = "たね切れ(全滅)"
        elif fin.get("opp_taken", 0) >= 4 or my_died:
            reason = "サイド取り切られ"
        else:
            reason = "不明"
    else:
        if fin.get("opp_deck") == 0:
            reason = "相手デッキ切れ"
        elif opp_died and fin.get("opp_board", 9) <= 1:
            reason = "相手たね切れ"
        else:
            reason = "サイド取り切り"

    boss = boss_audit(steps, my_index)
    return {
        "episode": path.stem, "my_reward": my_reward, "turns": max_turn,
        "my_first": my_first, "reason": reason,
        "opp_archetype": primary, "opp_pair": pair, "opp_deck_detail": detail[:4],
        "my_taken": fin.get("my_taken"), "opp_taken": fin.get("opp_taken"),
        "my_deck_end": fin.get("my_deck"), "opp_deck_end": fin.get("opp_deck"),
        "bench_after_t1": bench_after_t1, "solo_start": solo_start,
        "bench_declines": bench_declines, "my_decisions": my_decisions,
        "n_my_atk": len(my_atk), "n_opp_atk": len(opp_atk),
        "my_first_atk_turn": my_atk[0][0] if my_atk else None,
        "opp_first_atk_turn": opp_atk[0][0] if opp_atk else None,
        "my_atk_usage": dict(Counter(anm(a) for _, a in my_atk)),
        "opp_active_mode": nm(wall_id) if wall_id else None,
        "opp_active_mode_share": round(wall_share, 3),
        "max_lead": max((s["my_taken"] - s["opp_taken"] for s in snaps), default=0),
        "max_board": max((s["my_board"] for s in snaps), default=0),
        "boss_turns": boss["boss_turns"], "boss_suspect_turns": boss["suspect_turns"],
        "boss_suspect_converted": boss["suspect_converted"], "boss_events": boss["events"],
    }


def pool_archetype_map(cards) -> dict[str, str]:
    """9体プールの各相手の60枚を同じ分類器に通し、アーキタイプ名→プールキーの対応を作る。

    ライブの対面名とプールの相手名を人手で対応付けるとズレるので、
    「同じ分類器の出力が一致するか」で機械的に結ぶ。
    """
    import yaml
    sys.path.insert(0, str(_REPO / "src"))
    from ptcg_rl.eval.rule_based_opponents import load_opponent

    out: dict[str, str] = {}
    for name in ("mega_lucario", "ionos", "dragapult", "mega_abomasnow"):
        try:
            deck, _ = load_opponent(name)
            out[archetype_of(tuple(sorted(int(x) for x in deck)), cards)[0]] = name
        except Exception:
            pass
    try:
        cfg = yaml.safe_load(open(_REPO / "configs/opponent_pool.yaml"))
    except Exception:
        return out
    for grp in (cfg or {}).values():
        if not isinstance(grp, list):
            continue
        for e in grp:
            if not isinstance(e, dict) or "deck" not in e:
                continue
            p = _REPO / e["deck"]
            if p.exists():
                deck = tuple(sorted(int(x) for x in p.read_text().split()))
                out[archetype_of(deck, cards)[0]] = e["name"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--pool-results", default="results/hydv31_portQ_base_merged.json",
                    help="9体プールの対面別勝率（突き合わせ用）")
    ap.add_argument("--episode-dir", default="data/episodes/pokemon-tcg-ai-battle/raw")
    ap.add_argument("--cards", default="data/raw/JP_Card_Data.csv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _assert_enums()
    cards = load_card_meta(Path(args.cards))
    table = json.load(open(args.table))
    ep_dir = Path(args.episode_dir)

    rows = []
    for r in table:
        if r.get("self_play") or r.get("my_index") is None:
            continue
        p = ep_dir / f"{r['id']}.json"
        if not p.exists():
            print(f"  [skip] 未取得 {r['id']}")
            continue
        m = analyze(p, int(r["my_index"]), cards)
        m.update({"t": r.get("t"), "opp_sub": r.get("opp_sub"),
                  "opp_team": r.get("opp_team"), "opp_score": r.get("opp_score"),
                  "my_before": r.get("my_before"), "my_after": r.get("my_after")})
        m["rating_delta"] = (round(m["my_after"] - m["my_before"], 2)
                             if m["my_after"] is not None and m["my_before"] is not None else None)
        rows.append(m)

    # ---------------- 集計 ----------------
    n = len(rows)
    wins = sum(1 for r in rows if (r["my_reward"] or 0) > 0)
    by_arch = defaultdict(lambda: {"n": 0, "w": 0, "rating": 0.0})
    for r in rows:
        b = by_arch[r["opp_archetype"]]
        b["n"] += 1
        b["w"] += 1 if (r["my_reward"] or 0) > 0 else 0
        b["rating"] += r["rating_delta"] or 0.0
    # 9体プールの対面別勝率との突き合わせ
    amap = pool_archetype_map(cards)
    try:
        pool = json.load(open(args.pool_results)).get("per_opponent", {})
    except Exception:
        pool = {}
    matchups = {}
    for k, v in sorted(by_arch.items(), key=lambda kv: -kv[1]["n"]):
        pk = amap.get(k)
        pv = pool.get(pk) if pk else None
        matchups[k] = {"games": v["n"], "wins": v["w"],
                       "winrate": round(v["w"] / v["n"], 4),
                       "ci95": wilson(v["w"], v["n"]),
                       "rating_sum": round(v["rating"], 1),
                       "pool_key": pk,
                       "pool_winrate": round(pv["winrate"], 4) if pv else None,
                       "pool_games": pv["games"] if pv else None,
                       # 「プール内」の判定は yaml の在籍でなく **評価プール実測に値があるか**。
                       # rb_hydrapple は yaml には居るが 9体プール実測には無い（＝観測不能側）
                       "in_pool": pv is not None}
    off_pool = [k for k, v in matchups.items() if not v["in_pool"]]
    off_pool_games = sum(matchups[k]["games"] for k in off_pool)
    off_pool_wins = sum(matchups[k]["wins"] for k in off_pool)
    in_pool_games = n - off_pool_games
    in_pool_wins = wins - off_pool_wins

    losses = [r for r in rows if (r["my_reward"] or 0) < 0]
    clusters = Counter(r["reason"] for r in losses)
    rating_by_reason = defaultdict(float)
    for r in losses:
        rating_by_reason[r["reason"]] += r["rating_delta"] or 0.0

    solo = [r for r in rows if (r["solo_start"] or 0) <= 1]
    boss_turns = sum(r["boss_turns"] for r in rows)
    boss_susp = sum(r["boss_suspect_turns"] for r in rows)

    summary = {
        "label": args.label,
        "games": n, "wins": wins, "losses": n - wins,
        "winrate": round(wins / n, 4) if n else None,
        "winrate_ci95": wilson(wins, n),
        "rating_first": rows[0]["my_before"] if rows else None,
        "rating_last": rows[-1]["my_after"] if rows else None,
        "rating_sum_delta": round(sum(r["rating_delta"] or 0 for r in rows), 1),
        "first_player_games": sum(1 for r in rows if r["my_first"]),
        "first_player_wins": sum(1 for r in rows if r["my_first"] and (r["my_reward"] or 0) > 0),
        "matchups": matchups,
        "off_pool_archetypes": off_pool,
        "off_pool": {"games": off_pool_games, "wins": off_pool_wins,
                     "winrate": round(off_pool_wins / off_pool_games, 4) if off_pool_games else None,
                     "ci95": wilson(off_pool_wins, off_pool_games),
                     "rating_sum": round(sum(matchups[k]["rating_sum"] for k in off_pool), 1)},
        "in_pool": {"games": in_pool_games, "wins": in_pool_wins,
                    "winrate": round(in_pool_wins / in_pool_games, 4) if in_pool_games else None,
                    "ci95": wilson(in_pool_wins, in_pool_games)},
        "loss_clusters": dict(clusters),
        "loss_cluster_rating": {k: round(v, 1) for k, v in rating_by_reason.items()},
        "solo_start_games": len(solo),
        "solo_start_wins": sum(1 for r in solo if (r["my_reward"] or 0) > 0),
        "bench_declines_total": sum(r["bench_declines"] for r in rows),
        "my_decisions_total": sum(r["my_decisions"] for r in rows),
        "boss_turns_total": boss_turns,
        "boss_suspect_total": boss_susp,
        "boss_suspect_rate": round(boss_susp / boss_turns, 4) if boss_turns else None,
        "median_turns_loss": sorted(r["turns"] for r in losses)[len(losses) // 2] if losses else None,
    }
    out = {"summary": summary, "episodes": rows}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))

    print(f"\n=== {args.label}: {n}戦 {wins}W{n - wins}L = {summary['winrate']:.1%} "
          f"{summary['winrate_ci95']} / μ {summary['rating_first']:.1f}→{summary['rating_last']:.1f}")
    print("--- 対面別（プール値との突き合わせ） ---")
    for k, v in matchups.items():
        pw = f"{v['pool_winrate']:6.1%}({v['pool_key']})" if v["pool_winrate"] is not None else "  プール外"
        print(f"  {k:24s} {v['games']:3d}戦 {v['wins']:3d}W = {v['winrate']:6.1%}  Δμ{v['rating_sum']:+8.1f}  | プール {pw}")
    ip, op = summary["in_pool"], summary["off_pool"]
    print(f"  [プール内] {ip['games']}戦 {ip['winrate']}  /  [プール外] {op['games']}戦 "
          f"{op['winrate']} Δμ{op['rating_sum']:+.1f}  ← ローカルが原理的に観測できない領域")
    print("--- 敗因 ---")
    for k, v in clusters.most_common():
        print(f"  {k:20s} {v:3d}敗  Δμ{rating_by_reason[k]:+8.1f}")
    print(f"--- ボス誤ターゲット: {boss_susp}/{boss_turns} ボスターン "
          f"({summary['boss_suspect_rate']}) / ベンチ機会見送り {summary['bench_declines_total']}"
          f"（{summary['my_decisions_total']}決定中）")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
