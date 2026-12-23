#!/usr/bin/env python
"""ターン単位アドバンテージ A_turn のラベル生成（G0）。

設計: docs/ターン単位学習_設計案.md §3・§8（実行可能性プローブ済み）
系譜: scripts/advantage_labels.py（R2・決定単位）の器具をターン単位へ広げたもの。
      共有できる部品（教師読込・マスク・キャリア・OPP_POLICY）は import して使い、
      advantage_labels.py 自体には触れない。

定義:
    A_turn = mean_j [ (win_H(j) − win_T(j)) / 2 ]        # R2 と同じ勝率単位
    腕H: 人間の番の「終わり観測」（番の後の最初の相手決定の実観測）から
         search_begin → playout。**人間の番は再生しない**（実際に起きた盤面を使う）。
    腕T: 番の開始観測（自分の最初の決定）から search_begin し、
         playout の先頭で教師がその番を打ち、そのまま終局まで。
    ヌル腕 (--null-arm): 腕H を「教師が sandbox で番を1回打った終端」に差し替える。
         真の A_turn=0 のはずで、散らばりが器具ノイズ＋運の混入の実測値になる。

腕の対称性（バイアス封じ）:
    - 腕H の根では相手の実手札が見えている（相手視点の観測だから）。
      対称にするため **腕T の根に相手の実手札を注入**する（既知集合＋未知枚数サンプル）。
    - 自分の手札は腕H の根で隠れているので、**既知集合＋未知枚数**（=取ったサイド札）で注入。
    - 山札順は両腕ともサンプル。腕T は人間の実ドロー列を頭に置く（部分CRN・
      プローブD/E: シャッフルで再権化されるため最初のシャッフルまでしか効かない）。

G0 の判定線（事前登録・docs/ターン単位学習_設計案.md §4）:
    分割半 r > 0.60（R2 決定単位 0.417）/ 縮退率 < 15%（同 25.7%）/ ヌル腕 z の sd ≈ 1.0

使い方:
    .venv/bin/python scripts/turn_advantage_labels.py census
    .venv/bin/python scripts/turn_advantage_labels.py label --m 32 --workers 8
    .venv/bin/python scripts/turn_advantage_labels.py label --null-arm --games 24
    .venv/bin/python scripts/turn_advantage_labels.py report
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

import advantage_labels as AL  # noqa: E402  定数・マスク・キャリア・教師読込を共有

OUT_DIR = _REPO / "data/turn_eval/labels"
CTX_MAIN = 0


# ------------------------------------------------------------------ ターン構造

def hand_ids(obs: dict, seat: int) -> list[int] | None:
    """観測の手札 id リスト。キーは `id`（`cardId` ではない。設計案 §8-4）。"""
    ply = (obs.get("current") or {}).get("players") or []
    if seat >= len(ply):
        return None
    h = ply[seat].get("hand")
    if h is None:
        return None
    return [int(c.get("id", 0) or 0) for c in h if c]


def hand_count(obs: dict, seat: int) -> int:
    ply = (obs.get("current") or {}).get("players") or []
    return int(ply[seat].get("handCount", -1)) if seat < len(ply) else -1


def deck_count(obs: dict, seat: int) -> int:
    ply = (obs.get("current") or {}).get("players") or []
    return int(ply[seat].get("deckCount", -1)) if seat < len(ply) else -1


def build_turns(ep: dict, me: int, decisions, rows) -> tuple[list[dict], dict]:
    """真の手番（MAIN文脈を含む）を列挙し、腕H/腕T の根に要る材料を揃える。

    返り値の各要素:
        turn / idxs / i_first / i_last / n_disagree
        end_obs（無ければ None＝終局ターン） / end_step / gap
        known_hand_me: 番の終わりの自手札の既知集合（不足枚数は未知としてサンプル）
        known_hand_opp: 番の開始時の相手手札の既知集合
        draw_prefix: 番の中で山→手札に到着した札 id 列（部分CRN用）
    """
    from ptcg_rl.data.episode_convert import iter_decisions

    dopp = list(iter_decisions(ep, 1 - me))
    all_dec = sorted(
        [(d.step, me, d) for d in decisions] + [(d.step, 1 - me, d) for d in dopp],
        key=lambda x: x[0])
    byturn: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        byturn[r["turn"]].append(i)

    anomalies = Counter()
    turns: list[dict] = []
    for tn, idxs in sorted(byturn.items()):
        if not any(rows[i]["context"] == CTX_MAIN for i in idxs):
            continue                                   # リアクションのみの疑似ターン
        i_first = min(idxs, key=lambda i: rows[i]["step"])
        i_last = max(idxs, key=lambda i: rows[i]["step"])
        last_step = rows[i_last]["step"]
        nxt = next(((s, seat, d) for s, seat, d in all_dec if s > last_step), None)

        # --- 自手札（番の終わり）: 最終自決定の手札。以後の到着（取ったサイド等）は未知
        #     decisions と rows は同順（_prepare_game の zip）
        h_last = hand_ids(decisions[i_last].observation, me)

        # --- 相手手札（番の開始）: 番の開始 step より前の最後の相手決定の手札
        prev_opp = None
        for s, seat, d in all_dec:
            if s >= rows[i_first]["step"]:
                break
            if seat != me:
                prev_opp = d
        known_opp = hand_ids(prev_opp.observation, 1 - me) if prev_opp else []
        hc_opp_ts = hand_count(decisions[i_first].observation, 1 - me)

        # --- 実ドロー列（番の中で deckCount が減りつつ手札が増えた差分）
        prefix: list[int] = []
        prev_h: Counter | None = None
        prev_dn: int | None = None
        for i in sorted(idxs, key=lambda i: rows[i]["step"]):
            o = decisions[i].observation
            h = hand_ids(o, me)
            dn = deck_count(o, me)
            if h is not None and prev_h is not None and prev_dn is not None:
                new = Counter(h) - prev_h
                if new and dn < prev_dn:
                    prefix += sorted(new.elements())
            if h is not None:
                prev_h = Counter(h)
            prev_dn = dn

        rec = {
            "turn": tn, "idxs": idxs, "i_first": i_first, "i_last": i_last,
            "n_dec": len(idxs),
            "n_disagree": sum(1 for i in idxs if rows[i]["disagree"]),
            "end_obs": None, "end_step": None, "gap": None,
            "known_hand_me": h_last, "known_hand_opp": known_opp,
            "hc_opp_ts": hc_opp_ts, "draw_prefix": prefix,
        }
        if nxt is None:
            turns.append(rec)                          # 終局ターン（実測: 全て勝ち）
            continue
        s2, seat2, d2 = nxt
        if seat2 == me:
            anomalies["end_obs_is_me"] += 1            # プローブA2 では 0 件
            continue
        o2 = d2.observation
        if not o2.get("search_begin_input"):
            anomalies["end_obs_no_sbi"] += 1
            continue
        rec["end_obs"] = o2
        rec["end_step"] = s2
        rec["gap"] = int((o2.get("current") or {}).get("turn", 0)) - tn
        turns.append(rec)
    return turns, dict(anomalies)


# ------------------------------------------------------------------ 決定化

def sample_zones_known_hand(obs: dict, player: int, deck_cards: list[int],
                            rng: random.Random, known_hand: list[int] | None
                            ) -> tuple[list[int], list[int], list[int], int]:
    """`belief._sample_hidden_zones` の「手札の一部が既知」版。

    その席の手札が観測で隠れているとき、既知集合 known_hand を固定し、
    不足分（handCount − len(known)）だけを未知プールからサンプルする。
    known_hand=None は全サンプル（従来と同じ）。
    返り値: (deck, prize, hand, n_unknown_hand)
    """
    from ptcg_rl.mcts_expert.belief import (_reconcile_counter, _counts,
                                            visible_cards)

    cur = obs["current"]
    ps = cur["players"][player]
    hc = int(ps.get("handCount", 0))
    known = [k for k in (known_hand or []) if k > 0]   # id=0（読めない札）は既知にしない
    if len(known) > hc:                                # 再構成が過剰 → 全サンプルへ退避
        known = []
    n_unknown = hc - len(known)

    visible = _counts(visible_cards(obs, player, include_hand=True))
    fixed = visible + Counter(k for k in known if k > 0)
    deck_counter = _reconcile_counter(deck_cards, fixed)
    for cid, cnt in fixed.items():
        deck_counter[cid] -= cnt
        if deck_counter[cid] <= 0:
            deck_counter.pop(cid, None)
    pool = list(deck_counter.elements())
    rng.shuffle(pool)

    prize_state = list(ps.get("prize") or [])
    fixed_prize = [int(c.get("id", 0)) if c else None for c in prize_state]
    hidden_prize = sum(c is None for c in fixed_prize)
    required = int(ps.get("deckCount", 0)) + hidden_prize + n_unknown
    if len(pool) < required:
        pool.extend(rng.choices(deck_cards or [1], k=required - len(pool)))
    elif len(pool) > required:
        pool = pool[:required]

    hand = known + [pool.pop() for _ in range(n_unknown)]
    fill = iter([pool.pop() for _ in range(hidden_prize)])
    prize = [next(fill) if c is None else c for c in fixed_prize]
    deck = pool[: int(ps.get("deckCount", 0))]
    if len(deck) != int(ps.get("deckCount", 0)):
        from ptcg_rl.mcts_expert.belief import IncompatibleDeck
        raise IncompatibleDeck(f"deck={len(deck)} expected={ps.get('deckCount')}")
    return deck, prize, hand, n_unknown


def det_for_H(end_obs: dict, me: int, my60: list[int], opp60: list[int],
              known_hand_me: list[int] | None, rng: random.Random):
    """腕H の決定化。根は相手視点（yourIndex=相手）なので your_*=相手 / opponent_*=自分。"""
    from ptcg_rl.mcts_expert.belief import Determinization, _sample_hidden_zones
    their = 1 - me
    y_deck, y_prize, _, _ = _sample_hidden_zones(
        end_obs, their, list(opp60), rng, include_hand=False, include_active=False)
    o_deck, o_prize, o_hand, n_unk = sample_zones_known_hand(
        end_obs, me, list(my60), rng, known_hand_me)
    return Determinization(
        variant_name="turnH", archetype="known",
        your_deck=tuple(y_deck), your_prize=tuple(y_prize),
        opponent_deck=tuple(o_deck), opponent_prize=tuple(o_prize),
        opponent_hand=tuple(o_hand), opponent_active=()), n_unk


def det_for_T(ts_obs: dict, me: int, my60: list[int], opp60: list[int],
              known_hand_opp: list[int] | None, draw_prefix: list[int],
              rng: random.Random):
    """腕T の決定化。根は自分視点。相手の実手札を注入（腕Hとの対称性）。

    自山は実ドロー列 draw_prefix を頭に置く（部分CRN）。prefix の札が
    山の multiset に無ければ prefix を丸ごと捨てる（fallback として数える）。
    """
    from ptcg_rl.mcts_expert.belief import Determinization, _sample_hidden_zones
    their = 1 - me
    y_deck, y_prize, _, _ = _sample_hidden_zones(
        ts_obs, me, list(my60), rng, include_hand=False, include_active=False)
    prefix_ok = False
    if draw_prefix:
        pool = Counter(y_deck)
        need = Counter(draw_prefix)
        if all(pool[c] >= n for c, n in need.items()):
            rest = list((pool - need).elements())
            rng.shuffle(rest)
            y_deck = list(draw_prefix) + rest
            prefix_ok = True
    o_deck, o_prize, o_hand, n_unk = sample_zones_known_hand(
        ts_obs, their, list(opp60), rng, known_hand_opp)
    return Determinization(
        variant_name="turnT", archetype="known",
        your_deck=tuple(y_deck), your_prize=tuple(y_prize),
        opponent_deck=tuple(o_deck), opponent_prize=tuple(o_prize),
        opponent_hand=tuple(o_hand), opponent_active=()), n_unk, prefix_ok


# ------------------------------------------------------------------ 実行部品

def pub_fingerprint(obs: dict) -> dict:
    """根の整合検査に使う公開フィールドの指紋（プローブB/C と同じ）。"""
    cur = obs.get("current") or {}
    out = {"turn": cur.get("turn"), "result": cur.get("result")}
    for pi, p in enumerate(cur.get("players") or []):
        out[f"p{pi}"] = (
            p.get("handCount"), p.get("deckCount"), len(p.get("prize") or []),
            [(c or {}).get("id") for c in (p.get("active") or [])],
            sorted((c or {}).get("id", 0) for c in (p.get("bench") or []) if c))
    return out


def one_playout(api, FK, root_obs: dict, det, me: int, rollout_teacher, snap: dict,
                opp, carrier, max_decisions: int, st) -> int | None:
    """search_begin → playout → search_end の1本。root 不整合は例外で上げず None。"""
    try:
        root = api.search_begin(api.to_observation_class(root_obs),
                                **det.search_kwargs())
    except Exception:                                   # noqa: BLE001
        st.begin_failures += 1
        try:
            api.search_end()
        except Exception:                               # noqa: BLE001
            pass
        return None
    st.forks += 1
    try:
        AL_reset(FK, rollout_teacher, snap, opp, carrier)
        st.playouts += 1
        return FK.playout(api, root, me, rollout_teacher, opp,
                          max_decisions, st, root_id=root.searchId)
    finally:
        try:
            api.search_end()
        except Exception:                               # noqa: BLE001
            pass


def AL_reset(FK, rollout_teacher, snap, opp, carrier):
    FK._reset_seats(rollout_teacher, snap, opp, carrier)


def null_turn_measure(api, FK, TS, ts_obs: dict, det, me: int, rollout_teacher,
                      snap_T: dict, opp, carrier, m: int, max_dec: int, st,
                      max_steps: int = 200):
    """ヌル腕（変種B）: 1セッション内で教師が番を1回打ち、終端ノードから m 本 playout。

    実測（2026-08-13 スモーク）で sandbox 観測に `search_begin_input` が無く、
    「終端観測から search_begin し直す」忠実ミラーは不可能と判明したための変種。
    腕Hとの差: 終端ノード以下の決定化が m 本で共通（実Hは j ごとに再サンプル）。
    ＝ H側の根の再サンプル分散を含まない。報告に `null_variant: node` として明記する。

    教師の番が sandbox 内で終局した場合は実現結果を m 本に複製する
    （実Hの終局ターンの扱いと同型）。
    返り値: (out_h: list | None, reason)
    """
    from dataclasses import asdict
    try:
        root = api.search_begin(api.to_observation_class(ts_obs),
                                **det.search_kwargs())
    except Exception as e:                              # noqa: BLE001
        try:
            api.search_end()
        except Exception:                               # noqa: BLE001
            pass
        return None, f"begin:{type(e).__name__}"
    try:
        AL_reset(FK, rollout_teacher, snap_T, opp, carrier)
        state, obs = root, asdict(root.observation)
        node_e = None
        for _ in range(max_steps):
            cur = obs.get("current") or {}
            res = int(cur.get("result", -1))
            if res >= 0:                               # 教師の番で終局（実現1回ぶん）
                signed = 0 if res == 2 else (1 if res == me else -1)
                return [signed] * m, "ended_in_turn"
            if int(cur.get("yourIndex", me)) != me:
                node_e = state
                break
            sel = obs.get("select")
            if sel is None:
                return None, "no_select"
            try:
                idx = [int(x) for x in rollout_teacher.agent(obs)]
            except Exception:                           # noqa: BLE001
                idx = FK._minimal_action(sel)
            state = api.search_step(state.searchId, idx)
            obs = asdict(state.observation)
        if node_e is None:
            return None, "max_steps"
        snap_after = TS.snapshot(rollout_teacher)
        out_h: list[int | None] = []
        for _j in range(m):
            AL_reset(FK, rollout_teacher, snap_after, opp, carrier)
            st.playouts += 1
            out_h.append(FK.playout(api, node_e, me, rollout_teacher, opp,
                                    max_dec, st, root_id=node_e.searchId))
        return out_h, "ok"
    except Exception as e:                              # noqa: BLE001
        return None, f"step:{type(e).__name__}"
    finally:
        try:
            api.search_end()
        except Exception:                               # noqa: BLE001
            pass


# ------------------------------------------------------------------ ワーカ

def label_game(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    api, _ = sdk_adapter.load_sdk()
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    gid, opp_key, path = int(job["game_id"]), job["opponent"], Path(job["path"])
    m, seed0 = int(job["m"]), int(job["seed0"])
    null_arm = bool(job.get("null_arm"))
    max_dec = int(job.get("max_decisions", 600))
    deck = AL.my_deck()
    t_start = time.time()

    ep, mm, me, decisions, rows, pre_snaps, teacher = AL._prepare_game(path, deck)
    snap_final = TS.snapshot(teacher)
    turns, anomalies = build_turns(ep, me, decisions, rows)

    opp_deck_real = list(mm.decks[1 - me])
    pol_name, want_overlap = AL.OPP_POLICY[opp_key]
    pool_deck, _probe = load_any_opponent(pol_name, pool_path=str(AL.POOL_YAML))
    overlap = len(list((Counter(pool_deck) & Counter(opp_deck_real)).elements()))
    if overlap != want_overlap:
        raise RuntimeError(f"{path.name}: 相手デッキ重なり {overlap} != {want_overlap}")

    # 相手方策は**試合につき1体**を使い回す（BC方策はロードが重い。fork と同じ方針。
    # 状態は毎プレイアウト _reset_seats が snapshot/carrier から復元する）
    _d2, _p2 = load_any_opponent(pol_name, pool_path=str(AL.POOL_YAML))
    opp = AL._MaskedPolicy(_p2)

    rollout_teacher = AL._MaskedTeacher(AL.load_rulebase_fresh())
    won_real = mm.rewards[me] > mm.rewards[1 - me]

    out_rows: list[dict] = []
    for t_i, T in enumerate(turns):
        base = seed0 + t_i * 1009
        i_first, i_last = T["i_first"], T["i_last"]
        ts_obs = decisions[i_first].observation
        snap_T = pre_snaps[i_first]
        snap_H = pre_snaps[i_last + 1] if i_last + 1 < len(rows) else snap_final
        carrier_T = AL._OppCarrier(
            AL._opponent_history(ep, 1 - me, int(rows[i_first]["step"])))
        st = FK.ForkStats()
        t_turn = time.time()

        terminal = T["end_obs"] is None
        row = {
            "game_id": gid, "opponent": opp_key, "policy": pol_name,
            "turn": T["turn"], "n_dec": T["n_dec"], "n_disagree": T["n_disagree"],
            "terminal": terminal, "gap": T["gap"], "null_arm": null_arm,
            "won_real": bool(won_real), "m": m,
            "prefix_len": len(T["draw_prefix"]),
        }

        # ---- 腕H の根の準備
        h_root_obs, h_known, h_snap, h_carrier = None, None, None, None
        out_h_null: list[int | None] | None = None
        if null_arm:
            # ヌル腕は終局ターンも sandbox で測る（教師の番が終局すれば実現結果を複製）
            det0, _, _ = det_for_T(ts_obs, me, deck, opp_deck_real,
                                   T["known_hand_opp"], T["draw_prefix"],
                                   random.Random(base + 9999))
            st0 = FK.ForkStats()
            out_h_null, null_reason = null_turn_measure(
                api, FK, TS, ts_obs, det0, me, rollout_teacher, snap_T,
                opp, carrier_T, m, max_dec, st0)
            for k in ("forks", "playouts", "truncated", "step_errors",
                      "opp_fallbacks"):
                setattr(st, k, getattr(st, k) + getattr(st0, k))
            row["null_reason"] = null_reason
            row["null_variant"] = "node"
        elif not terminal:
            h_root_obs, h_known, h_snap = T["end_obs"], T["known_hand_me"], snap_H
            h_carrier = AL._OppCarrier(
                AL._opponent_history(ep, 1 - me, int(T["end_step"])))

        # ---- 腕T の根の教師検査（スナップショット往復の破れを検出。R2 の
        #      root_teacher_mismatch と同系。実観測＝sandbox根なので安価に実物で検査）
        FK._reset_seats(rollout_teacher, snap_T, opp, carrier_T)
        try:
            t_act0 = [int(x) for x in rollout_teacher.agent(ts_obs)]
            row["t_root_teacher_match"] = (t_act0 == rows[i_first]["teacher_action"])
        except Exception as e:                          # noqa: BLE001
            row["t_root_teacher_match"] = False
            row["t_root_err"] = type(e).__name__

        # ---- j==0 の根の整合検査（安いので毎ターン）
        if h_root_obs is not None:
            det_h0, _ = det_for_H(h_root_obs, me, deck, opp_deck_real,
                                  h_known, random.Random(base))
            try:
                r0 = api.search_begin(api.to_observation_class(h_root_obs),
                                      **det_h0.search_kwargs())
                from dataclasses import asdict as _ad
                row["h_root_match"] = (pub_fingerprint(_ad(r0.observation))
                                       == pub_fingerprint(h_root_obs))
                api.search_end()
            except Exception as e:                      # noqa: BLE001
                row["h_root_match"] = False
                row["h_root_err"] = type(e).__name__
                try:
                    api.search_end()
                except Exception:                       # noqa: BLE001
                    pass

        # ---- m 本のペアプレイアウト（共通シード）
        out_h: list[int | None] = []
        out_t: list[int | None] = []
        n_unk_h = n_unk_t = 0
        prefix_ok_any = False
        for j in range(m):
            # 腕T
            det_t, unk_t, pok = det_for_T(ts_obs, me, deck, opp_deck_real,
                                          T["known_hand_opp"], T["draw_prefix"],
                                          random.Random(base + j))
            n_unk_t = unk_t
            prefix_ok_any = prefix_ok_any or pok
            rt = one_playout(api, FK, ts_obs, det_t, me, rollout_teacher, snap_T,
                             opp, carrier_T, max_dec, st)
            out_t.append(rt)
            # 腕H
            if null_arm:
                out_h.append(out_h_null[j] if out_h_null else None)
                continue
            if terminal:
                out_h.append(1 if won_real else -1)     # 実測: 終局は全て勝ち
                continue
            if h_root_obs is None:
                out_h.append(None)
                continue
            det_h, unk_h = det_for_H(h_root_obs, me, deck, opp_deck_real,
                                     h_known, random.Random(base + j))
            n_unk_h = unk_h
            rh = one_playout(api, FK, h_root_obs, det_h, me, rollout_teacher,
                             h_snap, opp, h_carrier, max_dec, st)
            out_h.append(rh)

        pairs = [(h, t) for h, t in zip(out_h, out_t) if h is not None and t is not None]
        ds = [(h - t) / 2.0 for h, t in pairs]
        n = len(ds)
        mean_d = sum(ds) / n if n else None
        sd_d = (math.sqrt(sum((d - mean_d) ** 2 for d in ds) / (n - 1))
                if n >= 2 else None)
        row.update({
            "out_h": out_h, "out_t": out_t, "n_pairs": n,
            "A_turn": mean_d,
            "se": (sd_d / math.sqrt(n)) if (sd_d is not None and n) else None,
            "sd_d": sd_d,
            "degenerate": (sd_d == 0.0) if sd_d is not None else None,
            "n_unknown_hand_me": n_unk_h, "n_unknown_hand_opp": n_unk_t,
            "prefix_applied": prefix_ok_any,
            "seconds": round(time.time() - t_turn, 2),
            "stats": {k: getattr(st, k) for k in
                      ("forks", "det_failures", "begin_failures", "playouts",
                       "truncated", "step_errors", "opp_fallbacks")},
        })
        out_rows.append(row)

    sub = "null_games" if null_arm else "games"
    out_dir = OUT_DIR / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{gid}.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"game_id": gid, "opponent": opp_key, "turns": len(out_rows),
            "anomalies": anomalies, "seconds": round(time.time() - t_start, 1)}


# ------------------------------------------------------------------ census / label / report

def census(args) -> None:
    """SDK 不要の棚卸し: 母集団と腕H/腕T の材料の充足を数える。"""
    deck = AL.my_deck()
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    tot = Counter()
    for gid, opp_key, path in AL.list_games():
        ep = json.load(open(path, encoding="utf-8"))
        mm = episode_meta(ep)
        hits = [i for i in (0, 1)
                if sorted(mm.decks[i]) == sorted(deck)]
        me = hits[0]
        decisions = list(iter_decisions(ep, me))
        rows = []
        for d in decisions:
            sel = d.observation["select"]
            cur = d.observation.get("current") or {}
            rows.append({"turn": int(cur.get("turn", 0) or 0),
                         "context": int(sel.get("context", -1)),
                         "step": int(d.step), "disagree": False})
        turns, anomalies = build_turns(ep, me, decisions, rows)
        tot["games"] += 1
        tot["turns"] += len(turns)
        tot["terminal"] += sum(1 for t in turns if t["end_obs"] is None)
        tot["with_prefix"] += sum(1 for t in turns if t["draw_prefix"])
        tot["opp_excluded"] += int(opp_key not in AL.OPP_POLICY)
        for k, v in anomalies.items():
            tot[f"anom_{k}"] += v
    print(json.dumps(dict(tot), ensure_ascii=False, indent=1))


def label(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    games = [g for g in AL.list_games() if g[1] in AL.OPP_POLICY]
    if args.games:
        games = games[: args.games]
    sub = "null_games" if args.null_arm else "games"
    jobs = []
    for gid, opp_key, path in games:
        out = OUT_DIR / sub / f"{gid}.jsonl.gz"
        if out.exists() and not args.overwrite:
            continue
        jobs.append({"game_id": gid, "opponent": opp_key, "path": str(path),
                     "m": args.m, "seed0": args.seed0,
                     "null_arm": args.null_arm,
                     "max_decisions": args.max_decisions})
    print(f"対象 {len(jobs)} 試合（スキップ {len(games) - len(jobs)}）"
          f" m={args.m} null={args.null_arm}")
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(label_game, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] game={res['game_id']} opp={res['opponent']}"
                  f" turns={res['turns']} {res['seconds']}s"
                  + (f" anomalies={res['anomalies']}" if res["anomalies"] else ""))
    print(f"総所要 {time.time() - t0:.0f}s")


def _load_rows(sub: str) -> list[dict]:
    rows = []
    for p in sorted((OUT_DIR / sub).glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    return rows


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def report(args) -> None:
    rows_all = _load_rows("games")
    rows = [r for r in rows_all if r.get("n_pairs", 0) >= 2]
    print(f"本腕: {len(rows)} ターン（全 {len(rows_all)} 行・n_pairs<2 を除外）")
    # ---- 器具の健全性（先に見る。ここが汚れていたら数字を読まない）
    if rows_all:
        hchk = [r for r in rows_all if "h_root_match" in r]
        tchk = [r for r in rows_all if "t_root_teacher_match" in r]
        agg = Counter()
        for r in rows_all:
            for k, v in (r.get("stats") or {}).items():
                agg[k] += v
        print(json.dumps({
            "h_root_mismatch": sum(1 for r in hchk if not r["h_root_match"]),
            "h_root_checked": len(hchk),
            "t_root_teacher_mismatch": sum(1 for r in tchk
                                           if not r["t_root_teacher_match"]),
            "t_root_checked": len(tchk),
            "stats_sum": dict(agg),
            "pairs_lost": sum(r["m"] - r.get("n_pairs", 0) for r in rows_all),
        }, ensure_ascii=False, indent=1))
    out: dict = {"n_turns": len(rows)}
    if rows:
        A = [r["A_turn"] for r in rows]
        mean_A = sum(A) / len(A)
        var_A = sum((a - mean_A) ** 2 for a in A) / (len(A) - 1)
        mean_se2 = sum(r["se"] ** 2 for r in rows) / len(rows)   # mean(SE²)（Jensen注意）
        var_sig = max(0.0, var_A - mean_se2)
        deg = sum(1 for r in rows if r["degenerate"])
        # 分割半（偶奇 j）
        ae, ao = [], []
        for r in rows:
            ds = [(h - t) / 2.0 for h, t in zip(r["out_h"], r["out_t"])
                  if h is not None and t is not None]
            e = [d for k, d in enumerate(ds) if k % 2 == 0]
            o = [d for k, d in enumerate(ds) if k % 2 == 1]
            if e and o:
                ae.append(sum(e) / len(e))
                ao.append(sum(o) / len(o))
        r_half = _pearson(ae, ao)
        sb = 2 * r_half / (1 + r_half) if r_half == r_half else float("nan")
        out.update({
            "A_mean": round(mean_A, 5),
            "A_sd": round(math.sqrt(var_A), 5),
            "se_mean": round(sum(r["se"] for r in rows) / len(rows), 5),
            "mean_se2": round(mean_se2, 6),
            "signal_share": round(var_sig / var_A, 4) if var_A else None,
            "degenerate_rate": round(deg / len(rows), 4),
            "split_half_r": round(r_half, 4),
            "spearman_brown": round(sb, 4),
        })
        print(json.dumps(out, ensure_ascii=False, indent=1))
        # 層別
        for name, pred in [
            ("disagree=0", lambda r: r["n_disagree"] == 0),
            ("disagree>=1", lambda r: r["n_disagree"] >= 1),
            ("disagree>=3", lambda r: r["n_disagree"] >= 3),
            ("terminal", lambda r: r["terminal"]),
            ("attack系(gap0)", lambda r: r.get("gap") == 0),
        ]:
            sr = [r for r in rows if pred(r)]
            if not sr:
                continue
            a = [r["A_turn"] for r in sr]
            ma = sum(a) / len(a)
            print(f"  {name:14s} n={len(sr):4d} A={ma:+.4f} "
                  f"縮退={sum(1 for r in sr if r['degenerate'])/len(sr):.3f}")
    nrows_all = _load_rows("null_games")
    nrows = [r for r in nrows_all if r.get("n_pairs", 0) >= 2]
    if nrows:
        zs = [r["A_turn"] / r["se"] for r in nrows if r["se"]]
        nz = len(zs)
        mz = sum(zs) / nz
        sdz = math.sqrt(sum((z - mz) ** 2 for z in zs) / (nz - 1))
        na = [r["A_turn"] for r in nrows]
        print(f"\nヌル腕: {len(nrows)} ターン (z有効 {nz})")
        print(json.dumps({
            "null_A_mean": round(sum(na) / len(na), 5),
            "null_z_mean": round(mz, 4), "null_z_sd": round(sdz, 4),
            "null_abs_z_gt2": round(sum(1 for z in zs if abs(z) > 2) / nz, 4),
            "null_degenerate": round(sum(1 for r in nrows if r["degenerate"]) / len(nrows), 4),
            "null_reasons": dict(Counter(r.get("null_reason") for r in nrows_all
                                          if r.get("null_reason"))),
        }, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"→ {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("census")
    lp = sp.add_parser("label")
    lp.add_argument("--m", type=int, default=32)
    lp.add_argument("--workers", type=int, default=8)
    lp.add_argument("--seed0", type=int, default=20260813)
    lp.add_argument("--games", type=int, default=0, help="先頭N試合だけ（スモーク用）")
    lp.add_argument("--null-arm", action="store_true")
    lp.add_argument("--max-decisions", type=int, default=600)
    lp.add_argument("--overwrite", action="store_true")
    rp = sp.add_parser("report")
    rp.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "census":
        census(args)
    elif args.cmd == "label":
        label(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
