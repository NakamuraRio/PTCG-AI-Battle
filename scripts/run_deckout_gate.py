"""C6【関門】山札切れオラクルのレベル1検証。

指令 orders/C6.md REV:1（decisions D14）。事前登録
`results/prereg/2026-08-10_deckout-oracle.yaml`（LOCK済）の L1a / L1b を測る。

═══════════════════════════════════════════════════════════════════════════
何を何と比べるか
═══════════════════════════════════════════════════════════════════════════

正解値 D_start(t) は**公開ログから復元した山札枚数**（`DeckTracker`）で、
自分の TURN_START 時点・必須ドローの前の値。観測 `deckCount` と全決定で
突き合わせて同期ずれ0を自己検査する（ずれたら数値は全部無効なので必ず報告する）。

- **L1a-strict**（式の正しさ）: 「そのターンに実際に打たれた札の列」を条件に与えて
  厳密計算した山札枚数 vs 実際の枚数。プランは**方策の情報だけ**から復元する
  （選んだ選択肢の種類とカードID）。山札の移動そのものは一切見ないので、
  一致率は「式が正しいか」だけを測る。サーチの名目値（むしとりセット−2 等）を使う。
- **L1a-cond**（端例の切り分け）: 上に加えて「実際に何枚手札へ加えたか」の
  サブ選択も条件に与える。strict との差が「対象が見つからず効果が縮んだ」量になる。
- **L1b**（前向き点予測）: ターン頭の観測から、実現したサポート選択だけを条件に、
  残りは既定方策仮定（手札のグッズを全部打つ）で予測 vs 実際。
  区間 [min,max] の被覆率も測る。

外れは全件、機構を分類して JSON に残す（グッズ由来 / 相手干渉由来 / 式漏れ / サーチ縮み）。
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
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"

OPT_PLAY, OPT_ABILITY, OPT_ATTACK, OPT_CARD = 7, 10, 13, 3
CTX_TO_HAND = 7


def wilson(k: int, n: int) -> tuple[float, float]:
    """比率の Wilson 95%CI。点推定だけの報告は禁止（README §5.7）。"""
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963985
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def mean_ci(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = sum(xs) / n
    if n < 2:
        return (m, m, m)
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(v / n)
    return (m, m - 1.96 * se, m + 1.96 * se)


def _ev(pair, prefer: int):
    return pair[prefer] if pair[prefer] is not None else pair[1 - prefer]


# --------------------------------------------------------------- 1試合の解析

def analyse_game(rec: dict, DO) -> dict:
    """1試合から my-turn 単位の行を作る。"""
    side = int(rec["meta"]["side"])
    tl = rec["timeline"]
    decs = sorted(rec["decisions"], key=lambda d: d["pos"])

    tracker = DO.DeckTracker(side)
    ctx = DO.DeckoutContext(side)

    # 決定の位置引き（同期検査と obs 取り出しに使う）
    dec_at = collections.defaultdict(list)
    for d in decs:
        dec_at[d["pos"]].append(d)

    turn_no = 0
    my_turn_starts: dict[int, int] = {}        # turn -> D_start（ドロー前）
    my_turn_pos: dict[int, int] = {}
    turn_owner: dict[int, int] = {}
    opp_steps: dict[int, list] = collections.defaultdict(list)   # turn -> Step
    sync_deck_bad = sync_hand_bad = sync_n = 0
    deckout_turn = None
    result_reason = None
    result_winner = None
    ko_flag_at_turn: dict[int, bool] = {}
    blocked_at_turn: dict[int, bool] = {}

    for p in range(len(tl) + 1):
        for d in dec_at.get(p, []):
            cur = d["obs"].get("current") or {}
            if cur and (cur.get("players") or []):
                me = int(cur["yourIndex"])
                ps = cur["players"][me]
                ok_d, ok_h = tracker.sync(int(ps.get("deckCount", 0)),
                                          int(ps.get("handCount", 0)))
                sync_n += 1
                sync_deck_bad += (not ok_d)
                sync_hand_bad += (not ok_h)
        if p >= len(tl):
            break
        ev = _ev(tl[p], side)
        if ev is None:
            continue
        t = int(ev.get("type", -1))
        pi = ev.get("playerIndex")
        if t == DO.T_TURN_START:
            turn_no += 1
            turn_owner[turn_no] = int(pi) if pi is not None else -1
            ctx.feed(ev)
            if pi is not None and int(pi) == side:
                my_turn_starts[turn_no] = tracker.deck
                my_turn_pos[turn_no] = p
                ko_flag_at_turn[turn_no] = ctx.ko_last_opp_turn
                blocked_at_turn[turn_no] = ctx.items_blocked
            continue
        if t == DO.T_RESULT:
            result_reason = int(ev.get("reason", -1))
            result_winner = int(ev.get("result", -1))
            if result_reason == DO.RESULT_REASON_DECKOUT:
                deckout_turn = turn_no
            continue
        # 相手が自分の山札に触る札を打った（そのときの自分の手札枚数が要る）
        if t == DO.T_PLAY and pi is not None and int(pi) != side:
            cid = int(ev.get("cardId", 0))
            if cid in DO.OPP_REFRESH_DRAW_TO_ME:
                opp_steps[turn_no].append(
                    DO.Step("opp_play", cid, hand=int(tracker.hand or 0),
                            note="realized_opp"))
        ctx.feed(ev)
        tracker.feed(ev)

    # ---- my-turn 単位の行 ----
    my_turns = sorted(my_turn_starts)
    rows: list[dict] = []
    for i, t in enumerate(my_turns):
        nxt = my_turns[i + 1] if i + 1 < len(my_turns) else None
        d0 = my_turn_starts[t]
        row = {
            "my_turn_index": i, "n_my_turns": len(my_turns),
            "game": rec["meta"]["game_key"], "opponent": rec["meta"]["opponent"],
            "turn": t, "d_start": d0,
            "d_start_next": my_turn_starts[nxt] if nxt else None,
            "next_turn": nxt,
            "ko_last_opp_turn": ko_flag_at_turn.get(t, False),
            "items_blocked": blocked_at_turn.get(t, False),
            "opp_interference": [s.card_id for s in opp_steps.get(t + 1, [])],
            "is_last_my_turn": nxt is None,
        }
        # 実現プラン（方策の情報だけから復元）
        plan = DO.plan_from_decisions(rec, t)
        row["plan"] = [repr(s) for s in plan]
        row["plan_cards"] = sorted(s.card_id for s in plan if s.kind == "play")
        row["plan_abilities"] = sorted(s.card_id for s in plan if s.kind == "ability")
        row["realized_supporter"] = next(
            (s.card_id for s in plan
             if s.kind == "play" and s.card_id in DO.SUPPORTERS_IN_DECK), None)
        # 相手ターンの干渉は「次の自ターンの直前の相手ターン」＝ turn t+1
        steps = ([DO.Step("draw", n=1, note="mandatory")] + plan
                 + opp_steps.get(t + 1, []))
        prizes0 = None
        first_dec = None
        for d in decs:
            if int(d["turn"]) == t:
                cur = d["obs"].get("current") or {}
                if cur and (cur.get("players") or []):
                    first_dec = d
                    me = int(cur["yourIndex"])
                    prizes0 = len(cur["players"][me].get("prize") or [])
                break
        row["prizes_at_start"] = prizes0
        sim = DO.simulate(d0, steps, prizes0 if prizes0 is not None else 6)
        row["pred_strict"] = sim["deck"]
        row["trace"] = sim["trace"]
        # 残りプールから解いた収量での再計算（ターン頭の観測を使う）
        row["pool_consistent"] = None
        row["pred_pool"] = sim["deck"]
        if first_dec is not None:
            pool = DO.remaining_pool(first_dec["obs"])
            row["pool_consistent"] = bool(pool["consistent"])
            row["pool_n"] = pool["pool_n"]
            cst = DO.costs_from_pool(pool)
            row["pool_costs"] = cst
            row["pred_pool"] = DO.simulate(
                d0, steps, prizes0 if prizes0 is not None else 6,
                costs=cst)["deck"]
            # 上界コスト（＝最大消費）で計算した「保守側の下界」。
            # サーチ収量の上界はプールから硬く決まるので、これは山札枚数の
            # **硬い下界**になる（実現プラン条件付き）。片側性を実測で検証する。
            cst_hi = DO.costs_from_pool(pool, "hi")
            row["pool_costs_hi"] = cst_hi
            row["pred_pool_hi"] = DO.simulate(
                d0, steps, prizes0 if prizes0 is not None else 6,
                costs=cst_hi)["deck"]
        row["_steps"] = plan + opp_steps.get(t + 1, [])
        row["first_dec_pos"] = first_dec["pos"] if first_dec else None
        rows.append(row)

    return {
        "rows": rows,
        "sync": {"n": sync_n, "deck_bad": sync_deck_bad, "hand_bad": sync_hand_bad},
        "deckout_turn": deckout_turn,
        "result_reason": result_reason,
        "result_winner": result_winner,
        "side": side,
        "my_turns": my_turns,
        "turn_owner": turn_owner,
        # 山札切れで負けたなら「D_start==0 の自ターン」が最後に来ているはず（自己検査）
        "deckout_my_turn_index": next(
            (i for i, t in enumerate(my_turns) if my_turn_starts[t] == 0), None),
        "last_my_turn_deck": my_turn_starts[my_turns[-1]] if my_turns else None,
    }


# --------------------------------------------------------------- L1b（前向き）

def forward_rows(rec: dict, DO, analysis: dict) -> list[dict]:
    """ターン頭の観測から予測する（配備時と同じ obs-only ＋ 公開ログ追跡）。"""
    side = int(rec["meta"]["side"])
    decs = sorted(rec["decisions"], key=lambda d: d["pos"])
    ctx = DO.DeckoutContext(side)
    by_turn = {r["turn"]: r for r in analysis["rows"]}
    seen_turn: set[int] = set()
    out: list[dict] = []
    for d in decs:
        cur = d["obs"].get("current") or {}
        if not cur or not (cur.get("players") or []):
            continue
        ctx.feed_obs(d["obs"])                      # 配備時と同じ増分供給
        t = int(d["turn"])
        if t in seen_turn or t not in by_turn:
            continue
        seen_turn.add(t)
        row = by_turn[t]
        if row["d_start_next"] is None:
            continue
        me = int(cur["yourIndex"])
        ps = cur["players"][me]
        sup = row["realized_supporter"]
        res = DO.board_resources(d["obs"], ctx)
        pred = DO.predict(res, sup)
        pred_agg = DO.predict(res, sup, aggressive_ability=True)
        risk = DO.deckout_risk(None, ctx=ctx, default_supporter=sup,
                               res_override=res)
        # **後知恵なし版**: 実際に打ったサポートを知らない前提（配備時と同じ）。
        # 上の risk は「実現したサポート選択で条件付け」＝後知恵を含むので、
        # フラグ性能はこちらの数字で読むのが正しい。両方報告する。
        risk_nh = DO.deckout_risk(None, ctx=ctx, default_supporter=None,
                                  res_override=res)
        # ---- f7（NN入力）として実際に配備される構成の計測 ----
        # 推論時は「これから打つサポート」を知らないので supporter_choice=None。
        # ctx（公開ログ追跡）を渡さない構成も測って、配線の要否を判断できるようにする。
        costs_pool = DO.costs_from_pool(res["pool"])
        f7_ctx = DO.predict(res, None, costs=costs_pool,
                            draw_chain_rate=DO.DRAW_CHAIN_RATE)
        res_noctx = DO.board_resources(d["obs"], None)
        f7_noctx = DO.predict(res_noctx, None,
                              costs=DO.costs_from_pool(res_noctx["pool"]),
                              draw_chain_rate=DO.DRAW_CHAIN_RATE)
        risk_noctx = DO.deckout_risk(None, ctx=None, default_supporter=None,
                                     res_override=res_noctx,
                                     costs=DO.costs_from_pool(res_noctx["pool"]),
                                     draw_chain_rate=DO.DRAW_CHAIN_RATE)
        out.append({
            "_res": res, "n_new": pred["n_new_cards"],
            "f7a": f7_ctx["point"],
            "f7b": DO.calibrated_floor(f7_ctx["point"], f7_ctx["n_new_cards"]),
            "f7a_noctx": f7_noctx["point"],
            "f7_risk_noctx": risk_noctx["level"],
            "my_turn_index": row["my_turn_index"],
            "deckout_my_turn_index": analysis["deckout_my_turn_index"],
            "game": row["game"], "opponent": row["opponent"], "turn": t,
            "deck_obs": int(ps.get("deckCount", 0)),
            "hand_obs": int(ps.get("handCount", 0)),
            "d_start": row["d_start"], "actual": row["d_start_next"],
            "point": pred["point"], "point_aggressive": pred_agg["point"],
            "min": pred["min"], "max": pred["max"],
            "realized_supporter": sup,
            "n_items_in_hand": sum(pred["resources"]["items"].values()),
            "items_played": sum(1 for c in row["plan_cards"]
                                if c in DO.ITEMS_IN_DECK),
            "opp_interference": row["opp_interference"],
            "risk_level": risk["level"],
            "risk_level_nohint": risk_nh["level"],
            "risk_nohint_default": risk_nh["default"],
            "risk_default": risk["default"], "risk_min": risk["min"],
            "risk_max": risk["max"],
            "turn_action_count": int(cur.get("turnActionCount", -1)),
            "my_prizes": len(ps.get("prize") or []),
            "opp_prizes": len(cur["players"][1 - me].get("prize") or []),
            "recovery_available": risk_nh["recovery_available"],
            "recovery_best_gain": max([x["gain"] for x in risk_nh["recovery"]],
                                      default=0),
            "risk_max_nohint": risk_nh["max"],
            "ko_last_opp_turn": row["ko_last_opp_turn"],
        })
    return out


# --------------------------------------------------------------- 機構分類

def classify(row: dict, DO, pred_key: str = "pred_pool") -> str:
    """L1a の外れの機構分類（残差の符号 × プランの中身）。"""
    resid = row["d_start_next"] - row[pred_key]
    has_search = any(c in DO.SEARCH_COST for c in row["plan_cards"])
    has_attack_search = any(int(s.split(",")[1]) in DO.ATTACK_SEARCH_COST
                            for s in row["plan"] if s.startswith("Step(attack"))
    if row["opp_interference"]:
        return "相手干渉由来（1080/1217の手札枚数条件）"
    if resid > 0 and (has_search or has_attack_search):
        return "サーチ縮み（対象が山札に無く名目より減らなかった）"
    if resid < 0:
        return "式漏れ（消費を数え落としている）"
    return "未分類"


# --------------------------------------------------------------- 集計

def deck_elements(row: dict, DO) -> list[tuple[str, int]]:
    """そのターンで山札に触った「要素」の列挙（プランから。山札の移動は見ない）。"""
    out: list[tuple[str, int]] = []
    for c in row["plan_cards"]:
        if c in DO.REFRESH_DRAW:
            out.append(("refresh", c))
        elif c in DO.SEARCH_COST:
            out.append(("search", c))
    for c in row["plan_abilities"]:
        if DO.ABILITY_DRAW.get(c, 0) > 0:
            out.append(("ability", c))
    for s in row["plan"]:
        if s.startswith("Step(attack"):
            aid = int(s.split(",")[1])
            if aid in DO.ATTACK_SEARCH_COST:
                out.append(("attack", aid))
    return out


def single_element_census(rows: list[dict], DO) -> dict:
    """**1ターンに山札に触る要素がちょうど1個**のターンだけを集めて、
    その要素の実測コストを直接測る（残差の帰属先が一意になる唯一の切り口）。

    actual_delta = −1（必須ドロー） − cost なので cost = −actual_delta − 1。
    相手干渉があるターンは除く。これは循環していない（プランは方策の情報だけから
    復元し、山札の移動は一切見ていない）。
    """
    cens: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    zero = collections.Counter()
    for r in rows:
        if r["opp_interference"]:
            continue
        delta = r["d_start_next"] - r["d_start"]
        els = deck_elements(r, DO)
        if not els:
            zero[-delta - 1] += 1            # 要素0個 → cost=0 のはず
            continue
        if len(els) != 1:
            continue
        kind, cid = els[0]
        cens[f"{kind}:{cid}"][-delta - 1] += 1
    out = {"no_element": {"n": sum(zero.values()),
                          "cost_hist": dict(sorted(zero.items()))}}
    for k, c in sorted(cens.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        mode = max(c.items(), key=lambda kv: kv[1])[0]
        out[k] = {"n": n, "mode": mode,
                  "mean": round(sum(v * k2 for k2, v in c.items()) / n, 3),
                  "cost_hist": dict(sorted(c.items()))}
    return out


def summarise(rows: list[dict], key: str, pred_key: str, act_key: str) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r[pred_key] == r[act_key])
    lo, hi = wilson(k, n)
    resid = [r[act_key] - r[pred_key] for r in rows]
    m, mlo, mhi = mean_ci([float(x) for x in resid])
    absr = sorted(abs(x) for x in resid)
    return {
        "label": key, "n": n, "exact": k,
        "exact_rate": round(k / n, 5) if n else None,
        "exact_ci95": [round(lo, 5), round(hi, 5)],
        "mean_residual": round(m, 4),
        "mean_residual_ci95": [round(mlo, 4), round(mhi, 4)],
        "abs_residual_p50": absr[n // 2] if n else None,
        "abs_residual_p90": absr[int(n * 0.9)] if n else None,
        "within_1": round(sum(1 for x in resid if abs(x) <= 1) / n, 5) if n else None,
        "residual_hist": dict(sorted(collections.Counter(resid).items())),
    }


def sample_table(all_rows: list[dict], DO, n: int = 5) -> str:
    """関門提出物: 目視用「盤面 → 計算過程 → 予測 vs 実際」の表。

    層化して選ぶ（同じ種類の局面が並ぶと目視の意味がないため）:
      1) リーリエで山札が純増したターン
      2) ジャッジマンを打ったターン
      3) 山札が薄いターン（D_start ≤ 6）
      4) サーチが縮んで外れたターン
      5) 相手の干渉（1080/1217）が飛んできたターン
    """
    def pick(pred):
        for r in all_rows:
            if pred(r):
                return r
        return None

    picks = [
        ("リーリエで純増", pick(lambda r: DO.LILLIE in r["plan_cards"]
                          and r["d_start_next"] > r["d_start"])),
        ("ジャッジマン", pick(lambda r: DO.JUDGE in r["plan_cards"])),
        ("山札が薄い", pick(lambda r: r["d_start"] <= 6)),
        ("サーチ縮みで外れ", pick(lambda r: r["pred_pool"] < r["d_start_next"]
                           and any(c in DO.SEARCH_COST for c in r["plan_cards"]))),
        ("相手の干渉あり", pick(lambda r: r["opp_interference"])),
    ]
    lines = ["## 目視5ターンの計算過程（関門提出物）", "",
             "各行は「1ステップ適用するごとの山札枚数」。`before → after` が式の適用結果で、",
             "最後の `予測` と `実際` が一致していれば式は正しい。", ""]
    for label, r in picks:
        if r is None:
            lines += [f"### {label}: 該当ターンなし", ""]
            continue
        lines += [f"### {label} — {r['game']} 自ターン{r['turn']}"
                  f"（自ターン{r['my_turn_index']+1}／{r['n_my_turns']}）", "",
                  f"- ターン開始時 山札 **{r['d_start']}** 枚 / サイド残"
                  f" {r['prizes_at_start']} / 打った札 {r['plan_cards']}"
                  f" / 使った特性 {r['plan_abilities']}",
                  f"- 残りプール（山札＋サイド）{r.get('pool_n')} 枚 →"
                  f" プールから解いたサーチ収量 {r.get('pool_costs')}", "",
                  "| # | 適用した手 | 前 | 後 | Δ |", "|---|---|---|---|---|"]
        for i, tr in enumerate(r["trace"], 1):
            lines.append(f"| {i} | `{tr['step']}` | {tr['before']} | "
                         f"{tr['after']} | {tr['delta']:+d} |")
        ok = "一致" if r["pred_pool"] == r["d_start_next"] else "**不一致**"
        lines += ["",
                  f"→ 予測（名目）{r['pred_strict']} / 予測（プール）"
                  f"{r['pred_pool']} / **実際 {r['d_start_next']}** … {ok}", ""]
    return "\n".join(lines)


def recovery_census(fwd_rows: list[dict], DO) -> dict:
    """L3 回復可能性センサス（orders REV:2 タスク3）。

    問い: 「山札切れで負けた試合で、警戒が立った時点に回復手段があったか」＝
    **回復優先の行動変更で救えた負けは何件か**。行動変更の期待値の上限を出す。

    2つに分けて数える（混ぜると意味が変わる）:
      (a) **山札切れを避けられたか** … 警戒時点で `max > 0`（生き残る線がある）か、
          かつ山札が純増する回復札（リーリエ/ジャッジマン）が手札にあったか
      (b) **避けたら勝てたのか** … その時点のサイド残（自分 vs 相手）。
          自分が残り1〜2枚で相手が3枚以上なら「勝ち筋があった」。
          自分が6枚残（1枚も取れていない）なら山札切れを避けても**負けは変わらない**
    """
    by_game: dict[str, list[dict]] = collections.defaultdict(list)
    for r in fwd_rows:
        by_game[r["game"]].append(r)
    out: list[dict] = []
    for g, rows in sorted(by_game.items()):
        rows.sort(key=lambda r: r["my_turn_index"])
        if rows[0]["deckout_my_turn_index"] is None:
            continue                      # 山札切れで終わっていない試合
        di = rows[0]["deckout_my_turn_index"]
        warn = next((r for r in rows if r["risk_level_nohint"] != "SAFE"), None)
        crit = next((r for r in rows
                     if r["risk_level_nohint"] == "CRITICAL"), None)
        rec = next((r for r in rows if r["recovery_available"]), None)
        row = {
            "game": g, "opponent": rows[0]["opponent"],
            "split": rows[0]["split"],
            "deckout_my_turn_index": di, "n_my_turns": len(rows),
            "first_warn": None, "first_critical": None,
            "lead_my_turns": None, "lead_critical": None,
            "recovery_at_warn": None, "recovery_gain_at_warn": None,
            "any_recovery_before_deckout": bool(rec),
            "max_at_warn": None,
            "my_prizes_at_warn": None, "opp_prizes_at_warn": None,
            "winnable_at_warn": None,
        }
        if warn is not None:
            row.update({
                "first_warn": warn["my_turn_index"],
                "lead_my_turns": di - warn["my_turn_index"],
                "recovery_at_warn": bool(warn["recovery_available"]),
                "recovery_gain_at_warn": warn["recovery_best_gain"],
                "max_at_warn": warn["risk_max_nohint"],
                "my_prizes_at_warn": warn["my_prizes"],
                "opp_prizes_at_warn": warn["opp_prizes"],
                # 勝ち筋の粗い定義: 自分の残りサイド ≤ 相手の残りサイド
                "winnable_at_warn": bool(warn["my_prizes"] <= warn["opp_prizes"]),
                # 厳しめの勝ち筋: 自分が既に2枚以上取っていて、かつ相手より先行
                "winnable_strict": bool(warn["my_prizes"] <= warn["opp_prizes"]
                                        and warn["my_prizes"] <= 4),
                "hand_at_warn": warn["hand_obs"],
                "deck_at_warn": warn["deck_obs"],
                "level_at_warn": warn["risk_level_nohint"],
            })
        if crit is not None:
            row["first_critical"] = crit["my_turn_index"]
            row["lead_critical"] = di - crit["my_turn_index"]
            row["recovery_at_critical"] = bool(crit["recovery_available"])
        out.append(row)

    det = [r for r in out if r["first_warn"] is not None]
    leads = sorted(r["lead_my_turns"] for r in det)
    saveable = [r for r in det if r["recovery_at_warn"]]
    winnable = [r for r in det if r["winnable_at_warn"]]
    both = [r for r in det if r["recovery_at_warn"] and r["winnable_at_warn"]]
    both_strict = [r for r in det
                   if r["recovery_at_warn"] and r.get("winnable_strict")]
    rec_rows = [r for r in det if r["recovery_at_warn"]]
    norec = [r for r in det if not r["recovery_at_warn"]]
    return {
        "n_deckout_games": len(out),
        "n_detected": len(det),
        "detect_rate": round(len(det) / len(out), 4) if out else None,
        "lead_my_turns": {"p50": leads[len(leads) // 2] if leads else None,
                          "min": leads[0] if leads else None,
                          "max": leads[-1] if leads else None},
        "recovery_at_first_warning": {
            "n": len(saveable),
            "rate": round(len(saveable) / len(det), 4) if det else None,
            "ci95": [round(x, 4) for x in wilson(len(saveable), len(det))],
        },
        "any_recovery_before_deckout": sum(
            1 for r in out if r["any_recovery_before_deckout"]),
        "winnable_at_first_warning": {
            "n": len(winnable),
            "rate": round(len(winnable) / len(det), 4) if det else None,
            "ci95": [round(x, 4) for x in wilson(len(winnable), len(det))],
        },
        "saveable_and_winnable": {
            "n": len(both),
            "rate": round(len(both) / len(out), 4) if out else None,
            "ci95": [round(x, 4) for x in wilson(len(both), len(out))],
        },
        "saveable_and_winnable_strict": {
            "n": len(both_strict),
            "rate": round(len(both_strict) / len(out), 4) if out else None,
            "ci95": [round(x, 4) for x in wilson(len(both_strict), len(out))],
        },
        # 機構: 回復札が使えるのは「手札が詰まっている」ときで、それは
        # 「盤面が回っていない＝サイドを1枚も取れていない」ときと一致する
        "mechanism_recovery_vs_prizes": {
            "recovery_rows": len(rec_rows),
            "my_prizes_when_recovery": sorted(r["my_prizes_at_warn"]
                                              for r in rec_rows),
            "my_prizes_when_no_recovery": sorted(r["my_prizes_at_warn"]
                                                 for r in norec),
            "hand_when_recovery": sorted(r.get("hand_at_warn") or 0
                                         for r in rec_rows),
            "hand_when_no_recovery": sorted(r.get("hand_at_warn") or 0
                                            for r in norec),
        },
        "level_at_first_warning": dict(collections.Counter(
            r.get("level_at_warn") for r in det)),
        "detail": out,
    }


def pair_eval_context(path: Path) -> dict:
    """8,100ペア側 236敗の文脈（集計のみ。生obsが無いのでオラクルは回せない）。

    ここで測れるのは「その負けが山札切れを避ければ勝てたのか」の上限だけ。
    それでも行動変更の期待値を見積もるには十分な情報である。
    """
    if not path.exists():
        return {"available": False, "path": str(path)}
    r = json.loads(path.read_text())
    base = [g for g in r.get("games", []) if g.get("arm") == "base"]
    dl = [g for g in base if g.get("deckout_loss")]
    cross = collections.Counter()
    for g in dl:
        mine = 6 - int(g["prizes_taken"])      # 自分が勝つのに必要な残り
        theirs = 6 - int(g["prizes_lost"])     # 相手が勝つのに必要な残り
        cross[(mine, theirs)] += 1
    winnable = sum(v for (m, t), v in cross.items() if m <= t)
    hopeless = sum(v for (m, t), v in cross.items() if m == 6)
    return {
        "available": True, "n_games": len(base), "n_deckout_loss": len(dl),
        "rate": round(len(dl) / len(base), 5) if base else None,
        "by_opponent": dict(collections.Counter(
            g["opponent"] for g in dl).most_common()),
        "my_turns_median": sorted(g["my_turns"] for g in dl)[len(dl) // 2]
        if dl else None,
        "prize_need_cross_tab": {f"mine{m}_theirs{t}": v
                                 for (m, t), v in sorted(cross.items())},
        "winnable_when_deckout_avoided": {
            "n": winnable,
            "rate": round(winnable / len(dl), 4) if dl else None,
            "ci95": [round(x, 4) for x in wilson(winnable, len(dl))],
        },
        "hopeless_zero_prizes_taken": hopeless,
        "my_deck_min_is_zero_for_all": all(int(g["my_deck_min"]) == 0 for g in dl),
    }


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import deckout_oracle as DO

    files = battery.game_files(DATA)
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else len(files)
    files = files[:n_games]
    print(f"レベル1検証: {len(files)} 試合", flush=True)

    all_rows: list[dict] = []
    fwd_rows: list[dict] = []
    sync = {"n": 0, "deck_bad": 0, "hand_bad": 0}
    deckout_games: list[dict] = []
    ability_ids = collections.Counter()
    play_ids = collections.Counter()
    unfair_cond_ok = unfair_cond_n = 0
    fez_cond_ok = fez_cond_n = 0

    for gi, f in enumerate(files):
        rec = battery.load_game(f)
        an = analyse_game(rec, DO)
        for k in sync:
            sync[k] += an["sync"][k]
        for r in an["rows"]:
            for c in r["plan_abilities"]:
                ability_ids[c] += 1
            for c in r["plan_cards"]:
                play_ids[c] += 1
            # 自己検査: 条件付きカードの使用条件が公開ログ復元と整合するか
            if DO.UNFAIR_STAMP in r["plan_cards"]:
                unfair_cond_n += 1
                unfair_cond_ok += int(bool(r["ko_last_opp_turn"]))
            if DO.FEZANDIPITI_EX in r["plan_abilities"]:
                fez_cond_n += 1
                fez_cond_ok += int(bool(r["ko_last_opp_turn"]))
        all_rows += [r for r in an["rows"] if r["d_start_next"] is not None]
        fwd_rows += forward_rows(rec, DO, an)
        if an["result_reason"] == DO.RESULT_REASON_DECKOUT:
            deckout_games.append({
                "game": rec["meta"]["game_key"],
                "opponent": rec["meta"]["opponent"],
                "i_lost": an["result_winner"] != an["side"],
                "deckout_turn": an["deckout_turn"],
                "last_my_turns": [
                    {"turn": r["turn"], "d_start": r["d_start"],
                     "plan": r["plan_cards"], "abilities": r["plan_abilities"]}
                    for r in an["rows"][-3:]],
            })
        if (gi + 1) % 200 == 0:
            print(f"  {gi+1}/{len(files)} 試合  my-turn行 {len(all_rows)}", flush=True)

    # ---------------- 要素センサス（train 分割のみで校正）----------------
    for r in all_rows:
        r["split"] = battery.split_of(r["game"])
    for r in fwd_rows:
        r["split"] = battery.split_of(r["game"])
    train_rows = [r for r in all_rows if r["split"] == "train"]
    census = single_element_census(train_rows, DO)
    census_all = single_element_census(all_rows, DO)
    # 実測最頻値の表（train のみ・n≥20 の要素だけ採用）
    emp_costs = dict(DO.SEARCH_COST)
    for k, v in census.items():
        if k == "no_element" or v["n"] < 20:
            continue
        kind, cid = k.split(":")
        if kind == "search":
            emp_costs[int(cid)] = v["mode"]

    # 実測コストで L1a を測り直す（式の名目値 vs 実測最頻値）
    for r in all_rows:
        steps = [DO.Step("draw", n=1)]
        for s in r["_steps"]:
            steps.append(s)
        r["pred_emp"] = DO.simulate(
            r["d_start"], steps,
            r["prizes_at_start"] if r["prizes_at_start"] is not None else 6,
            costs=emp_costs)["deck"]

    # ---------------- L1a ----------------
    l1a = summarise(all_rows, "L1a-strict(名目)", "pred_strict", "d_start_next")
    l1a_emp = summarise(all_rows, "L1a-empirical-cost", "pred_emp", "d_start_next")
    l1a_pool = summarise(all_rows, "L1a-pool(残りプールの期待値)",
                         "pred_pool", "d_start_next")
    l1a_hi = summarise(all_rows, "L1a-pool-hi(保守側＝山札枚数の下界)",
                       "pred_pool_hi", "d_start_next")
    one_sided = {
        "nominal": {"n": len(all_rows),
                    "violations": sum(1 for r in all_rows
                                      if r["d_start_next"] < r["pred_strict"])},
        "pool_hi": {"n": len(all_rows),
                    "violations": sum(1 for r in all_rows
                                      if r["d_start_next"] < r["pred_pool_hi"])},
        "pool_point": {"n": len(all_rows),
                       "violations": sum(1 for r in all_rows
                                         if r["d_start_next"] < r["pred_pool"])},
    }
    l1a_test = summarise([r for r in all_rows if r["split"] == "test"],
                         "L1a-pool(test)", "pred_pool", "d_start_next")
    mism = [r for r in all_rows if r["pred_pool"] != r["d_start_next"]]
    mech = collections.Counter(classify(r, DO, "pred_pool") for r in mism)
    mech_strict = collections.Counter(
        classify(r, DO, "pred_strict") for r in all_rows
        if r["pred_strict"] != r["d_start_next"])
    by_opp = {}
    for opp in sorted({r["opponent"] for r in all_rows}):
        sub = [r for r in all_rows if r["opponent"] == opp]
        by_opp[opp] = summarise(sub, opp, "pred_pool", "d_start_next")
    pool_ok = sum(1 for r in all_rows if r["pool_consistent"])

    # ---------------- L1b ----------------
    # 実測コスト表での再予測（obs を再訪せず res から計算する）
    for r in fwd_rows:
        pool_costs = DO.costs_from_pool(r["_res"]["pool"])
        r["pool_consistent"] = bool(r["_res"]["pool"]["consistent"])
        p2 = DO.predict(r["_res"], r["realized_supporter"], costs=pool_costs)
        r["point_emp_raw"] = p2["point"]
        r["n_new"] = DO.cards_entering_hand(r["_res"], r["realized_supporter"],
                                            pool_costs)
        r["min_emp"], r["max_emp"] = p2["min"], p2["max"]
        lo_costs = DO.costs_from_pool(r["_res"]["pool"], "hi")   # 最も消費する
        hi_costs = DO.costs_from_pool(r["_res"]["pool"], "lo")   # 最も消費しない
        r["min"] = DO.predict(r["_res"], r["realized_supporter"],
                              costs=lo_costs)["min"]
        r["max"] = DO.predict(r["_res"], r["realized_supporter"],
                              costs=hi_costs)["max"]
    # ドロー連鎖率を train 分割だけで格子探索（test へ漏らさない）
    rate_grid = [round(0.05 * i, 2) for i in range(0, 13)]
    tr = [r for r in fwd_rows if r["split"] == "train"]
    rate_scan = []
    for rate in rate_grid:
        k = sum(1 for r in tr
                if max(0, r["point_emp_raw"] - int(round(rate * r["n_new"])))
                == r["actual"])
        rate_scan.append({"rate": rate, "train_exact": k,
                          "train_rate": round(k / len(tr), 4) if tr else None})
    best_rate = max(rate_scan, key=lambda d: d["train_exact"])["rate"]
    for r in fwd_rows:
        r["point_v2"] = max(0, r["point_emp_raw"]
                            - int(round(best_rate * r["n_new"])))

    l1b = summarise(fwd_rows, "L1b-point(名目・prereg既定)", "point", "actual")
    l1b_agg = summarise(fwd_rows, "L1b-point-aggressive", "point_aggressive", "actual")
    l1b_v2 = summarise(fwd_rows, "L1b-point-v2(実測コスト＋ドロー連鎖)",
                       "point_v2", "actual")
    l1b_v2_test = summarise([r for r in fwd_rows if r["split"] == "test"],
                            "L1b-point-v2(test)", "point_v2", "actual")
    cov = sum(1 for r in fwd_rows if r["min"] <= r["actual"] <= r["max"])
    cov_lo, cov_hi = wilson(cov, len(fwd_rows))
    over = [r for r in fwd_rows if r["actual"] > r["max"]]
    under = [r for r in fwd_rows if r["actual"] < r["min"]]
    widths = sorted(r["max"] - r["min"] for r in fwd_rows)
    thin = [r for r in fwd_rows if r["deck_obs"] <= 10]
    l1b_thin = summarise(thin, "L1b-point-v2(deck<=10)", "point_v2", "actual") \
        if thin else None
    cov_thin = (sum(1 for r in thin if r["min"] <= r["actual"] <= r["max"]) / len(thin)
                if thin else None)
    l1b_by_opp = {opp: summarise([r for r in fwd_rows if r["opponent"] == opp],
                                 opp, "point_v2", "actual")
                  for opp in sorted({r["opponent"] for r in fwd_rows})}
    # リスク判定の分布（L2 の設計材料。ここでは分布だけ見る）
    risk_dist = collections.Counter(r["risk_level"] for r in fwd_rows)
    risk_actual = collections.defaultdict(lambda: collections.Counter())
    for r in fwd_rows:
        risk_actual[r["risk_level"]]["deckout" if r["actual"] <= 0 else "alive"] += 1

    # ---------------- 校正済み予測区間（ユーザー仕様「min/max で束縛」への回答）----
    # 論理的な下界は**存在しない**（ターン中に引いた札を打てば山札はいくらでも減る）。
    # そこで train 分割の残差分位点で校正した予測区間を作り、test で被覆を測る。
    # 「硬い上界」（何も打たない線）とは別物なので名前を分けて報告する。
    def bucket(r: dict) -> str:
        n = r["n_new"]
        return "0" if n == 0 else ("1-3" if n <= 3 else ("4-6" if n <= 6 else "7+"))

    q_by_bucket: dict[str, tuple[int, int]] = {}
    tr_rows = [r for r in fwd_rows if r["split"] == "train"]
    for b in ("0", "1-3", "4-6", "7+"):
        sub = [r for r in tr_rows if bucket(r) == b]
        if not sub:
            q_by_bucket[b] = (0, 0)
            continue
        q_over = sorted(max(0, r["point_v2"] - r["actual"]) for r in sub)
        q_under = sorted(max(0, r["actual"] - r["point_v2"]) for r in sub)
        i = max(0, int(math.ceil(0.99 * len(sub))) - 1)
        q_by_bucket[b] = (q_over[i], q_under[i])
    for r in fwd_rows:
        lo_q, hi_q = q_by_bucket[bucket(r)]
        r["cal_lo"] = max(0, r["point_v2"] - lo_q)
        # 上側は `max` で切らない（`max` 自体が硬い上界ではない＝ターン中に引いた
        # サポートを打てるので破れる。実測57件／うち45件は相手干渉）
        r["cal_hi"] = r["point_v2"] + hi_q

    def cal_cov(rows: list[dict]) -> dict:
        n = len(rows)
        k = sum(1 for r in rows if r["cal_lo"] <= r["actual"] <= r["cal_hi"])
        w = sorted(r["cal_hi"] - r["cal_lo"] for r in rows)
        return {"n": n, "covered": k,
                "rate": round(k / n, 5) if n else None,
                "ci95": [round(x, 5) for x in wilson(k, n)],
                "width_p50": w[n // 2] if n else None,
                "width_p90": w[int(n * 0.9)] if n else None}

    calibrated = {
        "quantiles_train": {k: list(v) for k, v in q_by_bucket.items()},
        "all": cal_cov(fwd_rows),
        "test": cal_cov([r for r in fwd_rows if r["split"] == "test"]),
        "thin_deck_le10": cal_cov([r for r in fwd_rows if r["deck_obs"] <= 10]),
        "thin_deck_le5": cal_cov([r for r in fwd_rows if r["deck_obs"] <= 5]),
        "by_opponent": {opp: cal_cov([r for r in fwd_rows
                                      if r["opponent"] == opp])
                        for opp in sorted({r["opponent"] for r in fwd_rows})},
    }

    # ---------------- 二値判定（本当に効く量）----------------
    # 「次の自ターン開始時に山札0か」を当てられるか。点予測の完全一致より、
    # 実運用ではこの符号だけが行動を変える。
    def confusion(pred_fn, name: str) -> dict:
        tp = fp = fn = tn = 0
        for r in fwd_rows:
            a = (r["actual"] == 0)
            p = bool(pred_fn(r))
            tp += (a and p)
            fp += ((not a) and p)
            fn += (a and (not p))
            tn += ((not a) and (not p))
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        return {"signal": name, "n": len(fwd_rows), "tp": tp, "fp": fp,
                "fn": fn, "tn": tn,
                "precision": round(prec, 4) if prec is not None else None,
                "recall": round(rec, 4) if rec is not None else None,
                "precision_ci95": [round(x, 4) for x in wilson(tp, tp + fp)]
                if (tp + fp) else None,
                "recall_ci95": [round(x, 4) for x in wilson(tp, tp + fn)]
                if (tp + fn) else None}

    binary = [
        confusion(lambda r: r["point_v2"] <= 0, "point_v2 <= 0"),
        confusion(lambda r: r["point"] <= 0, "point(名目) <= 0"),
        confusion(lambda r: r["min"] <= 0, "min <= 0（最悪線が死ぬ）"),
        confusion(lambda r: r["max"] <= 0, "max <= 0（回避不能）"),
        confusion(lambda r: r["risk_level"] in ("CRITICAL", "ACT_NOW"),
                  "risk_level ∈ {CRITICAL, ACT_NOW}"),
        confusion(lambda r: r["risk_level"] != "SAFE",
                  "risk_level != SAFE（3段どれか・後知恵あり）"),
        confusion(lambda r: r["risk_level_nohint"] != "SAFE",
                  "risk_level != SAFE（**後知恵なし**）"),
        confusion(lambda r: r["risk_level_nohint"] in ("CRITICAL", "ACT_NOW"),
                  "risk ∈ {CRITICAL,ACT_NOW}（**後知恵なし**）"),
    ] + [confusion(lambda r, k=k: r["deck_obs"] <= k,
                   f"deck_obs <= {k}（素朴な代理）") for k in (1, 2, 3, 4, 5, 8)]

    # ---------------- L2 の目標値を決めるためのプレビュー（train 分割のみ）--------
    # 目標を「測ってから決める」ことを避けるため、**train 分割の山札切れ試合だけ**を
    # 見て提案する。L2 本測定は承認後に test を含めて行う（prereg 準拠）。
    l2_prev: dict = {"note": "train分割のみ・L2の目標値提案用", "games": []}
    for g in sorted({r["game"] for r in fwd_rows
                     if r["split"] == "train" and r["deckout_my_turn_index"] is not None}):
        rows_g = sorted([r for r in fwd_rows if r["game"] == g],
                        key=lambda r: r["my_turn_index"])
        if not rows_g:
            continue
        di = rows_g[0]["deckout_my_turn_index"]
        first = {}
        for sig, fn2 in (("point_v2<=0", lambda r: r["point_v2"] <= 0),
                         ("min<=0", lambda r: r["min"] <= 0),
                         ("risk_ACT_NOW", lambda r: r["risk_level"] in
                          ("CRITICAL", "ACT_NOW")),
                         ("deck<=3", lambda r: r["deck_obs"] <= 3)):
            hit = [r["my_turn_index"] for r in rows_g if fn2(r)]
            first[sig] = (di - min(hit)) if hit else None
        l2_prev["games"].append({"game": g, "opponent": rows_g[0]["opponent"],
                                 "deckout_my_turn_index": di,
                                 "lead_my_turns": first})
    lead_stats = {}
    for sig in ("point_v2<=0", "min<=0", "risk_ACT_NOW", "deck<=3"):
        vals = [g["lead_my_turns"][sig] for g in l2_prev["games"]
                if g["lead_my_turns"][sig] is not None]
        vals.sort()
        lead_stats[sig] = {"n_detected": len(vals),
                           "n_games": len(l2_prev["games"]),
                           "lead_p50": vals[len(vals) // 2] if vals else None,
                           "lead_max": vals[-1] if vals else None}
    l2_prev["lead_stats"] = lead_stats

    # ---------------- 境界仕様の不変条件（C1 の検証層4が参照する契約）----------
    # 実盤面を無作為に取り、観測山札枚数だけを 0..60 まで掃引して
    # (1) フラグが単調非増加 (2) 閾値以下でだけ立つ を確認する。
    # 掃引はプールとコスト表を観測時の値に固定して行う（deckCount だけ書き換えると
    # プール整合が崩れてコスト表が名目へ落ちるため。C1へ渡す注意事項）。
    boundary_check = {"n_boards": 0, "monotone_nonsafe_fail": 0,
                      "monotone_critical_fail": 0, "threshold_consistent_fail": 0,
                      "examples": []}
    step = max(1, len(fwd_rows) // 300)
    for r in fwd_rows[::step]:
        res = r["_res"]
        costs = DO.costs_from_pool(res["pool"])
        curve = []
        for dcount in range(0, 61):
            r2 = dict(res)
            r2["deck"] = dcount
            lv = DO.deckout_risk(None, ctx=None, default_supporter=None,
                                 res_override=r2, costs=costs,
                                 draw_chain_rate=DO.DRAW_CHAIN_RATE)["level"]
            curve.append((dcount, int(lv != "SAFE"), int(lv == "CRITICAL")))
        boundary_check["n_boards"] += 1
        mono_ns = all(curve[i][1] >= curve[i + 1][1] for i in range(len(curve) - 1))
        mono_cr = all(curve[i][2] >= curve[i + 1][2] for i in range(len(curve) - 1))
        boundary_check["monotone_nonsafe_fail"] += (not mono_ns)
        boundary_check["monotone_critical_fail"] += (not mono_cr)
        thr_ns = max([c[0] for c in curve if c[1]], default=-1)
        thr_cr = max([c[0] for c in curve if c[2]], default=-1)
        ok = all(c[1] == int(c[0] <= thr_ns) for c in curve) and \
             all(c[2] == int(c[0] <= thr_cr) for c in curve)
        boundary_check["threshold_consistent_fail"] += (not ok)
        if len(boundary_check["examples"]) < 6:
            boundary_check["examples"].append(
                {"game": r["game"], "turn": r["turn"], "deck_obs": r["deck_obs"],
                 "hand_obs": r["hand_obs"], "threshold_nonsafe": thr_ns,
                 "threshold_critical": thr_cr})

    # ---------------- f7 特徴の実測（配備構成＝サポート未知）----------------
    f7 = {
        "note": "推論時と同じ構成（supporter_choice=None・プールコスト・連鎖率0.10）",
        "f7a_point": summarise(fwd_rows, "f7a(サポート未知・ctxあり)", "f7a", "actual"),
        "f7a_point_noctx": summarise(fwd_rows, "f7a(ctxなし)", "f7a_noctx", "actual"),
        "f7a_thin_le10": summarise([r for r in fwd_rows if r["deck_obs"] <= 10],
                                   "f7a(山札<=10)", "f7a", "actual"),
        "f7a_thin_le5": summarise([r for r in fwd_rows if r["deck_obs"] <= 5],
                                  "f7a(山札<=5)", "f7a", "actual"),
        "f7b_floor": {
            "n": len(fwd_rows),
            "below_floor": sum(1 for r in fwd_rows if r["actual"] < r["f7b"]),
            "rate": round(sum(1 for r in fwd_rows if r["actual"] < r["f7b"])
                          / len(fwd_rows), 5) if fwd_rows else None,
            "below_floor_thin_le10": sum(1 for r in fwd_rows
                                         if r["deck_obs"] <= 10
                                         and r["actual"] < r["f7b"]),
            "n_thin_le10": sum(1 for r in fwd_rows if r["deck_obs"] <= 10),
            # **決定的な列**: 「床>0（安全と言った）のに実際は山札切れ」＝誤保証
            "false_assurance": sum(1 for r in fwd_rows
                                   if r["f7b"] > 0 and r["actual"] <= 0),
            "floor_positive_rate_thin_le10": round(
                sum(1 for r in fwd_rows if r["deck_obs"] <= 10 and r["f7b"] > 0)
                / max(1, sum(1 for r in fwd_rows if r["deck_obs"] <= 10)), 4),
        },
        "f7c_f7d_ctx": [
            confusion(lambda r: r["risk_level_nohint"] != "SAFE", "f7c(ctxあり)"),
            confusion(lambda r: r["risk_level_nohint"] == "CRITICAL", "f7d(ctxあり)"),
        ],
        "f7c_f7d_noctx": [
            confusion(lambda r: r["f7_risk_noctx"] != "SAFE", "f7c(ctxなし)"),
            confusion(lambda r: r["f7_risk_noctx"] == "CRITICAL", "f7d(ctxなし)"),
        ],
        "boundary_invariants": boundary_check,
        "ctx_effect_on_flags": {
            "level_changed": sum(1 for r in fwd_rows
                                 if r["risk_level_nohint"] != r["f7_risk_noctx"]),
            "n": len(fwd_rows),
        },
    }

    report = {
        "n_games": len(files),
        "f7_features": f7,
        "self_check": {
            "deck_hand_sync": sync,
            "deck_sync_mismatch_rate": round(sync["deck_bad"] / sync["n"], 6)
            if sync["n"] else None,
            "unfair_stamp_condition": {"n": unfair_cond_n, "ok": unfair_cond_ok},
            "fezandipiti_condition": {"n": fez_cond_n, "ok": fez_cond_ok},
            "ability_card_ids_seen": dict(ability_ids.most_common()),
            "play_card_ids_seen": dict(play_ids.most_common()),
        },
        "single_element_census_train": census,
        "single_element_census_all": census_all,
        "empirical_search_cost": {str(k): v for k, v in sorted(emp_costs.items())},
        "nominal_search_cost": {str(k): v for k, v in sorted(DO.SEARCH_COST.items())},
        "L1a_strict": l1a,
        "L1a_empirical": l1a_emp,
        "L1a_pool": l1a_pool,
        "L1a_pool_hi": l1a_hi,
        "L1a_one_sidedness": one_sided,
        "L1a_pool_test": l1a_test,
        "pool_consistent": {"n": len(all_rows), "ok": pool_ok,
                            "rate": round(pool_ok / len(all_rows), 5)
                            if all_rows else None},
        "L1a_mismatch_mechanisms": dict(mech.most_common()),
        "L1a_mismatch_mechanisms_strict": dict(mech_strict.most_common()),
        "L1a_by_opponent": by_opp,
        "L1a_mismatch_examples": [
            {k: r[k] for k in ("game", "turn", "d_start", "d_start_next",
                               "pred_strict", "pred_pool", "plan_cards",
                               "plan_abilities", "opp_interference",
                               "prizes_at_start", "pool_consistent",
                               "pool_costs")}
            for r in mism[:40]],
        "L1b_point": l1b,
        "L1b_point_aggressive": l1b_agg,
        "L1b_point_v2": l1b_v2,
        "L1b_point_v2_test": l1b_v2_test,
        "L1b_draw_chain_rate": {"selected": best_rate, "scan": rate_scan},
        "L1b_interval_coverage": {
            "n": len(fwd_rows), "covered": cov,
            "rate": round(cov / len(fwd_rows), 5) if fwd_rows else None,
            "ci95": [round(cov_lo, 5), round(cov_hi, 5)],
            "width_p50": widths[len(widths) // 2] if widths else None,
            "width_p90": widths[int(len(widths) * 0.9)] if widths else None,
            "width_mean": round(sum(widths) / len(widths), 3) if widths else None,
            "above_max": len(over), "below_min": len(under),
            "above_max_rate": round(len(over) / len(fwd_rows), 5) if fwd_rows else None,
            "below_min_rate": round(len(under) / len(fwd_rows), 5) if fwd_rows else None,
            "above_max_with_opp_interference": sum(
                1 for r in over if r["opp_interference"]),
            "above_max_examples": [
                {k: r[k] for k in ("game", "turn", "deck_obs", "hand_obs",
                                   "actual", "max", "realized_supporter",
                                   "opp_interference")} for r in over[:20]],
            "below_min_examples": [
                {k: r[k] for k in ("game", "turn", "deck_obs", "hand_obs",
                                   "actual", "min", "point", "realized_supporter",
                                   "n_items_in_hand", "items_played")}
                for r in under[:20]],
        },
        "L1b_thin_deck": {"summary": l1b_thin, "coverage": cov_thin,
                          "n": len(thin)},
        "L1b_by_opponent": l1b_by_opp,
        "risk_level_distribution": dict(risk_dist),
        "risk_level_nohint_distribution": dict(
            collections.Counter(r["risk_level_nohint"] for r in fwd_rows)),
        "risk_level_nohint_vs_actual": {
            k: dict(v) for k, v in
            {lv: collections.Counter(
                "deckout" if r["actual"] <= 0 else "alive"
                for r in fwd_rows if r["risk_level_nohint"] == lv)
             for lv in sorted({r["risk_level_nohint"] for r in fwd_rows})}.items()},
        "risk_level_vs_actual": {k: dict(v) for k, v in risk_actual.items()},
        "L1b_calibrated_interval": calibrated,
        "L1b_binary_deckout": binary,
        "L2_preview_train_only": l2_prev,
        "deckout_games": {"n": len(deckout_games),
                          "detail": deckout_games},
    }
    # ---------------- L3 センサス ----------------
    census3 = recovery_census(fwd_rows, DO)
    pair_ctx = pair_eval_context(_HERE / "results/eval/pathA-v5.json")
    (OUT / "deckout_oracle_census.json").write_text(json.dumps(
        {"part_a_oracle_900games": census3,
         "part_b_pair_eval_context_8100": pair_ctx},
        ensure_ascii=False, indent=1, default=str))
    print(f"\n[L3センサス] 山札切れ試合 {census3['n_deckout_games']}件・"
          f"検知 {census3['n_detected']}件（先行 p50={census3['lead_my_turns']['p50']}"
          f" max={census3['lead_my_turns']['max']} 自ターン）")
    print(f"[L3センサス] 警戒時点に回復札あり "
          f"{census3['recovery_at_first_warning']['n']}/{census3['n_detected']} "
          f"= {census3['recovery_at_first_warning']['rate']} "
          f"{census3['recovery_at_first_warning']['ci95']}")
    print(f"[L3センサス] 警戒時点で勝ち筋あり(自サイド残≤相手) "
          f"{census3['winnable_at_first_warning']['n']}/{census3['n_detected']}"
          f" / **救えて勝てた可能性 {census3['saveable_and_winnable']['n']}/"
          f"{census3['n_deckout_games']} = "
          f"{census3['saveable_and_winnable']['rate']}** / "
          f"厳しめ定義では {census3['saveable_and_winnable_strict']['n']}/"
          f"{census3['n_deckout_games']}")
    mv = census3["mechanism_recovery_vs_prizes"]
    print(f"[L3機構    ] 回復札あり時の自サイド残 {mv['my_prizes_when_recovery']} / "
          f"手札 {mv['hand_when_recovery']}")
    if pair_ctx.get("available"):
        print(f"[L3文脈8100] 山札切れ負け {pair_ctx['n_deckout_loss']}/"
              f"{pair_ctx['n_games']} = {100*pair_ctx['rate']:.2f}% / "
              f"避けたら勝てた見込み {pair_ctx['winnable_when_deckout_avoided']['n']}"
              f"件 ({pair_ctx['winnable_when_deckout_avoided']['rate']}) / "
              f"サイド0枚のまま負け {pair_ctx['hopeless_zero_prizes_taken']}件")

    (OUT / "deckout_oracle_level1_samples.md").write_text(
        sample_table(all_rows, DO))
    p = OUT / "deckout_oracle_level1.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))

    # 目視用の詳細行（L1b の外れ）
    miss = [{k: v for k, v in r.items() if not k.startswith("_")}
            for r in fwd_rows if r["point_v2"] != r["actual"]]
    (OUT / "deckout_oracle_level1_misses.json").write_text(
        json.dumps(miss[:500], ensure_ascii=False, indent=1, default=str))

    print(f"\n[L1a-名目  ] 一致 {l1a['exact']}/{l1a['n']} = "
          f"{100*l1a['exact_rate']:.2f}% CI{[round(100*x,2) for x in l1a['exact_ci95']]}")
    print(f"[L1a-プール] 一致 {l1a_pool['exact']}/{l1a_pool['n']} = "
          f"{100*l1a_pool['exact_rate']:.2f}% "
          f"CI{[round(100*x,2) for x in l1a_pool['exact_ci95']]} "
          f"(test {100*l1a_test['exact_rate']:.2f}%) "
          f"プール整合 {pool_ok}/{len(all_rows)}")
    for k, v in mech.most_common():
        print(f"   {k}: {v}")
    print(f"[L1a-emp   ] 一致 {l1a_emp['exact']}/{l1a_emp['n']} = "
          f"{100*l1a_emp['exact_rate']:.2f}% "
          f"(test {100*l1a_test['exact_rate']:.2f}%)  実測コスト表={emp_costs}")
    print(f"[L1b-point ] 名目 {100*l1b['exact_rate']:.2f}% / "
          f"v2(rate={best_rate}) {100*l1b_v2['exact_rate']:.2f}% "
          f"(test {100*l1b_v2_test['exact_rate']:.2f}%)")
    print(f"[L1b-区間  ] 被覆 {100*cov/len(fwd_rows):.2f}%  "
          f"上界超え {len(over)}({sum(1 for r in over if r['opp_interference'])}件は相手干渉) "
          f"下界割れ {len(under)}  幅 p50={widths[len(widths)//2]}")
    print(f"[校正区間  ] 全体 {100*calibrated['all']['rate']:.2f}% "
          f"test {100*calibrated['test']['rate']:.2f}% "
          f"薄い山札(<=10) {100*calibrated['thin_deck_le10']['rate']:.2f}% "
          f"幅p50={calibrated['all']['width_p50']} "
          f"分位点={calibrated['quantiles_train']}")
    for k in ("f7a_point", "f7a_point_noctx", "f7a_thin_le10", "f7a_thin_le5"):
        v = f7[k]
        print(f"[f7        ] {v['label']:28s} 一致{100*v['exact_rate']:.2f}% "
              f"±1枚{100*v['within_1']:.1f}% 平均残差{v['mean_residual']}")
    print(f"[f7        ] 床割れ {f7['f7b_floor']['below_floor']}/"
          f"{f7['f7b_floor']['n']} "
          f"(山札<=10では {f7['f7b_floor']['below_floor_thin_le10']}/"
          f"{f7['f7b_floor']['n_thin_le10']}) "
          f"**誤保証 {f7['f7b_floor']['false_assurance']}件**  "
          f"ctxでフラグが変わる件数 {f7['ctx_effect_on_flags']['level_changed']}")
    print(f"[境界      ] 盤面{boundary_check['n_boards']}枚を0..60枚で掃引: "
          f"単調性違反 非SAFE {boundary_check['monotone_nonsafe_fail']} / "
          f"CRITICAL {boundary_check['monotone_critical_fail']} / "
          f"閾値整合違反 {boundary_check['threshold_consistent_fail']}")
    for b in f7["f7c_f7d_ctx"] + f7["f7c_f7d_noctx"]:
        print(f"[f7二値    ] {b['signal']:16s} 適合{b['precision']} 再現{b['recall']} "
              f"(tp{b['tp']} fp{b['fp']} fn{b['fn']})")
    for b in binary:
        print(f"[二値      ] {b['signal']:34s} 適合{b['precision']} 再現{b['recall']} "
              f"(tp{b['tp']} fp{b['fp']} fn{b['fn']})")
    print(f"[L2preview ] {json.dumps(lead_stats, ensure_ascii=False)}")
    print(f"[同期検査  ] 山札ずれ {sync['deck_bad']}/{sync['n']} / "
          f"手札ずれ {sync['hand_bad']}/{sync['n']}")
    print(f"保存: {p}")


if __name__ == "__main__":
    main()
