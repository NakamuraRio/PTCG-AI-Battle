#!/usr/bin/env python
"""@legacy9 の不確実性実測（盤面読みライン C2 / docs/board_reading/orders/C2.md）。

評価軸 @legacy9（9対面固定）に「読む価値のある不確実性」がどれだけ残っているかを
実測し、軸拡張（多デッキ相手プール造成）の要否判断の材料を出す。

サブコマンド:
  t1t2    教師ルールベース(HydrapplePathA) vs @legacy9 を回し、
          T1: ターン別の型同定曲線（公開情報だけで相手が9体のどれか絞れるか）
          T2: 型内の不確実性（相手行動列のばらつき・スイング札の手札保持の予測不能性)
          を1試合1レコードで results/board_reading/axis_uncertainty.json へ書く。
  report  axis_uncertainty.json を集計して axis_uncertainty.md を書く。
  t3      _topband_stage の全リプレイをアーキタイプ分類し、実メタ分布と
          @legacy9 のカバー率を axis_meta_coverage.json/md へ書く。

T1 の判定器は NN ではなく**多重集合の包含**による単純ルール:
  公開された相手カードの多重集合 M_t（ターンtまで）に対し、
  候補 = { d ∈ legacy9 : M_t ⊆ d のデッキリスト(60枚) }。
  カードの多重度は serial（1試合内で物理カードごとに一意）で数えるため、
  同名カードの見間違いによる過剰計数は起きない。

公開情報の定義（リーク防止の設計）:
  - 相手の公開ゾーン（active/bench/discard）は**全ステップの観測**から拾う
    （どちらの席に配られた観測でも、これらのゾーンは公開で内容が同じ）。
  - ログ（logs）と looking/stadium は**自席に配られた観測だけ**から拾う。
    SDK はログを受信者ごとにマスク済み（実測: 相手のドロー type5 は cardId 無し、
    公開移動 type6 のみ cardId 付き）で、自席分だけ使えば原理的にリークしない。
  - select["deck"]（サーチ開示）は行動者の私的情報なので**使わない**。

既知の限界（意図的な設計）:
  - 相手ターン中の transient 開示（サーチ公開→山に戻る等）は、自席へのログ配達が
    次の自ターンになるため、first_seen が最大1ターン遅れて記録される
    （盤面ゾーンに残る通常の公開はステップ単位で遅延なし）。同定曲線は
    その分だけ悲観側（=候補が多い側）に振れる。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

POOL_YAML = "configs/opponent_pool.yaml"
LEGACY9 = [
    "mega_lucario", "ionos", "dragapult", "mega_abomasnow",
    "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
    "bc_mega_kangaskhan", "bc_rockets_mewtwo",
]
# ボス級スイング札（相手のベンチを強制的に呼び出す「gust」効果）。
# JP_Card_Data.csv の名前一致で同定: 1182=ボスの指令 / 1088=プライムキャッチャー /
# 1124=ポケモンキャッチャー。@legacy9 では 6/9 デッキがボスの指令のみ採用。
SWING_IDS = {1182, 1088, 1124}
MAX_TURN = 50  # ターン別スナップショットの上限（実測の平均は12前後）


# --------------------------------------------------------------------------
# デッキリスト
# --------------------------------------------------------------------------
def load_named_decklists(names: list[str],
                         pool_path: str = POOL_YAML) -> dict[str, Counter]:
    """任意の相手名リストのデッキリスト（カードID→枚数）。

    相手ロード（opponent_pool.load_any_opponent）と同じ出典から読む:
    bc: / rulebase: / kaihara_rulebase: 節の deck パス、それ以外は
    opponents/<name>/deck.csv（公式4種）。
    """
    import yaml

    spec = yaml.safe_load((ROOT / pool_path).read_text()) or {}
    declared: dict[str, str] = {}
    for section in ("bc", "rulebase", "kaihara_rulebase"):
        for item in (spec.get(section) or []):
            declared[str(item["name"])] = str(item["deck"])
    out: dict[str, Counter] = {}
    for name in names:
        path = (ROOT / declared[name] if name in declared
                else ROOT / "opponents" / name / "deck.csv")
        ids = [int(x) for x in path.read_text().split() if x.strip()]
        if len(ids) != 60:
            raise ValueError(f"{name}: deck size {len(ids)} != 60")
        out[name] = Counter(ids)
    return out


def load_legacy9_decklists(pool_path: str = POOL_YAML) -> dict[str, Counter]:
    """9対面のデッキリスト（カードID→枚数）。相手ロードと同じ出典から読む。"""
    return load_named_decklists(LEGACY9, pool_path)


# --------------------------------------------------------------------------
# T1/T2 ワーカ（1シャード = 1対面 × count試合）
# --------------------------------------------------------------------------
def _reveal_from_logs(ev: dict) -> list[tuple[int, int]]:
    """相手イベントから (serial, cardId) の開示ペアを取り出す。

    *Target / *Before は相手のカードとは限らない（攻撃対象は自分側）ので使わない。
    cardIdActive/cardIdBench（にげる・入れ替え）は同一プレイヤーのカード。
    """
    pairs = []
    for id_key, serial_key in (("cardId", "serial"),
                               ("cardIdActive", "serialActive"),
                               ("cardIdBench", "serialBench"),
                               ("cardIdAfter", "serialAfter")):
        cid, ser = ev.get(id_key), ev.get(serial_key)
        if cid and ser is not None:
            pairs.append((int(ser), int(cid)))
    return pairs


def _encode_action(obs: dict, chosen: list[int]) -> list:
    """相手の1決定を盤面意味（生indexではなくカードID）でエンコードする。"""
    from ptcg_rl.soft_distill_v3.features import _card_at, _source_ref, _target_ref

    cur, sel = obs["current"], obs["select"]
    me = int(cur["yourIndex"])
    items = []
    for idx in chosen:
        opts = sel.get("option") or []
        opt = opts[idx] if 0 <= idx < len(opts) else {}
        sp, sa, si = _source_ref(opt, me)
        src = _card_at(cur, sp, sa, si, sel)
        tref = _target_ref(opt, me)
        tgt = _card_at(cur, tref[0], tref[1], tref[2], sel) if tref else None
        items.append([
            int(opt.get("type", 0) or 0),
            int((src or {}).get("id", 0) or 0),
            int((tgt or {}).get("id", 0) or 0),
            int(opt.get("number") or opt.get("count") or 0),
        ])
    return [int(sel.get("type", 0) or 0), int(sel.get("context", 0) or 0), items]


def run_shard_t1t2(opponent: str, start: int, count: int,
                   deck: str = "HydrapplePathA", rulebase_dir: str = "rulebase",
                   pool_path: str = POOL_YAML, max_steps: int = 20000) -> list[dict]:
    """教師 vs opponent を count 試合回し、1試合1レコードで返す。"""
    import torch

    torch.set_num_threads(1)

    from eval_rulebase_pool import _load_rulebase
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    our_deck, our_policy = _load_rulebase(deck, rulebase_dir)
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=pool_path)
    decklists = load_legacy9_decklists(pool_path)
    swing_ids = set(SWING_IDS) & set(decklists[opponent])

    records = []
    for j in range(count):
        i = start + j
        side = i % 2                 # 教師のスロット（先攻ではない）
        opp_slot = 1 - side
        for pol in (our_policy, opp_policy):
            if hasattr(pol, "reset"):
                pol.reset()

        game = PTCGGame(our_deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else our_deck)
        obs = game.reset()
        steps = 0
        we_went_first = None

        # 公開情報アキュムレータ: (serial) -> (cardId, first_seen_turn)
        revealed: dict[int, tuple[int, int]] = {}
        opp_actions: list[dict] = []          # {"turn": t, "a": encoded}
        boss_records: list[dict] = []         # 相手ターン開始時の手札 ground truth
        boss_seen_turn = -1

        def note(serial: int, cid: int, turn: int) -> None:
            if serial not in revealed:
                revealed[serial] = (cid, turn)

        while not game.is_terminal() and steps < max_steps:
            cur = obs.get("current") or {}
            turn = int(cur.get("turn", 0))
            me = int(cur.get("yourIndex", 0))
            if we_went_first is None and int(cur.get("firstPlayer", -1)) >= 0:
                we_went_first = (int(cur["firstPlayer"]) == side)

            # --- 公開ゾーン（全ステップ・どちらの席の観測でも公開） ---
            players = cur.get("players") or []
            if opp_slot < len(players):
                ps = players[opp_slot]
                for zone in ("active", "bench", "discard"):
                    for c in (ps.get(zone) or []):
                        if isinstance(c, dict) and c.get("id") and c.get("serial") is not None:
                            note(int(c["serial"]), int(c["id"]), turn)

            # --- 自席に配られた観測だけ: マスク済みログ / looking / stadium ---
            if me == side:
                for ev in (obs.get("logs") or []):
                    if ev.get("playerIndex") == opp_slot:
                        for ser, cid in _reveal_from_logs(ev):
                            note(ser, cid, turn)
                for c in (cur.get("looking") or []) + (cur.get("stadium") or []):
                    if (isinstance(c, dict) and c.get("id")
                            and c.get("serial") is not None
                            and c.get("playerIndex") == opp_slot):
                        note(int(c["serial"]), int(c["id"]), turn)

            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue

            if game.acting_player == side:
                obs = game.step(our_policy(obs))
            else:
                # 相手ターン開始時の手札 ground truth（相手自身の観測から）
                if turn > boss_seen_turn and opp_slot < len(players):
                    boss_seen_turn = turn
                    hand = [int(c["id"]) for c in (players[opp_slot].get("hand") or [])
                            if isinstance(c, dict) and c.get("id")]
                    spent = sum(1 for (cid, ft) in revealed.values()
                                if cid in swing_ids)
                    boss_records.append({
                        "turn": turn,
                        "has_swing": (any(c in swing_ids for c in hand)
                                      if swing_ids else None),
                        "n_swing": sum(1 for c in hand if c in swing_ids),
                        "hand_count": len(hand),
                        "deck_count": int(players[opp_slot].get("deckCount", 0) or 0),
                        "spent_public": spent,
                    })
                chosen = opp_policy(obs)
                opp_actions.append({"turn": turn, "a": _encode_action(obs, chosen)})
                obs = game.step(chosen)
            steps += 1

        winner = game.winner()
        total_turns = int(game.current["turn"]) if game.current else 0
        game.finish()

        # --- ターン別の候補集合（多重集合包含） ---
        t_end = min(total_turns, MAX_TURN)
        per_turn = []
        true_violations = []
        for t in range(1, t_end + 1):
            m = Counter()
            for cid, ft in revealed.values():
                if ft <= t:
                    m[cid] += 1
            cands = [n for n, dl in decklists.items()
                     if all(dl.get(cid, 0) >= k for cid, k in m.items())]
            if opponent not in cands:
                true_violations.append(t)
            per_turn.append({
                "turn": t,
                "n_candidates": len(cands),
                "candidates": cands,
                "n_revealed": sum(m.values()),
                "n_revealed_distinct": len(m),
            })

        records.append({
            "opponent": opponent,
            "index": i,
            "side": side,
            "went_first": bool(we_went_first),
            "result": "D" if winner < 0 else ("W" if winner == side else "L"),
            "turns": total_turns,
            "steps": steps,
            "per_turn": per_turn,
            "true_deck_violations": true_violations,
            "swing_ids": sorted(swing_ids),
            "boss_records": boss_records,
            "opp_actions": opp_actions,
            "revealed_final": sorted(
                Counter(cid for cid, _ in revealed.values()).items()),
        })
    return records


def cmd_t1t2(args: argparse.Namespace) -> None:
    t0 = time.time()
    opponents = ([o.strip() for o in args.opponents.split(",") if o.strip()]
                 if args.opponents else list(LEGACY9))
    unknown = set(opponents) - set(LEGACY9)
    if unknown:
        raise SystemExit(f"@legacy9 に無い相手: {unknown}")

    tasks = []
    for name in opponents:
        s = 0
        while s < args.games:
            n = min(args.shard_games, args.games - s)
            tasks.append((name, s, n))
            s += n

    print(f"=== T1/T2: 教師({args.rulebase_dir}) vs {len(opponents)}対面 × "
          f"{args.games}試合 / {args.workers}ワーカ {len(tasks)}シャード ===",
          flush=True)
    all_records: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_shard_t1t2, name, s, n,
                          args.deck, args.rulebase_dir): (name, s, n)
                for (name, s, n) in tasks}
        for fut in as_completed(futs):
            name, s, n = futs[fut]
            try:
                recs = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [ERROR] {name} shard@{s}: {e}", flush=True)
                continue
            all_records.extend(recs)
            done += 1
            viol = sum(len(r["true_deck_violations"]) for r in recs)
            print(f"  [{done}/{len(tasks)}] {name} shard@{s} ({n}戦) "
                  f"sanity違反={viol}", flush=True)

    out = {
        "meta": {
            "deck": args.deck, "rulebase_dir": args.rulebase_dir,
            "opponents": opponents, "games_per_opponent": args.games,
            "pool": POOL_YAML, "swing_ids": sorted(SWING_IDS),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "n_records": len(all_records),
        },
        "records": all_records,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(all_records)}試合を保存: {path} "
          f"({time.time() - t0:.1f}秒)", flush=True)


# --------------------------------------------------------------------------
# 集計（report）
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def entropy_bits(counts: list[int]) -> float:
    n = sum(counts)
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in counts if c)


def bern_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _load_card_names() -> tuple[dict[int, str], dict[int, str]]:
    """カードID → (名前, 進化段階/種類)。静的解析セクション用。"""
    import csv

    names: dict[int, str] = {}
    stages: dict[int, str] = {}
    with open(ROOT / "data/raw/JP_Card_Data.csv", newline="",
              encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["カード ID"].isdigit():
                cid = int(row["カード ID"])
                names[cid] = row["カード名"]
                stages[cid] = row["ポケモンの進化の段階/エネルギー・トレーナーズの種類"]
    return names, stages


def _static_analysis_lines(decklists: dict[str, Counter]) -> tuple[list[str], dict]:
    """デッキリストの静的解析（親の追加要求1）。

    T1の実測より強い証拠: 「たねポケモンが9デッキ間で1種も共有されていない」なら、
    セットアップの公開だけで型が一意確定することが**構造として**言える
    （450試合の帰納ではなく証明）。
    """
    names, stages = _load_card_names()
    lines = ["## T0. デッキリスト静的解析（実測に先立つ構造の証明）", ""]
    js: dict = {"per_deck": {}, "top_shared_pairs": []}

    n_pool = len(decklists)
    lines.append(f"各デッキの識別札（{n_pool}体中そのデッキにしか入っていないカード種）と、"
                 "たねポケモンの識別性:")
    lines.append("")
    lines.append("| 対面 | 識別札(種) | たね(種) | うち識別たね | 識別たねの内訳 |")
    lines.append("|---|---|---|---|---|")
    for a, dl in decklists.items():
        others: set[int] = set()
        for b, dlb in decklists.items():
            if b != a:
                others |= set(dlb)
        uniq = [c for c in dl if c not in others]
        basics = [c for c in dl if stages.get(c, "") == "ポケモン/たね"]
        uniq_basics = [c for c in basics if c not in others]
        js["per_deck"][a] = {
            "unique_kinds": len(uniq), "basic_kinds": len(basics),
            "unique_basic_kinds": len(uniq_basics),
            "unique_basics": [names.get(c, str(c)) for c in uniq_basics],
        }
        lines.append(f"| {a} | {len(uniq)} | {len(basics)} | {len(uniq_basics)} | "
                     f"{'、'.join(names.get(c, str(c)) for c in uniq_basics)} |")
    lines.append("")

    all_unique = all(v["basic_kinds"] == v["unique_basic_kinds"]
                     for v in js["per_deck"].values())
    js["all_basics_unique"] = all_unique
    if all_unique:
        lines.append(f"**たねポケモンは{n_pool}デッキ間で1種も共有されていない**（全デッキの"
                     "全たねが識別札）。したがって、相手がバトル場にたねを出した瞬間"
                     "（ターン1のセットアップ公開）に型は一意確定する。これは試合数に"
                     "よらない構造的性質であり、T1の実測はその追認である。")
    else:
        lines.append("**たねを共有するデッキが存在する** — 該当デッキはたね公開だけ"
                     "では型が一意確定しない（進化・トレーナーズの差で割れるまで遅れる）:")
        lines.append("")
        js["shared_basics"] = []
        for a, dl in decklists.items():
            basics = [c for c in dl if stages.get(c, "") == "ポケモン/たね"]
            for c in basics:
                holders = [b for b, dlb in decklists.items()
                           if b != a and c in dlb]
                if holders and a < min(holders):  # 同じ共有を1回だけ書く
                    js["shared_basics"].append(
                        {"card": names.get(c, str(c)),
                         "decks": [a] + sorted(holders)})
                    lines.append(f"- {names.get(c, str(c))}: "
                                 f"{a} / {'、'.join(sorted(holders))}")
    lines.append("")

    if all_unique:
        lines.append("多重集合として共有が大きいペア（共有はトレーナーズ/基本エネルギーに"
                     "限られる。ポケモンを1枚公開すれば型が割れる）:")
    else:
        lines.append("多重集合として共有が大きいペア（このプールでは**ポケモンの共有を"
                     "含む**ペアがある点に注意）:")
    lines.append("")
    lines.append("| ペア | 共有枚数/60 | 共有カードの内訳（上位） |")
    lines.append("|---|---|---|")
    ns = list(decklists)
    pairs = []
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            inter = decklists[ns[i]] & decklists[ns[j]]
            pairs.append((sum(inter.values()), ns[i], ns[j], inter))
    pairs.sort(key=lambda x: -x[0])
    for total, a, b, inter in pairs[:8]:
        detail = "、".join(
            f"{names.get(c, str(c))}×{k}"
            for c, k in sorted(inter.items(), key=lambda t: -t[1])[:5])
        js["top_shared_pairs"].append(
            {"pair": [a, b], "shared_cards": total,
             "breakdown": {names.get(c, str(c)): k for c, k in inter.items()}})
        lines.append(f"| {a} ↔ {b} | {total} | {detail} |")
    lines.append("")
    return lines, js


def _snapshot_at(rec: dict, t: int) -> dict | None:
    """ターンtのスナップショット。試合が t 以前に終了していれば最終値を返す。"""
    pt = rec["per_turn"]
    if not pt:
        return None
    if t <= len(pt):
        return pt[t - 1]
    return pt[-1]


def cmd_report(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.src).read_text())
    records = data["records"]
    opponents = data["meta"]["opponents"]
    n_pool = len(LEGACY9)
    prior_bits = math.log2(n_pool)

    lines = []
    lines.append("# @legacy9 不確実性実測（T1/T2）")
    lines.append("")
    lines.append(f"- 生データ: `{args.src}`（1試合1レコード）")
    lines.append(f"- 教師: {data['meta']['deck']}/{data['meta']['rulebase_dir']} "
                 f"vs {len(opponents)}対面 × {data['meta']['games_per_opponent']}試合 "
                 f"= {data['meta']['n_records']}試合")
    lines.append(f"- 事前エントロピー: log2({n_pool}) = {prior_bits:.2f} bit（9対面均等）")
    lines.append(f"- 測定日: {data['meta']['date']} / "
                 f"所要 {data['meta']['elapsed_sec']}秒")
    lines.append("")

    # sanity
    viol = [(r["opponent"], r["index"], r["true_deck_violations"])
            for r in records if r["true_deck_violations"]]
    lines.append(f"## sanity（真デッキが候補から落ちた試合）: {len(viol)}件"
                 + ("" if not viol else " ← **判定器バグの疑い。本測定は無効**"))
    for v in viol[:10]:
        lines.append(f"- {v[0]} #{v[1]}: turns {v[2]}")
    lines.append("")

    # ---- T0: 静的解析（親の追加要求1） ----
    decklists = load_legacy9_decklists()
    static_lines, static_json = _static_analysis_lines(decklists)
    lines.extend(static_lines)

    # ---- T1: ターン別同定曲線（carried-forward: 終局後は最終値で固定） ----
    lines.append("## T1. 型同定曲線（ターン t 終了時点の公開情報）")
    lines.append("")
    lines.append("carried-forward 集計（t より早く終局した試合は最終値を保持）。"
                 "alive n = t 時点で未終局の試合数。")
    lines.append("")
    lines.append("| t | n(alive) | 平均候補数 | 一意確定率 [95%CI] | 残存bit | 平均開示枚数 |")
    lines.append("|---|---|---|---|---|---|")
    max_t = min(max((r["turns"] for r in records), default=0), MAX_TURN)
    t1_json = []
    for t in range(1, max_t + 1):
        snaps = [(_snapshot_at(r, t), r) for r in records]
        snaps = [(s, r) for s, r in snaps if s is not None]
        n = len(snaps)
        alive = sum(1 for s, r in snaps if r["turns"] >= t)
        if n == 0:
            continue
        mean_c = sum(s["n_candidates"] for s, _ in snaps) / n
        uniq = sum(1 for s, _ in snaps if s["n_candidates"] == 1)
        lo, hi = wilson(uniq, n)
        mean_bits = sum(math.log2(max(s["n_candidates"], 1)) for s, _ in snaps) / n
        mean_rev = sum(s["n_revealed"] for s, _ in snaps) / n
        t1_json.append({
            "turn": t, "n": n, "n_alive": alive, "mean_candidates": mean_c,
            "unique_rate": uniq / n, "unique_ci95": [lo, hi],
            "mean_residual_bits": mean_bits, "mean_revealed": mean_rev,
        })
        lines.append(f"| {t} | {alive} | {mean_c:.2f} | "
                     f"{uniq / n:.1%} [{lo:.1%}, {hi:.1%}] | "
                     f"{mean_bits:.2f} | {mean_rev:.1f} |")
    lines.append("")

    # 対面別: 一意確定したターンの分布
    lines.append("### 対面別: 一意確定ターン（中央値）と終局時の残存候補")
    lines.append("")
    lines.append("| 対面 | n | 一意確定した試合 | 確定ターン中央値 | 終局時も複数候補だった率 | 最頻の混同集合 |")
    lines.append("|---|---|---|---|---|---|")
    ident_json = {}
    for name in opponents:
        rs = [r for r in records if r["opponent"] == name]
        uniq_turns = []
        end_multi = 0
        confusion = Counter()
        for r in rs:
            ut = next((s["turn"] for s in r["per_turn"] if s["n_candidates"] == 1),
                      None)
            if ut is not None:
                uniq_turns.append(ut)
            final = r["per_turn"][-1] if r["per_turn"] else None
            if final and final["n_candidates"] > 1:
                end_multi += 1
                confusion[tuple(sorted(final["candidates"]))] += 1
        uniq_turns.sort()
        med = uniq_turns[len(uniq_turns) // 2] if uniq_turns else None
        top_conf = confusion.most_common(1)
        ident_json[name] = {
            "n": len(rs), "n_unique": len(uniq_turns),
            "median_unique_turn": med,
            "end_multi_rate": end_multi / len(rs) if rs else None,
            "top_confusion_sets": [
                {"set": list(s), "count": c} for s, c in confusion.most_common(3)],
        }
        lines.append(
            f"| {name} | {len(rs)} | {len(uniq_turns)} | {med} | "
            f"{end_multi / len(rs):.1%} | "
            f"{'/'.join(top_conf[0][0]) + f' ×{top_conf[0][1]}' if top_conf else '—'} |")
    lines.append("")

    # ---- T2a: 相手行動列のばらつき ----
    lines.append("## T2a. 型内の不確実性 — 相手行動列のばらつき")
    lines.append("")
    lines.append("相手の k 番目の自ターンまでの行動列（ターン1以降・セットアップ除く）の"
                 "ユニーク数とプラグイン・エントロピー。fine = 決定列をカードIDまで"
                 "解決した粒度 / coarse = 選択タイプの骨格だけの粒度。"
                 "上限は log2(n)。ユニーク数が n に張り付いた場合、エントロピーは"
                 "下限値でしかない（実態はさらに大きい）。")
    lines.append("")
    lines.append("| 対面 | n | fine k=1: uniq · H | k=2 | k=3 "
                 "| coarse k=1 | k=2 | k=3 | 上限 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    t2a_json = {}
    for name in opponents:
        rs = [r for r in records if r["opponent"] == name]
        cells_fine, cells_coarse = [], []
        t2a_json[name] = {}
        for gran in ("fine", "coarse"):
            for k in (1, 2, 3):
                prefixes = Counter()
                for r in rs:
                    opp_turns = sorted({a["turn"] for a in r["opp_actions"]
                                        if a["turn"] >= 1})
                    if len(opp_turns) < k:
                        continue
                    cut = opp_turns[k - 1]
                    acts = [a["a"] for a in r["opp_actions"]
                            if 1 <= a["turn"] <= cut]
                    if gran == "coarse":
                        acts = [[a[0], a[1], [it[0] for it in a[2]]]
                                for a in acts]
                    prefixes[json.dumps(acts)] += 1
                n = sum(prefixes.values())
                h = entropy_bits(list(prefixes.values()))
                t2a_json[name][f"{gran}_k{k}"] = {
                    "n": n, "unique": len(prefixes), "entropy_bits": h}
                (cells_fine if gran == "fine" else cells_coarse).append(
                    f"{len(prefixes)}/{n} · {h:.2f}")
        nn = t2a_json[name]["fine_k1"]["n"]
        lines.append(f"| {name} | {nn} | " + " | ".join(cells_fine) + " | "
                     + " | ".join(cells_coarse)
                     + f" | {math.log2(nn) if nn else 0:.2f} |")
    lines.append("")

    # ---- T2b: スイング札の手札保持の予測不能性 ----
    lines.append("## T2b. スイング札（ボスの指令等）の手札保持")
    lines.append("")
    lines.append("相手ターン開始時に手札にスイング札があるか（ground truth は相手席の"
                 "観測から取得）。H(has) が「型を知っていても残る不確実性」。"
                 "H(has|公開済み消費枚数) との差が、公開情報の追跡で削れる量。")
    lines.append("")
    lines.append("| 対面 | スイング枚数 | n(観測点) | P(保持) [95%CI] | H(has) bit | H(has\\|spent) bit | MI bit |")
    lines.append("|---|---|---|---|---|---|---|")
    t2b_json = {}
    decklists = load_legacy9_decklists()
    for name in opponents:
        rs = [r for r in records if r["opponent"] == name]
        n_swing_deck = sum(decklists[name].get(c, 0) for c in SWING_IDS)
        obs_pts = [b for r in rs for b in r["boss_records"]
                   if b["has_swing"] is not None and b["turn"] >= 2]
        if not obs_pts:
            t2b_json[name] = {"n": 0, "swing_copies": n_swing_deck}
            lines.append(f"| {name} | {n_swing_deck} | 0 | — | — | — | — |")
            continue
        n = len(obs_pts)
        k = sum(1 for b in obs_pts if b["has_swing"])
        p = k / n
        lo, hi = wilson(k, n)
        h = bern_entropy(p)
        by_spent = defaultdict(list)
        for b in obs_pts:
            by_spent[min(b["spent_public"], 4)].append(1 if b["has_swing"] else 0)
        h_cond = sum(len(v) / n * bern_entropy(sum(v) / len(v))
                     for v in by_spent.values())
        t2b_json[name] = {
            "n": n, "swing_copies": n_swing_deck, "p_has": p,
            "p_ci95": [lo, hi], "h_has_bits": h, "h_cond_spent_bits": h_cond,
            "mi_spent_bits": h - h_cond,
            "by_turn": _t2b_by_turn(obs_pts),
        }
        lines.append(f"| {name} | {n_swing_deck} | {n} | {p:.1%} "
                     f"[{lo:.1%}, {hi:.1%}] | {h:.3f} | {h_cond:.3f} | "
                     f"{h - h_cond:.3f} |")
    lines.append("")
    lines.append("（観測点は相手ターン2以降の各ターン開始時。スイング0枚の対面"
                 "（ionos / mega_abomasnow / bc_rockets_mewtwo）は測定対象外）")
    lines.append("")

    # ---- T2b プール版（親の追加要求2）: L2プローブの「読める余地」上限見積り ----
    lines.append("### T2b-pooled. 9対面プール（スイング採用6対面の全観測点）")
    lines.append("")
    pooled_pts = [b for r in records for b in r["boss_records"]
                  if b["has_swing"] is not None and b["turn"] >= 2]
    t2b_pooled: dict = {"n": len(pooled_pts)}
    if pooled_pts:
        n = len(pooled_pts)
        p = sum(1 for b in pooled_pts if b["has_swing"]) / n
        h_marg = bern_entropy(p)
        bands = [(2, 3, "T2-3"), (4, 6, "T4-6"), (7, 999, "T7+")]

        def band_of(t: int) -> str:
            return next(lbl for lo_, hi_, lbl in bands if lo_ <= t <= hi_)

        cells = defaultdict(list)
        for b in pooled_pts:
            cells[(band_of(b["turn"]), min(b["spent_public"], 4))].append(
                1 if b["has_swing"] else 0)
        h_cond = sum(len(v) / n * bern_entropy(sum(v) / len(v))
                     for v in cells.values())
        t2b_pooled.update({
            "p_has": p, "h_marginal_bits": h_marg,
            "h_cond_spent_band_bits": h_cond, "mi_bits": h_marg - h_cond,
            "cells": [{"band": k[0], "spent": k[1], "n": len(v),
                       "p_has": sum(v) / len(v)}
                      for k, v in sorted(cells.items())],
        })
        lines.append(f"- 観測点 n={n} / P(保持)={p:.1%} / **H(has)={h_marg:.3f} bit**")
        lines.append(f"- H(has | 公開消費枚数, ターン帯)={h_cond:.3f} bit / "
                     f"**MI={h_marg - h_cond:.3f} bit**")
        lines.append("")
        lines.append("公開情報（消費枚数の追跡＋ターン帯）だけで削れるのは MI 分のみで、"
                     "残る H(has|·) が「デッキリスト知識＋公開追跡を超えて読む余地」の"
                     "上限見積り。層2 L2 プローブの到達目標はこの値を超えられない。")
        lines.append("")
        lines.append("| ターン帯 | 公開消費 | n | P(保持) |")
        lines.append("|---|---|---|---|")
        for c in t2b_pooled["cells"]:
            lines.append(f"| {c['band']} | {c['spent']} | {c['n']} | "
                         f"{c['p_has']:.1%} |")
        lines.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "prior_bits": prior_bits,
        "sanity_violations": len(viol),
        "t0_static_analysis": static_json,
        "t1_curve": t1_json,
        "t1_per_opponent": ident_json,
        "t2a_action_variety": t2a_json,
        "t2b_swing_hold": t2b_json,
        "t2b_pooled": t2b_pooled,
    }
    if args.out_summary:
        Path(args.out_summary).write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"レポート: {out_md}", flush=True)


def _t2b_by_turn(obs_pts: list[dict]) -> list[dict]:
    by_turn = defaultdict(list)
    for b in obs_pts:
        by_turn[b["turn"]].append(1 if b["has_swing"] else 0)
    out = []
    for t in sorted(by_turn):
        v = by_turn[t]
        p = sum(v) / len(v)
        out.append({"turn": t, "n": len(v), "p_has": p,
                    "h_bits": bern_entropy(p)})
    return out


# --------------------------------------------------------------------------
# T3: 実メタ分布と @legacy9 カバー率
# --------------------------------------------------------------------------
def _classify_one(path_str: str) -> list[dict] | None:
    """1リプレイの両スロットのデッキを (fingerprint, deck) で返す。"""
    from ptcg_rl.data.kaggle_episodes import deck_fingerprint, extract_decklists

    try:
        ep = json.loads(Path(path_str).read_text())
    except (json.JSONDecodeError, OSError):
        return None
    decks = extract_decklists(ep)
    out = []
    for i, d in enumerate(decks):
        if d is None:
            continue
        out.append({"slot": i, "fingerprint": deck_fingerprint(d),
                    "deck": list(d)})
    return out


def cmd_t3(args: argparse.Namespace) -> None:
    from deck_archetype_census import archetype_of, load_card_meta

    t0 = time.time()
    stage = Path(args.stage)
    files = sorted(stage.glob("episode-*-replay.json"))
    if args.limit:
        files = files[:args.limit]
    print(f"=== T3: {stage} の {len(files)}試合を分類 ===", flush=True)

    cards = load_card_meta(ROOT / "data/raw/JP_Card_Data.csv")

    # fingerprint -> deck（同一構築は1回だけラベル付け）
    fp_deck: dict[str, tuple[int, ...]] = {}
    fp_slots = Counter()
    n_ep = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_classify_one, [str(p) for p in files], chunksize=16):
            n_ep += 1
            if n_ep % 2000 == 0:
                print(f"  parsed {n_ep}/{len(files)}", flush=True)
            if not res:
                n_fail += 1
                continue
            for r in res:
                fp_slots[r["fingerprint"]] += 1
                if r["fingerprint"] not in fp_deck:
                    fp_deck[r["fingerprint"]] = tuple(r["deck"])

    fp_label = {fp: archetype_of(d, cards) for fp, d in fp_deck.items()}

    # 集計（デッキスロット単位 = 遭遇シェア）
    total_slots = sum(fp_slots.values())
    by_pair = Counter()
    by_primary = Counter()
    for fp, n in fp_slots.items():
        primary, pair, _ = fp_label[fp]
        by_pair[pair] += n
        by_primary[primary] += n

    # @legacy9 のラベル
    legacy = load_legacy9_decklists()
    legacy_labels = {}
    for name, dl in legacy.items():
        deck_flat = tuple(sorted(c for c, k in dl.items() for _ in range(k)))
        primary, pair, detail = archetype_of(deck_flat, cards)
        from ptcg_rl.data.kaggle_episodes import deck_fingerprint
        legacy_labels[name] = {
            "primary": primary, "pair": pair,
            "fingerprint": deck_fingerprint(deck_flat),
            "key_cards": detail[:3],
        }

    legacy_pairs = {v["pair"] for v in legacy_labels.values()}
    legacy_primaries = {v["primary"] for v in legacy_labels.values()}
    legacy_fps = {v["fingerprint"] for v in legacy_labels.values()}
    cover_pair = sum(n for p, n in by_pair.items() if p in legacy_pairs)
    cover_primary = sum(n for p, n in by_primary.items() if p in legacy_primaries)
    cover_fp = sum(n for fp, n in fp_slots.items() if fp in legacy_fps)

    report = {
        "meta": {
            "stage": str(stage), "n_files": len(files), "n_parse_fail": n_fail,
            "n_deck_slots": total_slots, "n_distinct_builds": len(fp_deck),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "note": "スロット単位の遭遇シェア（1試合=2スロット。教師側スロットも"
                    "含むため、上位帯コーパスの性質上その分のバイアスがある）",
        },
        "top_pairs": [{"pair": p, "slots": n, "share": n / total_slots}
                      for p, n in by_pair.most_common(40)],
        "top_primaries": [{"primary": p, "slots": n, "share": n / total_slots}
                          for p, n in by_primary.most_common(40)],
        # 全構築の台帳（他プールのカバー率を再パースなしで計算するため。t4 が使う）
        "builds": [{"fingerprint": fp, "slots": n,
                    "primary": fp_label[fp][0], "pair": fp_label[fp][1]}
                   for fp, n in fp_slots.most_common()],
        "legacy9_labels": legacy_labels,
        "coverage": {
            "by_pair": cover_pair / total_slots if total_slots else 0,
            "by_primary": cover_primary / total_slots if total_slots else 0,
            "by_exact_fingerprint": cover_fp / total_slots if total_slots else 0,
        },
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    # markdown
    lines = ["# 実メタ分布と @legacy9 カバー率（T3）", ""]
    m = report["meta"]
    lines.append(f"- コーパス: `{m['stage']}` {m['n_files']}試合 "
                 f"(parse失敗 {m['n_parse_fail']}) → {m['n_deck_slots']}スロット / "
                 f"{m['n_distinct_builds']}構築")
    lines.append(f"- {m['note']}")
    lines.append("")
    lines.append("## 上位20アーキタイプ（pair = 主軸2体）")
    lines.append("")
    lines.append("| # | pair | スロット数 | シェア | @legacy9該当 |")
    lines.append("|---|---|---|---|---|")
    for i, row in enumerate(report["top_pairs"][:20], 1):
        hit = [k for k, v in legacy_labels.items() if v["pair"] == row["pair"]]
        lines.append(f"| {i} | {row['pair']} | {row['slots']} | "
                     f"{row['share']:.1%} | {'/'.join(hit) if hit else '—'} |")
    lines.append("")
    c = report["coverage"]
    lines.append("## @legacy9 のカバー率（スロット・シェア基準）")
    lines.append("")
    lines.append(f"- pair（主軸2体）一致: **{c['by_pair']:.1%}**")
    lines.append(f"- primary（主軸1体）一致: **{c['by_primary']:.1%}**")
    lines.append(f"- 完全同一構築（fingerprint）: **{c['by_exact_fingerprint']:.1%}**")
    lines.append("")
    lines.append("## @legacy9 各対面のラベル")
    lines.append("")
    lines.append("| 対面 | primary | pair | key cards |")
    lines.append("|---|---|---|---|")
    for name, v in legacy_labels.items():
        lines.append(f"| {name} | {v['primary']} | {v['pair']} | "
                     f"{', '.join(v['key_cards'])} |")
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"保存: {out_json} / {args.out_md} ({time.time() - t0:.1f}秒)",
          flush=True)


# --------------------------------------------------------------------------
# T4: @v2 / @v2_hard の静的解析（orders/C2.md REV:3・試合なし）
# --------------------------------------------------------------------------
def _pool_names(pool: str) -> list[str]:
    import yaml

    spec = yaml.safe_load((ROOT / POOL_YAML).read_text()) or {}
    return [str(x) for x in (spec.get("pools") or {})[pool]]


def _coverage_of(pool_decks: dict[str, Counter], builds: list[dict],
                 cards) -> dict:
    """t3 の構築台帳（builds）から任意プールのカバー率を計算する。"""
    from deck_archetype_census import archetype_of
    from ptcg_rl.data.kaggle_episodes import deck_fingerprint

    labels = {}
    for name, dl in pool_decks.items():
        flat = tuple(sorted(c for c, k in dl.items() for _ in range(k)))
        primary, pair, _ = archetype_of(flat, cards)
        labels[name] = {"primary": primary, "pair": pair,
                        "fingerprint": deck_fingerprint(flat)}
    pairs = {v["pair"] for v in labels.values()}
    primaries = {v["primary"] for v in labels.values()}
    fps = {v["fingerprint"] for v in labels.values()}
    total = sum(b["slots"] for b in builds)
    return {
        "labels": labels,
        "by_pair": sum(b["slots"] for b in builds if b["pair"] in pairs) / total,
        "by_primary": sum(b["slots"] for b in builds
                          if b["primary"] in primaries) / total,
        "by_exact_fingerprint": sum(b["slots"] for b in builds
                                    if b["fingerprint"] in fps) / total,
    }


def cmd_t4(args: argparse.Namespace) -> None:
    from deck_archetype_census import load_card_meta

    meta = json.loads(Path(args.meta_json).read_text())
    builds = meta.get("builds")
    if not builds:
        raise SystemExit(f"{args.meta_json} に builds 台帳が無い。"
                         "先に t3 を（現行版で）回し直すこと")
    cards = load_card_meta(ROOT / "data/raw/JP_Card_Data.csv")

    lines = ["# @v2 / @v2_hard 軸の静的解析（T4・試合なし）", ""]
    lines.append(f"- 実メタ分布の出典: `{args.meta_json}`"
                 f"（{meta['meta']['n_files']}試合 / "
                 f"{meta['meta']['n_deck_slots']}スロット）")
    lines.append("- T0（@legacy9）と同じ手法: 静的なデッキリスト解析のみ。"
                 "試合は回していない。")
    lines.append("")

    js: dict = {"pools": {}}
    cov_rows = {}
    for pool in args.pools.split(","):
        pool = pool.strip()
        names = _pool_names(pool)
        decks = load_named_decklists(names)
        lines.append(f"## @{pool}（{len(names)}体）のたね共有解析")
        lines.append("")
        static_lines, static_json = _static_analysis_lines(decks)
        # T0 見出し行は t4 側で独自の見出しを付けているので落とす
        lines.extend(ln for ln in static_lines if not ln.startswith("## T0."))
        cov = _coverage_of(decks, builds, cards)
        js["pools"][pool] = {"static": static_json, "coverage": cov}
        cov_rows[pool] = cov

    # @legacy9 との比較表
    legacy_cov = _coverage_of(load_legacy9_decklists(), builds, cards)
    cov_rows = {"legacy9": legacy_cov, **cov_rows}
    js["pools"]["legacy9"] = {"coverage": legacy_cov}
    lines.append("## 実メタカバー率の比較（スロット・シェア基準）")
    lines.append("")
    lines.append("| 軸 | 体数 | pair一致 | primary一致 | 完全同一構築 |")
    lines.append("|---|---|---|---|---|")
    for pool, cov in cov_rows.items():
        lines.append(f"| @{pool} | {len(cov['labels'])} | "
                     f"{cov['by_pair']:.1%} | {cov['by_primary']:.1%} | "
                     f"{cov['by_exact_fingerprint']:.1%} |")
    lines.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"保存: {out_md}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("t1t2", help="教師 vs @legacy9 を回して生データを書く")
    p1.add_argument("--deck", default="HydrapplePathA")
    p1.add_argument("--rulebase-dir", default="rulebase")
    p1.add_argument("--opponents", default=None,
                    help="カンマ区切り（省略時 @legacy9 全9対面）")
    p1.add_argument("--games", type=int, default=50)
    p1.add_argument("--workers", type=int, default=12)
    p1.add_argument("--shard-games", type=int, default=10)
    p1.add_argument("--out", default="results/board_reading/axis_uncertainty.json")
    p1.set_defaults(func=cmd_t1t2)

    p2 = sub.add_parser("report", help="生データを集計して md を書く")
    p2.add_argument("--src", default="results/board_reading/axis_uncertainty.json")
    p2.add_argument("--out-md", default="results/board_reading/axis_uncertainty.md")
    p2.add_argument("--out-summary",
                    default="results/board_reading/axis_uncertainty_summary.json")
    p2.set_defaults(func=cmd_report)

    p3 = sub.add_parser("t3", help="実メタ分布と@legacy9カバー率")
    p3.add_argument("--stage",
                    default="data/episodes/pokemon-tcg-ai-battle/_topband_stage")
    p3.add_argument("--limit", type=int, default=None)
    p3.add_argument("--workers", type=int, default=12)
    p3.add_argument("--out-json",
                    default="results/board_reading/axis_meta_coverage.json")
    p3.add_argument("--out-md",
                    default="results/board_reading/axis_meta_coverage.md")
    p3.set_defaults(func=cmd_t3)

    p4 = sub.add_parser("t4", help="@v2/@v2_hard の静的解析（試合なし）")
    p4.add_argument("--pools", default="v2,v2_hard",
                    help="カンマ区切りのプール名（configs/opponent_pool.yaml pools:）")
    p4.add_argument("--meta-json",
                    default="results/board_reading/axis_meta_coverage.json",
                    help="builds 台帳を含む t3 出力")
    p4.add_argument("--out-md", default="results/board_reading/axis_v2_static.md")
    p4.add_argument("--out-json",
                    default="results/board_reading/axis_v2_static.json")
    p4.set_defaults(func=cmd_t4)

    args = ap.parse_args()
    os.chdir(ROOT)
    args.func(args)


if __name__ == "__main__":
    main()
