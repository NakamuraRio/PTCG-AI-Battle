#!/usr/bin/env python
"""ルールベースを「10体プール × 並列」で評価する。

`scripts/eval_rulebase.py` の後継。2点だけ違う:

1. **BC相手プール対応** — `configs/opponent_pool.yaml` の BC 相手（人間リプレイ
   BCで作った実メタ上位アーキタイプ5種）を相手にできる。ルールベース4種だけでは
   実メタ遭遇シェアの 3.4% しかカバーせず、本番(Kaggle)との相関が取れない。
2. **並列化** — (相手 × ゲームシャード) をプロセスに割り付ける。旧版は単一
   プロセスで 0.43秒/戦だったため 8,000戦に57分かかり、変更ごとの確証評価が
   現実的でなかった。12並列なら約5分。

先攻/後攻は**グローバルなゲーム番号**で決まる（side = i % 2）。シャードは
開始番号を持ち回るので、分割しても先後の配分は分割前と1戦単位で一致する。

注意: cgエンジン(libcg.so)は std::random_device 由来で乱数種を外から与えられない
（BattleStart に seed 引数が無い）。したがって「同一シードでのペア比較」は原理的に
不可能で、構成間の比較は同一試合数・同一相手・同一先後配分の独立標本比較になる。
差を見たいときは試合数で潰すこと（8,000戦で差の95%帯 ±1.55pt、900戦で ±4.6pt）。

使い方:
  # 10体プール(4ルールベース+5BC) × 各100戦 = 900戦
  python scripts/eval_rulebase_pool.py --deck Dragapult --rulebase-dir rulebase_v2 \
      --games 100 --workers 12 --out results/dragapult_rbv2_pool900.json

  # 従来の4体軸 8,000戦（過去値との比較用）
  python scripts/eval_rulebase_pool.py --deck Dragapult --rulebase-dir rulebase_v2 \
      --opponents mega_lucario,ionos,dragapult,mega_abomasnow --games 2000 --workers 16

  # アブレーション（要素を1つ切る）
  PTCG_ABL_DISABLE=B python scripts/eval_rulebase_pool.py ... --tag noB

  # variantディレクトリ（プラン検証の独立コピー）: --rulebase-dir は
  # decks/<deck>/ 配下の**入れ子パス**をそのまま受け付ける（2026-08-06 実測確認）
  python scripts/eval_rulebase_pool.py --deck HydrappleV31 \
      --rulebase-dir plan_probes/case4 --games 900 \
      --plan-log-dir data/plan_logs/case4      # ← §3のプラン品質ログも回収
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

DEFAULT_POOL = "configs/opponent_pool.yaml"
RULE_NAMES = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow")
MIRROR = "mirror"


# --------------------------------------------------------------------------
# ワーカ（子プロセスでのみ SDK / torch をロードする）
# --------------------------------------------------------------------------
def _load_rulebase(deck: str, sub: str):
    """decks/<deck>/<sub>/rule_agent_*.py を (deck_ids, policy) で返す。

    `importlib.util.module_from_spec` + `exec_module` は sys.modules に登録
    しないため、2回呼べば**独立したモジュールオブジェクト**が2つ得られる。
    ミラー戦で両側に同じルールベースを置いてもグローバル状態が衝突しない。
    """
    import contextlib
    import importlib.util

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()  # `import cg` を解決（exec より先に必要）

    rb = _HERE / "decks" / deck / sub
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が見つかりません")

    old = os.getcwd()
    os.chdir(rb)  # rule_agent_*.py は冒頭で cwd の deck.csv を読む
    try:
        spec = importlib.util.spec_from_file_location(f"_rb_{deck}_{sub}", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)

    deck_csv = rb / "deck.csv"
    if not deck_csv.exists():  # rulebase_v4 等でデッキを持たない場合は本体を使う
        deck_csv = _HERE / "decks" / deck / "deck.csv"
    deck_ids = [int(x) for x in deck_csv.read_text().split() if x.strip()][:60]
    return deck_ids, mod.agent


def run_shard(deck: str, sub: str, opponent: str, start: int, count: int,
              pool_path: str | None, history_events: int,
              max_steps: int = 20000,
              delegate_ckpt: str | None = None,
              delegate_ctx: tuple = (),
              plan_log_dir: str | None = None) -> dict:
    """1シャード分（グローバル番号 start..start+count-1）を回して集計を返す。

    delegate_ckpt/delegate_ctx を渡すと、指定した SelectContext の決定だけを
    学習モデルへ完全委譲するハイブリッドになる（それ以外はルールベース）。

    plan_log_dir を渡すと**プラン品質ログ**（docs/プランナー分離検証要件.md §3）を
    回収する。エージェント側は環境変数で駆動する:
      PTCG_PLAN_LOG  … 1決定1行のJSONL出力先（シャードごとに別ファイル＝混線しない）
      PTCG_PLAN_GAME … 現在の試合ID。エージェントは各行の "game" にこれを入れる
    ハーネス側は同じIDで勝敗索引 games_*.jsonl を書くので、
    scripts/analyze_plan_quality.py が「プラン→勝敗」を結合できる。
    """
    import torch

    torch.set_num_threads(1)  # 12ワーカ×32スレッドの取り合いを防ぐ

    from ptcg_rl.envs.ptcg_env import PTCGGame

    games_fh = None
    if plan_log_dir:
        # 環境変数はルールベースの import より**先**に立てる
        # （エージェントはモジュール読み込み時に PTCG_PLAN_LOG を見る）
        d = Path(plan_log_dir)
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{opponent}_{start:05d}"
        os.environ["PTCG_PLAN_LOG"] = str(d / f"dec_{stem}.jsonl")
        # [F1' Step1] 乖離KPI台帳（§5）。プランログと同じディレクトリへ
        # シャードごとに別ファイルで書く（並列でも混線しない）
        os.environ["PTCG_S1_LOG"] = str(d / f"div_{stem}.jsonl")
        games_fh = open(d / f"games_{stem}.jsonl", "a", encoding="utf-8",
                        buffering=1)

    if delegate_ckpt and delegate_ctx:
        from ptcg_rl.eval.hybrid_agent import make_hybrid
        our_deck, our_policy = make_hybrid(
            deck=deck, rulebase_dir=sub, checkpoint=delegate_ckpt,
            contexts=delegate_ctx, history_events=history_events, instance="a")
    else:
        our_deck, our_policy = _load_rulebase(deck, sub)

    if opponent == MIRROR:
        opp_deck, opp_policy = _load_rulebase(deck, sub)  # 独立インスタンス
    else:
        from ptcg_rl.eval.opponent_pool import load_any_opponent
        opp_deck, opp_policy = load_any_opponent(
            opponent, pool_path=pool_path, history_events=history_events)

    w = l = d = 0
    w_first = n_first = 0
    turns_sum = 0
    for j in range(count):
        i = start + j
        game_id = f"{opponent}#{i:05d}"
        if plan_log_dir:
            os.environ["PTCG_PLAN_GAME"] = game_id
        # side はデッキスロット（play_game の第0引数側かどうか）であって
        # 先攻/後攻ではない。先攻はゲーム冒頭の IS_FIRST 選択で決まるので、
        # 実際の先攻は obs.current.firstPlayer から読む（下で判定）。
        side = i % 2
        # BC相手は HistoryTracker が turn<last_turn で自動リセットされるが、
        # 明示 reset も呼んでおく（1試合で終局した場合の取りこぼし防止）。
        for pol in (our_policy, opp_policy):
            if hasattr(pol, "reset"):
                pol.reset()

        game = PTCGGame(our_deck if side == 0 else opp_deck,
                        opp_deck if side == 0 else our_deck)
        obs = game.reset()
        steps = 0
        we_went_first: bool | None = None
        while not game.is_terminal() and steps < max_steps:
            cur = obs.get("current") or {}
            if we_went_first is None and int(cur.get("firstPlayer", -1)) >= 0:
                we_went_first = (int(cur["firstPlayer"]) == side)
            if obs.get("select") is None:
                obs = game.step([])
                steps += 1
                continue
            is_ours = (game.acting_player == side)
            obs = game.step((our_policy if is_ours else opp_policy)(obs))
            steps += 1

        winner = game.winner()
        turns_sum += int(game.current["turn"]) if game.current else 0
        game.finish()

        if we_went_first:
            n_first += 1
        if winner < 0:
            d += 1
        elif winner == side:
            w += 1
            if we_went_first:
                w_first += 1
        else:
            l += 1

        if games_fh is not None:
            games_fh.write(json.dumps({
                "game": game_id, "opponent": opponent, "index": i,
                "slot": side, "went_first": bool(we_went_first),
                "result": "D" if winner < 0 else ("W" if winner == side else "L"),
                "steps": steps,
            }, ensure_ascii=False) + "\n")

    if games_fh is not None:
        games_fh.close()

    st = getattr(our_policy, "stats", None)
    return {"opponent": opponent, "games": count, "wins": w, "losses": l,
            "draws": d, "wins_as_first": w_first, "games_as_first": n_first,
            "turns_sum": turns_sum,
            # 委譲が本当に発火したかの検証用（要素Oで「実装したつもりで
            # 1回も発火していなかった」事故を起こしたため必須）
            "deleg_total": (st or {}).get("total", 0),
            "deleg_used": (st or {}).get("delegated", 0),
            "deleg_fallback": (st or {}).get("fallback", 0)}


# --------------------------------------------------------------------------
# 親プロセス
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 区間（正規近似より小標本で素直）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def resolve_opponents(spec: str | None, pool_path: str | None,
                      include_mirror: bool) -> list[str]:
    """`--opponents` を相手名のリストに解決する。

    `@<名前>` は yaml の pools: 節の名前付き構成を指す（例 `@legacy9` / `@v2`）。
    省略時は従来どおり「4ルールベース + BC節の全員」＝ legacy9 相当。
    """
    if spec and spec.startswith("@"):
        from ptcg_rl.eval.opponent_pool import load_pool_set
        names = load_pool_set(pool_path, spec[1:])
        if include_mirror:
            names = names + [MIRROR]
        return names
    if spec:
        return [o.strip() for o in spec.split(",") if o.strip()]
    from ptcg_rl.eval.opponent_pool import load_bc_specs
    names = list(RULE_NAMES) + sorted(load_bc_specs(pool_path))
    if include_mirror:
        names.append(MIRROR)
    return names


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ルールベースの10体プール並列評価")
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--rulebase-dir", default="rulebase_v2")
    ap.add_argument("--games", type=int, default=100, help="対戦相手ごとの試合数")
    ap.add_argument("--opponents", default=None,
                    help="カンマ区切り。省略時は pool yaml の全相手")
    ap.add_argument("--pool", default=DEFAULT_POOL, help="相手プール宣言 yaml")
    ap.add_argument("--include-mirror", action="store_true",
                    help="ミラー（同じルールベース同士）を相手に加える")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-games", type=int, default=50,
                    help="1シャードあたりの試合数（並列度の粒度）")
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None, help="meta に残す構成名（例 noB / G1on）")
    ap.add_argument("--delegate-ckpt", default=None,
                    help="指定コンテキストを委譲する学習モデルのチェックポイント")
    ap.add_argument("--plan-log-dir", default=None,
                    help="プラン品質ログの出力先ディレクトリ（要件書§3）。"
                         "指定するとワーカが PTCG_PLAN_LOG/PTCG_PLAN_GAME を立て、"
                         "dec_*.jsonl（1決定1行）と games_*.jsonl（勝敗索引）を書く")
    ap.add_argument("--delegate-ctx", default=None,
                    help="委譲する SelectContext の数値をカンマ区切りで"
                         "（14=DAMAGE_COUNTER_ANY / 13=DAMAGE_COUNTER / "
                         "16=REMOVE_DAMAGE_COUNTER / 8=DISCARD）")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    opp_names = resolve_opponents(args.opponents, args.pool, args.include_mirror)

    # (相手, 開始番号, 試合数) のタスクへ分解。開始番号を持ち回るので
    # 分割しても side = i%2 の先後配分は分割前と一致する。
    tasks: list[tuple[str, int, int]] = []
    for name in opp_names:
        start = 0
        while start < args.games:
            n = min(args.shard_games, args.games - start)
            tasks.append((name, start, n))
            start += n

    abl = {k: os.environ.get(k) for k in ("PTCG_ABL_DISABLE", "PTCG_ABL_ONLY")
           if os.environ.get(k)}
    print(f"=== {args.deck} / {args.rulebase_dir} — 10体プール並列評価 ===")
    print(f"  相手     : {len(opp_names)}体 {opp_names}")
    print(f"  試合数   : {args.games}/相手 = 計 {args.games * len(opp_names)}戦")
    print(f"  並列     : {args.workers}ワーカ / {len(tasks)}シャード")
    if abl:
        print(f"  アブレーション: {abl}")
    print()

    dctx = tuple(int(x) for x in (args.delegate_ctx or "").replace(";", ",").split(",")
                 if x.strip())
    if args.delegate_ckpt and dctx:
        print(f"  委譲     : {args.delegate_ckpt} → context {list(dctx)}")
    acc: dict[str, dict] = {n: {"games": 0, "wins": 0, "losses": 0, "draws": 0,
                                "wins_as_first": 0, "games_as_first": 0,
                                "turns_sum": 0, "deleg_total": 0,
                                "deleg_used": 0, "deleg_fallback": 0}
                            for n in opp_names}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_shard, args.deck, args.rulebase_dir, name, start, n,
                      args.pool, args.history_events, 20000,
                      args.delegate_ckpt, dctx,
                      args.plan_log_dir): (name, start, n)
            for (name, start, n) in tasks
        }
        for fut in as_completed(futs):
            name, start, n = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  [ERROR] {name} shard@{start} ({n}戦): {e}")
                continue
            a = acc[r["opponent"]]
            for k in ("games", "wins", "losses", "draws", "wins_as_first",
                      "games_as_first", "turns_sum", "deleg_total",
                      "deleg_used", "deleg_fallback"):
                a[k] += r[k]
            done += 1
            print(f"  [{done}/{len(tasks)}] {name} shard@{start} "
                  f"({n}戦) -> {r['wins']}W{r['losses']}L{r['draws']}D",
                  flush=True)

    print()
    per_opponent: dict[str, dict] = {}
    for name in opp_names:
        a = acc[name]
        g = a["games"]
        if g == 0:
            continue
        wr = a["wins"] / g
        lo, hi = wilson(a["wins"], g)
        per_opponent[name] = {
            "games": g, "wins": a["wins"], "losses": a["losses"],
            "draws": a["draws"], "winrate": wr, "ci95": [lo, hi],
            # 真の先攻（obs.current.firstPlayer == 自分）に基づく内訳。
            # 先攻を取れた割合そのものが IS_FIRST 選択の効き方の診断になる。
            "games_as_first": a["games_as_first"],
            "first_rate": a["games_as_first"] / g,
            "winrate_as_first": (a["wins_as_first"] / a["games_as_first"]
                                 if a["games_as_first"] else None),
            "winrate_as_second": (
                (a["wins"] - a["wins_as_first"]) / (g - a["games_as_first"])
                if g - a["games_as_first"] else None),
            "mean_turns": a["turns_sum"] / g,
        }
        print(f"  vs {name:<24} 勝率 {wr:6.2%}  [{lo:.1%}, {hi:.1%}]  "
              f"({a['wins']}W {a['losses']}L {a['draws']}D / {g})")

    tot_g = sum(v["games"] for v in per_opponent.values())
    tot_w = sum(v["wins"] for v in per_opponent.values())
    overall = tot_w / tot_g if tot_g else 0.0
    lo, hi = wilson(tot_w, tot_g)
    mean_wr = (sum(v["winrate"] for v in per_opponent.values())
               / len(per_opponent)) if per_opponent else 0.0
    se_diff = math.sqrt(2 * overall * (1 - overall) / tot_g) if tot_g else 0.0

    dt = sum(a["deleg_total"] for a in acc.values())
    du = sum(a["deleg_used"] for a in acc.values())
    df_ = sum(a["deleg_fallback"] for a in acc.values())
    if dt:
        print(f"\n  委譲: 全決定 {dt:,} 中 {du:,} 件をモデルが決定 "
              f"({du / max(dt, 1):.2%}) / フォールバック {df_:,}")
    print("-" * 68)
    print(f"  総合勝率(全試合合算) : {overall:6.2%}  [{lo:.2%}, {hi:.2%}]  ({tot_w}/{tot_g})")
    print(f"  平均勝率(相手ごと平均): {mean_wr:6.2%}")
    print(f"  この規模での「2構成の差」の95%帯: ±{1.96 * se_diff * 100:.2f}pt")
    print(f"  所要 {time.time() - t0:.1f}秒 ({tot_g / max(time.time() - t0, 1e-9):.1f}戦/秒)")

    out = {
        "meta": {
            "deck": args.deck, "rulebase_dir": args.rulebase_dir,
            "tag": args.tag, "games_per_opponent": args.games,
            "opponents": opp_names, "pool": args.pool,
            "ablation_env": abl,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "workers": args.workers,
            "seed_note": "cgエンジンは乱数種を外部指定できないため独立標本比較",
            "delegate_ckpt": args.delegate_ckpt,
            "delegate_ctx": list(dctx),
            "plan_log_dir": args.plan_log_dir,
        },
        "per_opponent": per_opponent,
        "aggregate": {
            "games": tot_g, "wins": tot_w, "winrate": overall,
            "ci95": [lo, hi], "mean_winrate_over_opponents": mean_wr,
            "diff_ci95_pt": 1.96 * se_diff * 100,
        },
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n結果を保存: {args.out}")


if __name__ == "__main__":
    main()
