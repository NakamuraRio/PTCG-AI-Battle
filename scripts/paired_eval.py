"""ペア評価（デュプリケート方式）ハーネス — シード固定エンジン上の A/B 比較＋正準シードバッテリー。

なぜペア化するか
----------------
非ペア測定では「引き運（配り・サイド・コイン）」の分散がそのまま比較の分散になる。
8,100戦でも勝率差のCI半幅は ±1.3pt 前後あり、+1pt級の改善は検出できない。
両腕に **同一シード集合＋同一先後＋同一相手** を与えると、引き運が両腕で相殺され、
勝敗が割れたペア（discordant pairs）だけが情報を持つ。これを McNemar 検定にかける。

2つの使い方
-----------
1. ペアモード（両腕を同時に走らせる）:
     paired_eval.py --arm-a nn:<A.pth> --arm-b nn:<B.pth> --deck-csv ... \
                    --opponents @legacy9 --pairs 100 --base-seed 20260807 --out results/x.json
2. バッテリーモード（1腕が固定の「試験紙」を受験。後で保存結果の join だけで比較可能）:
     paired_eval.py --make-battery results/seed_battery_v1.json --opponents @legacy9 \
                    --pairs 900 --base-seed 20260807          # 定義を作る
     paired_eval.py --battery results/seed_battery_v1.json --arm-a nn:<X.pth> \
                    --label-a s501 --deck-csv ... --out results/battery_v1_s501.json

腕の指定形式
-----------
  nn:<path.pth>   kaihara lib.mcts_agent.policy_agent（sidecar json で schema 自動）
  rb:<dir>        rule_agent_*.py を含むディレクトリ（decks/<Deck>/rulebase 等）
  pool:<name>     configs/opponent_pool.yaml で解決できる相手名（自己対照用）

決定論の契約（engine_seeded/README_LOCAL.md）
-------------------------------------------
- `PTCG_SDK_DIR=engine_seeded/sdk` を import 前に設定
- `game_mod.NEXT_SEED = seed` を **battle_start ごとに** 設定
- エージェント側の乱数（python/numpy/torch）も試合シードから導出して固定する
  （NN のタイブレークやルールの内部乱数が残ると同一腕でも結果が割れる）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
CLONE = "/home/nakamura/kaihara-ptcg-ai-battle"
SEEDED_SDK = str(_HERE / "engine_seeded" / "sdk")


# ---------------------------------------------------------------- バッテリー

def build_battery(opponents: list[str], pairs: int, base_seed: int) -> list[dict]:
    """(相手, シード, 先後) の固定リストを決定的に生成する。

    - シードは `base_seed + index`（index は相手順×pairs の通し番号）＝記録から完全再現可能
    - `side` は自エージェントのプレイヤー枠(0/1)。`i % 2` で相手ごとに厳密50/50に固定割付し、
      **両腕で同一**にする。これで先後の偏りが A/B 差に混入しない。
    """
    out: list[dict] = []
    for oi, opp in enumerate(opponents):
        for i in range(pairs):
            idx = oi * pairs + i
            out.append({"opponent": opp, "seed": base_seed + idx, "side": i % 2})
    return out


def battery_meta(opponents: list[str], pairs: int, base_seed: int) -> dict:
    return {"kind": "seed_battery", "opponents": opponents, "pairs_per_opponent": pairs,
            "base_seed": base_seed, "n_games": len(opponents) * pairs,
            "side_rule": "i % 2 (相手ごとに厳密50/50・両腕共通)",
            "seed_rule": "base_seed + (opponent_index * pairs + i)",
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---------------------------------------------------------------- 腕のロード

# pkg: 腕の子プロセスをワーカプロセス内で使い回すためのキャッシュ（spec -> client）
_PKG_CLIENTS: dict = {}


def _make_arm(spec: str, deck: list[int]):
    """腕仕様 -> policy(obs)->list[int]。ワーカ内でのみ呼ぶ。"""
    kind, _, ref = spec.partition(":")
    if kind == "nn":
        import torch
        sys.path.insert(0, str(_HERE / "src"))
        if CLONE not in sys.path:
            sys.path.insert(0, CLONE)
        os.environ.setdefault("THREAT_GUARD", "0")
        from lib.mcts_agent import load_model, policy_agent  # type: ignore

        cfg_p = Path(ref).with_suffix(".json")
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        enum_s = cfg.get("enumeration_schema", 1)
        feat_s = cfg.get("feature_schema", 1)
        model = load_model(ref, device="cpu")
        model.eval()

        def policy(obs_dict):
            if obs_dict.get("select") is None:
                return list(deck)
            with torch.inference_mode():
                return policy_agent(obs_dict, deck, model,
                                    enumeration_schema=enum_s, feature_schema=feat_s)
        return policy
    if kind == "rb":
        import importlib.util
        path = sorted(Path(ref).glob("rule_agent_*.py"))[0].resolve()
        old = os.getcwd()
        os.chdir(ref)
        try:
            s = importlib.util.spec_from_file_location(f"_arm_{path.stem}", path)
            mod = importlib.util.module_from_spec(s)
            s.loader.exec_module(mod)
        finally:
            os.chdir(old)
        return mod.agent
    if kind == "res":
        # 残差蒸留（教師同梱NN）の腕。`res:<ckpt>@<deck>/<rulebase_dir>`。
        # compare_behavior_paired.py の同名仕様と同じ形。教師は**この腕専用の
        # 独立インスタンス**として読む（ルールベースはモジュール全域変数で試合状態を
        # 持つので、腕どうし・相手と共有すると簿記を踏み合う）。
        sys.path.insert(0, str(_HERE / "src"))
        from ptcg_rl.envs import sdk_adapter
        from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                   load_checkpoint)
        from ptcg_rl.soft_distill_v3.residual_teacher import \
            load_teacher_instances
        sdk_adapter.load_sdk()
        ckpt_path, _, rb_rel = ref.partition("@")
        if not rb_rel:
            raise ValueError("res: は <ckpt>@<deck>/<rulebase_dir> の形で書くこと")
        net, _ = load_checkpoint(ckpt_path, "cpu")
        pol = SoftDistillPolicy(net, device="cpu", history_events=96,
                                teacher=load_teacher_instances(rb_rel, n=1)[0])

        def policy(obs_dict):
            if obs_dict.get("select") is None:
                return list(deck)
            return pol(obs_dict)
        policy.reset = pol.reset
        return policy
    if kind == "sd":
        # soft_distill_v3 の重みを**教師入力なし**で動かす腕（NN単体の実力を測る）。
        # 残差重み(residual_teacher=True)を教師なしで読むと、教師バイアスが消えて
        # Δだけの方策になるため、複製NN(residual_teacher=False)専用と考えること。
        sys.path.insert(0, str(_HERE / "src"))
        from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                   load_checkpoint)
        net, _ = load_checkpoint(ref, "cpu")
        pol = SoftDistillPolicy(net, device="cpu", history_events=96)

        def policy(obs_dict):
            if obs_dict.get("select") is None:
                return list(deck)
            return pol(obs_dict)
        policy.reset = pol.reset     # ハーネスが試合ごとに呼ぶ
        return policy
    if kind == "pkg":
        # 提出物(tar.gz)の**同梱コードそのもの**を本番と同じ条件で動かす腕。
        # **プロセス内で使い回す**こと。_make_arm はシャードごとに呼ばれるため、
        # 毎回子プロセスを起こすと 324シャードぶん積み上がる（実測0.7GB/シャードで
        # 8,100ペアの本審査がメモリ枯渇寸前まで行った）。
        # ワーカ内で import すると、この評価プロセスに既に載っている
        # リポジトリ側の ptcg_rl を掴んでしまい「同梱物を測っていない」という
        # 2026-08-09 の事故を再現する。よって必ず**別プロセス**に隔離する。
        import atexit
        import tarfile
        import tempfile
        sys.path.insert(0, str(_HERE / "scripts"))
        from verify_packaged_agent import PackagedAgent

        cached = _PKG_CLIENTS.get(ref)
        if cached is not None:
            def policy(obs_dict, _c=cached):
                if obs_dict.get("select") is None:
                    return list(deck)
                return _c.act(obs_dict)
            return policy

        work = Path(tempfile.mkdtemp(prefix="pkgarm_"))
        agent_dir = work / "agent"
        agent_dir.mkdir()
        with tarfile.open(ref) as tf:
            tf.extractall(agent_dir)
        client = PackagedAgent(agent_dir)
        atexit.register(client.close)
        _PKG_CLIENTS[ref] = client

        def policy(obs_dict):
            if obs_dict.get("select") is None:
                return list(deck)
            return client.act(obs_dict)
        return policy
    if kind == "pool":
        from ptcg_rl.eval.opponent_pool import load_any_opponent
        _, pol = load_any_opponent(ref, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
        return pol
    raise ValueError(
        f"未知の腕仕様: {spec!r}（nn:/rb:/sd:/res:/pool:/pkg: のいずれか）")


def _seed_agent_rng(seed: int) -> None:
    """エージェント側の乱数を試合シードから導出して固定する。"""
    import random

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


# ---------------------------------------------------------------- 1シャード

def run_shard(arms: list[tuple[str, str]], deck_csv: str, entries: list[dict],
              metrics: bool = True, deck_dir: str | None = None) -> list[dict]:
    """entries（バッテリーの一部）を全腕について走らせ、試合単位の記録を返す。

    同一 entry を同一ワーカで全腕ぶん回すので、腕間の環境差（ライブラリ状態等）が入らない。
    metrics=True のとき、勝敗に加えて `ptcg_rl.eval.metrics` のコア指標
    （サイド収支・敗因・カード使用など）を各試合の記録に合流させる。
    """
    os.environ["PTCG_SDK_DIR"] = SEEDED_SDK
    import torch
    torch.set_num_threads(1)

    sys.path.insert(0, str(_HERE / "src"))
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    if metrics:
        from ptcg_rl.eval.metrics import GameMetrics, load_plugin

    deck = [int(x) for x in Path(deck_csv).read_text().split() if x.strip()][:60]
    policies = {label: _make_arm(spec, deck) for label, spec in arms}
    dd = deck_dir or str(Path(deck_csv).parent)

    recs: list[dict] = []
    for e in entries:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        for label, _spec in arms:
            my_policy = policies[label]
            # 自腕も試合ごとに状態を落とす（NN腕は試合内履歴を持つ）。
            # HistoryTracker はターン巻き戻りで自動リセットされるが、
            # 依存すると腕の実装差で壊れるので明示的に呼ぶ。
            if hasattr(my_policy, "reset"):
                my_policy.reset()
            opp_deck, opp_policy = load_any_opponent(
                opp, pool_path=str(_HERE / "configs/opponent_pool.yaml"))
            if hasattr(opp_policy, "reset"):
                opp_policy.reset()
            _seed_agent_rng(seed)
            game_mod.NEXT_SEED = seed
            game = PTCGGame(deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else deck)
            obs = game.reset()
            game_mod.NEXT_SEED = None
            rec = None
            if metrics:
                plug, _ = load_plugin(dd, {"learner": side, "deck": deck})
                rec = GameMetrics(learner_side=side, plugin=plug)
                rec.ingest(obs)
            first = int(obs["current"]["yourIndex"]) if obs.get("current") else -1
            steps = 0
            while not game.is_terminal() and steps < 20000:
                if obs.get("select") is None:
                    obs = game.step([]); steps += 1
                    if rec is not None:
                        rec.ingest(obs)
                    continue
                if game.acting_player == side:
                    act = my_policy(obs)
                    if rec is not None:
                        rec.observe_decision(obs, act)
                else:
                    act = opp_policy(obs)
                obs = game.step(act)
                if rec is not None:
                    rec.ingest(obs)
                steps += 1
            winner = game.winner()
            turns = int(game.current["turn"]) if game.current else 0
            game.finish()
            row = {"opponent": opp, "seed": seed, "side": side, "arm": label,
                   "win": int(winner == side), "draw": int(winner < 0),
                   "turns": turns, "steps": steps, "first": first}
            if rec is not None:
                row.update(rec.finalize(winner=winner, turns=turns, steps=steps))
                row["win"] = int(winner == side)   # コア側と定義を一致させる
            recs.append(row)
    return recs


# ---------------------------------------------------------------- 統計

def _wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _binom_two_sided(b: int, c: int) -> float:
    """b ~ Binom(b+c, 0.5) の両側正確p値（b+c が小さいとき用）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def mcnemar(pairs: list[tuple[int, int]]) -> dict:
    """pairs = [(win_A, win_B), ...] -> McNemar 判定＋ペア相関＋実効MDE。

    - b = A のみ勝ち / c = B のみ勝ち。z = (b-c)/sqrt(b+c)（b+c<25 は二項正確p）
    - 差 d = p_A - p_B = (b-c)/n。SE_paired = sqrt(b+c)/n
      （非ペアの SE = sqrt(p_A(1-p_A)/n + p_B(1-p_B)/n) と併記して改善倍率を出す）
    - 「実効MDE」は 1.96*SE（＝95%CI半幅。既報の「8,100戦でMDE±1.33pt」と同じ定義）と、
      検出力80%の (1.96+0.84)*SE の両方を出す（定義の取り違えを防ぐため）。
    """
    n = len(pairs)
    n11 = sum(1 for a, b in pairs if a and b)
    n10 = sum(1 for a, b in pairs if a and not b)
    n01 = sum(1 for a, b in pairs if not a and b)
    n00 = sum(1 for a, b in pairs if not a and not b)
    b, c = n10, n01
    if b + c == 0:
        z, p = 0.0, 1.0
        method = "degenerate(b+c=0)"
    elif b + c < 25:
        z = (b - c) / math.sqrt(b + c)
        p = _binom_two_sided(b, c)
        method = "exact_binomial"
    else:
        z = (b - c) / math.sqrt(b + c)
        p = 2 * _norm_sf(abs(z))
        method = "normal_approx"

    pa = (n11 + n10) / n if n else 0.0
    pb = (n11 + n01) / n if n else 0.0
    d = pa - pb
    se_paired = math.sqrt(b + c) / n if n else float("nan")
    se_unpaired = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n) if n else float("nan")
    # 2x2 の phi 係数＝両腕勝敗の相関（引き運の共有度）
    den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    rho = ((n11 * n00 - n10 * n01) / den) if den > 0 else 0.0
    return {
        "n_pairs": n, "n11": n11, "n10_A_only": b, "n01_B_only": c, "n00": n00,
        "discordant": b + c, "z": z, "p_value": p, "method": method,
        "winrate_A": pa, "winrate_B": pb, "diff_A_minus_B": d,
        "se_paired": se_paired, "se_unpaired_same_n": se_unpaired,
        "ci95_paired": [d - 1.96 * se_paired, d + 1.96 * se_paired],
        "ci95_unpaired_same_n": [d - 1.96 * se_unpaired, d + 1.96 * se_unpaired],
        "mde_ci95_paired_pt": 100 * 1.96 * se_paired,
        "mde_ci95_unpaired_pt": 100 * 1.96 * se_unpaired,
        "mde_power80_paired_pt": 100 * 2.80 * se_paired,
        "rho_pair_corr": rho,
        "variance_reduction_x": (se_unpaired / se_paired) if se_paired > 0 else float("inf"),
    }


def summarize(records: list[dict], arms: list[str]) -> dict:
    per_arm: dict = {}
    for label in arms:
        rs = [r for r in records if r["arm"] == label]
        per_opp: dict = {}
        for r in rs:
            p = per_opp.setdefault(r["opponent"], {"games": 0, "wins": 0, "draws": 0, "turns": 0})
            p["games"] += 1; p["wins"] += r["win"]; p["draws"] += r["draw"]; p["turns"] += r["turns"]
        for opp, p in per_opp.items():
            lo, hi = _wilson(p["wins"], p["games"])
            p["winrate"] = p["wins"] / max(1, p["games"])
            p["ci95"] = [lo, hi]
            p["mean_turns"] = p["turns"] / max(1, p["games"])
        w, g = sum(r["win"] for r in rs), len(rs)
        lo, hi = _wilson(w, g)
        per_arm[label] = {"games": g, "wins": w, "winrate": w / max(1, g), "ci95": [lo, hi],
                          "per_opponent": per_opp}
    return per_arm


def pair_up(records: list[dict], la: str, lb: str) -> tuple[list[tuple[int, int]], dict]:
    """(相手, seed, side) を鍵に2腕の試合結果を突き合わせる。"""
    idx: dict[tuple, dict] = {}
    for r in records:
        idx.setdefault((r["opponent"], r["seed"], r["side"]), {})[r["arm"]] = r
    pairs, by_opp = [], defaultdict(list)
    for key, d in sorted(idx.items()):
        if la in d and lb in d:
            t = (d[la]["win"], d[lb]["win"])
            pairs.append(t)
            by_opp[key[0]].append(t)
    return pairs, {k: mcnemar(v) for k, v in by_opp.items()}


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a", help="nn:<pth> / rb:<dir> / pool:<name> / pkg:<tar.gz>"
                                    " / sd:<v3ckpt> / res:<v3ckpt>@<deck>/<rulebase>")
    ap.add_argument("--arm-b", default=None)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--deck-csv", default="decks/HydrappleCoronel/deck.csv")
    ap.add_argument("--opponents", default="@legacy9")
    ap.add_argument("--pairs", type=int, default=100, help="相手あたりのペア数")
    ap.add_argument("--base-seed", type=int, default=20260807)
    ap.add_argument("--battery", default=None, help="既存バッテリーjsonを受験する")
    ap.add_argument("--battery-per-opponent", type=int, default=0,
                    help="バッテリーの**先頭N件/相手**だけを受験する（0=全件）。"
                         "定義ファイルは書き換えないので、後日の全件受験と"
                         "エントリが一致する＝過去の数値と突き合わせできる")
    ap.add_argument("--make-battery", default=None, help="バッテリー定義を生成して保存")
    ap.add_argument("--shard", type=int, default=25, help="1シャードのペア数")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-metrics", action="store_true",
                    help="コア指標の収集を止め、勝敗のみ記録する（旧挙動）")
    ap.add_argument("--deck-dir", default=None,
                    help="eval_plugin.py を探すディレクトリ（既定: --deck-csv の親）")
    args = ap.parse_args()

    sys.path.insert(0, str(_HERE / "src"))
    if args.battery:
        bat = json.loads(Path(args.battery).read_text())
        entries, bmeta = bat["entries"], bat["meta"]
        opponents = bmeta["opponents"]
        if args.battery_per_opponent > 0:
            taken: dict[str, int] = defaultdict(int)
            sub = []
            for e in entries:
                if taken[e["opponent"]] < args.battery_per_opponent:
                    taken[e["opponent"]] += 1
                    sub.append(e)
            entries = sub
            bmeta = {**bmeta, "subset_per_opponent": args.battery_per_opponent,
                     "subset_n_games": len(entries)}
    else:
        if args.opponents.startswith("@"):
            from ptcg_rl.eval.opponent_pool import load_pool_set
            opponents = load_pool_set(str(_HERE / "configs/opponent_pool.yaml"),
                                      args.opponents[1:])
        else:
            opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
        entries = build_battery(opponents, args.pairs, args.base_seed)
        bmeta = battery_meta(opponents, args.pairs, args.base_seed)
        bmeta["pool_name"] = args.opponents

    if args.make_battery:
        Path(args.make_battery).parent.mkdir(parents=True, exist_ok=True)
        Path(args.make_battery).write_text(json.dumps(
            {"meta": bmeta, "entries": entries}, ensure_ascii=False))
        print(f"バッテリー保存: {args.make_battery}  ({len(entries)}試合 / "
              f"{len(opponents)}相手 × {bmeta['pairs_per_opponent']} / base_seed={bmeta['base_seed']})")
        if not args.arm_a:
            return

    if not args.arm_a:
        ap.error("--arm-a が必要（--make-battery のみなら腕なしで可）")
    arms = [(args.label_a, args.arm_a)]
    if args.arm_b:
        arms.append((args.label_b, args.arm_b))

    tasks = [entries[i:i + args.shard] for i in range(0, len(entries), args.shard)]
    print(f"=== paired_eval: {args.tag} ===")
    for label, spec in arms:
        print(f"  腕 {label}: {spec}")
    print(f"  {len(entries)}エントリ × {len(arms)}腕 = {len(entries)*len(arms)}戦 / "
          f"{args.workers}ワーカ / base_seed={bmeta.get('base_seed')}", flush=True)

    t0 = time.time()
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_shard, arms, args.deck_csv, t,
                          not args.no_metrics, args.deck_dir) for t in tasks]
        for i, f in enumerate(futs):
            records.extend(f.result())
            if (i + 1) % 12 == 0:
                print(f"  [{i+1}/{len(futs)}] {time.time()-t0:.0f}s", flush=True)

    labels = [a[0] for a in arms]
    out = {"meta": {"tag": args.tag, "arms": {l: s for l, s in arms},
                    "deck_csv": args.deck_csv, "battery": bmeta,
                    "battery_path": args.battery or args.make_battery,
                    "sdk": SEEDED_SDK, "elapsed_sec": round(time.time() - t0, 1),
                    "date": time.strftime("%Y-%m-%d %H:%M:%S")},
           "per_arm": summarize(records, labels),
           "games": sorted(records, key=lambda r: (r["arm"], r["opponent"], r["seed"]))}
    for label in labels:
        a = out["per_arm"][label]
        print(f"  [{label}] 総合 {100*a['winrate']:.2f}% [{100*a['ci95'][0]:.1f},"
              f"{100*a['ci95'][1]:.1f}] ({a['wins']}/{a['games']})")
        for opp in opponents:
            p = a["per_opponent"].get(opp)
            if p:
                print(f"      vs {opp:26s} {100*p['winrate']:6.2f}%  ({p['wins']}/{p['games']})")
    if len(labels) == 2:
        pairs, by_opp = pair_up(records, labels[0], labels[1])
        m = mcnemar(pairs)
        out["mcnemar"] = m
        out["mcnemar_per_opponent"] = by_opp
        print(f"  --- McNemar ({labels[0]} vs {labels[1]}) ---")
        print(f"  b(Aのみ勝ち)={m['n10_A_only']} c(Bのみ勝ち)={m['n01_B_only']} "
              f"不一致={m['discordant']}/{m['n_pairs']} ({100*m['discordant']/max(1,m['n_pairs']):.1f}%)")
        print(f"  差 {100*m['diff_A_minus_B']:+.2f}pt  z={m['z']:+.2f} p={m['p_value']:.4g} ({m['method']})")
        print(f"  ρ={m['rho_pair_corr']:+.3f}  実効MDE(95%CI半幅) ペア ±{m['mde_ci95_paired_pt']:.2f}pt "
              f"vs 非ペア ±{m['mde_ci95_unpaired_pt']:.2f}pt  ＝ {m['variance_reduction_x']:.2f}倍改善")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
        print(f"保存: {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
