#!/usr/bin/env python
"""ダメカン配分 CRR-MC のパイロット計測（提案設計そのものを20試合ぶん回す）。

# 目的
mc_v2 からの外挿ではなく、**確定した設計どおりに動かして**次を直接測る:

  ① 210通りの w の真の広がり（split推定で winner's curse を除去）
  ② headroom = 最良の配分 − ルールベースが実際に選ぶ配分
  ③ N=32 のノイズに対する信号比
  ④ 1フォークあたりの実所要時間（本番規模の見積り）

**学習はしない。w を測るだけ。** 葉のエンコード定義（視点が2種に割れる件・
引き算では葉を再現できない件）は学習側の課題で、この計測には影響しないので
意図的にスコープ外に置く。

# 確定仕様
- フォーク: ファントムダイブの6個系列の先頭（select.remainDamageCounter == 6）。全ダイブ
- fork_turn_min = 4
- 候補: 210通り全列挙（相手ベンチ体数で 1/7/28/84/210）
- ロールアウト: N=32、終局まで。自分=rulebase_v4、相手=キャリアと同じ実bot
- baseline: フォーク内平均（対策B）

# 計測の正しさのために入れた3点（いずれも実測で必要と確認した）
1. **決定化の共通化**: エンジンのRNGは種を指定できないので配分間のペアリングは
   できないが、**隠れ情報の決定化は共有できる**。フォークごとに32個の決定化を作り、
   全配分が同じ決定化列を使う。配分間の差の分散から「相手の手札が何だったか」由来の
   成分が丸ごと落ちるので、同じN=32でも差の検出力が上がる。
2. **ルールベースのモジュール状態の復元**: 教師も相手botも global を持ち、リセットは
   `state.turn == 0` でしか走らない。ターン途中から始まるロールアウトでは一度も
   発火しないので、前のロールアウトの残留状態が次に漏れる。フォーク時点の状態を
   スナップショットし、毎ロールアウト前に戻す（ゼロ埋めではなく復元。フォーク前の
   ログ履歴を保てるので、ロールアウト方策が本番と同じ判断をできる）。
3. **セッションを毎回閉じる**: 1ロールアウト最大2.11MB。6,720本を開きっぱなしにはできない。
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))

DIVE_CONTEXT = 14      # SelectContext.DAMAGE_COUNTER_ANY
DIVE_COUNTERS = 6


# --------------------------------------------------------------------------
# ルールベースのモジュール状態
# --------------------------------------------------------------------------
class StateGuard:
    """rule_agent モジュールの可変グローバルを退避／復元する。

    対象は「関数内で `global` 宣言されている名前」＋「モジュール直下の可変
    コンテナのうち、ソース中で**実際に書き換えている**名前」。後者は
    `.clear()` / `[k] -= 1` のように `global` 宣言なしで書き換わる
    （prize / card_counts が該当）。

    可変コンテナを無条件に拾ってはいけない。rulebase_v4 には `all_card`（1267件）
    と `card_table`（1267件）という**読み取り専用のカードDB**があり、これを含めると
    復元1回に34.8ms かかる。1フォーク6,720本では4分がまるごと deepcopy に消える。
    """

    _SCALAR = (int, float, bool, str, type(None))
    # 破壊的メソッド／要素代入／複合代入。`card_table[x]` のような**読み取り**には
    # マッチさせない（= が続くかどうかで区別する）
    _MUT = (r"\b{n}\s*\.\s*(?:clear|append|extend|pop|add|remove|discard|"
            r"update|insert|sort|setdefault|popitem)\s*\(",
            r"\b{n}\s*\[[^\]]*\]\s*(?:[-+*/|&^]|//|\*\*)?=(?!=)",
            r"^\s*{n}\s*(?:[-+*/|&^]|//|\*\*)=(?!=)")

    def __init__(self, mod_globals: dict, source: Path | None):
        names: set[str] = set()
        src = ""
        if source is not None and source.exists():
            src = source.read_text(encoding="utf-8", errors="ignore")
            names |= set(re.findall(
                r"^\s*global\s+([A-Za-z_][A-Za-z_0-9]*)", src, re.M))
        for k, v in mod_globals.items():
            if k.startswith("__") or not isinstance(v, (list, dict, set)):
                continue
            if any(re.search(p.format(n=re.escape(k)), src, re.M)
                   for p in self._MUT):
                names.add(k)
        self.g = mod_globals
        self.keys = sorted(n for n in names if n in mod_globals)
        self.snap: dict = {}

    def capture(self) -> None:
        self.snap = {k: (v if isinstance(v := self.g[k], self._SCALAR)
                         else copy.deepcopy(v)) for k in self.keys}

    def restore(self) -> None:
        for k, v in self.snap.items():
            self.g[k] = v if isinstance(v, self._SCALAR) else copy.deepcopy(v)


def _guard_for(policy) -> StateGuard:
    """方策の**実体モジュール**の状態を守る StateGuard を返す。

    注意: 相手botの policy は rule_based_opponents._make_policy が返すクロージャで、
    その `__globals__` は rule_based_opponents.py を指す（＝守るべき状態が1つも無い）。
    実体は `__closure__` に閉じ込められた `mod` にある。ここを取り違えると
    guard.keys が空になり、保護しているつもりで何もしないコードになる。
    （監査で実際にこの取り違えが指摘され、実測では着手変化 0/1104 と無害だったが、
      obs から再導出できない記憶を持つ相手botを足すと壊れるので正しく掴む）
    """
    import types as _t

    cands = []
    g = getattr(policy, "__globals__", None)
    if g is not None:
        cands.append(g)
    for cell in (getattr(policy, "__closure__", None) or ()):
        try:
            v = cell.cell_contents
        except ValueError:
            continue
        if isinstance(v, _t.ModuleType):
            cands.insert(0, vars(v))      # 実体モジュールを優先
    for cg in cands:
        f = cg.get("__file__")
        sg = StateGuard(cg, Path(f) if f else None)
        if sg.keys:
            return sg
    return StateGuard(cands[0] if cands else {}, None)


def _as_dict(o):
    return asdict(o) if is_dataclass(o) else o


# --------------------------------------------------------------------------
# 1フォークの計測
# --------------------------------------------------------------------------
def measure_fork(api, fork_obs, me, our_deck, opp_deck, rb, opp_policy,
                 guards, rng, n_rollouts, max_allocs, max_steps, probe=0,
                 blind_pool=None):
    """この決定点の全配分について w を測り、統計を返す。"""
    from ptcg_rl.mcts_expert.dive_alloc import (
        enumerate_allocations, alloc_to_index_sequence, legal_targets)
    from ptcg_rl.mcts_expert.label_gen import _sample_hidden_zones

    t0 = time.time()
    tgt = legal_targets(fork_obs)
    if len(tgt) < 2:
        return None
    allocs = enumerate_allocations(len(tgt), DIVE_COUNTERS)
    if max_allocs and len(allocs) > max_allocs:
        allocs = rng.sample(allocs, max_allocs)

    # --- 決定化を N 個作って全配分で共有する（分散削減） ---
    # blind_pool を渡すと、決定化ごとに相手をプールから抽選する。
    # 「相手が誰か分からないので信念全体で平均する」という推論時の条件を再現する。
    # 特定の1体を代理に固定すると、その相手の強さで勝率水準が偏り、
    # 飽和フォークばかり引く（実測: mega_abomasnow 固定で w平均97.9%・飽和80%）。
    dets = []
    det_opps = []
    for _ in range(n_rollouts):
        if blind_pool:
            od, op = blind_pool[rng.randrange(len(blind_pool))]
        else:
            od, op = opp_deck, opp_policy
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                fork_obs, me, list(our_deck), rng,
                include_hand=False, include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                fork_obs, 1 - me, list(od), rng,
                include_hand=True, include_active=True)
        except Exception:
            continue
        dets.append(dict(your_deck=list(y_deck), your_prize=list(y_prize),
                         opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                         opponent_hand=list(o_hand), opponent_active=list(o_active)))
        det_opps.append(op)
    if len(dets) < 4:
        return None

    # 対象のHP。最良配分とルールベースの差が「KOの取り逃し」なのか
    # 「微妙な配分の違い」なのかを後から区別するために必要。
    # 前者ならルールで直せる話であり、学習を入れる理由にならない。
    tgt_hp = _target_hp(fork_obs, tgt)

    root = api.to_observation_class(fork_obs)

    # --- 決着済みフォークの早期打ち切り ---
    # 実測で47%のフォークは勝敗が既に決まっており、全配分が同じ結果になる。
    # そこへ全候補×32本（最大6,720本・145秒）を投じるのは無駄。
    # 極端に離れた3配分を少数本ずつ試し、結果が1種類しか出なければ判断の余地なしとみなす。
    if probe > 0 and len(allocs) >= 3:
        seen = set()
        for pa in (allocs[0], allocs[len(allocs) // 2], allocs[-1]):
            ps = alloc_to_index_sequence(pa, tgt)
            for det in dets[:probe]:
                v = _one_rollout(api, root, det, ps, me, rb, opp_policy,
                                 guards, max_steps)
                if v is not None:
                    seen.add(v)
            if len(seen) > 1:
                break
        if len(seen) <= 1:
            return {"n_allocs": 0, "n_rollouts": 3 * probe, "skipped": True,
                    "w_mean": (next(iter(seen)) if seen else 0.0),
                    "target_hp": tgt_hp, "elapsed": round(time.time() - t0, 1)}

    # --- ルールベースが実際に選ぶ配分を、系列を実際に歩いて特定する ---
    # 1個目だけ見て推測すると「同じ1個目から始まる配分」が複数残り headroom が
    # ぼやける。実エンジンで6手歩かせて配分を1つに確定させる。
    # search_begin は決定化6引数が必須なので、共有決定化の先頭を使う。
    rb_seq = _rulebase_sequence(api, root, dets[0], rb, guards)

    results = []
    for alloc in allocs:
        seq = alloc_to_index_sequence(alloc, tgt)
        outs = []
        for di, det in enumerate(dets):
            v = _one_rollout(api, root, det, seq, me, rb,
                             det_opps[di] if det_opps else opp_policy,
                             guards, max_steps)
            if v is not None:
                outs.append(v)
        if len(outs) >= 4:
            results.append({"alloc": list(alloc), "seq": seq, "outcomes": outs,
                            "w": statistics.fmean(outs)})
    if len(results) < 2:
        return None
    out = _summarize(results, rb_seq, len(dets), time.time() - t0)
    out["target_hp"] = tgt_hp
    return out


def _target_hp(obs: dict, tgt: list[int]) -> list[int | None]:
    """DAMAGE_COUNTER_ANY の各選択肢が指すポケモンの残りHP。"""
    from ptcg_rl.mcts_expert.dive_alloc import _card_at
    opts = (obs.get("select") or {}).get("option") or []
    hp: list[int | None] = []
    for i in tgt:
        c = _card_at(obs, opts[i]) if i < len(opts) else None
        hp.append(c.get("hp") if isinstance(c, dict) else None)
    return hp


def _rulebase_sequence(api, root, det, rb, guards) -> list[int] | None:
    """ルールベースに6個を実際に置かせ、その index 列を得る。"""
    for g in guards:
        g.restore()
    state = None
    try:
        state = api.search_begin(root, **det)
        obs = _as_dict(state.observation)
        seq: list[int] = []
        for _ in range(DIVE_COUNTERS * 3):
            sel = obs.get("select") or {}
            if int(sel.get("context", -1)) != DIVE_CONTEXT:
                break
            act = rb(obs)
            if not act:
                break
            seq.append(int(act[0]))
            state = api.search_step(state.searchId, list(act))
            obs = _as_dict(state.observation)
            if len(seq) >= DIVE_COUNTERS:
                break
        return seq if len(seq) == DIVE_COUNTERS else None
    except Exception:
        return None
    finally:
        if state is not None:
            try:
                api.search_end()
            except Exception:
                pass


def _one_rollout(api, root, det, seq, me, rb, opp_policy, guards, max_steps):
    """1つの決定化で、配分 seq をロールインしてから終局までロールアウトする。"""
    for g in guards:
        g.restore()
    state = None
    try:
        state = api.search_begin(root, **det)
        obs = _as_dict(state.observation)
        # search_step は**新しい state を返す**。戻り値を捨てて最初の searchId を
        # 使い回すと同じノードを再生し続けて一歩も進まない（実測で3000ステップ空回り）。
        for idx in seq:
            act = [] if obs.get("select") is None else [idx]
            state = api.search_step(state.searchId, act)
            obs = _as_dict(state.observation)
        for _ in range(max_steps):
            cur = obs.get("current") or {}
            res = int(cur.get("result", -1))
            if res >= 0:
                return 0.5 if res == 2 else (1.0 if res == me else 0.0)
            sel = obs.get("select")
            if sel is None:
                state = api.search_step(state.searchId, [])
                obs = _as_dict(state.observation)
                continue
            actor = int(cur.get("yourIndex", me))
            try:
                act = rb(obs) if actor == me else opp_policy(obs)
            except Exception:
                mn = max(0, int(sel.get("minCount", 0)))
                act = list(range(min(mn, len(sel.get("option") or []))))
            try:
                state = api.search_step(state.searchId, list(act))
            except Exception:      # 不正手 → 最小合法手で1回だけ再試行
                mn = max(0, int(sel.get("minCount", 0)))
                state = api.search_step(
                    state.searchId,
                    list(range(min(mn, len(sel.get("option") or [])))))
            obs = _as_dict(state.observation)
        return None                      # 打ち切り = 未決着なので捨てる
    except Exception:
        return None
    finally:
        if state is not None:
            try:
                api.search_end()
            except Exception:
                pass


def _split_corr(halves) -> float | None:
    """前半16本と後半16本の w の相関。**信号が存在するかの直接の検定**。

    広がり（最良−平均）は雑音でも正になり得るので、それだけでは判断できない。
    同じ配分を独立に2回測って順位が再現するなら相関は正、
    測っているのが雑音だけなら相関は0付近になる。
    """
    a = [h[0] for h in halves]
    b = [h[1] for h in halves]
    if len(a) < 3:
        return None
    sa, sb = statistics.pstdev(a), statistics.pstdev(b)
    if sa == 0 or sb == 0:
        return None
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    cov = statistics.fmean((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / (sa * sb)


def _summarize(results, rb_seq, n_det, elapsed) -> dict:
    ws = [r["w"] for r in results]
    halves = []
    for r in results:
        o = r["outcomes"]
        h = len(o) // 2
        halves.append((statistics.fmean(o[:h]), statistics.fmean(o[h:])))
    # split推定: 前半で選び、後半で評価する（argmax のバイアスを除去）
    best_i = max(range(len(results)), key=lambda i: halves[i][0])
    w_best_split = halves[best_i][1]
    mean_second = statistics.fmean(h[1] for h in halves)

    rb_w = None
    if rb_seq is not None:
        key = sorted(rb_seq)
        for r in results:
            if sorted(r["seq"]) == key:
                rb_w = r["w"]
                break
    return {
        "n_allocs": len(results),
        "n_det": n_det,
        "n_rollouts": sum(len(r["outcomes"]) for r in results),
        "w_mean": statistics.fmean(ws),
        "w_sd": statistics.pstdev(ws),
        "w_max_naive": max(ws),
        "w_min": min(ws),
        "w_best_split": w_best_split,
        "spread_split": w_best_split - mean_second,
        "spread_naive": max(ws) - statistics.fmean(ws),
        "rb_seq": rb_seq,
        "rb_w": rb_w,
        "headroom_vs_rb": (w_best_split - rb_w) if rb_w is not None else None,
        # 信号の有無そのものを測る指標。雑音だけなら0付近になる
        "split_corr": _split_corr(halves),
        "w_range": max(ws) - min(ws),
        "n_unique_w": len(set(ws)),
        "elapsed": round(elapsed, 1),
        "allocs": [{"alloc": r["alloc"], "w": r["w"],
                    "w1": h[0], "w2": h[1]}
                   for r, h in zip(results, halves)],
    }


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="ダメカン配分の広がりを直接測る")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--game-start", type=int, default=0,
                    help="並列時のゲーム番号オフセット（相手と先後の割当を決める）")
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--max-allocs", type=int, default=0, help="0=210全通り")
    ap.add_argument("--fork-turn-min", type=int, default=4)
    ap.add_argument("--max-forks", type=int, default=9999)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--blind", default="",
                    help="ロールアウトで相手の正体を知らないことにする。"
                         "\"pool\" なら決定化ごとに相手プールから抽選（推奨。"
                         "相手が誰か分からない条件の正しいモデル）。指定した"
                         "相手名のデッキと方策を代理として使う（実戦の相手とは別）。"
                         "推論時は相手のデッキリストも方策も未知なので、"
                         "これを外した測定は伸びしろを水増ししている可能性がある")
    ap.add_argument("--probe", type=int, default=0,
                    help="決着済みフォークの早期打ち切り。3配分×この本数で"
                         "結果が1種類なら以降を省く。0=無効")
    ap.add_argument("--rulebase-dir", default="rulebase_v4")
    ap.add_argument("--deck", default="Dragapult")
    ap.add_argument("--opponents",
                    default="mega_lucario,ionos,dragapult,mega_abomasnow")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/dive_pilot.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.eval.hybrid_agent import load_rulebase
    from ptcg_rl.eval.rule_based_opponents import load_opponent
    api, _ = sdk_adapter.load_sdk()

    rng = random.Random(args.seed + args.game_start * 7919)
    our_deck, rb = load_rulebase(args.deck, args.rulebase_dir, instance="pilot")
    rb_guard = _guard_for(rb)
    opp_names = [o.strip() for o in args.opponents.split(",") if o.strip()]

    forks: list[dict] = []
    t0, n_fail, n_roll, n_skip = time.time(), 0, 0, 0
    for gi in range(args.game_start, args.game_start + args.games):
        if len(forks) >= args.max_forks:
            break
        opp_name = opp_names[gi % len(opp_names)]
        opp_deck, opp_policy = load_opponent(opp_name)
        # ロールアウト用の相手。--blind なら実戦とは別の相手を代理に使う。
        # 推論時は相手のデッキリストも方策も分からないので、それを知った状態の
        # 測定は伸びしろを水増ししている。その差を直接測るための切替。
        blind_pool = None
        if args.blind == "pool":
            # 相手が誰か分からない条件。プール全体で平均する
            blind_pool = [load_opponent(n) for n in opp_names]
            roll_deck, roll_policy = opp_deck, opp_policy
        elif args.blind and args.blind != opp_name:
            roll_deck, roll_policy = load_opponent(args.blind)
        else:
            roll_deck, roll_policy = opp_deck, opp_policy
        guards = [rb_guard, _guard_for(opp_policy), _guard_for(roll_policy)]
        if blind_pool:
            guards += [_guard_for(pp) for _, pp in blind_pool]

        me = gi % 2
        game = PTCGGame(our_deck if me == 0 else opp_deck,
                        opp_deck if me == 0 else our_deck)
        obs = game.reset()
        steps = 0
        while not game.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = game.step([]); steps += 1; continue
            ours = (game.acting_player == me)
            turn = int((obs.get("current") or {}).get("turn", 0))
            if (ours and int(sel.get("context", -1)) == DIVE_CONTEXT
                    and int(sel.get("remainDamageCounter", 0)) == DIVE_COUNTERS
                    and turn >= args.fork_turn_min
                    and len(forks) < args.max_forks):
                for g in guards:
                    g.capture()
                rec = measure_fork(api, obs, me, our_deck, roll_deck, rb,
                                   roll_policy, guards, rng, args.rollouts,
                                   args.max_allocs, args.max_steps, args.probe,
                                   blind_pool)
                for g in guards:
                    g.restore()
                if rec is None:
                    n_fail += 1
                elif rec.get("skipped"):
                    n_skip += 1
                    n_roll += rec["n_rollouts"]
                    forks.append({**rec, "game": gi, "opponent": opp_name,
                                  "turn": turn})
                    print(f"[skip ] g{gi} t{turn:2d} {opp_name:15s} "
                          f"決着済み(w={rec['w_mean']*100:.0f}%) "
                          f"{rec['elapsed']:5.1f}s", flush=True)
                else:
                    rec.update({"game": gi, "opponent": opp_name, "turn": turn})
                    forks.append(rec)
                    n_roll += rec["n_rollouts"]
                    print(f"[pilot] g{gi} t{turn:2d} {opp_name:15s} "
                          f"{rec['n_allocs']:3d}配分×{rec['n_det']}本"
                          f"={rec['n_rollouts']:5d}  {rec['elapsed']:6.1f}s  "
                          f"w平均{rec['w_mean']*100:5.1f}% "
                          f"広がり(split){rec['spread_split']*100:+5.2f}pt "
                          f"RB比{(rec['headroom_vs_rb'] or 0)*100:+5.2f}pt",
                          flush=True)
            obs = game.step(rb(obs) if ours else opp_policy(obs))
            steps += 1
        game.finish()

    el = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "config": vars(args), "forks": forks, "n_forks": len(forks),
        "n_fork_failures": n_fail, "n_rollouts": n_roll,
        "elapsed_sec": round(el, 1),
        "rollouts_per_sec": round(n_roll / max(el, 1e-9), 2),
    }, ensure_ascii=False), encoding="utf-8")
    print(f"\nfork {len(forks)} (うち決着済みで打ち切り {n_skip}) / "
          f"失敗 {n_fail} / ロールアウト {n_roll:,} / "
          f"{el:.0f}秒 ({n_roll/max(el,1e-9):.1f}本/秒)\n保存: {args.out}")


if __name__ == "__main__":
    main()
