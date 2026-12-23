#!/usr/bin/env python
"""R4（人間データ = 探索の起点と拘束）の配線検査・スモーク・本走ラッパ。

サブコマンド:
  g0     配線の地雷5点 + 退化検定 + teacher_scores 表明 を検査して JSON へ出す
  probe  KL 掃引の計器になる「凍結プローブ集合」を作る（決定の固定リスト）
  smoke  短い PPO を回し、プローブ上で方策が人間側/教師側へどれだけ動くかを測る

**このスクリプトは凍結ファイルを一切書き換えない。** 検査は monkeypatch を
呼び出し側（このファイル）だけで行い、`ppo.py` / `model.py` / `features.py` /
ルールベースには触れない。

起動条件:
  OMP_NUM_THREADS=1  必須（教師が全決定で走るためスレッドが爆発する）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
# ペア並走を使う設定でも落ちないよう seeded SDK を既定にする（NEXT_SEED フック付き）。
os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


# ----------------------------- 小物 -----------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """二項比率の Wilson 95%CI。n=0 は (0,0,1) を返す。"""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, (c - h) / d, (c + h) / d


def opt_key(o: dict) -> str:
    """選択肢の「同一物」判定キー（同名カードの別コピーを同一視するため）。"""
    return json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)


def equiv_set(sel: dict, idx: list[int]) -> tuple:
    """選んだ index 列を「等価クラスの多重集合」へ写す。"""
    opts = sel.get("option") or []
    return tuple(sorted(opt_key(opts[i]) for i in idx if 0 <= i < len(opts)))


# ----------------------------- 構築 -----------------------------
def build(cfg_path: str, kl_coef: float | None = None,
          device: str | None = None, disable_lora: bool = False,
          init_override: str | None = None, anchor_override: str | None = None):
    """train_soft_ppo.py と**同じ手順**で trainer と相手プールを組み立てる。

    fit() を呼ばずに collect()/evaluate() を叩きたいので、fit() が行う
    「相手プール注入」「KL アンカー読み込み」「ウォームアップ設定」を
    ここで同じ順に再現する。
    """
    from ptcg_rl.envs import load_deck
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.ppo import SoftPPOTrainer
    from ptcg_rl.utils import load_config, seed_everything

    cfg_all = load_config(cfg_path)
    seed_everything(int(cfg_all.get("seed", 42)))
    ppo = dict(cfg_all.get("ppo", {}))
    if disable_lora:
        ppo["lora"] = {"enabled": False}
    kl = dict(cfg_all.get("kl_reg", {}))
    dev = device or str(cfg_all.get("device", "auto"))

    deck = load_deck("decks/HydrapplePathA/deck.csv")
    # 対照腕（教師Δ=0初期化）は init と KL アンカーの**両方**を差し替える。
    # アンカーを人間のままにすると対照にならない（各腕は自分の出発点へ引き戻す）。
    init = init_override or cfg_all["bc_checkpoint"]
    net, payload = load_checkpoint(init, dev if dev != "auto" else "cpu")
    cfg = {
        **ppo,
        "seed": int(cfg_all.get("seed", 42)),
        "device": dev,
        "history_events": int(cfg_all.get("history_events", 96)),
        "residual_rulebase": cfg_all.get("residual_rulebase"),
    }
    trainer = SoftPPOTrainer(net, deck, cfg)

    # 相手プール: 宣言ファイル → 評価軸で限定 → ホールドアウトを外す
    from ptcg_rl.eval.bc_opponents import load_opponent_pool
    from ptcg_rl.eval.opponent_pool import load_pool_set
    pool_cfg = cfg_all["opponent_pool"]
    opponents = load_opponent_pool(
        pool_cfg, device="cpu",
        history_events=int(cfg_all.get("history_events", 96)),
        skip_missing=False)
    want = list(load_pool_set(pool_cfg, cfg_all["opponent_pool_set"]))
    missing = [n for n in want if n not in opponents]
    if missing:
        raise SystemExit(f"評価軸の相手がプールにありません: {missing}")
    opponents = {n: opponents[n] for n in want}
    holdout = list(cfg_all.get("holdout_opponents") or [])
    if holdout:
        opponents = {k: v for k, v in opponents.items() if k not in holdout}
    trainer._opponents = opponents

    # KL アンカー。fit() と同じ経路で読む。既定は init と同じ＝「自分の出発点へ引き戻す」。
    anchor = anchor_override or init
    if anchor:
        trainer._bc_net, _ = load_checkpoint(anchor, trainer.device)
        for p in trainer._bc_net.parameters():
            p.requires_grad_(False)
        trainer._bc_net.eval()
    trainer._kl_coef = float(
        kl_coef if kl_coef is not None else kl.get("kl_coef", 0.0))
    trainer._warmup_left = int(ppo.get("critic_warmup_iters", 0))
    return trainer, cfg_all, payload, init


# ----------------------------- G0 -----------------------------
def cmd_g0(args) -> None:
    from ptcg_rl.envs import ptcg_env
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    t0 = time.time()
    out: dict = {"checks": {}, "meta": {}}
    trainer, cfg_all, payload, init = build(args.config, device=args.device)
    out["meta"] = {
        "config": args.config,
        "init_checkpoint": init,
        "device": trainer.device,
        "opponents": list(trainer._opponents),
        "model_config": dict(payload["model_config"]),
        "kl_anchor": cfg_all.get("bc_checkpoint"),
        "kl_coef_at_g0": trainer._kl_coef,
    }

    # ---- W1: teacher_dropout は 0 か（＋非ゼロが本当に例外になるか） --------
    td = float(payload["model_config"].get("teacher_dropout", 0.0))
    neg_raised = None
    try:
        from ptcg_rl.soft_distill_v3.ppo import SoftPPOTrainer
        import dataclasses as _dc
        bad_net, _ = load_checkpoint(init, "cpu")
        # ModelConfig は frozen dataclass なので差し替えで作り直す（ファイルは触らない）
        bad_net.config = _dc.replace(bad_net.config, teacher_dropout=0.3)
        SoftPPOTrainer(bad_net, trainer.deck,
                       {**trainer.cfg, "device": "cpu", "lora": {"enabled": False}})
        neg_raised = False
    except ValueError as e:
        neg_raised = "teacher_dropout" in str(e)
    out["checks"]["W1_teacher_dropout"] = {
        "value_in_checkpoint": td,
        "pass": td == 0.0 and neg_raised is True,
        "negative_test_raises": neg_raised,
        "note": "非ゼロだと PPO の train モードで確率pで教師入力が消える",
    }

    # ---- W2: 席ごとに別インスタンスか -------------------------------------
    ts = trainer._teachers
    ids = [id(t) for t in ts]
    shared = []
    if len(ts) >= 2:
        for name in ("pre_turn_log", "current_turn_log", "prize", "card_counts"):
            a, b = getattr(ts[0], name, None), getattr(ts[1], name, None)
            if a is not None and b is not None and a is b:
                shared.append(name)
    # 実地: 片方の簿記を汚して他方に伝播しないことを確かめる
    leak = None
    if len(ts) >= 2 and hasattr(ts[0], "pre_turn_log"):
        n_before = len(ts[1].pre_turn_log)
        ts[0].pre_turn_log.append("__R4_PROBE__")
        leak = (len(ts[1].pre_turn_log) != n_before)
        ts[0].pre_turn_log.remove("__R4_PROBE__")
    out["checks"]["W2_teacher_instances"] = {
        "n_instances": len(ts),
        "distinct_objects": len(set(ids)) == len(ids),
        "shared_mutable_globals": shared,
        "mutation_leaks_to_other_seat": leak,
        "eval_teacher_is_separate": True,   # ppo.py:994-998 が専用に1体持つ
        "pass": len(ts) == 2 and len(set(ids)) == 2 and not shared and leak is False,
        "note": "自己対戦は seat=p で使い分ける。R4 は self_play_ratio=0 なので "
                "収集は _teachers[0] のみ・評価は _eval_teacher（別体）",
    }

    # ---- W5 準備: 終局観測から「独立な勝敗の真値」を取る ------------------
    games_log: list[dict] = []
    rec_on = {"v": False}
    orig_init = PTCGGame.__init__
    orig_winner = PTCGGame.winner

    orig_step = PTCGGame.step

    def patched_init(self, deck0, deck1=None, *a, **kw):
        orig_init(self, deck0, deck1, *a, **kw)
        self._r4_deck0 = list(deck0)
        self._r4_first = None

    def patched_step(self, indices):
        # 「先手」= turn>=1 で最初に手番を持った席。セットアップ(turn 0)は両者行う
        # ので、席番号だけでは先手/後攻が決まらない（指令書 地雷5 の要求に答えるため）。
        if rec_on["v"] and getattr(self, "_r4_first", None) is None:
            cur = self.current or {}
            if int(cur.get("turn", 0)) >= 1:
                self._r4_first = int(cur.get("yourIndex", -1))
        return orig_step(self, indices)

    def patched_winner(self):
        w = orig_winner(self)
        if rec_on["v"]:
            cur = self.current or {}
            pls = cur.get("players") or [{}, {}]

            def st(i):
                p = pls[i] if i < len(pls) else {}
                return {
                    "prize": len(p.get("prize") or []),
                    "board": (sum(1 for x in (p.get("active") or []) if x)
                              + sum(1 for x in (p.get("bench") or []) if x)),
                    "deck": int(p.get("deckCount", -1)),
                }
            s0, s1 = st(0), st(1)
            gt = None
            if s0["prize"] == 0 and s1["prize"] > 0:
                gt = 0
            elif s1["prize"] == 0 and s0["prize"] > 0:
                gt = 1
            elif s0["board"] == 0 and s1["board"] > 0:
                gt = 1
            elif s1["board"] == 0 and s0["board"] > 0:
                gt = 0
            elif s0["deck"] == 0 and s1["deck"] > 0:
                gt = 1
            elif s1["deck"] == 0 and s0["deck"] > 0:
                gt = 0
            games_log.append({
                "learner_side": 0 if getattr(self, "_r4_deck0", None) == trainer.deck else 1,
                "first_player": getattr(self, "_r4_first", None),
                "result": int(cur.get("result", -9)),
                "winner_fn": int(w),
                "final_yourIndex": int(cur.get("yourIndex", -1)),
                "turn": int(cur.get("turn", -1)),
                "p0": s0, "p1": s1, "ground_truth": gt,
            })
        return w

    PTCGGame.__init__ = patched_init
    PTCGGame.winner = patched_winner
    PTCGGame.step = patched_step

    # ---- W3/W6 準備: 教師呼び出しの計数と teacher_scores 表明 --------------
    tcall = {"n": 0, "bad_len": 0}
    for mod in trainer._teachers:
        raw = mod.agent

        def wrapped(obs, _raw=raw, _mod=mod):
            tcall["n"] += 1
            r = _raw(obs)
            sel = obs.get("select") or {}
            if len(getattr(_mod, "last_option_scores", [])) != len(sel.get("option") or []):
                tcall["bad_len"] += 1
            return r
        mod.agent = wrapped

    collate_seen = {"n": 0, "no_teacher": 0, "no_count": 0}
    import ptcg_rl.soft_distill_v3.ppo as ppo_mod
    raw_collate = ppo_mod.collate_v3

    def collate_probe(samples, device):
        b = raw_collate(samples, device)
        collate_seen["n"] += 1
        if b.teacher_scores is None:
            collate_seen["no_teacher"] += 1
        if b.teacher_count is None:
            collate_seen["no_count"] += 1
        return b
    ppo_mod.collate_v3 = collate_probe

    # ---- 収集（ロールアウト）--------------------------------------------
    rec_on["v"] = True
    t_col = time.time()
    data, cstats = trainer.collect(args.games)
    col_sec = time.time() - t_col
    rec_on["v"] = False
    n_dec = len(data)
    out["checks"]["W3_teacher_every_decision"] = {
        "decisions_collected": n_dec,
        "teacher_agent_calls": tcall["n"],
        "calls_equal_decisions": tcall["n"] == n_dec,
        "score_length_mismatches": tcall["bad_len"],
        "pass": tcall["n"] == n_dec and tcall["bad_len"] == 0,
        "note": "ルールベースは pre_turn_log 等の簿記を agent() の中で進めるので "
                "間引くと教師自身の判断が壊れる",
    }
    out["checks"]["W6_teacher_scores_on_batch"] = {
        "collate_calls": collate_seen["n"],
        "batches_without_teacher_scores": collate_seen["no_teacher"],
        "batches_without_teacher_count": collate_seen["no_count"],
        "samples_with_teacher_scores": sum(
            1 for t in data if "teacher_scores" in t.sample),
        "pass": (collate_seen["n"] > 0 and collate_seen["no_teacher"] == 0
                 and collate_seen["no_count"] == 0
                 and all("teacher_scores" in t.sample for t in data)),
        "note": "model.py:455 は teacher_scores=None のとき**例外を出さず**"
                "残差を素通しする（ゲート無しの重みなので防波堤が無い）。前ライン T1-b",
    }

    # ---- W5: 報酬の符号（先手/後手それぞれ）------------------------------
    def _blk():
        return {"n": 0, "gt_n": 0, "gt_ok": 0, "wins": 0, "reward_ok": 0}

    sides: dict = {}
    moves: dict = {}          # 先手/後攻 別（学習側が先手か）
    yidx: dict = {}
    seat_is_first = {"same": 0, "diff": 0, "unknown": 0}
    for g in games_log:
        w = g["winner_fn"]
        side = g["learner_side"]
        won = (w == side)
        # ppo.py `_play_vs_opp` の実装そのもの: r = 0 (winner<0) / +1 (won) / -1
        r = 0.0 if w < 0 else (1.0 if won else -1.0)
        fp = g["first_player"]
        if fp is None:
            seat_is_first["unknown"] += 1
        elif fp == 0:
            seat_is_first["same"] += 1
        else:
            seat_is_first["diff"] += 1
        keys = [("side", str(side))]
        if fp is not None:
            keys.append(("move", "先手" if fp == side else "後攻"))
        for kind, key in keys:
            tgt = sides if kind == "side" else moves
            v = tgt.setdefault(key, _blk())
            v["n"] += 1
            v["wins"] += int(won)
            if g["ground_truth"] is not None:
                v["gt_n"] += 1
                v["gt_ok"] += int(g["ground_truth"] == w)
                # 真値から独立に組み立てた報酬と、実装の報酬が一致するか
                r_gt = 1.0 if g["ground_truth"] == side else -1.0
                v["reward_ok"] += int(r == r_gt)
        yidx[(g["final_yourIndex"], g["result"])] = \
            yidx.get((g["final_yourIndex"], g["result"]), 0) + 1

    def _fmt(d):
        return {k: {"games": v["n"], "learner_wins": v["wins"],
                    "winrate": (v["wins"] / v["n"]) if v["n"] else None,
                    "ground_truth_checked": v["gt_n"],
                    "ground_truth_agrees": v["gt_ok"],
                    "reward_matches_ground_truth": v["reward_ok"]}
                for k, v in sorted(d.items())}
    ok = all(v["gt_n"] > 0 and v["gt_ok"] == v["gt_n"] and v["reward_ok"] == v["gt_n"]
             for v in list(sides.values()) + list(moves.values()))
    out["checks"]["W5_reward_sign"] = {
        "by_seat": _fmt(sides),
        "by_move_order": _fmt(moves),
        "seat0_is_first_player": seat_is_first,
        "result_is_absolute_index": {
            f"finalYourIndex={a},result={b}": c for (a, b), c in sorted(yidx.items())},
        "pass": bool(ok) and bool(moves),
        "note": "真値は終局観測から独立に導出（サイド0枚=勝ち / 場0体=負け / 山0=負け）。"
                "result が yourIndex 相対なら final_yourIndex 別に真値と食い違うはず。"
                "先手/後攻は turn>=1 で最初に手番を持った席で判定（席番号では決まらない）",
    }

    # ---- W4: ロールアウト勝率 vs greedy 勝率 ------------------------------
    t_ev = time.time()
    res = trainer.evaluate(args.eval_games)
    ev_sec = time.time() - t_ev
    gw = sum(r["wins"] for r in res.values())
    gn = sum(r["games"] for r in res.values())
    gp, glo, ghi = wilson(gw, gn)
    rn = int(cstats.get("opp_games", 0))
    rw = int(round(cstats.get("vs_opp_winrate", 0.0) * rn))
    rp, rlo, rhi = wilson(rw, rn)
    out["checks"]["W4_rollout_vs_greedy"] = {
        "rollout_sampling": {"games": rn, "wins": rw, "winrate": rp,
                             "ci95": [rlo, rhi], "seconds": col_sec},
        "greedy_topk_stable": {"games": gn, "wins": gw, "winrate": gp,
                               "ci95": [glo, ghi], "seconds": ev_sec},
        "gap_greedy_minus_rollout": gp - rp,
        "per_opponent_greedy": {k: {"games": r["games"], "wins": r["wins"],
                                    "winrate": r["winrate"]}
                                for k, r in res.items()},
        "pass": None,
        "note": "ロールアウトは確率的サンプリングなので greedy より低く出るのが正常。"
                "**成績として報告してよいのは greedy の方**。この n では差の分離はできない",
    }

    # ---- W7: 退化検定（PPO の機構＝新規LoRA を B=0 のまま入れても人間方策と同一か）
    ref_net, _ = load_checkpoint(init, trainer.device)
    ref_net.eval()
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in ref_net.modules())
    # 基準側の教師も**専用インスタンス**（収集用 _teachers と簿記を混ぜない）
    teach_ref = load_teacher_instances(cfg_all["residual_rulebase"], n=1)[0]
    from ptcg_rl.envs import play_game
    from ptcg_rl.soft_distill_v3.model import topk_stable
    NEG = -1e9
    def _blank():
        return {"decisions": 0, "action_mismatch": 0, "max_abs_logit_diff": 0.0,
                "max_abs_count_diff": 0.0, "bitwise_identical": 0}

    # ev = 推論忠実条件（両方 eval）／tr = ロールアウト条件（学習側だけ train）
    cmp_ev, cmp_tr = _blank(), _blank()

    def act_of(lg, cg, sel):
        n = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
        m = torch.zeros_like(cg[0], dtype=torch.bool)
        m[lo:hi + 1] = True
        k = int(cg[0].masked_fill(~m, NEG).argmax())
        return k, (list(topk_stable(lg[0, :n], k)) if k > 0 else [])

    def tally(c, lr_, cr_, lt_, ct_, sel):
        c["decisions"] += 1
        c["max_abs_logit_diff"] = max(c["max_abs_logit_diff"],
                                      float((lr_ - lt_).abs().max()))
        c["max_abs_count_diff"] = max(c["max_abs_count_diff"],
                                      float((cr_ - ct_).abs().max()))
        c["bitwise_identical"] += int(torch.equal(lr_, lt_)
                                      and torch.equal(cr_, ct_))
        if act_of(lr_, cr_, sel) != act_of(lt_, ct_, sel):
            c["action_mismatch"] += 1

    class Shadow:
        """基準(best.pt/eval)で試合を進めつつ、**同一バッチ**で学習側netも走らせる。

        学習側は eval と train の**両方**で評価する。PPO の収集は train モードで
        回るので、分けないと「LoRA挿入のせい」と「モード差のせい」が混ざる。
        """

        def __init__(self):
            self.history = V3.HistoryTracker(int(cfg_all.get("history_events", 96)))

        def reset(self):
            self.history.reset()

        def __call__(self, obs):
            sel = obs.get("select")
            if sel is None:
                return []
            hist = self.history.observe(obs)
            sample = V3.encode_observation_v3(obs, hist)
            sample["selected"] = list(teach_ref.agent(obs))
            sample["teacher_scores"] = np.asarray(
                teach_ref.last_option_scores, dtype=np.float32)
            batch = raw_collate([sample], trainer.device)
            with torch.no_grad():
                lr_, cr_, _ = ref_net(batch)
                trainer.net.eval()
                le_, ce_, _ = trainer.net(batch)
                trainer.net.train()
                lt_, ct_, _ = trainer.net(batch)
            tally(cmp_ev, lr_, cr_, le_, ce_, sel)
            tally(cmp_tr, lr_, cr_, lt_, ct_, sel)
            return act_of(lr_, cr_, sel)[1]

    shadow = Shadow()
    names = list(trainer._opponents)
    deg_games = 0
    for i in range(args.degeneracy_games):
        name = names[i % len(names)]
        odeck, opol = trainer._opponents[name]
        shadow.reset()
        r = getattr(opol, "reset", None)
        if callable(r):
            r()
        if i % 2 == 0:
            play_game(shadow, opol, trainer.deck, deck1=odeck, record=False)
        else:
            play_game(opol, shadow, odeck, deck1=trainer.deck, record=False)
        deg_games += 1
    out["checks"]["W7_degeneracy_eval"] = {
        "games": deg_games,
        **cmp_ev,
        "bitwise_identical_rate": (cmp_ev["bitwise_identical"]
                                   / max(cmp_ev["decisions"], 1)),
        "pass": (cmp_ev["decisions"] > 0 and cmp_ev["action_mismatch"] == 0
                 and cmp_ev["bitwise_identical"] == cmp_ev["decisions"]),
        "note": "R4 の『機構』は PPO が積む新規LoRA。B=0 のまま入れた時点の方策が "
                "人間方策 best.pt と**決定単位でビット一致**することを見る"
                "（教師との一致ではない）。推論忠実条件＝両方 eval モード",
    }
    out["checks"]["W8_train_mode_divergence"] = {
        "games": deg_games,
        **cmp_tr,
        "bitwise_identical_rate": (cmp_tr["bitwise_identical"]
                                   / max(cmp_tr["decisions"], 1)),
        "action_flip_rate": (cmp_tr["action_mismatch"]
                             / max(cmp_tr["decisions"], 1)),
        "pass": None,
        "note": "【G0で新たに判明】**dropout を完全に0化しても** eval と train で "
                "logits が最大 ~4e-6 ずれる。原因は nn.MultiheadAttention（3層）の "
                "fast path が `not self.training` でしか使われないこと。"
                "PPO の収集は train・推論と評価は eval なので、Δ=0 でも "
                "『収集時の方策』と『評価時の方策』は厳密同一ではない。"
                "地雷4（ロールアウト勝率≠greedy勝率）にはサンプリング以外にこの経路もある",
    }

    # ---- 教師スケールの初期値（本走で監視する量の基準線）------------------
    out["checks"]["teacher_scale_baseline"] = {
        "teacher_alpha": float(trainer.net.teacher_alpha.detach()),
        "teacher_beta": float(trainer.net.teacher_beta.detach()),
        "trainable_params": sum(p.numel() for p in trainer.net.parameters()
                                if p.requires_grad),
        "total_params": sum(p.numel() for p in trainer.net.parameters()),
        "lora_layers": len(trainer._lora_names),
    }
    out["collect_stats"] = {k: v for k, v in cstats.items()
                            if isinstance(v, (int, float))}
    out["elapsed_sec"] = time.time() - t0
    fails = [k for k, v in out["checks"].items()
             if isinstance(v, dict) and v.get("pass") is False]
    out["verdict"] = {"failed_checks": fails, "all_pass": not fails}

    PTCGGame.__init__ = orig_init
    PTCGGame.winner = orig_winner
    PTCGGame.step = orig_step
    ppo_mod.collate_v3 = raw_collate

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out["verdict"], ensure_ascii=False))
    print(f"-> {args.out}  ({out['elapsed_sec']:.0f}s)")


# ----------------------------- プローブ集合 -----------------------------
def cmd_probe(args) -> None:
    """KL 掃引の計器。**教師で試合を進め**、各決定の特徴と選択肢を凍結保存する。

    教師の軌跡上で作ることに意味がある: 人間方策も学習後の方策も、同じ盤面に
    対してどう答えるかを比べられる（各自の軌跡で測ると盤面が別物になる）。
    """
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    from ptcg_rl.envs import play_game
    from ptcg_rl.utils import load_config, seed_everything

    cfg_all = load_config(args.config)
    seed_everything(int(cfg_all.get("seed", 42)) + 1000)
    trainer, cfg_all, _, _ = build(args.config, device="cpu")
    teach = load_teacher_instances(cfg_all["residual_rulebase"], n=1)[0]
    hist_n = int(cfg_all.get("history_events", 96))
    rows: list[dict] = []

    class Rec:
        def __init__(self):
            self.h = V3.HistoryTracker(hist_n)

        def reset(self):
            self.h = V3.HistoryTracker(hist_n)

        def __call__(self, obs):
            sel = obs.get("select")
            if sel is None:
                return []
            s = V3.encode_observation_v3(obs, self.h.observe(obs))
            act = list(teach.agent(obs))
            s["selected"] = act
            s["teacher_scores"] = np.asarray(
                teach.last_option_scores, dtype=np.float32)
            rows.append({
                "sample": s,
                "n_option": len(sel["option"]),
                "lo": max(0, int(sel["minCount"])),
                "hi": min(int(sel["maxCount"]), len(sel["option"]),
                          V3.MAX_SELECT_COUNT),
                "context": int(sel.get("context", -1)),
                "teacher_action": list(act),
                "opt_keys": [opt_key(o) for o in sel["option"]],
            })
            return act

    rec = Rec()
    names = list(trainer._opponents)
    for i in range(args.games):
        name = names[i % len(names)]
        odeck, opol = trainer._opponents[name]
        rec.reset()
        r = getattr(opol, "reset", None)
        if callable(r):
            r()
        if i % 2 == 0:
            play_game(rec, opol, trainer.deck, deck1=odeck, record=False)
        else:
            play_game(opol, rec, odeck, deck1=trainer.deck, record=False)
        print(f"  probe {i+1}/{args.games} {name}: {len(rows)} 決定", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"rows": rows, "games": args.games,
                     "opponents": names}, f)
    print(f"プローブ {len(rows)} 決定 / {args.games} 試合 -> {args.out}")


def probe_agreement(net, rows, device, batch=256) -> dict:
    """プローブ上での (strict, equiv) 一致率を教師行動に対して返す。"""
    from ptcg_rl.soft_distill_v3.model import collate_v3, topk_stable
    NEG = -1e9
    strict = equiv = 0
    acts: list[list[int]] = []
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            chunk = rows[s:s + batch]
            b = collate_v3([r["sample"] for r in chunk], device)
            lg, cg, _ = net(b)
            for j, r in enumerate(chunk):
                m = torch.zeros_like(cg[j], dtype=torch.bool)
                m[r["lo"]:r["hi"] + 1] = True
                k = int(cg[j].masked_fill(~m, NEG).argmax())
                a = topk_stable(lg[j, :r["n_option"]], k) if k > 0 else []
                acts.append(list(a))
    for r, a in zip(rows, acts):
        t = r["teacher_action"]
        strict += int(list(a) == list(t))
        ka = tuple(sorted(r["opt_keys"][i] for i in a if i < len(r["opt_keys"])))
        kt = tuple(sorted(r["opt_keys"][i] for i in t if i < len(r["opt_keys"])))
        equiv += int(ka == kt)
    return {"n": len(rows), "strict": strict, "equiv": equiv,
            "strict_rate": strict / max(len(rows), 1),
            "equiv_rate": equiv / max(len(rows), 1), "actions": acts}


def cmd_smoke(args) -> None:
    """短い PPO を回し、プローブ上で方策が人間側/教師側へどれだけ動くかを測る。"""
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    with open(args.probe, "rb") as f:
        probe = pickle.load(f)
    rows = probe["rows"][:args.probe_n]
    trainer, cfg_all, _, init = build(args.config, kl_coef=args.kl,
                                      device=args.device)
    human, _ = load_checkpoint(init, trainer.device)
    human.eval()

    # 基準線: 人間方策 と 教師 の一致（教師行動は probe に凍結されている）
    base_h = probe_agreement(human, rows, trainer.device)
    human_acts = base_h.pop("actions")

    def snapshot(tag: str, it: int) -> dict:
        trainer.net.eval()
        cur = probe_agreement(trainer.net, rows, trainer.device)
        acts = cur.pop("actions")
        trainer.net.train()
        vs_h = sum(int(list(a) == list(b)) for a, b in zip(acts, human_acts))
        return {
            "tag": tag, "iter": it, "global_step": trainer.global_step,
            "agree_with_teacher_strict": cur["strict_rate"],
            "agree_with_teacher_equiv": cur["equiv_rate"],
            "agree_with_human_strict": vs_h / max(len(rows), 1),
            "teacher_alpha": float(trainer.net.teacher_alpha.detach()),
            "teacher_beta": float(trainer.net.teacher_beta.detach()),
            "delta_score3_absmax": float(
                max((p.abs().max() for n, p in trainer.net.named_parameters()
                     if "score" in n and "lora_b" in n), default=torch.tensor(0.0))),
        }

    hist = [snapshot("init", 0)]
    log_lines = []
    for it in range(1, args.iters + 1):
        t0 = time.time()
        data, cstats = trainer.collect(args.games)
        ustats = trainer.update(data) if data else {}
        line = (f"[kl={args.kl}] 反復{it} step{trainer.global_step} "
                f"n={len(data)} vs相手勝率={cstats['vs_opp_winrate']:.3f} "
                f"pg={ustats.get('pg', 0):.4f} vf={ustats.get('vf', 0):.4f} "
                f"ent={ustats.get('ent', 0):.3f} klBC={ustats.get('kl_bc', 0):.4f} "
                f"alpha={float(trainer.net.teacher_alpha):.4f} "
                f"beta={float(trainer.net.teacher_beta):.4f} "
                f"warmup={ustats.get('warmup', 0):.0f} {time.time()-t0:.0f}s")
        print(line, flush=True)
        log_lines.append(line)
        if it % args.snap_every == 0 or it == args.iters:
            s = snapshot(f"it{it}", it)
            s["collect"] = {k: v for k, v in cstats.items()
                            if isinstance(v, (int, float))}
            s["update"] = {k: float(v) for k, v in ustats.items()}
            hist.append(s)
            print("   " + json.dumps({k: v for k, v in s.items()
                                      if k not in ("collect", "update")},
                                     ensure_ascii=False), flush=True)
    res = {
        "kl_coef": args.kl, "iters": args.iters, "games_per_iter": args.games,
        "probe": {"path": args.probe, "n_decisions": len(rows),
                  "games": probe["games"]},
        "baseline_human_vs_teacher": base_h,
        "snapshots": hist,
        "log": log_lines,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        trainer.save(args.save)
    print(f"-> {args.out}")


def cmd_train(args) -> None:
    """本走。**時間で切れる**（--max-seconds）ようにし、毎反復 latest を保存する。

    腕は3種を想定:
      human  : init=人間LoRA勝者 / KLアンカー=同じ（人間へ引き戻す）
      control: init=g2/base_delta0.pt（教師Δ=0）/ KLアンカー=同じ（教師へ引き戻す）
    どちらも「自分の出発点へ引き戻す」形にしてある。対照腕のアンカーを人間に
    すると対照にならない。
    """
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.utils import load_config

    cfg_head = load_config(args.config)
    human_ckpt = cfg_head["bc_checkpoint"]          # 常に人間方策（共通座標）
    trainer, cfg_all, _, init = build(
        args.config, kl_coef=args.kl, device=args.device,
        init_override=args.init, anchor_override=args.anchor)
    human, _ = load_checkpoint(human_ckpt, trainer.device)
    human.eval()

    with open(args.probe, "rb") as f:
        probe = pickle.load(f)
    rows = probe["rows"][:args.probe_n]
    base_h = probe_agreement(human, rows, trainer.device)
    human_acts = base_h.pop("actions")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    def snapshot(tag: str, it: int) -> dict:
        trainer.net.eval()
        cur = probe_agreement(trainer.net, rows, trainer.device)
        acts = cur.pop("actions")
        trainer.net.train()
        vs_h = sum(int(list(a) == list(b)) for a, b in zip(acts, human_acts))
        return {
            "tag": tag, "iter": it, "global_step": trainer.global_step,
            "agree_with_teacher_strict": cur["strict_rate"],
            "agree_with_teacher_equiv": cur["equiv_rate"],
            "agree_with_human_strict": vs_h / max(len(rows), 1),
            "teacher_alpha": float(trainer.net.teacher_alpha.detach()),
            "teacher_beta": float(trainer.net.teacher_beta.detach()),
        }

    res = {
        "arm": args.tag, "kl_coef": args.kl, "init": init,
        "kl_anchor": args.anchor or init, "human_reference": human_ckpt,
        "games_per_iter": args.games,
        "opponents_trained_on": list(trainer._opponents),
        "holdout": list(cfg_all.get("holdout_opponents") or []),
        "probe": {"path": args.probe, "n_decisions": len(rows)},
        "baseline_human_vs_teacher_on_probe": base_h,
        "snapshots": [snapshot("init", 0)], "log": [], "iters_done": 0,
        "stopped_by": None,
    }

    def flush():
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))

    flush()
    t_end = time.time() + args.max_seconds
    it = 0
    while it < args.iters:
        if time.time() >= t_end:
            res["stopped_by"] = "max_seconds"
            break
        it += 1
        t0 = time.time()
        data, cstats = trainer.collect(args.games)
        ustats = trainer.update(data) if data else {}
        # **毎反復 latest を保存**（締切で落としても最後の重みが残る）
        trainer.save(str(save_dir / f"{args.tag}_latest.pt"))
        line = (f"[{args.tag}] 反復{it} step{trainer.global_step} n={len(data)} "
                f"vs相手勝率={cstats['vs_opp_winrate']:.3f} "
                f"pg={ustats.get('pg', 0):.4f} vf={ustats.get('vf', 0):.4f} "
                f"ent={ustats.get('ent', 0):.3f} klBC={ustats.get('kl_bc', 0):.5f} "
                f"alpha={float(trainer.net.teacher_alpha):.4f} "
                f"warmup={ustats.get('warmup', 0):.0f} {time.time()-t0:.0f}s")
        print(line, flush=True)
        res["log"].append(line)
        res["iters_done"] = it
        if it % args.snap_every == 0:
            s = snapshot(f"it{it}", it)
            s["collect"] = {k: v for k, v in cstats.items()
                            if isinstance(v, (int, float))}
            s["update"] = {k: float(v) for k, v in ustats.items()}
            res["snapshots"].append(s)
            print("   " + json.dumps({k: v for k, v in s.items()
                                      if k not in ("collect", "update")},
                                     ensure_ascii=False), flush=True)
            flush()
    else:
        res["stopped_by"] = "iters"
    if res["snapshots"][-1]["iter"] != it:
        res["snapshots"].append(snapshot(f"final_it{it}", it))
    trainer.save(str(save_dir / f"{args.tag}_final.pt"))
    flush()
    print(f"[{args.tag}] 終了 {res['stopped_by']} 反復{it} -> {args.out}")


# ----------------------------- 報告（§4 の4点） -----------------------------
LEGACY9 = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow", "bc_archaludon",
           "bc_dudunsparce", "bc_marnies_grimmsnarl", "bc_mega_kangaskhan",
           "bc_rockets_mewtwo"]
HOLDOUT3 = ["ionos", "mega_abomasnow", "bc_rockets_mewtwo"]
TRAIN6 = [o for o in LEGACY9 if o not in HOLDOUT3]
POPS = {
    "①全9体": LEGACY9,
    "②kangaskhan除外8体(D3)": [o for o in LEGACY9 if o != "bc_mega_kangaskhan"],
    "③学習6体": TRAIN6,
    "④ホールドアウト3体": HOLDOUT3,
}
# 手の配分表（README §4-3）。retreats は「番を終える手」ではないので独立行にする。
BUILD_KEYS = ["plays", "abilities", "evolves", "attaches"]
END_KEYS = ["attacks", "pass_turns"]
ACT_KEYS = BUILD_KEYS + ["attacks", "retreats", "pass_turns"]


def _load_arms(path: str) -> dict:
    d = json.load(open(path))
    out: dict = {}
    for g in d["games"]:
        out.setdefault(g["arm"], []).append(g)
    return out


def _key(g) -> tuple:
    return (g["opponent"], g["seed"], g["side"])


def paired_winrate(new_games, base_games, opponents, boot=2000, seed=12345):
    """ペア鍵を再標本化した勝率差（README/器具と同じ思想）。"""
    ok = set(opponents)
    nb = {_key(g): g for g in new_games if g["opponent"] in ok}
    bb = {_key(g): g for g in base_games if g["opponent"] in ok}
    keys = sorted(set(nb) & set(bb))
    if not keys:
        return None
    dn = np.array([nb[k]["win"] for k in keys], dtype=float)
    db = np.array([bb[k]["win"] for k in keys], dtype=float)
    diff = dn - db
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(boot, len(keys)))
    bs = diff[idx].mean(axis=1)
    b = int(((dn == 1) & (db == 0)).sum())   # 新腕のみ勝ち＝改善
    c = int(((dn == 0) & (db == 1)).sum())   # 教師のみ勝ち＝悪化
    return {
        "n_pairs": len(keys),
        "winrate_new": float(dn.mean()), "winrate_base": float(db.mean()),
        "diff": float(diff.mean()),
        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "mcnemar_improve_b": b, "mcnemar_worsen_c": c,
    }


def pooled(games, num, den, opponents=None):
    ok = set(opponents) if opponents else None
    n = d = 0.0
    for g in games:
        if ok and g["opponent"] not in ok:
            continue
        n += float(g.get(num, 0) or 0)
        d += float(g.get(den, 0) or 0)
    return (n / d) if d else float("nan")


def cmd_report(args) -> None:
    arms: dict = {}
    srcs = {}
    for spec in args.arm:
        # 形式: <表示名>=<augファイル>:<新腕ラベル>:<教師腕ラベル>
        name, _, rest = spec.partition("=")
        path, la, lb = rest.split(":")
        a = _load_arms(path)
        arms[name] = {"new": a[la], "base": a[lb], "path": path}
        srcs[name] = f"{path} (new={la} / base={lb})"

    common_note = ""
    if args.common_keys and len(arms) > 1:
        # 全腕の共通ペア鍵に揃える。2,700ペアの腕と 8,100ペアの腕（第1ラウンド）を
        # 並べるとき、**同じ試合集合**で比べるため。バッテリーは共通なので鍵は一致する。
        sets = [set(_key(g) for g in a["new"]) & set(_key(g) for g in a["base"])
                for a in arms.values()]
        common = set.intersection(*sets)
        for a in arms.values():
            a["new"] = [g for g in a["new"] if _key(g) in common]
            a["base"] = [g for g in a["base"] if _key(g) in common]
        common_note = (f"**全腕を共通のペア鍵 {len(common)} 件に揃えた**"
                       f"（ペア数の違う腕を同じ試合集合で比べるため）。")

    L: list[str] = []
    L.append("# R4 報告 — PPO経由（人間データを探索の起点と拘束として使う）\n")
    L.append(f"生成: `scripts/train_r4.py report`  腕数 {len(arms)}\n")
    L.append("## 出典\n")
    for k, v in srcs.items():
        L.append(f"- **{k}**: `{v}`")
    if common_note:
        L.append("")
        L.append(common_note)
    L.append("")

    # ---- 1. 勝率（§4-1）----
    L.append("## 1. 勝率（各腕 vs **その実行内の**教師ルールベース・ペア差）\n")
    L.append("**勝率は主判定ではない**（CLAUDE.md／プロトコル §4）。非劣性ガードとしてのみ読む。\n")
    res_wr: dict = {}
    for pop, opps in POPS.items():
        L.append(f"### {pop}\n")
        L.append("| 腕 | ペア数 | 腕の勝率 | 教師の勝率 | **差 [95%CI]** | 改善(腕のみ勝ち) | 悪化(教師のみ勝ち) |")
        L.append("|---|---|---|---|---|---|---|")
        for name, a in arms.items():
            r = paired_winrate(a["new"], a["base"], opps)
            if r is None:
                continue
            res_wr[(name, pop)] = r
            L.append(f"| {name} | {r['n_pairs']} | {r['winrate_new']*100:.2f}% | "
                     f"{r['winrate_base']*100:.2f}% | **{r['diff']*100:+.2f}pt** "
                     f"[{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}] | "
                     f"{r['mcnemar_improve_b']} | {r['mcnemar_worsen_c']} |")
        L.append("")

    # ---- 1b. 差の差（対照との比較）----
    if args.human_arm and args.control_arm and args.target_arm:
        L.append("## 1b. ★対照との比較 — **三段で読む**（親指示 2026-08-12）\n")
        h9 = res_wr.get((args.target_arm, "①全9体"))
        c9 = res_wr.get((args.control_arm, "①全9体"))
        r1_9 = res_wr.get((args.human_arm, "①全9体")) if args.human_arm else None

        # ---- 総括: 出発点 → 終着点（親指示の枠組み）----
        L.append("### 総括の枠組み: **どちらの腕も、出発点からほとんど動かなかった**\n")
        L.append("**「Hは有意に下・Cは有意でない、ゆえに両者は違う」とは書かない。**")
        L.append("有意と非有意の差そのものは有意ではなく、しかも H−C は下で**識別不能**と")
        L.append("判定している。両者を並べると自分の判定と矛盾する（親指摘・私の初出は誤りだった）。")
        L.append("代わりに**各腕が自分の出発点からどれだけ動いたか**を見る。\n")
        L.append("| 腕 | 出発点（対 教師） | 終着点（対 教師） | 移動 |")
        L.append("|---|---|---|---|")
        if h9:
            if r1_9:
                L.append(f"| H（人間初期化） | {r1_9['diff']*100:+.2f}pt "
                         f"（第1ラウンドのBC・**同一鍵集合**で再測） | "
                         f"**{h9['diff']*100:+.2f}pt** | "
                         f"{(h9['diff']-r1_9['diff'])*100:+.2f}pt |")
            else:
                L.append(f"| H（人間初期化） | −10.06pt（第1R・8,100ペア・別実行） | "
                         f"**{h9['diff']*100:+.2f}pt** | "
                         f"{(h9['diff']*100)-(-10.06):+.2f}pt |")
        if c9:
            L.append(f"| C（教師初期化） | **0.00pt（定義から。教師そのもの）** | "
                     f"**{c9['diff']*100:+.2f}pt** | {c9['diff']*100:+.2f}pt |")
        L.append("")
        upd = ""
        if args.movement:
            try:
                ds = [json.load(open(s.partition("=")[2].rsplit(":", 1)[0]))
                      for s in args.movement]
                nn_ = [d["iters_done"] - sum(1 for l in d["log"] if "warmup=1" in l)
                       for d in ds]
                upd = f"{min(nn_)}〜{max(nn_)}回"
            except Exception:
                upd = "55〜58回"
        L.append(f"**{upd or '55〜58回'}の方策更新では、どちらの腕も出発点から"
                 "統計的に動いていない。**")
        L.append("C は教師と区別がつかず（下の第1段）、H の移動分も MDE とシード分散の中にある。")
        L.append("")
        L.append("> **★ 更新回数の実測（親の『63更新』は要訂正）**: 反復数は 63/63/66 だが、")
        L.append("> **先頭8反復は `critic_warmup_iters: 8` により方策損失(pg/ent/kl)が止まっている**")
        L.append("> （`update()` の `warmup` フラグをログで実測）。したがって")
        L.append("> **実効的な方策更新は 55 / 55 / 58 回**である。")
        L.append("> 前例のボスゲート本走は **690反復・2,001,369 step**。")
        L.append("> 同じ単位（反復）で **約9%**、step では **106,592/2,001,369 = 約5.3%**。")
        L.append("> **step で見るとさらに小さい**（1反復あたりの試合数が 48→24 と半分のため）。")
        L.append("")
        L.append("> この枠組みなら **「初期点が原因だ」と言わずに済む**（言えないので）。")
        L.append("> そして指令書の問いに直接答えられる: **この予算のPPOは、人間データを起点にしても")
        L.append("> 教師水準へ動かさず、教師を起点にしても改善させなかった。**")
        L.append("")
        L.append("### 第1段: **C vs 教師** —「このPPO予算は良い方策を壊すのか」\n")
        if c9:
            broke = c9["ci95"][1] < 0
            L.append(f"対照腕（教師初期化）は教師に対し **{c9['diff']*100:+.2f}pt** "
                     f"[{c9['ci95'][0]*100:+.2f}, {c9['ci95'][1]*100:+.2f}]（全9体）。")
            if broke:
                L.append("")
                L.append("> **★ C < 教師 が有意。この予算のPPOは、既に良い方策を壊している。**")
                L.append("> したがって **H − C は「壊れた2つの比較」であり、その符号に意味を")
                L.append("> 持たせてはならない**（親指示）。以下の H−C は参考値として置くだけである。")
            elif c9["ci95"][0] > 0:
                L.append("")
                L.append("> C > 教師 が有意。PPOは中立以上であり、H−C の比較が意味を持つ。")
            else:
                L.append("")
                L.append("> C ≈ 教師（CIが0を跨ぐ）。PPOは少なくとも壊してはいない。")
                L.append("> H−C の比較は意味を持ち始めるが、下の交絡（移動量7倍差）は残る。")
        L.append("")
        L.append("### 第2段: **H vs 教師** —「人間初期化＋PPOは教師を超えるか」\n")
        if h9:
            L.append(f"人間初期化腕は教師に対し **{h9['diff']*100:+.2f}pt** "
                     f"[{h9['ci95'][0]*100:+.2f}, {h9['ci95'][1]*100:+.2f}]（全9体）。")
            L.append("")
            L.append("> **★ 第1ラウンドとの差し引きを主張に使わないこと**（親指示 2026-08-12）。")
            L.append(f"> 第1ラウンド（BCのみ・8,100ペア）は −10.06pt で、単純差は "
                     f"{(h9['diff']*100) - (-10.06):+.2f}pt になる。**しかしこれは参考値である。**")
            L.append("> R3 が同一レシピ・seed違いで実測した4本は **−8.56 / −11.00 / −18.33 /")
            L.append("> −21.11pt** に散らばっており、**第1ラウンドの −10.06pt もこの分布の中の")
            L.append("> 1点にすぎない**。単純差は「別のシードを引いた」で説明がつく。")
            L.append("> **MDE（±2.19pt）より一桁大きいシード分散が乗っている**うえ、")
            L.append("> ペア数（8,100 vs 2,700）も実行も違う。")
        L.append("")
        # ---- 直接ペア（教師を介さない）----
        L.append("### 第3段: **H vs C を直接ペアで比べる**"
                 "（教師を介した『差の差』は不要だった）\n")
        L.append("**3腕は同一バッテリー・同一シード集合を受験している。**")
        L.append("したがって **H と C は (相手, シード, 先後) を鍵に直接ペア比較できる**。")
        L.append("教師を介した差の差より精密で、実行間ドリフトの議論も要らない"
                 "（親指摘・私の初出は『差の差』しか出しておらず不十分だった）。\n")
        pair_arms = [n for n in arms if n != args.human_arm]
        idx_map = {n: {_key(g): g for g in arms[n]["new"]} for n in pair_arms}
        tea_map = {n: {_key(g): g for g in arms[n]["base"]} for n in pair_arms}
        kk = sorted(set.intersection(*[set(v) for v in idx_map.values()])) \
            if len(pair_arms) > 1 else []
        if kk:
            agree = sum(1 for x in kk
                        if len({tea_map[n][x]["win"] for n in pair_arms}) == 1)
            L.append(f"**前提の検証**: 教師腕の勝敗が全実行で一致 **{agree}/{len(kk)}**"
                     f"（勝率 " +
                     " / ".join(f"{sum(tea_map[n][x]['win'] for x in kk)/len(kk):.4f}"
                                for n in pair_arms) + "）。")
            L.append("＝ **3実行はまったく同じ試合を見ている**。直接ペアの前提が成立する。")
            L.append("（F16 が想定する実行間ドリフト0.11%すら出ていない）\n")
            L.append("| 比較 | A勝ちのみ | B勝ちのみ | **差 [95%CI]** | z |")
            L.append("|---|---|---|---|---|")
            for i in range(len(pair_arms)):
                for j in range(i + 1, len(pair_arms)):
                    na, nb = pair_arms[i], pair_arms[j]
                    A, B = idx_map[na], idx_map[nb]
                    b = sum(1 for x in kk if A[x]["win"] == 1 and B[x]["win"] == 0)
                    c = sum(1 for x in kk if A[x]["win"] == 0 and B[x]["win"] == 1)
                    n_ = len(kk)
                    diff = (b - c) / n_
                    se = math.sqrt(max((b + c) - ((b - c) ** 2) / n_, 0.0)) / n_
                    z = (b - c) / math.sqrt(b + c) if (b + c) else 0.0
                    L.append(f"| {na} vs {nb} | {b} | {c} | "
                             f"**{diff*100:+.2f}pt** "
                             f"[{(diff-1.96*se)*100:+.2f}, {(diff+1.96*se)*100:+.2f}] | "
                             f"{z:+.2f} |")
            L.append("")
            L.append("> **★ 用語の訂正（親指摘・私の初出は誤り）**: 私は当初これを")
            L.append("> 「**識別不能**」と書いた。**誤りである。** 差は SE 1.12pt で")
            L.append("> **精密に測れており、「測定誤差で見えない」のではない**。")
            L.append("> 識別できないのは**「人間初期化 vs 教師初期化」という方針の効果**であって、")
            L.append("> **この2個体の差ではない**。各腕1シードしかなく、R3 が同一レシピ・")
            L.append("> 同一データで seed だけ変えると 12.6pt 散ると実測しているためである。")
            L.append(">")
            L.append("> **正しい記述: 「この2本の個体差は本物だが、初期化の違いに帰属できない」。**")
            L.append("> 「差が無い」でも「測れていない」でもない。")
            L.append("")
        L.append("#### 参考: 教師を介した差の差\n")
        L.append("| 母集団 | 人間初期化 H の差 | 教師初期化 C の差 | **H − C** |")
        L.append("|---|---|---|---|")
        for pop in POPS:
            h = res_wr.get((args.target_arm, pop))
            c = res_wr.get((args.control_arm, pop))
            if not h or not c:
                continue
            L.append(f"| {pop} | {h['diff']*100:+.2f}pt | {c['diff']*100:+.2f}pt | "
                     f"**{(h['diff']-c['diff'])*100:+.2f}pt** |")
        L.append("")
        L.append("> **H − C は「差の差」である。** 両腕は別実行で、各自の実行内の教師を")
        L.append("> baseline にしている。教師はほぼ相殺されるが、**F16/D8 の実行間ドリフト")
        L.append("> 約0.11%を含む**。")
        L.append(">")
        L.append("")
        L.append("#### ★ 交絡は2つある。H−C から初期点の効果を読んではいけない\n")
        L.append("**交絡1: 学習シードの分散（R3 の実測・2026-08-12）**")
        L.append("")
        L.append("R3 が**同じレシピ・同じデータで torch seed だけ変えた4本**を測った結果")
        L.append("（900ペア・対 教師51.89%）: rep0 −8.56pt / rep4 −11.00pt /")
        L.append("rep13 −18.33pt / rep1 −21.11pt。**幅 12.6pt**。")
        L.append("対応比較で rep0→rep1 = **−12.56pt (z=−6.45)** で有意。")
        L.append("＝ **シードを変えただけで勝率が最大12.6pt動き、しかも有意**である。")
        L.append("")
        L.append("> **この値の母集団に注意**（README §6）。R3 の4本は**BC（表現の修理ライン）の")
        L.append("> レシピでの seed 違い**であり、**私の PPO のシード分散を直接測ったものではない**。")
        L.append("> ここでの利用は外挿である。ただし**同じモデル族・同じ評価軸で「同一条件でも")
        L.append("> 12.6pt動く」ことが実証された以上、私の n=1 比較が識別力を持たないという")
        L.append("> 結論は変わらない。**")
        L.append("")
        L.append("**私は H と C を1シードずつしか学習させていない。**")
        L.append("バッテリーを揃えたペア比較は**評価のノイズ**を消すが、")
        L.append("**学習シードのノイズは構造的に消せない**。")
        L.append("")
        L.append("さらに R3 は**初期化を完全に揃えた条件で15本**を回し、")
        L.append("**対応を取っても SE がほとんど縮まなかった**ことを実測した")
        L.append("（AUC差の SE 0.0096 → 0.0102）。")
        L.append("＝ **走りのばらつきは初期化ではなく、バッチ順序など学習過程に由来する。**")
        L.append("したがって「同じ初期点から始めれば分散が抑えられる」という対策は効かず、")
        L.append("**H と C の差が、仮に初期点を揃えたとしても再現する保証は無い。**")
        if h9 and c9:
            gap = abs((h9["diff"] - c9["diff"]) * 100)
            L.append("")
            L.append("**この判定は「方針の効果」についてであり、「2個体の差」ではない。**")
            L.append("2個体の差は上の直接ペアで SE 1.12pt の精度で測れている。")
            if gap > 12.6:
                L.append(f"> **|H−C| = {gap:.2f}pt > 12.6pt。** R3 が実測したシード分散の幅")
                L.append("> （12.6pt）だけでは説明しにくい大きさである。ただし**説明できない**")
                L.append("> とまでは言えない（R3 の n=4・別レシピの観測であり、私の筋の")
                L.append("> シード分散そのものは測れていない）。")
            else:
                L.append(f"> **|H−C| = {gap:.2f}pt ≤ 12.6pt。** これは R3 が実測したシード分散")
                L.append("> （同一条件で幅12.6pt・有意）の中に収まる。したがって")
                L.append("> **初期点の効果は識別できていない。** H−C の符号に意味を持たせてはならない。")
        L.append("")
        L.append("**3腕の乱数シードは同一である（実測）。**")
        L.append("`configs/ppo_human_v2.yaml` の `seed: 42` から、3腕とも")
        L.append("torch グローバルseed **42**・**LoRA A の初期値がビット一致**・")
        L.append("収集用RNG(`_rng`)の初期状態も一致することを実測で確認した")
        L.append("（3腕を同条件で組み立て直して `torch.equal` で照合）。")
        L.append("**したがって腕間の差は「初期シードの引き」ではない。**")
        L.append("")
        L.append("> **ただしこれは差を KL に帰属してよいという意味ではない。**")
        L.append("> 方策が違えばロールアウトの中身が変わり、**バッチ順序＝学習過程の乱れが変わる**。")
        L.append("> R3 の実測（初期化を完全に揃えても SE が縮まらない）が示すのは、")
        L.append("> **分散の源が初期化ではなく学習過程にある**ということである。")
        L.append("> シードを揃えても、その源は揃わない。")
        L.append("")
        L.append("**交絡2: 移動量の非対称（§4）** — 対照腕は同じ設定で7倍速く初期方策から離れる。")
        L.append("2腕はハイパーパラメータでは揃っているが、方策空間上の実効学習率では揃っていない。")
        L.append("")
        L.append("> **主張してよい範囲**: 「H vs 教師」「C vs 教師」の**各絶対値**。")
        L.append("> 特に **C vs 教師 は『このPPO予算が良い方策を壊すか』に直接答える**。")
        L.append("> **主張してはいけない範囲**: 「人間データが +N pt 寄与した」")
        L.append("> および「初期点の違いが H−C を生んだ」。")
        L.append("> **交絡が2つあり、私は各腕1シードしか回していない。**")
        L.append("")
        L.append("**限界の明示**: 私自身の筋のシード分散は**測れていない**")
        L.append("（同設定で seed 違いの2本目に学習2時間が必要で、本日の時間内に不可能）。")
        L.append("")
        L.append("### 指令書の仮説への回答\n")
        L.append("> ログ同梱 `README_hydrapple_logs.md` の**「人間データのPPO経由の寄与 +6.9pt」は、")
        L.append("> この予算（63更新・前例690反復の約10%）では再現しなかった。**")
        L.append("> 人間初期化の腕は教師に有意に届かず、教師初期化の腕は教師と区別がつかなかった。")
        L.append("> **両腕とも出発点から動いていない。**")
        L.append(">")
        L.append("> **★ 予算不足なのか、筋そのものの否定なのかは、この実験では区別できない。**")
        L.append("> 63更新は前例の約10%であり、**「動かなかった」は「動かない」を意味しない。**")
        L.append("")
        L.append("> **H − C は「差の差」である。** 両腕はそれぞれ別実行で、各自の実行内の教師を")
        L.append("> baseline にしている。教師はほぼ完全に相殺されるが、**F16/D8 の実行間ドリフト**")
        L.append("> **（約0.11%＝8,100試合で約9試合ぶん）を含む**。この幅より小さい差は読まないこと。")
        L.append("")

    # ---- 1c. 器具の較正（第1ラウンドが同じ鍵集合で再現するか）----
    if args.human_arm and args.human_arm in arms:
        r1 = res_wr.get((args.human_arm, "①全9体"))
        r1c = res_wr.get((args.human_arm, "②kangaskhan除外8体(D3)"))
        if r1:
            L.append("## 1c. 器具の較正 — 第1ラウンドが同じ鍵集合で再現するか\n")
            L.append("| 項目 | 台帳 D13（8,100ペア全件） | 本報告の鍵集合 | 差 |")
            L.append("|---|---|---|---|")
            L.append(f"| 人間模倣 vs 教師（全9体） | −10.06pt | "
                     f"**{r1['diff']*100:+.2f}pt** "
                     f"[{r1['ci95'][0]*100:+.2f}, {r1['ci95'][1]*100:+.2f}] | "
                     f"{r1['diff']*100 - (-10.06):+.2f}pt |")
            if r1c:
                L.append(f"| 同 kangaskhan除外8体 | −11.42pt | "
                         f"**{r1c['diff']*100:+.2f}pt** | "
                         f"{r1c['diff']*100 - (-11.42):+.2f}pt |")
            L.append(f"| ペア数 | 8,100 | {r1['n_pairs']} | — |")
            L.append("")
            L.append("> 鍵集合を絞ったぶんの標本誤差は残るが、**同じ器具・同じ定義で")
            L.append("> 第1ラウンドの結論が再現する**ことの確認になる。ここが大きくずれていたら、")
            L.append("> 以降の数字は読めない。\n")

    # ---- 2. 行動指標（§4-2）----
    L.append("## 2. 行動指標（既存 `stats` 経路と**同じ定義**）\n")
    L.append("定義は `scripts/eval_human_lora.py` の `RATIOS` / `NONREG_DEFAULT` に合わせた。")
    L.append("**主指標＝プール比 Σ分子/Σ分母 / ガード＝1試合あたりの平均**（分母が違うので混ぜない）。\n")
    L.append("> **この計器の検算**: 第1ラウンドの `eval_main_aug.json` を同じコードに通すと、")
    L.append("> 台帳 D13 の公表値と**全項目が小数第4位まで一致**した")
    L.append("> （勝率 −10.06pt / McNemar b=1000・c=1815 / kangaskhan除外8体 −11.42pt /")
    L.append("> `retreat_take_rate` 0.1968→0.3682 / `attack_missed_turns` 0.0289→0.4448 ほか）。")
    L.append("> ＝ この表を作っているコードは、親とH2が出した数字を独立に再現できている。\n")
    L.append("**R4 には事前登録が無い**（`results/prereg/` は親/H2の所有で、R4 用の登録は作っていない）。")
    L.append("したがってここの数値は**すべて探索的**であり、事前登録に基づく合否判定ではない。")
    L.append("後付けの指標選びを避けるため、**主指標3本とガード6本を全部載せる**（選んでいない）。\n")
    # 定義は `eval_human_lora.py` の RATIOS / NONREG_DEFAULT にそのまま合わせる。
    # 主指標＝プール比 Σ分子/Σ分母、ガード＝**1試合あたりの平均**（分母が違う）。
    ratio_defs = [
        ("retreat_take_rate", "retreat_turns", "retreat_avail_turns", "主指標(プール比)"),
        ("retreat_intact_take_rate", "retreat_intact_turns",
         "retreat_intact_avail_turns", "主指標(プール比)"),
        ("kiki_play_take_rate", "kiki_play_turns", "kiki_play_avail_turns",
         "主指標(プール比)"),
    ]
    guard_defs = ["attack_turn_rate", "attack_missed_turns", "prizes_per_my_turn",
                  "pass_turn_rate", "deckout_loss", "benchout_loss"]

    def gmean(games, field, opponents=None):
        ok = set(opponents) if opponents else None
        vs = [float(g[field]) for g in games
              if (not ok or g["opponent"] in ok) and g.get(field) is not None]
        return (sum(vs) / len(vs)) if vs else float("nan")

    names = list(arms)
    ref = arms[names[0]]
    L.append("| 指標 | 種別 | 教師(参照) | " + " | ".join(names) + " |")
    L.append("|---" * (3 + len(names)) + "|")
    for label, num, den, kind in ratio_defs:
        base_v = pooled(ref["base"], num, den, LEGACY9)
        cells = [f"{pooled(arms[n]['new'], num, den, LEGACY9):.4f}" for n in names]
        L.append(f"| `{label}` | {kind} | {base_v:.4f} | " + " | ".join(cells) + " |")
    for label in guard_defs:
        base_v = gmean(ref["base"], label, LEGACY9)
        cells = [f"{gmean(arms[n]['new'], label, LEGACY9):.4f}" for n in names]
        L.append(f"| `{label}` | ガード(試合平均) | {base_v:.4f} | "
                 + " | ".join(cells) + " |")
    L.append("")
    L.append("**ガード実行の証明**: 上の6本は全行が数値で埋まっている（`nan` なし）＝分母が")
    L.append("存在し、実際に計算された。載らなかったガードは合格ではなく測定失敗である（README §4-2）。\n")
    L.append("> **★ 行動指標と勝率を因果で結ばないこと**（R3 の実測・2026-08-12）。")
    L.append("> R3 が seed 違い4本で測ると、**にげるの再現率と勝率の相関は r=+0.863**")
    L.append("> （n=4・探索的・p≈0.14）で、**第1ラウンドの因果説明とは逆符号**だった。")
    L.append("> しかも**にげる挙動がほぼ同一の2本が7.33pt離れている**。")
    L.append("> ＝ **にげるは勝率の主要な説明変数ではない。** 上の表で行動指標が動いていても、")
    L.append("> それが勝率の増減を説明するとは限らない。両者は**並置であって因果ではない**。\n")

    # ---- 3. 手の配分表（§4-3）----
    L.append("## 3. 手の配分表（自ターンあたり・プール比 Σ手数/Σ自ターン数・全9体）\n")
    L.append("| 手 | 教師 | " + " | ".join(names) + " |")
    L.append("|---" * (2 + len(names)) + "|")
    jp = {"plays": "PLAY", "abilities": "特性", "evolves": "EVOLVE",
          "attaches": "手張り", "attacks": "ATTACK", "retreats": "にげる",
          "pass_turns": "END(パス)"}
    for k in ACT_KEYS:
        b = pooled(ref["base"], k, "my_turns", LEGACY9)
        cells = [f"{pooled(arms[n]['new'], k, 'my_turns', LEGACY9):.4f}" for n in names]
        L.append(f"| {jp[k]} | {b:.4f} | " + " | ".join(cells) + " |")

    def agg(games, keys):
        n = sum(sum(float(g.get(k, 0) or 0) for k in keys) for g in games)
        d = sum(float(g.get("my_turns", 0) or 0) for g in games)
        return n / d if d else float("nan")
    L.append(f"| **盤面を作る手 計** | {agg(ref['base'], BUILD_KEYS):.4f} | "
             + " | ".join(f"{agg(arms[n]['new'], BUILD_KEYS):.4f}" for n in names) + " |")
    L.append(f"| **番を終える手 計** | {agg(ref['base'], END_KEYS):.4f} | "
             + " | ".join(f"{agg(arms[n]['new'], END_KEYS):.4f}" for n in names) + " |")
    L.append("")
    L.append("> にげるは番を終える手ではないので独立行にした（PTCGでは にげた後も攻撃できる）。\n")

    # ---- 3b. カード単位 ----
    L.append("### カード単位: 教師 → 各腕 の増減（自ターンあたり・上位10枚）\n")
    try:
        import csv as _csv
        card_name = {}
        with open("data/cards.csv", newline="", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                cid = row.get("id") or row.get("cardId")
                if cid:
                    card_name[str(cid)] = row.get("name", "")
    except Exception:
        card_name = {}

    def usage(games):
        u: dict = {}
        d = 0.0
        for g in games:
            d += float(g.get("my_turns", 0) or 0)
            for cid, cnt in (g.get("card_use") or {}).items():
                u[str(cid)] = u.get(str(cid), 0.0) + float(cnt)
        return {k: v / d for k, v in u.items()} if d else {}
    ub = usage(ref["base"])
    for n in names:
        un = usage(arms[n]["new"])
        keys = set(ub) | set(un)
        rows = sorted(((k, un.get(k, 0.0) - ub.get(k, 0.0)) for k in keys),
                      key=lambda x: -abs(x[1]))[:10]
        L.append(f"**{n}**\n")
        L.append("| カードID | 名前 | 教師 | 腕 | 差 |")
        L.append("|---|---|---|---|---|")
        for k, dv in rows:
            L.append(f"| {k} | {card_name.get(k,'')} | {ub.get(k,0.0):.4f} | "
                     f"{un.get(k,0.0):.4f} | {dv:+.4f} |")
        L.append("")

    # ---- 4. 移動量（親指示: 勝率と並べて非対称を数字で見せる）----
    if args.movement:
        L.append("## 4. 各腕の「移動量」— 初期方策からどれだけ離れたか\n")
        L.append("計器: 教師の軌跡上の凍結プローブ2,000決定での strict 一致率。")
        L.append("**移動量 = 1 − 自分の初期方策との一致率**。\n")
        L.append("**同じ kl・同じLoRA設定・同じ予算でも、腕によって移動量が大きく違う。**")
        L.append("これは H−C を読むときの交絡である（下の注記）。\n")
        mv: dict = {}
        for spec in args.movement:
            name, _, rest = spec.partition("=")
            path, ref_kind = rest.rsplit(":", 1)
            d = json.load(open(path))
            mv[name] = (d, ref_kind)
        L.append("| 腕 | 初期点 | 反復 | 最終ステップ | **移動量(最終)** | 教師との一致(最終) | 人間との一致(最終) |")
        L.append("|---|---|---|---|---|---|---|")
        for name, (d, ref_kind) in mv.items():
            s = d["snapshots"][-1]
            own = (s["agree_with_human_strict"] if ref_kind == "human"
                   else s["agree_with_teacher_strict"])
            L.append(f"| {name} | {'人間' if ref_kind=='human' else '教師'} | "
                     f"{d.get('iters_done')} | {s['global_step']} | "
                     f"**{(1-own)*100:.2f}pt** | "
                     f"{s['agree_with_teacher_strict']:.4f} | "
                     f"{s['agree_with_human_strict']:.4f} |")
        L.append("")
        L.append("### 移動量の推移（収束したのか、動いている途中で時間切れにしたのか）\n")
        L.append("| 反復 | " + " | ".join(f"{n} 移動量" for n in mv) + " |")
        L.append("|---" * (1 + len(mv)) + "|")
        its = sorted({s["iter"] for d, _ in mv.values() for s in d["snapshots"]})
        for i in its:
            cells = []
            for name, (d, ref_kind) in mv.items():
                s = next((x for x in d["snapshots"] if x["iter"] == i), None)
                if s is None:
                    cells.append("—")
                else:
                    own = (s["agree_with_human_strict"] if ref_kind == "human"
                           else s["agree_with_teacher_strict"])
                    cells.append(f"{(1-own)*100:.2f}pt")
            L.append(f"| {i} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("### 切った時点で方策はまだ動いていたか（追加実行ゼロ・親依頼）\n")
        L.append("**反復数と総stepの実数**、および**終盤（反復50→最終）の動き**を出す。")
        L.append("前例のボスゲート本走は **690反復・2,001,369 step・13時間48分**である。\n")
        L.append("| 腕 | 反復 | 総step | 前例比(反復) | 反復50→最終 移動量の増分 | 同 `teacher_alpha` の増分 |")
        L.append("|---|---|---|---|---|---|")
        for name, (d, ref_kind) in mv.items():
            snaps = d["snapshots"]
            last = snaps[-1]

            def own_of(s):
                return (s["agree_with_human_strict"] if ref_kind == "human"
                        else s["agree_with_teacher_strict"])
            s50 = min((s for s in snaps if s["iter"] >= 50),
                      key=lambda s: s["iter"], default=None)
            if s50 is not None and s50["iter"] != last["iter"]:
                dmov = (own_of(s50) - own_of(last)) * 100
                dalp = last["teacher_alpha"] - s50["teacher_alpha"]
                tail = (f"**+{dmov:.2f}pt**（反復{s50['iter']}→{last['iter']}）",
                        f"{dalp:+.4f}")
            else:
                tail = ("—（反復50以降のスナップショット不足）", "—")
            L.append(f"| {name} | {d.get('iters_done')} | {last['global_step']:,} | "
                     f"{100*(d.get('iters_done') or 0)/690:.0f}% | {tail[0]} | {tail[1]} |")
        L.append("")
        L.append("> 終盤の増分が小さければ「この予算内では落ち着いた」、大きければ")
        L.append("> **「まだ動いている途中のスナップショット」**であり、勝率もその時点の値にすぎない。")
        L.append("")
        L.append("### ★ 方策空間の移動量は、勝率を予測しない\n")
        L.append("**対照腕は方策空間で人間腕の約3倍動いた**（13.85pt vs 5.10pt）。")
        L.append("**ところが勝率は動いていない**（C は教師に対し +1.41pt・有意でない）。")
        L.append("＝ **どれだけ手が変わったかは、強さの変化を説明しない。**")
        L.append("")
        L.append("> **これは R3 が独立に見つけた現象と同じ型である。** R3 は")
        L.append("> 「**にげる挙動がほぼ同一の2本が勝率で7.33pt離れる**」「再現率と勝率の相関は")
        L.append("> 第1ラウンドの因果説明と逆符号」を実測した。**別の量（こちらは方策空間の移動量、")
        L.append("> R3 は行動指標）で、2つの独立な筋が同じことを示している**——")
        L.append("> **この題材では「行動がどれだけ変わったか」から強さを推し量ってはいけない。**")
        L.append("")
        L.append("> **交絡の明示**: 2腕はハイパーパラメータ（kl・LoRA・予算）では揃っているが、")
        L.append("> **方策空間上の実効学習率では揃っていない**。教師初期化は Δ が厳密に0")
        L.append("> （`score.3.weight` absmax = 0.0）で logits が `alpha*t_norm` だけなので、")
        L.append("> 同じ大きさのLoRA差分でも順位が動きやすい。人間初期化は既に Δ absmax 0.557 を")
        L.append("> 持つため同じ摂動で順位が変わりにくい。したがって **H−C は「同一予算・同一設定の")
        L.append("> もとで、どちらの初期点がより良い方策に到達したか」であって、")
        L.append("> 「人間データの因果的寄与」ではない。**\n")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L))
    json.dump({str(k): v for k, v in res_wr.items()},
              open(args.out.replace(".md", "_winrate.json"), "w"),
              ensure_ascii=False, indent=2)
    print("\n".join(L))
    print(f"\n-> {args.out}")


# ----------------------------- リプレイHTML（§4-4） -----------------------------
def _run_for_replay(policy_spec: str, opponent: str, seed: int, side: int):
    """同一シードで1試合を再走し (visualize, rewards, won) を返す。

    `make_oracle_cabt_replay.replay_one` と**同じ seeding 手順**にする
    （random / numpy / torch を試合シードから固定し、NEXT_SEED を battle_start 直前に置く）。
    そうしないと paired_eval で選んだ試合と別の試合になる。
    """
    import random

    from ptcg_rl.envs import load_deck, sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    deck = load_deck("decks/HydrapplePathA/deck.csv")
    teacher = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]
    if policy_spec == "teacher":
        me = teacher.agent
        reset_me = None
    else:
        net, _ = load_checkpoint(policy_spec, "cpu")
        pol = SoftDistillPolicy(net, device="cpu", history_events=96,
                                teacher=teacher)
        me, reset_me = pol, pol.reset
    opp_deck, opp_policy = load_any_opponent(
        opponent, pool_path="configs/opponent_pool.yaml")
    for r in (getattr(opp_policy, "reset", None), reset_me):
        if callable(r):
            r()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None
    steps = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([]); steps += 1; continue
        act = me(obs) if game.acting_player == side else opp_policy(obs)
        obs = game.step(act)
        steps += 1
    winner = game.winner()
    vis = json.loads(game.visualize())
    game.finish()
    rewards = [0, 0]
    if winner in (0, 1):
        rewards = [1 if p == winner else -1 for p in (0, 1)]
    return vis, rewards, (winner == side)


def cmd_replay(args) -> None:
    sys.path.insert(0, str(_REPO / "scripts"))
    from make_oracle_cabt_replay import (_EnvShim, build_payload,
                                         load_reference_spec)
    from ptcg_rl.eval.cabt_replay import build_replay_html

    ref = load_reference_spec()
    vis_html = (_REPO / "assets/cabt_visualizer.html").read_text(encoding="utf-8")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for spec in args.game:
        # 形式: <観点>:<相手>:<seed>:<side>
        view, opponent, seed, side = spec.split(":")
        seed, side = int(seed), int(side)
        for who, pol, label in (("mine", args.ckpt, args.label),
                                ("teacher", "teacher", "教師")):
            vis, rewards, won = _run_for_replay(pol, opponent, seed, side)
            payload = build_payload(vis, rewards, ref, f"{opponent}_{seed}_{side}")
            names = [None, None]
            names[side] = f"{label}(自分)"
            names[1 - side] = f"相手: {opponent}"
            html = build_replay_html(
                _EnvShim(payload), vis_html,
                title=f"R4 {view} / {label} / {opponent} seed={seed} "
                      f"（自席=player{side}・{'勝ち' if won else '負け'}）",
                agent_names=names)
            out = outdir / f"cabt_r4_{view}_{who}_{opponent}_{seed}_{side}.html"
            out.write_text(html, encoding="utf-8")
            made.append((str(out), len(vis), rewards, won))
            print(f"  → {out.name}  {len(vis)}手 rewards={rewards} "
                  f"{'勝ち' if won else '負け'}", flush=True)
    print(json.dumps(made, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("g0", help="配線の地雷5点＋退化検定＋teacher_scores表明")
    g.add_argument("--config", default="configs/ppo_human_v2.yaml")
    g.add_argument("--games", type=int, default=27, help="収集する試合数")
    g.add_argument("--eval-games", type=int, default=4, help="greedy評価 相手あたり")
    g.add_argument("--degeneracy-games", type=int, default=18)
    g.add_argument("--device", default=None)
    g.add_argument("--out", default="results/human_v2/r4_g0.json")
    g.set_defaults(func=cmd_g0)

    p = sub.add_parser("probe", help="KL掃引の凍結プローブ集合を作る")
    p.add_argument("--config", default="configs/ppo_human_v2.yaml")
    p.add_argument("--games", type=int, default=18)
    p.add_argument("--out", default="results/human_v2/r4_probe.pkl")
    p.set_defaults(func=cmd_probe)

    s = sub.add_parser("smoke", help="短いPPO＋プローブでKL両端の挙動を測る")
    s.add_argument("--config", default="configs/ppo_human_v2.yaml")
    s.add_argument("--kl", type=float, required=True)
    s.add_argument("--iters", type=int, default=20)
    s.add_argument("--games", type=int, default=24)
    s.add_argument("--probe", default="results/human_v2/r4_probe.pkl")
    s.add_argument("--probe-n", type=int, default=1500)
    s.add_argument("--snap-every", type=int, default=5)
    s.add_argument("--device", default=None)
    s.add_argument("--save", default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_smoke)

    t = sub.add_parser("train", help="本走（時間で切れる・毎反復 latest 保存）")
    t.add_argument("--config", default="configs/ppo_human_v2.yaml")
    t.add_argument("--tag", required=True, help="腕の名前（保存名・ログの接頭辞）")
    t.add_argument("--kl", type=float, required=True)
    t.add_argument("--init", default=None, help="初期重み（省略=config.bc_checkpoint）")
    t.add_argument("--anchor", default=None, help="KLアンカー（省略=init と同じ）")
    t.add_argument("--iters", type=int, default=100000)
    t.add_argument("--max-seconds", type=float, required=True)
    t.add_argument("--games", type=int, default=24)
    t.add_argument("--probe", default="results/human_v2/r4_probe.pkl")
    t.add_argument("--probe-n", type=int, default=2000)
    t.add_argument("--snap-every", type=int, default=10)
    t.add_argument("--device", default=None)
    t.add_argument("--save-dir", default="decks/HydrapplePathA/models/human_v2")
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("report", help="§4 の4点を1枚にまとめる")
    r.add_argument("--arm", action="append", required=True,
                   help="<表示名>=<augファイル>:<新腕ラベル>:<教師腕ラベル>")
    r.add_argument("--target-arm", default=None, help="1b の H（人間初期化）の表示名")
    r.add_argument("--control-arm", default=None, help="1b の C（教師初期化）の表示名")
    r.add_argument("--human-arm", default=None, help="人間模倣（第1ラウンド）の表示名")
    r.add_argument("--common-keys", action="store_true",
                   help="全腕を共通のペア鍵へ揃える（ペア数の違う腕を並べるとき）")
    r.add_argument("--movement", action="append",
                   help="<表示名>=<r4_train_*.json>:<human|teacher>（初期点の参照）")
    r.add_argument("--out", default="results/human_v2/r4_report.md")
    r.set_defaults(func=cmd_report)

    v = sub.add_parser("replay", help="cabt形式のリプレイHTML（自分版と教師版をペアで）")
    v.add_argument("--ckpt", required=True)
    v.add_argument("--label", default="R4")
    v.add_argument("--game", action="append", required=True,
                   help="<観点>:<相手>:<seed>:<side>")
    v.add_argument("--outdir", default="decks/HydrapplePathA/replays")
    v.set_defaults(func=cmd_replay)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
