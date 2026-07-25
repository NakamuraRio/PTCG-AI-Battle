#!/usr/bin/env python
"""Gate-C0: LLM意図ラベル(llm_phaseA.jsonl)から PBRS 用小型Φを蒸留する（H8-C）。

背景と設計（docs/H8_自律検証要件.md §3 H8-C）:
  llm_phaseA.jsonl の998決定には v3 obs が保存されておらず、eval_llm.py は
  play_game にシードを渡さないため対局の再現も不可能（=正確なobs復元は不能）。
  一方 user_prompt は serialize.py の決定的な直列化であり、盤面スカラー
  （ターン/HP/エネルギー/サイド/手札枚数など）はテキストから正確に読み戻せる。
  そこで **2段蒸留** を採る:

  Stage1: user_prompt → 盤面スカラー特徴 f、教師 y = LLM選択肢スコアの集約
          （既定: max/100 ∈ [0,1]）。ridge / 小型MLP で g(f)≈y を
          ゲーム単位のk-fold で検証する。**ここが「998件で成立するか」の判定点**。
  Stage2: 実対局（BC自己対戦＋ルールベース4種）で生成した実obsに、
          f を obs から直接計算して ŷ=g(f) の擬似ラベルを貼り、
          human_bc_v1 の凍結エンコーダ上で value_head のみを回帰する。
          これで `SoftPPOTrainer.fit(pbrs_checkpoint=...)` が期待する
          SoftDistillV3 checkpoint（value_output="prob", Φ∈[-1,1]）が
          **ppo.py ゼロ改修**で得られる（PHI_V2_PBRS_REPORT.md の前例と同形式）。

  PBRSは任意のΦで方策不変（Ng et al. 1999）なので、Stage1の適合度が低くても
  学習を壊さないが「効かない」。Stage1のval相関がゲート判定の一次証拠になる。

使い方:
  .venv/bin/python scripts/distill_llm_phi.py --deck Alakazam
  # 生成済み状態キャッシュを再利用して Stage1/3 のみやり直す:
  .venv/bin/python scripts/distill_llm_phi.py --deck Alakazam --cache <path>.pt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


# ===================== 共有スカラー特徴（テキスト/obs 両対応） =====================
# 重要: f_text（プロンプト解析）と f_obs（obs直読み）は _assemble() を共有し、
# 意味と正規化を完全一致させる。ここがズレると Stage1→Stage2 の転写が壊れる。

FEATURE_NAMES = (
    ["turn", "action_cnt", "is_first", "supporter_played", "energy_attached",
     "stadium_played", "retreated", "stadium_present"]
    + [f"{side}_{k}" for side in ("me", "opp")
       for k in ("active_present", "active_hp_frac", "active_dmg", "active_energy",
                 "bench_cnt", "bench_energy", "bench_hp_frac", "bench_dmg",
                 "prize_left", "deck", "hand", "discard", "cond_active")]
    + ["prize_taken_diff", "energy_diff", "board_dmg_diff", "bench_diff", "hand_diff"]
)

_HP_RE = re.compile(r"HP (\d+)/(\d+)")
_ENERGY_RE = re.compile(r"\{[A-Za-z]+\}(?:x(\d+))?")


def _blank_side() -> dict:
    return {k: 0.0 for k in (
        "active_present", "active_hp_frac", "active_dmg", "active_energy",
        "bench_cnt", "bench_energy", "bench_hp_frac", "bench_dmg",
        "prize_left", "deck", "hand", "discard", "cond_active")}


def _assemble(g: dict, me: dict, opp: dict) -> list[float]:
    """(グローバル, 自分, 相手) の生スカラー → 正規化済み特徴ベクトル。"""
    out = [
        min(g["turn"] / 30.0, 1.0), min(g["action_cnt"] / 10.0, 1.0),
        g["is_first"], g["supporter_played"], g["energy_attached"],
        g["stadium_played"], g["retreated"], g["stadium_present"],
    ]
    for s in (me, opp):
        out += [
            s["active_present"], s["active_hp_frac"],
            min(s["active_dmg"] / 30.0, 1.0), min(s["active_energy"] / 4.0, 1.0),
            s["bench_cnt"] / 5.0, min(s["bench_energy"] / 8.0, 1.0),
            s["bench_hp_frac"], min(s["bench_dmg"] / 60.0, 1.0),
            s["prize_left"] / 6.0, s["deck"] / 60.0,
            min(s["hand"] / 10.0, 1.0), min(s["discard"] / 40.0, 1.0),
            s["cond_active"],
        ]
    my_energy = me["active_energy"] + me["bench_energy"]
    opp_energy = opp["active_energy"] + opp["bench_energy"]
    my_dmg = me["active_dmg"] + me["bench_dmg"]
    opp_dmg = opp["active_dmg"] + opp["bench_dmg"]
    out += [
        (opp["prize_left"] - me["prize_left"]) / 6.0,   # 自分が多く取っていれば正
        max(-1.0, min(1.0, (my_energy - opp_energy) / 8.0)),
        max(-1.0, min(1.0, (opp_dmg - my_dmg) / 60.0)),  # 相手盤面が痛んでいれば正
        (me["bench_cnt"] - opp["bench_cnt"]) / 5.0,
        max(-1.0, min(1.0, (me["hand"] - opp["hand"]) / 10.0)),
    ]
    assert len(out) == len(FEATURE_NAMES)
    return out


def _fix_setup_prizes(g: dict, me: dict, opp: dict) -> None:
    """セットアップ中（サイド未配置）は両者0枚に見える。6枚として扱う。"""
    if g["turn"] <= 1 and me["prize_left"] == 0 and opp["prize_left"] == 0:
        me["prize_left"] = opp["prize_left"] = 6.0


# ---------- f_text: user_prompt からの解析 ----------

def _energy_count(line: str) -> float:
    m = re.search(r"\| (no energy|energy [^|]*)", line)
    if not m or m.group(1) == "no energy":
        return 0.0
    return float(sum(int(x or 1) for x in _ENERGY_RE.findall(m.group(1))))


def _pokemon_line_stats(line: str) -> tuple[float, float, float]:
    """'Name | HP 60/80 | energy...' → (hp_frac, damage_counters, energy)。"""
    hp = _HP_RE.search(line)
    if hp:
        cur, mx = float(hp.group(1)), max(float(hp.group(2)), 1.0)
        return cur / mx, (mx - cur) / 10.0, _energy_count(line)
    return 1.0, 0.0, _energy_count(line)


def _parse_side_text(sec: str, is_me: bool) -> dict:
    s = _blank_side()
    m = re.search(r"^\s*Active: (.+)$", sec, re.M)
    if m and not m.group(1).startswith("(empty)"):
        s["active_present"] = 1.0
        s["active_hp_frac"], s["active_dmg"], s["active_energy"] = \
            _pokemon_line_stats(m.group(1))
    bench = re.findall(r"^\s*Bench#\d+: (.+)$", sec, re.M)
    fracs = []
    for line in bench:
        frac, dmg, en = _pokemon_line_stats(line)
        fracs.append(frac)
        s["bench_energy"] += en
        s["bench_dmg"] += dmg
    s["bench_cnt"] = float(len(bench))
    s["bench_hp_frac"] = float(np.mean(fracs)) if fracs else 1.0
    m = re.search(r"Special conditions on Active: (.+)$", sec, re.M)
    s["cond_active"] = 0.0 if (not m or m.group(1).strip() == "none") else 1.0
    s["prize_left"] = float(re.search(r"Prize cards left: (\d+)", sec).group(1))
    s["deck"] = float(re.search(r"Deck: (\d+) cards", sec).group(1))
    if is_me:
        s["hand"] = float(re.search(r"Hand \((\d+) cards?\)", sec).group(1))
    else:
        s["hand"] = float(re.search(r"Hand: (\d+) cards", sec).group(1))
    m = re.search(r"^\s*Discard: (.+)$", sec, re.M)
    if m and not m.group(1).startswith("(empty)"):
        items = m.group(1).split(", ")
        s["discard"] = float(sum(
            int(x.rsplit(" x", 1)[1]) if re.search(r" x\d+$", x) else 1
            for x in items))
    return s


def parse_prompt_features(prompt: str) -> np.ndarray | None:
    """user_prompt の '## BOARD' セクション → 特徴ベクトル。解析不能なら None。"""
    try:
        board = prompt.split("## BOARD", 1)[1]
        board = re.split(r"\n## ", board, 1)[0]
        you = board.split("### YOU", 1)[1]
        you, opp_sec = you.split("### OPPONENT", 1)
        head = board.split("### YOU", 1)[0]

        m = re.search(r"Turn (\d+) \(action #(\d+)", head)
        flags_line = re.search(r"This turn: (.+)$", head, re.M)
        flags = flags_line.group(1) if flags_line else ""
        g = {
            "turn": float(m.group(1)), "action_cnt": float(m.group(2)),
            "is_first": 1.0 if "| you go first" in head else 0.0,
            "supporter_played": 1.0 if "Supporter already played" in flags else 0.0,
            "stadium_played": 1.0 if "Stadium already played" in flags else 0.0,
            "energy_attached": 1.0 if "Energy already attached" in flags else 0.0,
            "retreated": 1.0 if "already retreated" in flags else 0.0,
            "stadium_present":
                0.0 if re.search(r"Stadium in play: none", head) else 1.0,
        }
        me = _parse_side_text(you, True)
        opp = _parse_side_text(opp_sec, False)
        _fix_setup_prizes(g, me, opp)
        return np.asarray(_assemble(g, me, opp), dtype=np.float64)
    except (AttributeError, IndexError, ValueError):
        return None


# ---------- f_obs: obs dict からの直読み（Stage2用、意味は f_text と同一） ----------

def _parse_side_obs(ps: dict, is_me: bool) -> dict:
    s = _blank_side()

    def poke_stats(p: dict) -> tuple[float, float, float]:
        mx = max(float(p.get("maxHp") or 1), 1.0)
        cur = float(p.get("hp") or 0)
        return cur / mx, (mx - cur) / 10.0, float(len(p.get("energies") or []))

    active = [p for p in (ps.get("active") or []) if p]
    if active:
        s["active_present"] = 1.0
        s["active_hp_frac"], s["active_dmg"], s["active_energy"] = poke_stats(active[0])
    fracs = []
    for p in (ps.get("bench") or []):
        if not p:
            continue
        frac, dmg, en = poke_stats(p)
        fracs.append(frac)
        s["bench_energy"] += en
        s["bench_dmg"] += dmg
    s["bench_cnt"] = float(len(fracs))
    s["bench_hp_frac"] = float(np.mean(fracs)) if fracs else 1.0
    s["cond_active"] = 1.0 if any(
        ps.get(k) for k in ("poisoned", "burned", "asleep", "paralyzed", "confused")
    ) else 0.0
    s["prize_left"] = float(len(ps.get("prize") or []))
    s["deck"] = float(ps.get("deckCount") or 0)
    # serialize.render_side と同じ参照: 自分= len(hand) / 相手= handCount
    s["hand"] = float(len(ps.get("hand") or []) if is_me else (ps.get("handCount") or 0))
    s["discard"] = float(len(ps.get("discard") or []))
    return s


def obs_features(obs: dict) -> np.ndarray:
    cur = obs["current"]
    me_i = int(cur["yourIndex"])
    P = cur["players"]
    g = {
        "turn": float(cur.get("turn", 0)),
        "action_cnt": float(cur.get("turnActionCount", 0)),
        "is_first": 1.0 if cur.get("firstPlayer", -1) == me_i else 0.0,
        "supporter_played": 1.0 if cur.get("supporterPlayed") else 0.0,
        "stadium_played": 1.0 if cur.get("stadiumPlayed") else 0.0,
        "energy_attached": 1.0 if cur.get("energyAttached") else 0.0,
        "retreated": 1.0 if cur.get("retreated") else 0.0,
        "stadium_present": 1.0 if (cur.get("stadium") or []) else 0.0,
    }
    me = _parse_side_obs(P[me_i], True)
    opp = _parse_side_obs(P[1 - me_i], False)
    _fix_setup_prizes(g, me, opp)
    return np.asarray(_assemble(g, me, opp), dtype=np.float64)


# ===================== Stage1: ラベル → g(f) =====================

def _teacher_y(scores: list[float], kind: str) -> float:
    a = np.asarray(scores, dtype=np.float64) / 100.0
    if kind == "max":
        return float(a.max())
    if kind == "mean":
        return float(a.mean())
    if kind == "top3mean":
        return float(np.sort(a)[-3:].mean())
    if kind == "blend":
        return float(0.5 * a.max() + 0.5 * a.mean())
    raise ValueError(kind)


def load_labels(path: Path) -> list[dict]:
    """LLM決定のみ（bc_fallback/スコア欠損は除外）を返す。"""
    out = []
    n_bad_parse = 0
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("source") != "llm" or not r.get("scores"):
                continue
            x = parse_prompt_features(r["user_prompt"])
            if x is None:
                n_bad_parse += 1
                continue
            out.append({"game_id": r["game_id"], "x": x, "scores": r["scores"]})
    if n_bad_parse:
        print(f"[stage1] プロンプト解析失敗 {n_bad_parse} 件をスキップ")
    return out


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from scipy import stats
    mse = float(np.mean((y - p) ** 2))
    var = float(np.var(y))
    return {
        "mse": mse,
        "r2": 1.0 - mse / max(var, 1e-12),
        "pearson": float(stats.pearsonr(y, p)[0]) if p.std() > 1e-9 else 0.0,
        "spearman": float(stats.spearmanr(y, p)[0]) if p.std() > 1e-9 else 0.0,
        "baseline_mse": var,
    }


def _game_folds(game_ids: list[str], k: int, seed: int) -> np.ndarray:
    """ゲーム単位のfold割当（同一ゲーム内リークを防ぐ）。"""
    uniq = sorted(set(game_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {gid: i % k for i, gid in enumerate(uniq)}
    return np.asarray([fold_of[g] for g in game_ids])


def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple:
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    ym = y.mean()
    A = Xs.T @ Xs + alpha * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xs.T @ (y - ym))
    return mu, sd, w, ym


def ridge_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray,
             alphas=(1.0, 3.0, 10.0, 30.0, 100.0)) -> tuple[dict, dict]:
    """group-CVでalphaを選び、(全データ再学習済みg, OOF指標) を返す。"""
    best = None
    for a in alphas:
        oof = np.zeros_like(y)
        for f in range(folds.max() + 1):
            tr, va = folds != f, folds == f
            mu, sd, w, ym = _ridge_fit(X[tr], y[tr], a)
            oof[va] = ((X[va] - mu) / sd) @ w + ym
        m = _metrics(y, oof)
        if best is None or m["mse"] < best[1]["mse"]:
            best = (a, m, oof)
    a, m, _ = best
    mu, sd, w, ym = _ridge_fit(X, y, a)
    g = {"kind": "ridge", "alpha": a, "mu": mu, "sd": sd, "w": w, "ym": ym}
    return g, {**m, "alpha": a}


def mlp_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray, seed: int
           ) -> tuple[dict, dict]:
    """小型MLP（[F,32,16,1]+sigmoid）のgroup-CV。非線形の上積みがあるか確認する。"""
    import torch

    def make(dim):
        torch.manual_seed(seed)
        return torch.nn.Sequential(
            torch.nn.Linear(dim, 32), torch.nn.GELU(),
            torch.nn.Linear(32, 16), torch.nn.GELU(),
            torch.nn.Linear(16, 1))

    def fit(Xt, yt, epochs=400):
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-8
        Xs = torch.as_tensor((Xt - mu) / sd, dtype=torch.float32)
        yy = torch.as_tensor(yt, dtype=torch.float32)
        net = make(Xt.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(
                torch.sigmoid(net(Xs).squeeze(-1)), yy)
            loss.backward()
            opt.step()
        return mu, sd, net

    def predict(mu, sd, net, Xt):
        import torch as T
        with T.no_grad():
            Xs = T.as_tensor((Xt - mu) / sd, dtype=T.float32)
            return T.sigmoid(net(Xs).squeeze(-1)).numpy().astype(np.float64)

    oof = np.zeros_like(y)
    for f in range(folds.max() + 1):
        tr, va = folds != f, folds == f
        mu, sd, net = fit(X[tr], y[tr])
        oof[va] = predict(mu, sd, net, X[va])
    m = _metrics(y, oof)
    mu, sd, net = fit(X, y)
    g = {"kind": "mlp", "mu": mu, "sd": sd, "net": net}
    return g, m


def predict_g(g: dict, X: np.ndarray) -> np.ndarray:
    if g["kind"] == "ridge":
        p = ((X - g["mu"]) / g["sd"]) @ g["w"] + g["ym"]
    else:
        import torch
        with torch.no_grad():
            Xs = torch.as_tensor((X - g["mu"]) / g["sd"], dtype=torch.float32)
            p = torch.sigmoid(g["net"](Xs).squeeze(-1)).numpy().astype(np.float64)
    return np.clip(p, 0.0, 1.0)


# ===================== Stage2: 実対局から (v3特徴, f_obs) を採取 =====================

_W: dict = {}


def _init_worker(deck_name: str, bc_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    from ptcg_rl.envs import load_deck
    from ptcg_rl.eval.rule_based_opponents import load_all_opponents
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    _W["deck"] = load_deck(f"decks/{deck_name}/deck.csv")
    _W["opponents"] = load_all_opponents()
    _W["net"], _ = load_checkpoint(bc_path, "cpu")


def _gen_one(task: tuple[str, int]) -> dict:
    """1ゲーム対局し、学習側（自デッキ側）決定の (v3 sample, f_obs) を返す。

    PPO収集（ppo.py collect）と同じ分布: 自己対戦は両側とも自デッキ、
    ルールベース戦は自側のみ。履歴は _act と同じく手番側 HistoryTracker で積む。
    """
    from ptcg_rl.envs.ptcg_env import play_game
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy

    mode, gi = task
    me_pol = SoftDistillPolicy(_W["net"], "cpu")
    if mode == "self":
        opp_deck, opp_pol = _W["deck"], SoftDistillPolicy(_W["net"], "cpu")
        ours = (0, 1)
    else:
        opp_deck, opp_pol = _W["opponents"][mode]
        ours = (gi % 2,)
    getattr(opp_pol, "reset", lambda: None)()
    side = ours[0]
    if side == 0:
        result = play_game(me_pol, opp_pol, _W["deck"], deck1=opp_deck)
    else:
        result = play_game(opp_pol, me_pol, opp_deck, deck1=_W["deck"])

    trackers = {p: V3.HistoryTracker(max_events=96) for p in ours}
    samples, feats = [], []
    for d in result.decisions:
        if d.player not in trackers:
            continue
        hist = trackers[d.player].observe(d.obs_dict)
        samples.append(V3.encode_observation_v3(d.obs_dict, hist))
        feats.append(obs_features(d.obs_dict))
    return {"game": f"{mode}#{gi}", "samples": samples,
            "feats": np.asarray(feats, dtype=np.float64)}


def generate_states(deck: str, bc_path: str, games_self: int, games_opp: int,
                    workers: int) -> list[dict]:
    import concurrent.futures as cf
    import multiprocessing as mp

    from ptcg_rl.eval.rule_based_opponents import OPPONENT_NAMES

    tasks = [("self", i) for i in range(games_self)]
    tasks += [(n, i) for n in OPPONENT_NAMES for i in range(games_opp)]
    t0 = time.perf_counter()
    out: list[dict] = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                initializer=_init_worker,
                                initargs=(deck, bc_path)) as ex:
        futs = [ex.submit(_gen_one, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            out.append(fut.result())
            if i % 20 == 0:
                print(f"[stage2] 対局 {i}/{len(tasks)} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
    n = sum(len(g["samples"]) for g in out)
    print(f"[stage2] {len(out)}対局 / {n}決定を採取 "
          f"({time.perf_counter() - t0:.0f}s)")
    return out


# ===================== Stage3: value_head 回帰 → checkpoint保存 =====================

def train_phi_head(games: list[dict], g: dict, bc_path: str, out_path: Path,
                   device: str, seed: int, stage1_report: dict) -> dict:
    import torch

    from ptcg_rl.soft_distill_v3.model import (_mlp, collate_v3, load_checkpoint)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    net, _ = load_checkpoint(bc_path, dev)
    net.eval()
    h = net.config.hidden_dim

    # 擬似ラベルとゲーム単位split（10%をval）
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(games))
    n_val = max(1, len(games) // 10)
    val_set = {games[i]["game"] for i in order[:n_val]}

    def flatten(is_val: bool):
        ss, ys = [], []
        for gm in games:
            if (gm["game"] in val_set) != is_val or not gm["samples"]:
                continue
            ss.extend(gm["samples"])
            ys.append(predict_g(g, gm["feats"]))
        return ss, np.concatenate(ys) if ys else np.zeros(0)

    tr_s, tr_y = flatten(False)
    va_s, va_y = flatten(True)
    print(f"[stage3] train {len(tr_s)} / val {len(va_s)} states "
          f"(device={dev})  ŷ: mean {tr_y.mean():.3f} std {tr_y.std():.3f}")

    # 凍結エンコーダの state を一括キャッシュ（value_head入力は state のみ）
    @torch.no_grad()
    def encode(samples):
        outs = []
        for i in range(0, len(samples), 512):
            b = collate_v3(samples[i:i + 512], dev)
            _, _, _, state = net(b, return_state=True)
            outs.append(state.float())
        return torch.cat(outs) if outs else torch.zeros(0, h, device=dev)

    t0 = time.perf_counter()
    tr_x, va_x = encode(tr_s), encode(va_s)
    print(f"[stage3] state encode {time.perf_counter() - t0:.0f}s")

    torch.manual_seed(seed)
    head = _mlp([h, h, 1]).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    tr_t = torch.as_tensor(tr_y, dtype=torch.float32, device=dev)
    va_np = va_y
    best = (1e9, None)
    bs = 4096
    for epoch in range(60):
        perm = torch.randperm(len(tr_x), device=dev)
        head.train()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            logit = head(tr_x[idx]).squeeze(-1)
            # value_output="prob" 前提: Φ=2σ(logit)−1。教師p=ŷ∈[0,1]をBCEで。
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, tr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            va_p = torch.sigmoid(head(va_x).squeeze(-1)).cpu().numpy()
        mse = float(np.mean((va_p - va_np) ** 2))
        if mse < best[0]:
            best = (mse, {k: v.detach().clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    head.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(head(va_x).squeeze(-1)).cpu().numpy()
    m3 = _metrics(va_np, va_p.astype(np.float64))
    print(f"[stage3] value_head val: MSE {m3['mse']:.5f} "
          f"(baseline {m3['baseline_mse']:.5f}) "
          f"pearson {m3['pearson']:.3f} spearman {m3['spearman']:.3f}")

    # checkpoint 組み立て: bc重み + 学習済みvalue_head + prob出力設定
    # ModelConfig は frozen dataclass のため replace で差し替える
    import dataclasses

    net.value_head.load_state_dict(head.state_dict())
    net.config = dataclasses.replace(
        net.config, value_output="prob", value_temperature=1.0, value_bias=0.0)
    payload = net.checkpoint(distill={
        "source_labels": "decks/Alakazam/logs/llm_phaseA.jsonl",
        "carrier_init": bc_path,
        "feature_names": FEATURE_NAMES,
        "stage1": stage1_report,
        "stage3_val": m3,
        "n_states": len(tr_s) + len(va_s),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)

    # 往復検証: load_checkpoint → forward で Φ∈[-1,1] が出ること
    net2, _ = load_checkpoint(str(out_path), dev)
    with torch.no_grad():
        b = collate_v3(va_s[:256] if va_s else tr_s[:256], dev)
        _, _, phi = net2(b)
    phi = phi.float().cpu().numpy()
    print(f"[save] {out_path}  Φ range [{phi.min():+.3f}, {phi.max():+.3f}] "
          f"mean {phi.mean():+.3f}")
    m3["phi_range"] = [float(phi.min()), float(phi.max())]
    m3["phi_mean"] = float(phi.mean())
    return m3


# ===================== main =====================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Alakazam")
    ap.add_argument("--labels", default="decks/Alakazam/logs/llm_phaseA.jsonl")
    ap.add_argument("--bc", default=None,
                    help="凍結エンコーダ兼キャリア。既定 decks/<deck>/models/human_bc_v1.pt")
    ap.add_argument("--out", default=None,
                    help="既定 decks/<deck>/models/llm_phi_v1.pt")
    ap.add_argument("--teacher", default="max",
                    choices=("max", "mean", "top3mean", "blend"),
                    help="φ教師: 選択肢スコアの集約方法（要件推奨=max）")
    ap.add_argument("--games-self", type=int, default=48)
    ap.add_argument("--games-opp", type=int, default=12, help="ルールベース1種あたり")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", default=None,
                    help="Stage2生成状態のキャッシュ(.pt)。存在すれば再利用、無ければ生成後保存")
    ap.add_argument("--report", default="results/llm_phi_v1_distill.json")
    ap.add_argument("--stage1-only", action="store_true",
                    help="Stage1の信号検証のみ実施（撤退判定用）")
    args = ap.parse_args()

    bc_path = args.bc or f"decks/{args.deck}/models/human_bc_v1.pt"
    out_path = Path(args.out or f"decks/{args.deck}/models/llm_phi_v1.pt")

    # ---- Stage1 ----
    labels = load_labels(Path(args.labels))
    X = np.stack([r["x"] for r in labels])
    gids = [r["game_id"] for r in labels]
    folds = _game_folds(gids, 5, args.seed)
    print(f"[stage1] 使用ラベル {len(labels)} 件 / {len(set(gids))} ゲーム / "
          f"特徴 {X.shape[1]} 次元")

    stage1: dict = {"n_labels": len(labels), "teachers": {}}
    for kind in ("max", "mean", "top3mean", "blend"):
        y = np.asarray([_teacher_y(r["scores"], kind) for r in labels])
        g_r, m_r = ridge_cv(X, y, folds)
        g_m, m_m = mlp_cv(X, y, folds, args.seed)
        stage1["teachers"][kind] = {
            "y_mean": float(y.mean()), "y_std": float(y.std()),
            "ridge": m_r, "mlp": m_m,
        }
        print(f"[stage1] teacher={kind:9s} y(μ±σ)={y.mean():.3f}±{y.std():.3f} | "
              f"ridge R²={m_r['r2']:+.3f} ρ={m_r['spearman']:+.3f} | "
              f"mlp R²={m_m['r2']:+.3f} ρ={m_m['spearman']:+.3f}")
        if kind == args.teacher:
            use = (g_m, m_m) if m_m["mse"] < m_r["mse"] else (g_r, m_r)
            g_use, m_use, y_use = use[0], use[1], y
    stage1["chosen"] = {"teacher": args.teacher, "model": g_use["kind"], **m_use}
    print(f"[stage1] 採用: teacher={args.teacher} model={g_use['kind']} "
          f"val MSE {m_use['mse']:.5f} / baseline {m_use['baseline_mse']:.5f} "
          f"(R² {m_use['r2']:+.3f})")
    if g_use["kind"] == "ridge":
        top = np.argsort(-np.abs(g_use["w"]))[:8]
        stage1["top_features"] = {FEATURE_NAMES[i]: float(g_use["w"][i]) for i in top}
        print("[stage1] 主要係数:", {FEATURE_NAMES[i]: round(float(g_use["w"][i]), 4)
                                     for i in top})

    report = {"stage1": stage1, "args": {k: v for k, v in vars(args).items()}}
    if args.stage1_only:
        _write_report(args.report, report)
        return

    # ---- Stage2 ----
    import torch
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        games = torch.load(cache, weights_only=False)
        print(f"[stage2] キャッシュ再利用: {cache} ({len(games)}対局)")
    else:
        games = generate_states(args.deck, bc_path, args.games_self,
                                args.games_opp, args.workers)
        if cache:
            torch.save(games, cache)
            print(f"[stage2] キャッシュ保存: {cache}")
    report["stage2"] = {
        "games": len(games),
        "states": int(sum(len(g_["samples"]) for g_ in games)),
    }

    # ---- Stage3 ----
    m3 = train_phi_head(games, g_use, bc_path, out_path,
                        args.device, args.seed, stage1["chosen"])
    report["stage3"] = m3
    report["checkpoint"] = str(out_path)
    _write_report(args.report, report)


def _write_report(path: str, report: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(f"[report] {p}")


if __name__ == "__main__":
    main()
