"""キャリア対局（ラベル生成の母体になる1試合）のドライバ。

`scripts/paired_eval.py` の決定論契約をそのまま踏襲する:

- `PTCG_SDK_DIR=engine_seeded/sdk` を import 前に設定（`run_shard` 側で行う）
- `game_mod.NEXT_SEED = seed` を battle_start の直前に設定し、直後に None へ戻す
- エージェント側の乱数（random / numpy / torch）も試合シードから導出

このドライバは「自分の決定に割り込む hook」を1つだけ持つ。hook が None 以外を
返せばその選択で進み（＝**強制**）、None を返せば教師の実選択で進む。
G1 検査（強制した試合＝教師そのままの試合）と、ラベル生成（決定点でフォークして
教師の選択のまま進む）の両方を、**同じ1本の経路**で回すためにこの形にしている。
経路が2本あると「観測が汚染されていない」ことを別々に保証しなければならない。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

_REPO = Path(__file__).resolve().parents[4]
TEACHER_REL = "HydrapplePathA/rulebase"
TEACHER_DECK_CSV = _REPO / "decks" / TEACHER_REL / "deck.csv"
POOL_YAML = _REPO / "configs" / "opponent_pool.yaml"


def teacher_deck() -> list[int]:
    return [int(x) for x in TEACHER_DECK_CSV.read_text().split() if x.strip()][:60]


def obs_digest(obs: dict) -> str:
    """観測の指紋。`search_begin_input` は実時計を含むので必ず除く。

    engine_seeded/README_LOCAL.md:「同一seedでも search_begin_input は毎回変わる。
    決定論比較ではこのキーを除外すること」。
    """
    payload = {k: v for k, v in obs.items() if k != "search_begin_input"}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


@dataclass
class DecisionView:
    """自分（教師）の1決定。hook にはこれが渡る。"""
    index: int                  # 自分の決定の通し番号（0 始まり）
    step: int                   # 試合全体のステップ番号
    turn: int
    context: int
    n_options: int
    min_count: int
    max_count: int
    scores: list[float]         # 教師の全候補スコア（`last_option_scores`）
    chosen: list[int]           # 教師の実選択（`agent()` の戻り）
    obs: dict                   # 生観測（`search_begin_input` 込み・参照）
    digest: str
    teacher: ModuleType         # キャリア側の教師インスタンス（簿記の写し元）
    opponent: str
    side: int
    # 配備時（`SoftDistillPolicy`）と厳密に同じ規約で溜めた公開ログ履歴。
    # 学習時に `features.encode_history` へ渡す生イベント列（参照・複製は呼び出し側で）
    history_events: list = field(default_factory=list)


@dataclass
class CarrierResult:
    opponent: str
    seed: int
    side: int
    winner: int
    turns: int
    steps: int
    first_player: int
    n_decisions: int
    forced: int = 0
    trace: list[dict] = field(default_factory=list)   # 決定単位の突き合わせ用


def _seed_agent_rng(seed: int) -> None:
    import random

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def run_carrier(
    opponent: str,
    seed: int,
    side: int,
    teacher: ModuleType,
    deck: list[int] | None = None,
    hook: Callable[[DecisionView], list[int] | None] | None = None,
    max_steps: int = 20000,
    trace: bool = True,
    opponent_cache: dict[str, tuple[list[int], Any]] | None = None,
    history_events: int = 96,
) -> CarrierResult:
    """1試合を回す。hook が選択を返せばそれで**強制**する。

    `teacher` は**この対局専用の独立インスタンス**でなければならない
    （ルールベースはモジュール全域変数で簿記を持つ。相手やプレイアウトと
    共有すると互いの簿記を踏み合う）。
    """
    from ...envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ...envs.ptcg_env import PTCGGame
    from ...eval.opponent_pool import load_any_opponent
    from ...soft_distill_v3 import features as V3

    # 配備時の `SoftDistillPolicy` と同一規約: 自分の決定のときだけ observe する。
    # ここを外すと学習データの履歴が本番と別物になる。
    tracker = V3.HistoryTracker(max_events=history_events)

    deck = list(deck) if deck is not None else teacher_deck()
    if opponent_cache is not None and opponent in opponent_cache:
        opp_deck, opp_policy = opponent_cache[opponent]
    else:
        opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(POOL_YAML))
        if opponent_cache is not None:
            opponent_cache[opponent] = (opp_deck, opp_policy)
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()

    _seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    first = int(obs["current"]["yourIndex"]) if obs.get("current") else -1
    rows: list[dict] = []
    n_dec = 0
    n_forced = 0
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        if game.acting_player == side:
            tracker.observe(obs)
            chosen = [int(i) for i in teacher.agent(obs)]
            scores = [float(s) for s in teacher.last_option_scores]
            sel = obs["select"]
            cur = obs.get("current") or {}
            view = DecisionView(
                index=n_dec, step=steps,
                turn=int(cur.get("turn", 0) or 0),
                context=int(sel.get("context", -1)),
                n_options=len(sel.get("option") or []),
                min_count=int(sel.get("minCount", 0)),
                max_count=int(sel.get("maxCount", 0)),
                scores=scores, chosen=chosen, obs=obs,
                digest=obs_digest(obs), teacher=teacher,
                opponent=opponent, side=side,
                history_events=tracker.events,
            )
            act = chosen
            if hook is not None:
                forced = hook(view)
                if forced is not None:
                    act = [int(i) for i in forced]
                    if act != chosen:
                        n_forced += 1
            if trace:
                rows.append({
                    "i": n_dec, "step": steps, "turn": view.turn,
                    "ctx": view.context, "n": view.n_options,
                    "min": view.min_count, "max": view.max_count,
                    "digest": view.digest, "scores": scores,
                    "teacher_choice": chosen, "played": list(act),
                })
            n_dec += 1
        else:
            act = opp_policy(obs)
        obs = game.step(act)
        steps += 1

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    game.finish()
    return CarrierResult(
        opponent=opponent, seed=int(seed), side=int(side), winner=int(winner),
        turns=turns, steps=steps, first_player=first, n_decisions=n_dec,
        forced=n_forced, trace=rows,
    )
