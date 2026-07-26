"""ルールベース(rule-base)を教師とした模倣学習用データ生成。

[decks/<deck>/rulebase/rule_agent_*.py] の `agent(obs_dict)->list[int]` は
[ptcg_env.play_game] の `Policy` 契約そのものなので、4種サンプル相手＋ミラーに
当てて **自分(Alakazam)側の select 決定だけ** を教師サンプル化する（[[il-rl-plan]] Phase0）。

設計上の必須事項（ルールベースのモジュールグローバル状態に起因）:
  - rule-base は `pre_turn_log` 等のグローバルを持ち state.turn==0 で自己リセットする。
    よって **自分側の決定ごとに必ず agent(o) を呼ぶ**（ラベル取得 + 内部ログ追従）。
    ε探索ロールインで実行手を差し替えても、ラベルは常に agent(o) の選択。
  - ミラー戦は自分側と相手側で同一モジュールのグローバルが衝突するため、
    rule-base を **独立した2モジュールとしてロード** して別インスタンスにする。

各サンプル = 1決定:
  encode_observation(obs) の各配列 + label(rule-base の順序付き選択) + value(終端報酬±1/0)
保存は torch.save シャード（data/expert/<deck>/shard_*.pt）。
"""
from __future__ import annotations
import contextlib
import glob
import importlib.util
import os
import random
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import torch

from .. import features as F
from ..envs import sdk_adapter
from ..envs.ptcg_env import PTCGGame
from ..eval.rule_based_opponents import OPPONENT_NAMES, load_opponent
from ..utils.logging import get_logger

log = get_logger("expert_gen")

Policy = Callable[[dict], list[int]]
MIRROR = "mirror"

_REPO = Path(__file__).resolve().parents[3]


@contextlib.contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_rulebase(deck: str, instance: str = "a",
                  rulebase_dir: str | None = None) -> tuple[list[int], Policy]:
    """decks/<deck>/rulebase の rule-base を (deck_ids, agent) で返す。

    instance: 一意なモジュール名サフィックス。ミラー戦で2インスタンスを
              独立させるために別の値（"a"/"b"）を渡す。
    rulebase_dir: 教師ディレクトリの明示指定（例: decks/<deck>/rulebase_v2。
                  省略時は従来どおり decks/<deck>/rulebase＝完全後方互換）。
    """
    sdk_adapter.load_sdk()  # `import cg` 解決（exec前に必須）
    rb = Path(rulebase_dir).resolve() if rulebase_dir else (_REPO / "decks" / deck / "rulebase")
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{rb}/rule_agent_*.py が見つかりません。")
    main_py = cands[0]
    with _chdir(rb):  # rule-base は冒頭で cwd の deck.csv を読む
        spec = importlib.util.spec_from_file_location(
            f"_rulebase_{deck}_{instance}", main_py)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    deck_ids = [int(x) for x in (rb / "deck.csv").read_text().split() if x.strip()][:60]
    return deck_ids, mod.agent


def _random_choice(sel: dict, rng: random.Random) -> list[int]:
    """合法手から一様ランダムに選ぶ（ε探索ロールイン用）。"""
    n = len(sel["option"])
    if n == 0:
        return []
    k = min(rng.randint(sel["minCount"], sel["maxCount"]), n)
    return rng.sample(range(n), k) if k > 0 else []


def _sample_dict(fo: F.FeaturizedObs, label: list[int], value: float) -> dict:
    return {
        "entity_card_ids": fo.entity_card_ids,
        "entity_cont": fo.entity_cont,
        "global_feats": fo.global_feats,
        "option_type_ids": fo.option_type_ids,
        "option_card_ids": fo.option_card_ids,
        "option_cont": fo.option_cont,
        "label": list(label),
        "value": float(value),
    }


def _augment_label(label: list[int], fo: F.FeaturizedObs, max_count: int) -> list[int]:
    """教師ラベル(実index列)に、必要なら STOP トークンを付与する。

    minCount==0 決定では fo 末尾に STOP がある（stop_index_of>=0）。教師が maxCount 未満
    しか選ばなかった＝「そこで打ち切る/見送る」意図なので、末尾に STOP を足して学習させる。
    これにより方策は「何も選ばない」「maxCount 未満で止める」を明示的に模倣できる。
    """
    stop_idx = F.stop_index_of(fo)
    if stop_idx >= 0 and len(label) < max_count:
        return list(label) + [stop_idx]
    return list(label)


def _rollout(our_agent: Policy, opp_policy: Policy, deck_our: list[int],
             deck_opp: list[int], our_side: int, epsilon: float,
             rng: random.Random, max_steps: int = 20000,
             roll_in: Optional[Policy] = None, p_teacher: float = 1.0) -> list[dict]:
    """1ゲーム。自分側の各決定で (obs, rule-baseラベル) を記録し、終端報酬を付与。

    ロールイン（実行手の分布）:
      - roll_in 指定時（DAgger）: 確率 (1-p_teacher) で roll_in(=現方策) が実行手を選び、
        学習方策が実際に訪れる状態へ分布を進める。**ラベルは常に rule-base**（教師照会）。
      - roll_in 無指定: 確率 epsilon で一様ランダム、それ以外は教師手（従来のBC生成）。
    いずれも covariate shift 対策で、ラベル取得のための our_agent(obs) は毎回必ず呼ぶ。
    """
    deck0 = deck_our if our_side == 0 else deck_opp
    deck1 = deck_opp if our_side == 0 else deck_our
    game = PTCGGame(deck0, deck1)
    obs = game.reset()
    policies = [None, None]
    policies[our_side] = our_agent
    policies[1 - our_side] = opp_policy

    pending: list[tuple[F.FeaturizedObs, list[int]]] = []
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        sel = obs.get("select")
        if sel is None:
            obs = game.step([])
            steps += 1
            continue
        p = game.acting_player
        if p == our_side:
            # rule-base を必ず呼ぶ（ラベル取得 + 内部ログ追従）
            label = our_agent(obs)
            fo = F.encode_observation(obs)
            pending.append((fo, _augment_label(label, fo, int(sel["maxCount"]))))
            # 実行手（ロールイン分布）: DAgger は現方策、無指定は ε-ランダム
            if roll_in is not None and rng.random() >= p_teacher:
                executed = roll_in(obs)
            elif rng.random() < epsilon:
                executed = _random_choice(sel, rng)
            else:
                executed = label
            obs = game.step(executed)
        else:
            obs = game.step(policies[p](obs))
        steps += 1

    winner = game.winner()
    game.finish()
    reward = 0.0 if winner < 0 else (1.0 if winner == our_side else -1.0)
    return [_sample_dict(fo, label, reward) for fo, label in pending]


def generate(deck: str = "Alakazam", n_games: int = 3000, epsilon: float = 0.15,
             opponents: Optional[list[str]] = None,
             out_dir: Optional[str] = None, seed: int = 42,
             shard_size: int = 20000,
             roll_in: Optional[Policy] = None, p_teacher: float = 1.0) -> int:
    """教師データを生成して torch.save シャードに保存。戻り値は総サンプル数。

    roll_in 指定時は DAgger 生成（現方策で状態分布を進め、ラベルは rule-base）。
    p_teacher は実行手に教師手を使う確率（1.0=純ロールイン無し, 0.0=完全に現方策で進行）。
    """
    rng = random.Random(seed)
    opp_names = opponents or (list(OPPONENT_NAMES) + [MIRROR])
    out = Path(out_dir or (_REPO / "data" / "expert" / deck))
    out.mkdir(parents=True, exist_ok=True)

    deck_our, our_agent = load_rulebase(deck, instance="a")

    # 相手ポリシーを事前ロード（mirror は独立インスタンス）
    opp_table: dict[str, tuple[list[int], Policy]] = {}
    for name in opp_names:
        if name == MIRROR:
            opp_table[name] = load_rulebase(deck, instance="b")
        else:
            opp_table[name] = load_opponent(name)

    log.info("教師データ生成: deck=%s games=%d ε=%.2f 相手=%s",
             deck, n_games, epsilon, opp_names)

    buf: list[dict] = []
    shard_idx = 0
    total = 0

    def flush():
        nonlocal buf, shard_idx, total
        if not buf:
            return
        path = out / f"shard_{shard_idx:04d}.pt"
        torch.save(buf, path)
        log.info("  shard 保存: %s (%d samples)", path.name, len(buf))
        total += len(buf)
        shard_idx += 1
        buf = []

    for g in range(n_games):
        name = opp_names[g % len(opp_names)]
        deck_opp, opp_policy = opp_table[name]
        our_side = g % 2  # 先攻/後攻を交互に
        samples = _rollout(our_agent, opp_policy, deck_our, deck_opp,
                           our_side, epsilon, rng,
                           roll_in=roll_in, p_teacher=p_teacher)
        buf.extend(samples)
        if len(buf) >= shard_size:
            flush()
        if (g + 1) % 100 == 0:
            log.info("  進捗 %d/%d ゲーム（累計 %d サンプル）",
                     g + 1, n_games, total + len(buf))
    flush()
    log.info("完了: 総 %d サンプル -> %s", total, out)
    return total


def load_samples(pattern: str) -> list[dict]:
    """glob に一致する全シャードのサンプルを展開する。"""
    samples: list[dict] = []
    for p in sorted(glob.glob(pattern)):
        samples.extend(torch.load(p, weights_only=False))
    return samples


def to_featurized(sample: dict) -> tuple[F.FeaturizedObs, list[int], float]:
    """保存サンプル dict → (FeaturizedObs, label, value)。"""
    fo = F.FeaturizedObs(
        entity_card_ids=np.asarray(sample["entity_card_ids"], dtype=np.int64),
        entity_cont=np.asarray(sample["entity_cont"], dtype=np.float32),
        global_feats=np.asarray(sample["global_feats"], dtype=np.float32),
        option_type_ids=np.asarray(sample["option_type_ids"], dtype=np.int64),
        option_card_ids=np.asarray(sample["option_card_ids"], dtype=np.int64),
        option_cont=np.asarray(sample["option_cont"], dtype=np.float32),
    )
    return fo, list(sample["label"]), float(sample["value"])
