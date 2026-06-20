"""学習監視: 定量メトリクス（戦績・挙動統計）とリプレイ保存。

- evaluate(): 学習方策 vs 対戦相手を一定数対戦し、勝率・平均ターン・サイド取得・
  行動タイプ分布を返す（左右の手番を交互にして公平に評価）。
- save_replay(): 代表1ゲームの visualize_data() を JSON 保存し、直近K件にローテ。
- summarize_behavior(): 行動タイプ分布を人間可読の比率に整形。
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from typing import Callable, Optional
import glob
import json
import os
import random
import numpy as np

from ..agents.pointer_policy import NeuralPolicy
from ..envs import play_game, random_policy, sdk_adapter

OPTION_TYPE_NAMES = {
    0: "MAIN", 1: "YES", 2: "NO", 3: "CARD", 4: "TOOL", 5: "ENERGY_CARD",
    6: "ENERGY", 7: "PLAY", 8: "ATTACH", 9: "EVOLVE", 10: "ABILITY",
    11: "DISCARD", 12: "RETREAT", 13: "ATTACK", 14: "END", 15: "SKILL",
    16: "SPECIAL_CONDITION",
}

CARD_TYPE_NAMES = {0: "ポケモン", 1: "グッズ", 2: "道具", 3: "サポート",
                   4: "スタジアム", 5: "基本エネ", 6: "特殊エネ"}

Policy = Callable[[dict], list[int]]


def _behavior(decisions, learner_side: int) -> Counter:
    c: Counter = Counter()
    for d in decisions:
        if d.player != learner_side:
            continue
        for idx in d.chosen:
            c[int(d.obs_dict["select"]["option"][idx]["type"])] += 1
    return c


def _card_usage(decisions, learner_side: int) -> Counter:
    """学習側が選んだ各操作を、対象カードのcardIdに解決して数える。

    PLAY/ATTACH/EVOLVE/ABILITY/ATTACK(=バトル場ポケモン) を「使用」として集計。
    """
    c: Counter = Counter()
    for d in decisions:
        if d.player != learner_side:
            continue
        cur = d.obs_dict.get("current")
        for idx in d.chosen:
            opt = d.obs_dict["select"]["option"][idx]
            cid = sdk_adapter.option_card_id(opt, cur, learner_side)
            if cid > 0:
                c[cid] += 1
    return c


def _prizes_taken(final_obs: dict | None, side: int) -> int:
    if not final_obs or not final_obs.get("current"):
        return 0
    prize = final_obs["current"]["players"][side].get("prize") or []
    return 6 - len(prize)


def evaluate(net, deck: list[int], games: int = 40,
             opponent_policy: Optional[Policy] = None,
             opp_deck: Optional[list[int]] = None,
             device: str = "cpu", seed: int = 0) -> dict:
    """学習方策(貪欲)を対戦相手とgames回対戦して戦績・挙動を集計。

    opp_deck: 対戦相手のデッキ（None の場合は our deck と同じ）
    """
    learner = NeuralPolicy(net, device, deterministic=True)
    opp = opponent_policy or random_policy(random.Random(seed))
    w = l = d = 0
    turns: list[int] = []
    beh: Counter = Counter()
    usage: Counter = Counter()
    prizes: list[int] = []
    for i in range(games):
        side = i % 2  # 手番を交互に
        if side == 0:
            res = play_game(learner, opp, deck, deck1=opp_deck)
        else:
            res = play_game(opp, learner, opp_deck or deck, deck1=deck)
        if res.winner < 0:
            d += 1
        elif res.winner == side:
            w += 1
        else:
            l += 1
        turns.append(res.turns)
        beh += _behavior(res.decisions, side)
        usage += _card_usage(res.decisions, side)
        prizes.append(_prizes_taken(res.final_obs, side))
    total = max(w + l + d, 1)
    return {
        "games": games, "wins": w, "losses": l, "draws": d,
        "winrate": w / total,
        "mean_turns": float(np.mean(turns)) if turns else 0.0,
        "mean_prizes_taken": float(np.mean(prizes)) if prizes else 0.0,
        "behavior": dict(beh),
        "card_usage": dict(usage),
    }


def evaluate_all_opponents(net, deck: list[int], games_per_opp: int = 20,
                           device: str = "cpu", seed: int = 0) -> dict[str, dict]:
    """全ルールベース対戦相手と対戦し、対戦相手名 → 評価結果の辞書を返す。

    各対戦相手のデッキと方策をロードして evaluate() を呼ぶ。
    ロードに失敗した場合はスキップ（setup_opponents.py が未実行の場合など）。
    """
    from .rule_based_opponents import load_all_opponents
    results: dict[str, dict] = {}
    try:
        opponents = load_all_opponents()
    except Exception as e:
        return {"_error": {"winrate": 0.0, "error": str(e)}}
    for name, (opp_deck, opp_policy) in opponents.items():
        try:
            results[name] = evaluate(
                net, deck, games=games_per_opp,
                opponent_policy=opp_policy, opp_deck=opp_deck,
                device=device, seed=seed,
            )
        except Exception as e:
            results[name] = {"winrate": 0.0, "games": 0, "error": str(e)}
    return results


def summarize_behavior(beh: dict) -> dict[str, float]:
    """行動タイプ count -> 比率（名前付き）。"""
    total = sum(beh.values()) or 1
    return {OPTION_TYPE_NAMES.get(k, str(k)): v / total
            for k, v in sorted(beh.items(), key=lambda x: -x[1])}


def save_replay(net, deck: list[int], path: str, device: str = "cpu",
                opponent_policy: Optional[Policy] = None,
                opp_deck: Optional[list[int]] = None,
                keep: int = 8) -> dict:
    """代表1ゲーム(学習方策 vs 相手)の可視化JSONを保存し、直近keep件にローテ。

    opp_deck: 対戦相手のデッキ（None の場合は our deck と同じ）
    SDKの visualize_data() 出力（=公式の可視化フォーマット）をそのまま保存する。
    """
    learner = NeuralPolicy(net, device, deterministic=True)
    opp = opponent_policy or learner   # 既定は自己対戦（ミラー）
    res = play_game(learner, opp, deck, deck1=opp_deck, capture_replay=True)
    out = Path(path).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.replay or "[]", encoding="utf-8")
    _rotate(out.parent, keep)
    return {"winner": res.winner, "turns": res.turns,
            "decisions": len(res.decisions), "json": str(out)}


def card_usage_report(usage: dict, deck: list[int], games: int = 1) -> list[dict]:
    """cardId別使用数 -> デッキ全カードの (名前/種別/総数/1ゲーム平均) 一覧。

    デッキに入っているのに使われていないカード(count=0)も含めて返す
    （「ちゃんと使えているか」の確認用）。使用数の降順→名前順。
    """
    cards = sdk_adapter.card_table()
    deck_ids = sorted(set(deck))
    rows = []
    for cid in deck_ids:
        cd = cards.get(cid)
        n = int(usage.get(cid, 0))
        rows.append({
            "card_id": cid,
            "name": cd.name if cd else f"#{cid}",
            "type": CARD_TYPE_NAMES.get(cd.cardType, "?") if cd else "?",
            "count": n,
            "per_game": n / games if games else 0.0,
        })
    rows.sort(key=lambda r: (-r["count"], r["name"]))
    return rows


def format_usage_table(rows: list[dict]) -> str:
    """card_usage_report の結果を人間可読のテキスト表に整形。"""
    lines = ["  使用数  /game  種別      カード名"]
    for r in rows:
        lines.append(f"  {r['count']:5d}  {r['per_game']:5.2f}  {r['type']:<8s}  {r['name']}")
    return "\n".join(lines)


def _rotate(dir_: Path, keep: int) -> None:
    """直近keep件の step_* を残し、古い html/json を対で削除（孤立JSON防止）。"""
    for ext in ("html", "json"):
        files = sorted(glob.glob(str(dir_ / f"step_*.{ext}")))
        for f in files[:-keep] if keep > 0 else files:
            try:
                os.remove(f)
            except OSError:
                pass
