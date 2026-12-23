"""選定5試合を**公式 cabt ビジュアライザ形式**のリプレイHTMLで再生成する。

背景（実現方式・親へ一報済み）:
  `run_cabt()` は `kaggle_environments.make("cabt")` ＋ `env.run()` で、
  **乱数種を外部から指定する口が無い**。したがって cabt を素直に走らせても
  engine_seeded で選定した5試合（シード固定）は再現できない。

  一方、`env.toJSON()["steps"][0][0]["visualize"]` に入る可視化ペイロードは、
  SDK の `visualize_data()` が返すものと**同一構造**である（実測で確認）:
    - 参照HTML(h2h_v2_vs_v6) の visualize: list・174要素
    - `PTCGGame.visualize()` の戻り: 同じ形の JSON 文字列
  そこで **engine_seeded で同一シードの試合を再走し、その visualize を
  cabt リプレイJSON形式へ変換**して公式ビジュアライザに載せる。
  再走の同一性は G0（分岐試合数 0/450）で担保されている。

  `specification` は環境定義の静的部分なので、既存の公式リプレイ
  （decks/HydrapplePathA/replays/h2h_v2_vs_v6.html）から取り出して再利用する。

出力: results/board_reading/replay_oracle/cabt_<観点>_<game_key>.html
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading/replay_oracle"
REF_HTML = _HERE / "decks/HydrapplePathA/replays/h2h_v2_vs_v6.html"
VIS = _HERE / "assets/cabt_visualizer.html"


def load_reference_spec() -> dict:
    """既存の公式リプレイHTMLから `specification` と静的メタを取り出す。"""
    s = REF_HTML.read_text(encoding="utf-8")
    i = s.index("const REPLAY = ") + len("const REPLAY = ")
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                break
    r = json.loads(s[i:j + 1])
    return {"specification": r["specification"],
            "configuration": r["configuration"],
            "version": r.get("version"), "module_version": r.get("module_version"),
            "name": r.get("name"), "title": r.get("title"),
            "description": r.get("description"),
            "schema_version": r.get("schema_version", 1)}


class _EnvShim:
    """`cabt_replay.build_replay_html` が要求する `.toJSON()` だけを持つ薄い器。"""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def toJSON(self) -> dict:            # noqa: N802（公式APIに合わせる）
        return self._payload


def build_payload(visualize: list, rewards: list[int], ref: dict,
                  game_key: str) -> dict:
    """engine_seeded の visualize を cabt リプレイJSONへ整形する。

    **TeamNames はここでは設定しない**（2026-08-10 修正）。初版は
    `["PathA教師(自分)", "相手"]` を席0固定で焼き込んでおり、しかも
    `build_replay_html` 側の `if not info.get("TeamNames")` を打ち消していたため、
    教師が後席（side=1）の試合で相手デッキに「PathA教師」の名札が付いていた。
    名札は呼び出し側が **席順に並べた** agent_names を渡して付ける。
    """
    n = len(visualize)
    steps = []
    for k in range(n + 1):
        obs = {"remainingOverageTime": 600, "step": k, "select": None,
               "logs": [], "current": None, "search_begin_input": None}
        last = (k == n)
        row = []
        for seat in (0, 1):
            cell = {"action": [], "reward": rewards[seat] if last else 0,
                    "info": {}, "observation": dict(obs),
                    "status": "DONE" if last else "ACTIVE"}
            if k == 0 and seat == 0:
                cell["visualize"] = visualize
            row.append(cell)
        steps.append(row)
    return {"id": f"engine-seeded-{game_key}", "name": ref["name"],
            "title": ref["title"], "description": ref["description"],
            "version": ref["version"], "module_version": ref["module_version"],
            "configuration": ref["configuration"],
            "specification": ref["specification"],
            "steps": steps, "rewards": rewards,
            "statuses": ["DONE", "DONE"],
            "schema_version": ref["schema_version"],
            "info": {}}


def replay_one(opponent: str, seed: int, side: int) -> tuple[list, list[int]]:
    """同一シードで再走し (visualize, rewards) を返す。"""
    import random

    import numpy as np
    import torch

    from ptcg_rl.board_reading.rollout import POOL_YAML, TEACHER_DECK_CSV
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    teacher = load_teacher_instances("HydrapplePathA/rulebase", n=1)[0]
    deck = [int(x) for x in TEACHER_DECK_CSV.read_text().split() if x.strip()][:60]
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(POOL_YAML))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()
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
            obs = game.step([])
            steps += 1
            continue
        act = (teacher.agent(obs) if game.acting_player == side
               else opp_policy(obs))
        obs = game.step(act)
        steps += 1
    winner = game.winner()
    vis = json.loads(game.visualize())
    game.finish()
    rewards = [0, 0]
    if winner in (0, 1):
        rewards = [1 if p == winner else -1 for p in (0, 1)]
    return vis, rewards


def main() -> None:
    from ptcg_rl.eval.cabt_replay import build_replay_html
    if not VIS.exists():
        print(f"[エラー] 公式ビジュアライザが無い: {VIS}\n"
              f"  scripts/build_cabt_visualizer.sh で生成してください")
        return
    ref = load_reference_spec()
    vis_html = VIS.read_text(encoding="utf-8")

    only = sys.argv[1] if len(sys.argv) > 1 else None
    made = []
    for md in sorted(OUT.glob("*.md")):
        if md.name == "README.md":
            continue
        stem = md.stem
        vp = next((v for v in ("lethal_taken", "boss_lethal", "kangaskhan",
                               "intraturn", "missed1", "missed2", "missed3",
                               "missed4", "loss") if stem.startswith(v + "_")),
                  None)
        if vp is None or (only and vp != only):
            continue
        key = stem[len(vp) + 1:]
        opponent, seed, side = key.rsplit("_", 2)
        print(f"[再走] {vp}: {key}", flush=True)
        visualize, rewards = replay_one(opponent, int(seed), int(side))
        payload = build_payload(visualize, rewards, ref, key)
        # **席順に並べる**: 自席は side、相手は 1-side（初版はここを席0固定にしていた）
        names = [None, None]
        names[int(side)] = "PathA教師(自分)"
        names[1 - int(side)] = f"相手: {opponent}"
        html = build_replay_html(_EnvShim(payload), vis_html,
                                 title=f"{vp} / {key}（自席=player{side}）",
                                 agent_names=names)
        out = OUT / f"cabt_{vp}_{key}.html"
        out.write_text(html, encoding="utf-8")
        made.append((out, len(visualize), rewards))
        print(f"   → {out.name}  visualize {len(visualize)}手  rewards={rewards}")
    for p, n, r in made:
        print(p)


if __name__ == "__main__":
    main()
