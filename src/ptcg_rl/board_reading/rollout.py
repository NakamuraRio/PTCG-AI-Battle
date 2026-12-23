"""T1: 教師ルールベース vs @legacy9 のロールアウトを記録する。

1試合 = 1レコード（gzip pickle）。レコードは後段（labels / encode）が必要とする
最小限の生データを持つ:

- **両視点イベントタイムライン** — `obs["logs"]` は「その視点プレイヤーが前回観測して
  以降の増分」なので、視点ごとの観測位置を持てば全イベントを位置で厳密に統合できる
  （`ptcg_rl.eval.metrics` で検証済みの方式）。同じ位置のイベントでも視点によって
  表現が違う（自分の DRAW は cardId 付き / 相手からは DRAW_REVERSE）ため、
  **両視点の版を別々に保持**する。相手視点の版があれば相手手札の中身まで追える。
- **自分（教師）の全決定点** — 生 obs の deepcopy（履歴リプレイと特徴量化に必要）と
  教師の選択。obs 内の `search_begin_input`（探索用の巨大文字列）だけ落とす。
- **相手の決定時点の手札スナップショット** — 相手視点 obs から (serial, cardId) を
  記録する。L2（ボス在否）復元の同期点＝自己検査点になる。

決定論: `game_mod.NEXT_SEED = seed` ＋ エージェント側 RNG も seed 固定
（`scripts/paired_eval.py` の契約と同一）。
"""
from __future__ import annotations

import copy
import gzip
import os
import pickle
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]

TEACHER_REL = "HydrapplePathA/rulebase"
TEACHER_DECK_CSV = _REPO / "decks" / TEACHER_REL / "deck.csv"
POOL_YAML = _REPO / "configs" / "opponent_pool.yaml"

# @legacy9 のクラス順（L1 ラベルの正典。並びを変えるとラベル互換が壊れるので固定）
LEGACY9 = (
    "mega_lucario", "ionos", "dragapult", "mega_abomasnow",
    "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
    "bc_mega_kangaskhan", "bc_rockets_mewtwo",
)


def game_key(opponent: str, seed: int, side: int) -> str:
    return f"{opponent}_{seed}_{side}"


def _strip_obs(obs: dict) -> dict:
    """保存用 obs: search_begin_input（数十KBの探索文字列）だけ落として deepcopy。"""
    out = {k: v for k, v in obs.items() if k != "search_begin_input"}
    return copy.deepcopy(out)


class TimelineRecorder:
    """両視点の obs["logs"] を位置合わせして統合タイムラインを作る。

    timeline[p] = [視点0の版 or None, 視点1の版 or None]
    pos[v] = 視点 v が観測済みのイベント数（＝次に来る logs の先頭位置）
    """

    def __init__(self) -> None:
        self.timeline: list[list[dict | None]] = []
        self.pos = {0: 0, 1: 0}

    def ingest(self, obs: dict) -> None:
        cur = obs.get("current") or {}
        if not cur:
            return
        viewer = int(cur.get("yourIndex", 0))
        logs = obs.get("logs") or []
        start = self.pos[viewer]
        for i, ev in enumerate(logs):
            p = start + i
            while len(self.timeline) <= p:
                self.timeline.append([None, None])
            if self.timeline[p][viewer] is None:
                self.timeline[p][viewer] = dict(ev)
        self.pos[viewer] = start + len(logs)


def run_one_game(opponent: str, seed: int, side: int,
                 teacher_mod, max_steps: int = 20000) -> dict:
    """1試合を回し、決定点・タイムライン・同期点つきのレコードを返す。

    side は教師（自分）のプレイヤー枠。teacher_mod は `load_teacher_instances` の
    戻り値1体（試合間は turn==0 自己リセットに任せる＝本リポの流儀）。
    """
    from ..envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ..envs.ptcg_env import PTCGGame
    from ..eval.opponent_pool import load_any_opponent

    import random

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)

    deck = [int(x) for x in TEACHER_DECK_CSV.read_text().split() if x.strip()][:60]
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(POOL_YAML))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()

    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None

    tl = TimelineRecorder()
    tl.ingest(obs)
    decisions: list[dict] = []
    opp_sync: list[dict] = []
    first = int(obs["current"]["yourIndex"]) if obs.get("current") else -1
    steps = 0
    while not game.is_terminal() and steps < max_steps:
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            tl.ingest(obs)
            continue
        p = game.acting_player
        cur = obs["current"]
        sel = obs["select"]
        if p == side:
            chosen = list(teacher_mod.agent(obs))
            act_arr = (cur["players"][side].get("active") or [])
            active = act_arr[0] if act_arr else None
            decisions.append({
                "pos": tl.pos[side],           # この決定より前のイベント数
                "turn": int(cur.get("turn", 0) or 0),
                "context": int(sel.get("context", -1)),
                "select_type": int(sel.get("type", -1)),
                "n_options": len(sel.get("option") or []),
                "active_serial": (int(active["serial"])
                                  if active and active.get("serial") is not None else None),
                "active_hp": (int(active.get("hp") or 0) if active else None),
                "obs": _strip_obs(obs),
                "chosen": chosen,
            })
            act = chosen
        else:
            # 相手視点 obs = 相手手札の真値スナップショット（L2 の同期点）
            hand = (cur["players"][p].get("hand") or [])
            opp_sync.append({
                "pos": tl.pos[p],
                "hand": [(int(c["serial"]), int(c["id"])) for c in hand if c],
            })
            act = opp_policy(obs)
        obs = game.step(act)
        steps += 1
        tl.ingest(obs)

    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    game.finish()
    return {
        "meta": {
            "opponent": opponent, "seed": int(seed), "side": int(side),
            "winner": int(winner), "first_player": first,
            "turns": turns, "steps": steps,
            "game_key": game_key(opponent, seed, side),
        },
        "timeline": tl.timeline,
        "decisions": decisions,
        "opp_sync": opp_sync,
    }


# ---------------------------------------------------------------- 並列生成

def build_entries(games_per_opp: int, base_seed: int) -> list[dict]:
    """(相手, シード, 先後) の決定的リスト。paired_eval.build_battery と同じ規約。"""
    out = []
    for oi, opp in enumerate(LEGACY9):
        for i in range(games_per_opp):
            idx = oi * games_per_opp + i
            out.append({"opponent": opp, "seed": base_seed + idx, "side": i % 2})
    return out


def run_shard(entries: list[dict], out_dir: str) -> list[str]:
    """ワーカプロセス本体。教師1体を使い回して entries を順に回し、保存する。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    from ..soft_distill_v3.residual_teacher import load_teacher_instances
    teacher = load_teacher_instances(TEACHER_REL, n=1)[0]

    outp = Path(out_dir) / "games"
    outp.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for e in entries:
        rec = run_one_game(e["opponent"], int(e["seed"]), int(e["side"]), teacher)
        f = outp / f"{rec['meta']['game_key']}.pkl.gz"
        with gzip.open(f, "wb", compresslevel=6) as fh:
            pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)
        saved.append(str(f))
    return saved


def generate_dataset(out_dir: str, games_per_opp: int, base_seed: int,
                     workers: int, shard_size: int = 10,
                     log=print) -> list[str]:
    """メインプロセスから呼ぶ並列生成。既に存在する試合ファイルはスキップ（再開可能）。"""
    from concurrent.futures import ProcessPoolExecutor

    entries = build_entries(games_per_opp, base_seed)
    outp = Path(out_dir) / "games"
    outp.mkdir(parents=True, exist_ok=True)
    todo = [e for e in entries
            if not (outp / f"{game_key(e['opponent'], e['seed'], e['side'])}.pkl.gz").exists()]
    log(f"[rollout] {len(entries)}試合中 {len(todo)} を生成 "
        f"({workers}ワーカ / base_seed={base_seed})")
    shards = [todo[i:i + shard_size] for i in range(0, len(todo), shard_size)]
    t0 = time.time()
    done = 0
    if shards:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in [ex.submit(run_shard, s, out_dir) for s in shards]:
                done += len(fut.result())
                if done % 50 < shard_size:
                    log(f"[rollout] {done}/{len(todo)}  {time.time()-t0:.0f}s")
    files = sorted(str(p) for p in outp.glob("*.pkl.gz"))
    log(f"[rollout] 完了: {len(files)}試合  {time.time()-t0:.0f}s")
    return files
