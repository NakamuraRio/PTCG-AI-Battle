"""フェーズ5b T19: 「救えた試合」の代表5件を cf_ 方式のリプレイ対で出す。

`run_lethal_override_gate.py` が残した `win_examples`（教師は落としたが
オーバーライド版は勝った試合）から、相手と介入種別が散るように5件を選び、
**同一シードで OFF/ON の2本**を再生して公式 cabt ビジュアライザHTMLにする。

作りは `make_counterfactual_replays.py` と同じ二重化:
  1. 検証済み経路（C5 の `run_carrier`）で勝敗・ターン数を取る
  2. 鏡像ドライバで `visualize()` を拾い、**1 と結果が一致することを assert** する
鏡像側は `run_carrier` と同一契約でなければ意味が無いので、
DecisionView と同じフィールドを持つ替え玉を組んで hook に渡す。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

RESULTS = _HERE / "results/board_reading"
OUT = _HERE / "decks/HydrapplePathA/replays"
SRC = RESULTS / (os.environ.get("OVERRIDE_OUT", "lethal_override_main.json"))
N_PICK = 5


class _View:
    """`carrier.DecisionView` のうち hook が触るフィールドだけの替え玉。"""

    __slots__ = ("obs", "chosen", "context", "index", "turn", "side")

    def __init__(self, obs, chosen, index, side):
        self.obs = obs
        self.chosen = list(chosen)
        self.context = int((obs.get("select") or {}).get("context", -1))
        self.index = int(index)
        self.turn = int((obs.get("current") or {}).get("turn", 0) or 0)
        self.side = int(side)


def mirror_run(opponent: str, seed: int, side: int, teacher, hook):
    """`run_carrier` と同一契約の鏡像ドライバ（visualize を拾うためだけに存在）。"""
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3

    tracker = V3.HistoryTracker(max_events=96)
    deck = C.teacher_deck()
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(C.POOL_YAML))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()
    C._seed_agent_rng(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None
    n_dec = steps = n_forced = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        if game.acting_player == side:
            tracker.observe(obs)
            chosen = [int(i) for i in teacher.agent(obs)]
            act = chosen
            if hook is not None:
                forced = hook(_View(obs, chosen, n_dec, side))
                if forced is not None:
                    act = [int(i) for i in forced]
                    if act != chosen:
                        n_forced += 1
            n_dec += 1
        else:
            act = opp_policy(obs)
        obs = game.step(act)
        steps += 1
    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    vis = json.loads(game.visualize())
    game.finish()
    return {"winner": winner, "turns": turns, "steps": steps,
            "forced": n_forced, "visualize": vis}


def pick(examples: list[dict], n: int) -> list[dict]:
    """相手と介入種別が散るように選ぶ（同じ相手ばかりの5件にしない）。"""
    out: list[dict] = []
    seen_opp: set[str] = set()
    seen_kind: set[str] = set()
    for e in examples:
        key = tuple(e.get("kinds") or [])
        if e["opponent"] in seen_opp and key and set(key) <= seen_kind:
            continue
        out.append(e)
        seen_opp.add(e["opponent"])
        seen_kind |= set(key)
        if len(out) >= n:
            return out
    for e in examples:                     # 足りなければ順に埋める
        if e not in out:
            out.append(e)
        if len(out) >= n:
            break
    return out[:n]


def main() -> None:
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.board_reading.lethal_override import LethalOverride
    from ptcg_rl.eval.cabt_replay import build_replay_html
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    from make_oracle_cabt_replay import (VIS, _EnvShim, build_payload,
                                         load_reference_spec)

    data = json.loads(SRC.read_text())
    examples = data.get("win_examples") or []
    if not examples:
        print(f"救えた試合が0件（{SRC.name}）。リプレイは生成しない。")
        (RESULTS / "saved_game_replays.json").write_text(
            json.dumps({"n_saved": 0, "rows": []}, ensure_ascii=False, indent=1))
        return

    ref = load_reference_spec()
    vis_html = VIS.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, e in enumerate(pick(examples, N_PICK), start=1):
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        key = f"{opp}_{seed}_{side}"
        row = {"n": n, "game": key, "opponent": opp, "seed": seed, "side": side,
               "kinds": e.get("kinds"), "interventions": e.get("interventions")}
        for tag, enabled in (("off", False), ("on", True)):
            t_a = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            h_a = LethalOverride(enabled=enabled)
            res = C.run_carrier(opp, seed, side, t_a, hook=h_a, trace=False)
            t_b = load_teacher_instances(C.TEACHER_REL, n=1)[0]
            h_b = LethalOverride(enabled=enabled)
            mir = mirror_run(opp, seed, side, t_b, h_b)
            assert (res.winner, res.turns, res.steps) == \
                   (mir["winner"], mir["turns"], mir["steps"]), \
                f"{key}/{tag}: carrier と鏡像で結果が違う {res} vs {mir}"

            rewards = [0, 0] if mir["winner"] < 0 else \
                [1 if p == mir["winner"] else -1 for p in (0, 1)]
            payload = build_payload(mir["visualize"], rewards, ref,
                                    f"cf_saved{n}_{tag}_{key}")
            names = [None, None]
            names[side] = ("PathA教師" if not enabled
                           else "PathA教師＋確定リーサル")
            names[1 - side] = f"相手: {opp}"
            html = build_replay_html(
                _EnvShim(payload), vis_html,
                title=(f"救えた試合{n} / {key}（自席=player{side}・"
                       f"{'教師のまま' if not enabled else 'オーバーライドON'}）"),
                agent_names=names)
            out = OUT / f"cf_saved{n}_{tag}_{key}.html"
            out.write_text(html, encoding="utf-8")
            row[tag] = {"winner": mir["winner"], "turns": mir["turns"],
                        "result": "勝ち" if mir["winner"] == side else "負け",
                        "forced": res.forced,
                        "html": str(out.relative_to(_HERE))}
        assert row["off"]["result"] == "負け" and row["on"]["result"] == "勝ち", \
            f"{key}: 救えた試合として記録されているのに再現しない {row}"
        rows.append(row)
        print(f"[救{n}] {key}: 教師={row['off']['result']}({row['off']['turns']}T) "
              f"→ +リーサル={row['on']['result']}({row['on']['turns']}T) "
              f"介入{row['on']['forced']}回 {row['kinds']}", flush=True)

    (RESULTS / "saved_game_replays.json").write_text(
        json.dumps({"n_saved": len(examples), "rows": rows},
                   ensure_ascii=False, indent=1))
    print(f"\n救えた試合 全{len(examples)}件から代表{len(rows)}件を出力")
    print(f"保存: {OUT}/cf_saved*.html")


if __name__ == "__main__":
    main()
