#!/usr/bin/env python
"""相手プール用 BC の合格ゲート判定（docs/相手プール多デッキBC要件.md D3）。

用途が「RL の対戦相手」なので判定基準は勝率ではない:

  ゲート1: val 人間一致率（checkpoint の best_val = strict_acc）≥ 0.60
  ゲート2: 自己整合 — 同 checkpoint 同士のミラー戦が正常完走する
           = 例外0 / 打ち切り0 / 引き分け率 ≤10% /
             ミラー戦の1側あたり決定数が教師実測の 0.6〜1.6倍
           （デッキが機能していない BC は「何もできずに時間切れ」か
             「異常に短い試合」になるので、この帯でほぼ弾ける）

参考情報としてルールベース4種の勝率も出す（判定には使わない。4種は
上位帯の遭遇シェア 3.4% しかカバーしていないため）。

  .venv/bin/python scripts/eval_pool_gate.py --deck Dudunsparce \
      --checkpoint decks/Dudunsparce/models/human_bc_v1.pt --games 100
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

SPECS_PATH = Path("data/episodes/pokemon-tcg-ai-battle/pool_deck_specs.json")
ACC_GATE = 0.60
DRAW_GATE = 0.10
DEC_LO, DEC_HI = 0.6, 1.6


def teacher_decisions_per_game(deck: str) -> float | None:
    if not SPECS_PATH.exists():
        return None
    for spec in json.loads(SPECS_PATH.read_text()):
        if spec["deck"] == deck and spec["games"]:
            return spec["est_decisions"] / spec["games"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--vs-rule-based", action="store_true",
                    help="参考としてルールベース4種の勝率も測る（時間がかかる）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ptcg_rl.envs import load_deck, play_game
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    deck = load_deck(f"decks/{args.deck}/deck.csv")
    net, payload = load_checkpoint(args.checkpoint, "cpu")
    best_val = float(payload.get("best_val", float("nan")))

    a = SoftDistillPolicy(net, "cpu", args.history_events)
    b = SoftDistillPolicy(net, "cpu", args.history_events)

    wins = [0, 0]
    draws = 0
    errors: list[str] = []
    turns: list[int] = []
    per_side_decisions: list[int] = []
    for gi in range(args.games):
        a.reset()
        b.reset()
        try:
            r = play_game(a, b, deck, deck1=deck)
        except Exception as e:  # noqa: BLE001 - 何が出ても不合格材料として記録する
            errors.append(f"game{gi}: {type(e).__name__}: {e}")
            continue
        if r.winner < 0:
            draws += 1
        else:
            wins[r.winner] += 1
        turns.append(r.turns)
        n0 = sum(1 for d in r.decisions if d.player == 0)
        n1 = sum(1 for d in r.decisions if d.player == 1)
        per_side_decisions.extend((n0, n1))
        if (gi + 1) % 20 == 0:
            print(
                f"[gate] mirror {gi + 1}/{args.games} "
                f"draw={draws} err={len(errors)}",
                flush=True,
            )

    played = args.games - len(errors)
    mirror_dec = statistics.mean(per_side_decisions) if per_side_decisions else 0.0
    teacher_dec = teacher_decisions_per_game(args.deck)
    ratio = (mirror_dec / teacher_dec) if teacher_dec else None

    gate1 = best_val >= ACC_GATE
    draw_rate = draws / played if played else 1.0
    gate2 = (
        not errors
        and played == args.games
        and draw_rate <= DRAW_GATE
        and (ratio is None or DEC_LO <= ratio <= DEC_HI)
    )

    report = {
        "deck": args.deck,
        "checkpoint": args.checkpoint,
        "gate1_val_strict_acc": {
            "value": best_val, "threshold": ACC_GATE, "pass": gate1,
        },
        "gate2_self_consistency": {
            "games": args.games,
            "played": played,
            "errors": errors[:5],
            "n_errors": len(errors),
            "draw_rate": round(draw_rate, 3),
            "draw_threshold": DRAW_GATE,
            "mirror_decisions_per_side": round(mirror_dec, 1),
            "teacher_decisions_per_game": (
                round(teacher_dec, 1) if teacher_dec else None
            ),
            "ratio": round(ratio, 2) if ratio else None,
            "ratio_band": [DEC_LO, DEC_HI],
            "avg_turns": round(statistics.mean(turns), 1) if turns else 0.0,
            "side_balance": wins,
            "pass": gate2,
        },
        "verdict": "PASS" if (gate1 and gate2) else "FAIL",
    }

    if args.vs_rule_based:
        from ptcg_rl.eval.rule_based_opponents import load_all_opponents
        ref = {}
        for name, (odeck, opol) in load_all_opponents().items():
            w = l = d = 0
            for gi in range(args.games):
                a.reset()
                reset = getattr(opol, "reset", None)
                if callable(reset):
                    reset()
                if gi % 2 == 0:
                    r = play_game(a, opol, deck, deck1=odeck)
                    me = 0
                else:
                    r = play_game(opol, a, odeck, deck1=deck)
                    me = 1
                if r.winner < 0:
                    d += 1
                elif r.winner == me:
                    w += 1
                else:
                    l += 1
            ref[name] = {"wins": w, "losses": l, "draws": d,
                         "win_rate": round(w / args.games, 3)}
            print(f"[gate] vs {name}: {ref[name]}", flush=True)
        report["reference_vs_rule_based"] = ref
        report["reference_mean_win_rate"] = round(
            statistics.mean(v["win_rate"] for v in ref.values()), 3
        )

    out = Path(args.out) if args.out else Path(
        f"results/pool_gate_{args.deck.lower()}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"[gate] {report['verdict']} -> {out}")


if __name__ == "__main__":
    main()
