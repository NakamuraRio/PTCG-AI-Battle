"""教師コーパスから「ボス誤ターゲット」ターンの自手番stepを落とす前処理。

判定ロジックは `scripts/analyze_boss_target_pattern.py` と同一（定数・KO判定関数を
そのままimportして使う）。違いは入力だけ:
  - analyze_boss_target_pattern: その場で対戦を回して観測を見る
  - 本スクリプト: gen_teacher_replays.py が記録した episode JSON を読む
    （記録には教師側の全決定局面の observation と選んだ option index 列が入っている）

「該当ターンの自手番step」を落とす方法は **observation を {} に潰す**。
imitation_from_replays.extract_samples は `prev_obs` に select が無いステップを
無条件に捨てるため、その決定だけが教師サンプルから消える（前後の決定は無傷。
prev_obs は毎ステップ更新されるので連鎖しない）。

疑い定義（実測で「疑いの約半分は無害壁への正当なfarm」と判明しているため、
検出器と同じく脅威条件では絞らない = 検出器の raw な suspect をそのまま使う。
脅威条件で絞る版は --armed-only で選べる）:
  boss_played AND ボスを切った時点の相手バトル場が手持ちワザでKO可能
  （取り切り勝利ターンは除外）

使い方:
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \
      scripts/filter_gen2_blunders.py \
      --in-dir  data/episodes/pokemon-tcg-ai-battle/_gen2_teacher_stage \
      --out-dir data/episodes/pokemon-tcg-ai-battle/_gen2_teacher_filtered \
      --workers 12 --report results/gen2_filter.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))
if str(_HERE / "scripts") not in sys.path:
    sys.path.insert(0, str(_HERE / "scripts"))


def process_files(paths: list[str], out_dir: str, armed_only: bool) -> dict:
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from cg.api import OptionType, SelectContext, all_card_data

    from analyze_boss_target_pattern import (
        BOSS, EX_IMMUNE, GRASS, MYRIAD, PUSH_DOWN, SOLAR_BEAM, SYRUP, g_entries,
    )

    cardinfo = {}
    for c in all_card_data():
        cardinfo[c.cardId] = (
            3 if getattr(c, "megaEx", False) else 2 if getattr(c, "ex", False) else 1,
            getattr(c, "weakness", 0) or 0,
            c.name,
        )
    MAIN = int(SelectContext.MAIN)
    OT_PLAY, OT_ATTACK = int(OptionType.PLAY), int(OptionType.ATTACK)

    def weak2(cid, dmg):
        return dmg * 2 if cardinfo.get(cid, (1, 0, ""))[1] == GRASS else dmg

    M = defaultdict(int)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    for path in paths:
        obj = json.loads(Path(path).read_text())
        steps = obj["steps"]
        won = bool(obj.get("gen_meta", {}).get("winner_is_teacher",
                                               obj.get("rewards", [0, 0])[0] == 1))
        M["games"] += 1

        # --- 自手番の決定を走査して「疑いターン」を特定 ---
        turn_steps: dict[int, list[int]] = defaultdict(list)   # turn -> step index list
        turn_order: list[int] = []
        cur_turn = -1
        t_boss = False
        t_koable = False
        t_active_id = None
        t_active_energies = 0
        suspect_turns: set[int] = set()

        def close_turn(turn: int, game_over_won: bool):
            if not t_boss:
                return
            M["boss_turns"] += 1
            if t_koable and not game_over_won:
                # 要素X と同じ「武装した脅威」定義: ex/メガ **または** エネ2個以上
                armed = (t_active_id is not None
                         and (cardinfo.get(t_active_id, (1, 0, ""))[0] >= 2
                              or t_active_energies >= 2))
                M["suspect_turns"] += 1
                if armed:
                    M["suspect_turns_armed"] += 1
                if (not armed_only) or armed:
                    suspect_turns.add(turn)

        for j, st in enumerate(steps):
            entry = st[0]
            obs = entry.get("observation") or {}
            sel = obs.get("select")
            if not sel:
                continue
            action = steps[j + 1][0].get("action") if j + 1 < len(steps) else None
            if action is None or (isinstance(action, list) and len(action) == 60):
                continue
            cur = obs["current"]
            me = cur["players"][cur["yourIndex"]]
            op = cur["players"][1 - cur["yourIndex"]]
            turn = int(cur["turn"])
            if turn != cur_turn:
                if cur_turn >= 0:
                    close_turn(cur_turn, False)
                cur_turn = turn
                t_boss = False
                t_koable = False
                t_active_id = None
                t_active_energies = 0
                turn_order.append(turn)
                M["my_turns"] += 1
            turn_steps[turn].append(j)
            M["my_decisions"] += 1

            if sel.get("context") != MAIN:
                continue
            opts = sel.get("option") or []
            hand = me.get("hand") or []
            boss_chosen = any(
                i < len(opts) and opts[i].get("type") == OT_PLAY
                and opts[i].get("index") is not None
                and opts[i]["index"] < len(hand) and hand[opts[i]["index"]]
                and hand[opts[i]["index"]].get("id") == BOSS
                for i in action)
            if not (boss_chosen and not t_boss):
                continue
            t_boss = True
            opp_active = next((p for p in (op.get("active") or []) if p), None)
            if opp_active is None:
                continue
            cid = opp_active.get("id", 0)
            hp = opp_active.get("hp", 999)
            t_active_id = cid
            t_active_energies = len(opp_active.get("energies") or [])
            atk_ids = {o.get("attackId") for o in opts
                       if o.get("type") == OT_ATTACK and o.get("attackId")}
            my_mons = [p for p in (me.get("active") or []) if p] + \
                      [p for p in (me.get("bench") or []) if p]
            grass_all = sum(g_entries(p) for p in my_mons)
            koable = False
            if cid not in EX_IMMUNE:
                if SYRUP in atk_ids and weak2(cid, 30 + 30 * grass_all) >= hp:
                    koable = True
                if MYRIAD in atk_ids:
                    mine = next((p for p in (me.get("active") or []) if p), None)
                    d = 30 + 30 * (len((mine or {}).get("energies") or [])
                                   + len(opp_active.get("energies") or []))
                    if weak2(cid, d) >= hp:
                        koable = True
            if SOLAR_BEAM in atk_ids and weak2(cid, 140) >= hp:
                koable = True
            if PUSH_DOWN in atk_ids and weak2(cid, 50) >= hp:
                koable = True
            t_koable = koable

        if cur_turn >= 0:
            close_turn(cur_turn, won)   # 最終ターンだけ取り切り勝利を除外

        # --- 疑いターンの自手番stepを潰す ---
        dropped = 0
        for turn in suspect_turns:
            for j in turn_steps[turn]:
                steps[j][0]["observation"] = {}
                steps[j][0]["blunder_filtered"] = True
                dropped += 1
        M["dropped_decisions"] += dropped
        M["dropped_turns"] += len(suspect_turns)
        if suspect_turns:
            M["games_with_drop"] += 1

        obj["filter_meta"] = {"suspect_turns": sorted(suspect_turns),
                              "dropped_decisions": dropped,
                              "armed_only": armed_only}
        (out_p / Path(path).name).write_text(
            json.dumps(obj, ensure_ascii=False, separators=(",", ":")))

    return dict(M)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--armed-only", action="store_true", default=False,
                    help="武装した脅威(ex/メガ)の放置だけを落とす（既定は検出器と同じ全疑い）")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    files = sorted(str(p) for p in Path(args.in_dir).glob("*.json"))
    print(f"=== filter_gen2_blunders: {len(files)} files ===", flush=True)
    chunks = [files[i:i + args.chunk] for i in range(0, len(files), args.chunk)]

    t0 = time.time()
    total = defaultdict(int)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_files, c, args.out_dir, args.armed_only) for c in chunks]
        for f in futs:
            for k, v in f.result().items():
                total[k] += v
            done += 1
            if done % 10 == 0:
                print(f"  [{done}/{len(chunks)}] {time.time()-t0:.0f}s", flush=True)

    rep = {
        "in_dir": args.in_dir, "out_dir": args.out_dir, "armed_only": args.armed_only,
        "games": total["games"], "my_turns": total["my_turns"],
        "my_decisions": total["my_decisions"],
        "boss_turns": total["boss_turns"], "suspect_turns": total["suspect_turns"],
        "suspect_turns_armed": total["suspect_turns_armed"],
        "suspect_rate_of_boss": total["suspect_turns"] / max(1, total["boss_turns"]),
        "dropped_turns": total["dropped_turns"],
        "dropped_decisions": total["dropped_decisions"],
        "drop_rate_of_decisions": total["dropped_decisions"] / max(1, total["my_decisions"]),
        "games_with_drop": total["games_with_drop"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        print(f"保存: {args.report}")


if __name__ == "__main__":
    main()
