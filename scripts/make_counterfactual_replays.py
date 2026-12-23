"""反実仮想リプレイ: 「その決定だけオラクルの手を強制し、以降は教師で続行」した試合。

親指令（2026-08-10）。対象は見逃し4場面（missed1〜4）＋ボス対象選択1場面（boss_lethal）。

強制機構は **C5 の `layer3/carrier.py` の hook を import 再利用**する（読み取りのみ・
G1-D で検証済みの経路）。`run_carrier` は `game.finish()` 後に返るため visualize を
取れないので、**同じ決定論契約・同じ hook で走る鏡像ドライバ**を用意して visualize を
拾い、`run_carrier` の結果（winner/turns/steps）と**一致すること**を assert する
（＝鏡像が本物と同じ試合であることの保証）。

出力: decks/HydrapplePathA/replays/cf_<観点>_<game_key>.html（公式cabtビジュアライザ形式）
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

DATA = str(_HERE / "results/board_reading/battery_dataset")
DOC = _HERE / "results/board_reading/replay_oracle"
OUT = _HERE / "decks/HydrapplePathA/replays"
RESULTS = _HERE / "results/board_reading"
VIEWPOINTS = ("missed1", "missed2", "missed3", "missed4", "boss_lethal")
OPT_ATTACK = 13


def find_force_target(rec) -> dict | None:
    """単独決定の強制で確定リーサルになる (決定index, 選択肢index) を探す。

    採る基準は**候補レベル**（f4 = damage_now でKO＋サイド取り切り / f5b = ボス対象）。
    閉包基準（手札の草を貼ってから撃つ）の確定リーサルは、**その決定だけを強制しても
    実現できない**（先にエネ装着の決定が要る）。該当した場合は None を返し、
    呼び出し側が「機構」として分類する。
    """
    from ptcg_rl.board_reading import oracle_features as OF
    for k, dec in enumerate(rec["decisions"]):
        f = OF.candidate_oracle_features(dec["obs"])
        chosen = set(dec.get("chosen") or [])
        for i in range(len(f)):
            if f[i, 3] and i not in chosen:
                return {"decision": k, "option": i, "kind": "f4_attack",
                        "turn": dec["turn"], "context": dec["context"]}
            if f[i, 5] and i not in chosen:
                return {"decision": k, "option": i, "kind": "f5b_boss_target",
                        "turn": dec["turn"], "context": dec["context"]}
    return None


def closure_only_misses(rec) -> list[dict]:
    """閉包基準のみで確定リーサルだった（＝単独強制では届かない）決定の一覧。"""
    from ptcg_rl.board_reading import lethal_oracle as LO
    out = []
    for k, dec in enumerate(rec["decisions"]):
        if dec["context"] != 0:
            continue
        r = LO.lethal(dec["obs"])
        if not r["certain_lethal"]:
            continue
        opts = (dec["obs"].get("select") or {}).get("option") or []
        attacked = any(int((opts[i] or {}).get("type", -1)) == OPT_ATTACK
                       for i in (dec.get("chosen") or []) if i < len(opts))
        if not attacked:
            br = r.get("best_route") or {}
            out.append({"decision": k, "turn": dec["turn"],
                        "damage_now": br.get("damage_now"),
                        "damage_closure": br.get("damage_closure"),
                        "target_hp": br.get("target_hp")})
    return out


def mirror_run(opponent: str, seed: int, side: int, teacher, hook):
    """`run_carrier` と同一契約の鏡像ドライバ。visualize を拾うためだけに存在する。"""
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
            forced = hook(n_dec)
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


def main() -> None:
    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.eval.cabt_replay import build_replay_html
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    from make_oracle_cabt_replay import (VIS, _EnvShim, build_payload,
                                         load_reference_spec)

    files = {f.name[:-len(".pkl.gz")]: f for f in battery.game_files(DATA)}
    keys = {}
    for md in sorted(DOC.glob("*.md")):
        for vp in VIEWPOINTS:
            if md.stem.startswith(vp + "_"):
                keys[vp] = md.stem[len(vp) + 1:]
    ref = load_reference_spec()
    vis_html = VIS.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for vp in VIEWPOINTS:
        key = keys.get(vp)
        if key is None:
            continue
        rec = battery.load_game(files[key])
        m = rec["meta"]
        opponent, seed, side = key.rsplit("_", 2)
        seed, side = int(seed), int(side)
        tgt = find_force_target(rec)
        row = {"viewpoint": vp, "game": key, "opponent": opponent,
               "side": side, "seed": seed,
               "baseline_winner": m["winner"], "baseline_turns": m["turns"],
               "baseline_result": "勝ち" if m["winner"] == side else "負け",
               "target": tgt,
               "closure_only_misses": closure_only_misses(rec)}
        if tgt is None:
            row["status"] = "単独強制不能（閉包リーサルのみ）"
            rows.append(row)
            print(f"[skip] {vp}: 単独強制で成立する手が無い（閉包のみ）", flush=True)
            continue

        def hook_idx(i, _t=tgt):
            return [_t["option"]] if i == _t["decision"] else None

        # 1) 検証済み経路（C5 carrier）で結果を取る
        teacher_a = load_teacher_instances(C.TEACHER_REL, n=1)[0]
        res = C.run_carrier(opponent, seed, side, teacher_a,
                            hook=lambda v: hook_idx(v.index), trace=False)
        # 2) 鏡像ドライバで visualize を取る（結果一致を assert）
        teacher_b = load_teacher_instances(C.TEACHER_REL, n=1)[0]
        mir = mirror_run(opponent, seed, side, teacher_b, hook_idx)
        assert (res.winner, res.turns, res.steps) == \
               (mir["winner"], mir["turns"], mir["steps"]), \
            f"{vp}: carrier と鏡像で結果が違う {res} vs {mir}"

        rewards = [0, 0] if mir["winner"] < 0 else \
            [1 if p == mir["winner"] else -1 for p in (0, 1)]
        payload = build_payload(mir["visualize"], rewards, ref, f"cf_{key}")
        names = [None, None]
        names[side] = "PathA教師（1手だけオラクル強制）"
        names[1 - side] = f"相手: {opponent}"
        html = build_replay_html(
            _EnvShim(payload), vis_html,
            title=f"反実仮想 {vp} / {key}（自席=player{side}・"
                  f"決定#{tgt['decision']} を強制）", agent_names=names)
        out = OUT / f"cf_{vp}_{key}.html"
        out.write_text(html, encoding="utf-8")

        row.update({
            "forced_applied": res.forced,
            "cf_winner": mir["winner"], "cf_turns": mir["turns"],
            "cf_result": "勝ち" if mir["winner"] == side else "負け",
            "won_on_forced_turn": bool(mir["winner"] == side
                                       and mir["turns"] <= tgt["turn"] + 1),
            "html": str(out.relative_to(_HERE)),
            "status": "ok",
        })
        rows.append(row)
        print(f"[{vp}] 決定#{tgt['decision']}(T{tgt['turn']}, {tgt['kind']}) 強制 → "
              f"{row['cf_result']}（{mir['turns']}T） / 元は {row['baseline_result']}"
              f"（{m['turns']}T）", flush=True)

    (RESULTS / "counterfactual_replays.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    print(f"\n保存: {RESULTS / 'counterfactual_replays.json'}")


if __name__ == "__main__":
    main()
