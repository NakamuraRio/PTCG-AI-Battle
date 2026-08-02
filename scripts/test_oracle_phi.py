#!/usr/bin/env python
"""oracle_phi.py の単体テスト＋ΔΦ分布の実測（係数較正の入力）。

使い方:
    .venv/bin/python scripts/test_oracle_phi.py [--games 30]

1) 合成状態での式の一致テスト（コスト充足・Φ_side・厳密打点式）
2) rb_hydrappleミラー実対戦でΦ軌跡を採取し、不変量（範囲・勝敗との整合）を検査
3) per-step ΔΦ 分布を実測し、推奨係数を出力（docs/オラクル報酬PPO要件.md OR6:
   mean|r_φ|≈0.02/step 帯・P95クリップ制約の小さい方）
"""
import argparse
import importlib.util
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from ptcg_rl.envs.sdk_adapter import load_sdk  # noqa: E402

api, game = load_sdk()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import oracle_phi  # noqa: E402


def test_unit():
    cs = oracle_phi._cost_satisfied
    assert cs([1, 1, 0, 0], [1, 1]) is False, "エネ不足で充足になった"
    assert cs([1, 1, 0, 0], [1, 1, 1, 1]) is True, "草4でウッドハンマー可のはず"
    assert cs([0, 0], [1, 1]) is True, "無無は草2で充足のはず"
    assert cs([1], [7]) is False, "タイプ不一致で充足になった"
    assert cs([], []) is True

    def pk(cid, hp, energies):
        return {"id": cid, "hp": hp, "maxHp": hp, "energies": energies, "energyCards": []}

    def state(p0_active, p0_bench, p1_active, p0_prize=6, p1_prize=6):
        return {
            "turn": 5,
            "players": [
                {"active": [p0_active], "bench": p0_bench, "prize": [None] * p0_prize,
                 "deckCount": 30, "handCount": 5, "discard": []},
                {"active": [p1_active], "bench": [], "prize": [None] * p1_prize,
                 "deckCount": 30, "handCount": 5, "discard": []},
            ],
        }

    # みつあめストーム: 自場草6エントリ → 30+180=210
    s = state(pk(150, 330, [1, 1]), [pk(710, 160, [1, 1]), pk(96, 210, [1, 1])], pk(150, 330, []))
    assert oracle_phi._best_damage(s, 0) == 210, oracle_phi._best_damage(s, 0)
    # まんようしぐれ: 自3+相手2=5エントリ → 30+150=180（みつあめは自分が96なので不適用）
    s2 = state(pk(96, 210, [1, 1, 1]), [], pk(150, 330, [1, 1]))
    assert oracle_phi._best_damage(s2, 0) == 180, oracle_phi._best_damage(s2, 0)
    # ウッドハンマー: 草4 → 220
    s3 = state(pk(920, 140, [1, 1, 1, 1]), [], pk(150, 330, []))
    assert oracle_phi._best_damage(s3, 0) == 220, oracle_phi._best_damage(s3, 0)
    # Do the Wave: ベンチ2 → 40
    s4 = state(pk(93, 80, [1]), [pk(917, 70, []), pk(917, 70, [])], pk(150, 330, []))
    assert oracle_phi._best_damage(s4, 0) == 40, oracle_phi._best_damage(s4, 0)
    # Φ_side: サイド4-6（自分2枚取得済み）→ +2/6
    s5 = state(pk(150, 330, []), [], pk(150, 330, []), p0_prize=4, p1_prize=6)
    assert abs(oracle_phi.phi_side(s5, 0) - 2 / 6) < 1e-9
    assert abs(oracle_phi.phi_side(s5, 1) + 2 / 6) < 1e-9
    # Φ_lethal: 対称初期盤面では0
    s6 = state(pk(150, 330, [1, 1]), [], pk(150, 330, [1, 1]))
    assert abs(oracle_phi.phi_lethal(s6, 0) + oracle_phi.phi_lethal(s6, 1)) < 1e-9
    print("unit: OK")


def load_agent(tag):
    spec = importlib.util.spec_from_file_location(
        tag, "decks/Hydrapple/rulebase/rule_agent_hydrapple.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_games(n_games):
    deck = [int(x) for x in open("decks/Hydrapple/rulebase/deck.csv").read().split() if x.strip()][:60]
    traj_stats = {"side": [], "lethal": []}  # per-step ΔΦ（player0視点・player0決定点間）
    phis_all = []
    sign_ok = 0
    decided = 0
    for g in range(n_games):
        agents = (load_agent(f"p0_{g}"), load_agent(f"p1_{g}"))
        obs, sd = game.battle_start(deck, deck)
        assert sd.battlePtr
        prev = {"side": None, "lethal": None}
        last = {"side": 0.0, "lethal": 0.0}
        step = 0
        while step < 20000:
            cur = obs.get("current")
            sel = obs.get("select")
            if cur is None or cur.get("result", -1) != -1:
                break
            me = cur["yourIndex"]
            if me == 0 and cur.get("turn", 0) >= 1:
                for kind, fn in oracle_phi.PHI_FUNCS.items():
                    v = fn(cur, 0)
                    assert -1.0 <= v <= 1.0, f"Φ_{kind}={v} が範囲外"
                    phis_all.append(v)
                    if prev[kind] is not None:
                        traj_stats[kind].append(v - prev[kind])
                    prev[kind] = v
                    last[kind] = v
            obs = game.battle_select([] if sel is None else agents[me].agent(obs))
            step += 1
        cur = obs.get("current") or {}
        result = cur.get("result", -1)
        game.battle_finish()
        if result in (0, 1):
            decided += 1
            p0_won = (result == 0) if cur.get("yourIndex") == 0 else (result == 1)
            # 勝者視点の最終Φ_sideは非負のはず（最終サイドレースで劣位のまま勝つのは稀）
            if (last["side"] >= 0) == p0_won or last["side"] == 0:
                sign_ok += 1
    return traj_stats, phis_all, sign_ok, decided


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=30)
    args = ap.parse_args()

    test_unit()
    traj, phis, sign_ok, decided = run_games(args.games)
    print(f"games={args.games} decided={decided} sign_consistency(side)={sign_ok}/{decided}")
    print(f"Φ range: [{min(phis):.3f}, {max(phis):.3f}]  n={len(phis)}")
    for kind in ("side", "lethal"):
        d = traj[kind]
        nz = [abs(x) for x in d if x != 0.0]
        mean_abs = statistics.mean(abs(x) for x in d) if d else 0.0
        p95 = sorted(abs(x) for x in d)[int(len(d) * 0.95)] if d else 0.0
        mx = max((abs(x) for x in d), default=0.0)
        # OR6: c×mean|ΔΦ|≈0.02 かつ c×P95≤0.2 の小さい方
        c_mean = 0.02 / mean_abs if mean_abs > 0 else 0.0
        c_p95 = 0.2 / p95 if p95 > 0 else float("inf")
        c = round(min(c_mean, c_p95), 2)
        print(f"ΔΦ_{kind}: steps={len(d)} nonzero={len(nz)} mean|ΔΦ|={mean_abs:.4f} "
              f"P95={p95:.4f} max={mx:.4f}  → 推奨係数 c={c} "
              f"(c×mean={c * mean_abs:.4f}/step, c×P95={c * p95:.3f})")


if __name__ == "__main__":
    main()
