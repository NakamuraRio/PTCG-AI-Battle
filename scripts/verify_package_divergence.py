"""T22-5: **パッケージ実体** vs 教師 の分岐が全件リーサル介入であることを検査する。

T18 で `LethalOverride` に対して行った検査を、**梱包した main.py が本番条件で
動いた結果**に対して繰り返す。verify_packaged_agent が「梱包物 ≡ ローカル実行」を
見るのに対し、こちらは「梱包物 vs 素の教師」の差が確定リーサルの介入だけで
説明できることを見る（＝v6 からの挙動差が意図した1点に限られている証拠）。

同一シードで2本回す:
  teacher … 教師ルールベースだけ（v6 相当の挙動）
  package … 展開した main.py を**リポジトリ由来の sys.path を外した子プロセス**で実行

検査:
  (1) 分岐した試合の全件で、最初に分岐した決定が確定リーサルの介入であること
  (2) 反転負け 0 件
"""
from __future__ import annotations

import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading"
PKG = _HERE / "submissions/v7_lethal-override.tar.gz"


def main() -> None:
    from verify_packaged_agent import PackagedAgent, _OvView
    from ptcg_rl.board_reading.layer3 import carrier as C
    from ptcg_rl.board_reading.lethal_override import LethalOverride
    from ptcg_rl.board_reading.rollout import LEGACY9
    from ptcg_rl.envs import sdk_adapter
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances
    _, game_mod = sdk_adapter.load_sdk()

    per = int(sys.argv[1]) if len(sys.argv) > 1 else 50      # 9体 × 50 = 450ペア
    base_seed = 20260813
    tmp = tempfile.mkdtemp(prefix="pkgdiv_")
    agent_dir = Path(tmp) / "agent"
    agent_dir.mkdir(parents=True)
    with tarfile.open(PKG) as tf:
        tf.extractall(agent_dir)
    client = PackagedAgent(agent_dir)

    deck = C.teacher_deck()
    table = {n: load_any_opponent(n, pool_path=str(C.POOL_YAML)) for n in LEGACY9}
    agg = {"games": 0, "branched": 0, "bad_branch": 0, "flipped_win": 0,
           "flipped_loss": 0, "teacher_wins": 0, "package_wins": 0,
           "forced_total": 0, "bad_examples": []}
    t0 = time.time()
    try:
        for oi, opp in enumerate(LEGACY9):
            for i in range(per):
                seed = base_seed + oi * per + i
                side = i % 2
                opp_deck, opp_policy = table[opp]
                runs = {}
                for tag in ("teacher", "package"):
                    if hasattr(opp_policy, "reset"):
                        opp_policy.reset()
                    teacher = load_teacher_instances(C.TEACHER_REL, n=1)[0]
                    hook = LethalOverride(enabled=True)
                    C._seed_agent_rng(seed)
                    game_mod.NEXT_SEED = seed
                    g = PTCGGame(deck if side == 0 else opp_deck,
                                 opp_deck if side == 0 else deck)
                    obs = g.reset()
                    game_mod.NEXT_SEED = None
                    played, forced_at, n_dec, steps = [], set(), 0, 0
                    while not g.is_terminal() and steps < 20000:
                        if obs.get("select") is None:
                            obs = g.step([])
                            steps += 1
                            continue
                        if g.acting_player == side:
                            if tag == "teacher":
                                act = [int(x) for x in teacher.agent(obs)]
                            else:
                                act = [int(x) for x in client.act(obs)]
                                # 参照側のフックにも同じ obs を通し、この決定が
                                # 「確定リーサルの介入だったか」を記録しておく
                                base = [int(x) for x in teacher.agent(obs)]
                                if hook(_OvView(obs, base, n_dec, side)) is not None:
                                    forced_at.add(n_dec)
                            played.append((n_dec, tuple(sorted(act))))
                            n_dec += 1
                            obs = g.step(act)
                        else:
                            obs = g.step(opp_policy(obs))
                        steps += 1
                    runs[tag] = {"winner": g.winner(), "played": played,
                                 "forced_at": forced_at}
                    g.finish()

                agg["games"] += 1
                a, b = runs["teacher"], runs["package"]
                agg["teacher_wins"] += int(a["winner"] == side)
                agg["package_wins"] += int(b["winner"] == side)
                agg["forced_total"] += len(b["forced_at"])
                d = -1
                for (i1, x), (i2, y) in zip(a["played"], b["played"]):
                    if x != y:
                        d = i1
                        break
                if d == -1 and len(a["played"]) != len(b["played"]):
                    d = min(len(a["played"]), len(b["played"]))
                if d != -1:
                    agg["branched"] += 1
                    if d not in b["forced_at"]:
                        agg["bad_branch"] += 1
                        if len(agg["bad_examples"]) < 20:
                            agg["bad_examples"].append(
                                {"opponent": opp, "seed": seed, "side": side,
                                 "first_diff": d,
                                 "forced": sorted(b["forced_at"])[:10]})
                if a["winner"] == side and b["winner"] != side:
                    agg["flipped_loss"] += 1
                elif b["winner"] == side and a["winner"] != side:
                    agg["flipped_win"] += 1
            print(f"[pkgdiv] {opp} まで {agg['games']}試合 "
                  f"分岐{agg['branched']} 不正{agg['bad_branch']}", flush=True)
    finally:
        client.close()

    agg["elapsed_sec"] = round(time.time() - t0, 1)
    agg["package"] = str(PKG.relative_to(_HERE))
    (OUT / "package_divergence.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))
    n = max(1, agg["games"])
    print(f"\n=== パッケージ実体 vs 教師（{agg['games']}ペア）===")
    print(f"  分岐した試合: {agg['branched']}")
    print(f"  **介入以外での分岐**: {agg['bad_branch']}  （0であるべき）")
    print(f"  教師 {agg['teacher_wins']}/{agg['games']} = "
          f"{agg['teacher_wins']/n:.4f}")
    print(f"  v7   {agg['package_wins']}/{agg['games']} = "
          f"{agg['package_wins']/n:.4f}")
    print(f"  救えた {agg['flipped_win']} / **落とした {agg['flipped_loss']}**")
    print(f"  強制の総数 {agg['forced_total']}   {agg['elapsed_sec']}s")
    print(f"保存: {OUT / 'package_divergence.json'}")


if __name__ == "__main__":
    main()
