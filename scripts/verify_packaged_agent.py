#!/usr/bin/env python
"""提出物の**同梱コードだけ**を本番と同じ条件で走らせ、教師と1手ずつ突き合わせる。

なぜ必要か（2026-08-09 の事故）:
  v3 残差提出は本番で189決定すべてが安全ラッパの list(range(minCount)) だった
  （＝サーチで何も持ってこない・手札の先頭から捨てる）。にもかかわらず
  `validate_submission.py` は PASS していた。理由は2つ:

    1. venv に editable install の .pth があり `<repo>/src` が常に sys.path に居る。
       kaggle_environments はエージェントのディレクトリを **append** するので、
       `import ptcg_rl` はリポジトリ側を掴む＝**同梱コードが一度も実行されない**
    2. 安全ラッパが例外を握り潰すため、落ちても「弱いエージェント」にしか見えない

  そこでこのスクリプトは**別プロセス**を立て、その中で
    - sys.path から `<repo>` 由来のパスを全部除去する
    - エージェントのディレクトリだけを append する（本番と同じ順序）
    - main.py を exec(compile(...), {}) で読む（__file__ 未定義も本番同様）
  という条件を作り、そこへ親プロセスから観測をJSONで送って行動を受け取る。

判定（すべて満たせば PASS）:
  - 教師（ルールベース）との**行動不一致 0 件**
  - 同梱エージェントの自己申告 STATS で **フォールバック発火 0 件**
  - 例外・タイムアウト 0 件

使い方:
  .venv/bin/python scripts/verify_packaged_agent.py \\
      --package submissions/.../v4_xxx.tar.gz \\
      --deck HydrapplePathA --rulebase-dir rulebase \\
      --opponents @legacy9 --games 18
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# 子プロセス側。ここには**リポジトリのコードを一切持ち込まない**。
CHILD = r'''
import json, os, sys, traceback

AGENT_DIR = os.path.abspath(sys.argv[1])
REPO = os.path.abspath(sys.argv[2])
BREAK_TORCH = len(sys.argv) > 3 and sys.argv[3] == "break-torch"

if BREAK_TORCH:
    # フォールト注入: torch を import できなくする。本番で実際に起きた事象
    # （load_checkpoint が全決定で失敗）と同じ状況を作り、**それでも教師の手を
    # 打てるか**を検査する。ここが通らない提出物は出してはいけない。
    class _Blocker:
        def find_module(self, name, path=None):
            return self if name == "torch" or name.startswith("torch.") else None
        def find_spec(self, name, path=None, target=None):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("fault injection: torch is unavailable")
            return None
        def load_module(self, name):
            raise ImportError("fault injection: torch is unavailable")
    sys.meta_path.insert(0, _Blocker())

# 1) リポジトリ**のソース**を sys.path から排除する（editable .pth 対策）。
#    ただし .venv/site-packages はリポジトリ配下にあっても残す。本番にも
#    torch/numpy は在るので、それまで消すと「torchが無い環境」を検査してしまい、
#    同梱コードの欠陥ではなく検査の設定ミスで FAIL する。
def _is_repo_source(p):
    ap = os.path.abspath(p)
    if not ap.startswith(REPO):
        return False
    return ("site-packages" not in ap) and ("dist-packages" not in ap)

sys.path = [p for p in sys.path if p and not _is_repo_source(p)]
# 2) 本番と同じく **append**（insert(0) ではない）。
sys.path.append(AGENT_DIR)


env = {}
try:
    with open(os.path.join(AGENT_DIR, "main.py")) as f:
        raw = f.read()
    exec(compile(raw, os.path.join(AGENT_DIR, "main.py"), "exec"), env)   # __file__ 無し
    fns = [v for v in env.values() if callable(v)]
    agent = fns[-1]        # kaggle_environments の get_last_callable と同じ規約
except BaseException:
    sys.stdout.write(json.dumps({"fatal": traceback.format_exc()}) + "\n")
    sys.stdout.flush()
    sys.exit(1)

sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if msg.get("cmd") == "stats":
        st = env.get("STATS", {})
        sys.stdout.write(json.dumps({"stats": st}) + "\n")
        sys.stdout.flush()
        continue
    if msg.get("cmd") == "quit":
        break
    try:
        out = agent(msg["obs"])
        sys.stdout.write(json.dumps({"action": list(out)}) + "\n")
    except BaseException:
        sys.stdout.write(json.dumps({"error": traceback.format_exc()}) + "\n")
    sys.stdout.flush()
'''


class PackagedAgent:
    """別プロセスで動く同梱エージェントへのクライアント。"""

    def __init__(self, agent_dir: Path, break_torch: bool = False) -> None:
        child = agent_dir.parent / "_child_runner.py"     # パッケージ外に置く
        child.write_text(CHILD)
        argv = [sys.executable, "-u", str(child), str(agent_dir), str(_REPO)]
        if break_torch:
            argv.append("break-torch")
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, cwd=str(agent_dir.parent),
            env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
                 "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        first = json.loads(self.proc.stdout.readline())
        if "fatal" in first:
            raise RuntimeError("同梱 main.py の読み込みに失敗:\n" + first["fatal"])

    def act(self, obs: dict) -> list[int]:
        self.proc.stdin.write(json.dumps({"obs": obs}) + "\n")
        self.proc.stdin.flush()
        res = json.loads(self.proc.stdout.readline())
        if "error" in res:
            raise RuntimeError("同梱エージェントが例外:\n" + res["error"])
        return res["action"]

    def stats(self) -> dict:
        self.proc.stdin.write(json.dumps({"cmd": "stats"}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline()).get("stats", {})

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:      # noqa: BLE001
            self.proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--rulebase-dir", default="rulebase")
    ap.add_argument("--opponents", default="@legacy9")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--games", type=int, default=18)
    ap.add_argument("--break-torch", action="store_true",
                    help="フォールト注入: torch を import 不能にして、それでも"
                         "教師の手を打てるか（縮退の梯子が効くか）を検査する")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.soft_distill_v3.data import (_resolve_opponent_names,
                                              load_scored_rulebase)
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    work = Path(tempfile.mkdtemp(prefix="pkgcheck_"))
    agent_dir = work / "agent"
    agent_dir.mkdir()
    with tarfile.open(args.package) as tf:
        tf.extractall(agent_dir)
    print(f"[verify] 展開: {agent_dir}")
    print(f"[verify] 子プロセスの sys.path から {_REPO} 由来を全排除して起動する")

    deck, teacher = load_scored_rulebase(args.deck, "verify", args.rulebase_dir)
    names = _resolve_opponent_names(
        [x.strip() for x in args.opponents.split(",") if x.strip()], args.pool)
    table = {n: load_any_opponent(n, pool_path=args.pool) for n in names}

    client = PackagedAgent(agent_dir, break_torch=args.break_torch)
    n_dec = n_diff = 0
    diffs: list[dict] = []
    try:
        for game_id in range(args.games):
            name = names[game_id % len(names)]
            opp_deck, opp = table[name]
            if hasattr(opp, "reset"):
                opp.reset()
            side = game_id % 2
            g = PTCGGame(deck if side == 0 else opp_deck,
                         opp_deck if side == 0 else deck)
            obs = g.reset()
            steps = 0
            while not g.is_terminal() and steps < 20000:
                sel = obs.get("select")
                if sel is None:
                    obs = g.step([])
                    steps += 1
                    continue
                if g.acting_player == side:
                    got = client.act(obs)          # 同梱エージェント（本番条件）
                    want = list(teacher.agent(obs))  # 教師（あるべき手）
                    n_dec += 1
                    if sorted(got) != sorted(want):
                        n_diff += 1
                        if len(diffs) < 10:
                            diffs.append({"game": game_id, "opponent": name,
                                          "context": int(sel["context"]),
                                          "n_options": len(sel["option"]),
                                          "min": int(sel["minCount"]),
                                          "max": int(sel["maxCount"]),
                                          "packaged": got, "teacher": want})
                    obs = g.step(got)
                else:
                    obs = g.step(opp(obs))
                steps += 1
            g.finish()
            if (game_id + 1) % 3 == 0:
                print(f"[verify] {game_id + 1}/{args.games} 試合 "
                      f"決定{n_dec} 不一致{n_diff}")
        stats = client.stats()
    finally:
        client.close()

    print("\n===== 同梱エージェントの自己申告 =====")
    for k, v in stats.items():
        print(f"  {k:<20} {v}")
    fallback = (int(stats.get("teacher", 0)) + int(stats.get("nn_load_fail", 0))
                + int(stats.get("nn_call_fail", 0))
                + int(stats.get("identity_mismatch", 0)))
    print(f"\n===== 判定 =====")
    print(f"  決定 {n_dec} 件 / 教師との不一致 {n_diff} 件")
    print(f"  NN経路で処理 {stats.get('nn', 0)} 件 / 縮退・不一致の合計 {fallback} 件")
    for d in diffs:
        print(f"    ★ game{d['game']} ctx={d['context']} n={d['n_options']} "
              f"min={d['min']} 同梱={d['packaged']} 教師={d['teacher']}")
    if args.break_torch:
        # torch を殺した状態では NN経路0・教師経路で全決定、かつ教師と完全一致が合格。
        ok = (n_diff == 0 and int(stats.get("nn", 0)) == 0
              and int(stats.get("teacher", 0)) == n_dec)
        print("  （フォールト注入モード: 教師のみで完走し一致0なら合格）")
    else:
        ok = (n_diff == 0 and fallback == 0 and int(stats.get("nn", 0)) == n_dec)
    print(f"\n判定: {'PASS' if ok else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"package": args.package, "decisions": n_dec, "mismatch": n_diff,
             "stats": stats, "diffs": diffs, "pass": ok},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {args.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
