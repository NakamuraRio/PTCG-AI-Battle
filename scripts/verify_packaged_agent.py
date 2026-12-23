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

照合相手は重みで決まる（--expect auto）:
  Δ=0（未学習の土台）  … **教師**と1手ずつ突き合わせる。構造上つねに一致するはず
  Δ≠0（学習済み）      … **同じ重みをローカルで動かした結果**と突き合わせる。
                        学習済みモデルを教師と比べても当然ズレるので無意味。
                        ここで見たいのは「梱包した結果が手元の結果と同じか」であり、
                        それが同じなら本番でも手元と同じ強さが出る。

判定（すべて満たせば PASS）:
  - 照合相手との**行動不一致 0 件**
  - 同梱エージェントの自己申告 STATS で **縮退（教師フォールバック）0 件**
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
BREAK_TORCH = "break-torch" in sys.argv[3:]
CHDIR_AGENT = "chdir-agent" in sys.argv[3:]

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
if CHDIR_AGENT:
    # 本番の agent dir は実際に /kaggle_simulations/agent なので、ルールベースが
    # ハードコードしている候補が当たって deck.csv が見つかる。こちらの一時展開先は
    # そのパスではないため、cwd を合わせて同じ解決性を与える。
    # **厳格ゲートでは使わない**（自己位置解決の弱さを隠してしまうため）。
    os.chdir(AGENT_DIR)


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
        st = (env.get("_NN_STATS") or env.get("_LETHAL_STATS")
              or env.get("STATS") or {})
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

    def __init__(self, agent_dir: Path, break_torch: bool = False,
                 chdir_agent: bool = False) -> None:
        child = agent_dir.parent / "_child_runner.py"     # パッケージ外に置く
        child.write_text(CHILD)
        argv = [sys.executable, "-u", str(child), str(agent_dir), str(_REPO)]
        if break_torch:
            argv.append("break-torch")
        if chdir_agent:
            argv.append("chdir-agent")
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


class _OvView:
    """オーバーライドのフックへ渡す窓（carrier.DecisionView と同じ契約）。"""

    __slots__ = ("obs", "chosen", "context", "index", "turn", "side")

    def __init__(self, obs, chosen, index, side):
        cur = (obs or {}).get("current") or {}
        self.obs = obs
        self.chosen = list(chosen or [])
        self.context = int(((obs or {}).get("select") or {}).get("context", -1))
        self.index = int(index)
        self.turn = int(cur.get("turn", 0) or 0)
        self.side = int(side)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--rulebase-dir", default="rulebase")
    ap.add_argument("--opponents", default="@legacy9")
    ap.add_argument("--pool", default="configs/opponent_pool.yaml")
    ap.add_argument("--games", type=int, default=18)
    ap.add_argument("--expect", choices=["auto", "teacher", "model", "override"],
                    default="auto",
                    help="照合相手。auto は同梱 agent_config.json の delta_is_zero "
                         "から決める（Δ=0→teacher / 学習済み→model）")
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

    # 照合相手の決定。学習済み重みを教師と比べるのは無意味なので自動で切り替える。
    cfg_path = agent_dir / "agent_config.json"
    delta_zero = None
    if cfg_path.exists():
        delta_zero = json.loads(cfg_path.read_text()).get("delta_is_zero")
    kind = None
    meta = Path(str(args.package) + ".meta.json")
    if not meta.exists():
        meta = Path(str(args.package).replace(".tar.gz", ".meta.json"))
    if meta.exists():
        kind = json.loads(meta.read_text()).get("agent_kind")
    expect = args.expect
    if expect == "auto":
        # **v7（確定リーサル・オーバーライド）は教師と意図的に違う手を打つ**ので、
        # 照合相手は教師ではなく「同ロジックのローカル実行」でなければならない。
        if kind == "lethal_override":
            expect = "override"
        elif delta_zero is None:
            raise SystemExit("agent_config.json から判定できません。--expect を明示してください")
        else:
            expect = "teacher" if delta_zero else "model"
    _label = {"teacher": "教師ルールベース",
              "model": "同じ重みのローカル実行",
              "override": "教師＋確定リーサルのローカル実行"}[expect]
    print(f"[verify] agent_kind={kind} Δ=0={delta_zero} → 照合相手 = {_label}")

    deck, teacher = load_scored_rulebase(args.deck, "verify", args.rulebase_dir)
    reference = None
    ov_hook = None
    ov_index = 0
    if expect == "override":
        # リポジトリ側のオラクルで同じ判断を作り、梱包物と1手ずつ突き合わせる。
        from ptcg_rl.board_reading.lethal_override import LethalOverride
        ov_hook = LethalOverride(enabled=True)
    if expect == "model":
        # 同梱の重みを**リポジトリ側のコード**でローカル実行し、それを正解とする。
        import torch  # noqa: F401
        from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                   load_checkpoint)
        _, ref_teacher = load_scored_rulebase(args.deck, "verify_ref",
                                              args.rulebase_dir)
        net, _ = load_checkpoint(str(agent_dir / "models" / "soft_policy.pt"), "cpu")
        reference = SoftDistillPolicy(
            net, device="cpu", history_events=96,
            teacher=ref_teacher if getattr(net.config, "residual_teacher", False)
            else None)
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
            if reference is not None:
                reference.reset()
            if ov_hook is not None:
                from ptcg_rl.board_reading.lethal_override import LethalOverride
                ov_hook = LethalOverride(enabled=True)   # 試合ごとに作り直す
                ov_index = 0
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
                    if reference is not None:
                        want = list(reference(obs))     # 同じ重みのローカル実行
                    else:
                        want = list(teacher.agent(obs))  # 教師（あるべき手）
                        if ov_hook is not None:
                            forced = ov_hook(_OvView(obs, want, ov_index, side))
                            ov_index += 1
                            if forced is not None:
                                want = [int(i) for i in forced]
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
    # キー名は版で違う（v5: teacher/nn_load_fail/nn_call_fail、v6: rule/load_fail/call_fail）
    _rule = int(stats.get("teacher", stats.get("rule", 0)))
    _lf = int(stats.get("nn_load_fail", stats.get("load_fail", 0)))
    _cf = int(stats.get("nn_call_fail", stats.get("call_fail", 0)))
    fallback = _rule + _lf + _cf + int(stats.get("identity_mismatch", 0))
    print(f"\n===== 判定 =====")
    label = "教師" if expect == "teacher" else "ローカル実行"
    print(f"  決定 {n_dec} 件 / {label}との不一致 {n_diff} 件")
    print(f"  NN経路で処理 {stats.get('nn', 0)} 件 / 縮退・不一致の合計 {fallback} 件")
    for d in diffs:
        print(f"    ★ game{d['game']} ctx={d['context']} n={d['n_options']} "
              f"min={d['min']} 同梱={d['packaged']} 教師={d['teacher']}")
    if args.break_torch:
        # torch を殺した状態では NN経路0・教師経路で全決定。照合相手が教師のときのみ
        # 一致0も要求する（学習済みモデルは教師と違って当然なので一致は問わない）。
        if expect == "override":
            # v7 は元から torch を使わない。torch を殺しても**通常どおり**
            # 完走し、ローカル実行と1手も違わないことを要求する（縮退を許さない）。
            ok = (n_diff == 0
                  and int(stats.get("build_fail", 0)) == 0
                  and int(stats.get("call_fail", 0)) == 0
                  and int(stats.get("rejected", 0)) == 0)
        else:
            ok = (int(stats.get("nn", 0)) == 0
                  and _rule == n_dec
                  and (n_diff == 0 or expect == "model"))
        print("  （フォールト注入モード: 教師のみで完走できれば合格。"
              "学習済み重みでは教師との一致は問わない）")
    elif expect == "override":
        # v7（確定リーサル）の合格条件。NN は載っていないので nn 件数は見ない。
        #   - ローカル実行と1手も違わない
        #   - オラクルの組み立て失敗・呼び出し例外・不正手による差し戻しが全て0
        #   - 決定数の申告がこちらの数え方と一致する（層が全決定を通っている証拠）
        _bf = int(stats.get("build_fail", 0))
        _cf2 = int(stats.get("call_fail", 0))
        _rej = int(stats.get("rejected", 0))
        ok = (n_diff == 0 and _bf == 0 and _cf2 == 0 and _rej == 0
              and int(stats.get("decisions", -1)) == n_dec)
        print(f"  オーバーライド: 強制 {stats.get('forced', 0)} 件 / "
              f"組み立て失敗 {_bf} / 呼び出し例外 {_cf2} / 不正手で差し戻し {_rej}")
    else:
        ok = (n_diff == 0 and fallback == 0 and int(stats.get("nn", 0)) == n_dec)
    print(f"\n判定: {'PASS' if ok else 'FAIL'}")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"package": args.package, "expect": expect,
             "delta_is_zero": delta_zero,
             "decisions": n_dec, "mismatch": n_diff,
             "stats": stats, "diffs": diffs, "pass": ok},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"-> {args.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
