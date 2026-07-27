#!/usr/bin/env python3
"""提出tar.gzの本番相当ローカル検証（アップロード前の最後の関門）。

Kaggle側の Validation Episode で落ちると提出枠を1つ無駄にするため、
**提出物そのもの（tar.gzを展開したファイル）** を使って以下を確認する:

  1. 形式     : tar.gz / main.py がトップレベル / deck.csv 60行 / サイズ ≤197.7 MiB
  2. 可搬性   : リポジトリ外の一時ディレクトリへ展開し、**別のcwdから** import して動くか
                （絶対パス依存・リポジトリ相対パス依存を炙り出す）
  3. ミラー戦 : 自分 vs 自分（Kaggleの Validation Episode と同型）。
                ルールベースはモジュールグローバルを持つため**2インスタンス独立ロード**する。
  4. 実戦     : 公式サンプル相手4種と対戦し、クラッシュ0・合法手のみを確認
  5. 時間予算 : 1試合あたりのエージェント総消費時間と最大1手時間を計測し
                本番の 600秒/試合バンクに対する余裕を出す（本番CPUは 1.6 vCPU）
  6. 資源     : ピークRSS（本番 8GB 制限）

使い方:
  .venv/bin/python scripts/validate_submission.py \\
      --package submissions/v1_rulebase-v2.tar.gz --games 3
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import resource
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

OPPONENTS = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow"]
SIZE_LIMIT_MIB = 197.7
TIME_BANK_S = 600.0          # 1試合1エージェントあたりの持ち時間
KAGGLE_VCPU = 1.6            # 本番CPU（ローカルとの換算注意書き用）


class TimedAgent:
    """agent呼び出しの所要時間と合法性を記録するラッパ。"""

    def __init__(self, fn, name: str):
        self.fn, self.name = fn, name
        self.calls = 0
        self.total_s = 0.0
        self.max_s = 0.0
        self.illegal: list[str] = []
        self.errors: list[str] = []

    def reset_game(self) -> None:
        self.calls, self.total_s, self.max_s = 0, 0.0, 0.0

    def as_fn(self):
        """kaggle_environments は引数の個数でシグネチャを判定するため、
        引数1個の**素の関数**を渡す（callableオブジェクトだと (obs, config) を渡される）。"""
        def fn(obs):
            return self.call(obs)
        return fn

    def call(self, obs: dict) -> list:
        t0 = time.perf_counter()
        try:
            out = self.fn(obs)
        except Exception:
            self.errors.append(traceback.format_exc(limit=3))
            raise
        dt = time.perf_counter() - t0
        self.calls += 1
        self.total_s += dt
        self.max_s = max(self.max_s, dt)

        sel = obs.get("select")
        if sel is not None:  # 合法性チェック（本番では不正手＝Error判定）
            n = len(sel.get("option", []))
            lo, hi = int(sel.get("minCount", 1)), int(sel.get("maxCount", 1))
            if not isinstance(out, list):
                self.illegal.append(f"list以外: {type(out)}")
            elif len(set(out)) != len(out):
                self.illegal.append(f"重複: {out}")
            elif any((not isinstance(i, int)) or i < 0 or i >= n for i in out):
                self.illegal.append(f"範囲外: {out} (n={n})")
            elif not (lo <= len(out) <= hi):
                self.illegal.append(f"個数違反: len={len(out)} not in [{lo},{hi}]")
        return out


def load_agent_from(path: Path, instance: str):
    """展開済みディレクトリの main.py を独立モジュールとしてロードする。

    ルールベースは pre_turn_log 等のモジュールグローバルを持つので、
    ミラー戦では instance を変えて**別モジュールとして2回**ロードする必要がある。
    """
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()  # `import cg` 解決（本番では実行環境が提供する）
    spec = importlib.util.spec_from_file_location(f"_sub_{instance}", path / "main.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not hasattr(mod, "agent"):
        raise AttributeError("main.py に agent() がありません")
    return mod.agent


STANDALONE_PROBE = r'''
# 本番(/kaggle_simulations/agent/)を模した「リポジトリを一切見ない」検証。
# kaggle_environments はファイル指定エージェントのディレクトリを sys.path 先頭に挿すので、
# ここでも agent_dir だけを sys.path に置く。使うのは展開した同梱ファイルのみ:
#   同梱 cg/ を import → main.py を exec → 同梱 cg のエンジンでミラー戦を完走
# これが本番の Validation Episode と同じ経路。
import json, os, sys, time
agent_dir, n_games = sys.argv[1], int(sys.argv[2])
out = {"ok": False}
try:
    # ---- kaggle_environments/agent.py の build_agent → get_last_callable を忠実に再現 ----
    # importlib で読むと __file__ が定義されてしまい、本番との差で不具合を見逃す。
    # 本番は「ソースを文字列で読む → compile → 空dictへexec → 最後のcallableを採用」。
    t0 = time.perf_counter()
    main_path = os.path.join(agent_dir, "main.py")
    raw = open(main_path).read()
    code = compile(raw, main_path, "exec")
    env = {}
    sys.path.append(os.path.dirname(main_path))   # 本番も append（insert(0)ではない）
    exec(code, env)
    sys.path.pop()                                 # 本番同様、exec後に外す
    out["import_s"] = round(time.perf_counter() - t0, 2)

    callables = [v for v in env.values() if callable(v)]
    if not callables:
        raise RuntimeError("callable が1つも定義されていません")
    picked = callables[-1]                         # 本番が採用するのはこれ
    out["picked_callable"] = getattr(picked, "__name__", str(picked))
    if out["picked_callable"] != "agent":
        raise RuntimeError(
            f"本番が採用するのは最後のcallable = {out['picked_callable']}。"
            f" agent() を main.py の最後に定義してください")
    if getattr(picked, "__code__", None) and picked.__code__.co_argcount not in (1, 2):
        raise RuntimeError(f"agent() の引数が {picked.__code__.co_argcount} 個")
    import cg.api as _api
    import cg.game as _game
    out["cg_file"] = _api.__file__

    deck = [int(x) for x in open(agent_dir + "/deck.csv").read().split() if x.strip()][:60]
    out["deck_len"] = len(deck)

    games, max_dec_s = [], 0.0
    for g in range(n_games):
        obs, sd = _game.battle_start(deck, deck)
        if not _game.Battle.battle_ptr:
            raise RuntimeError(f"battle_start失敗 errorPlayer={sd.errorPlayer} "
                               f"errorType={sd.errorType}")
        decisions, agent_s = 0, 0.0
        try:
            while True:
                cur = obs.get("current")
                if cur is None or int(cur.get("result", -1)) != -1:
                    break
                td = time.perf_counter()
                choice = picked(obs)             # 両側とも提出エージェント＝ミラー
                dt = time.perf_counter() - td
                agent_s += dt
                max_dec_s = max(max_dec_s, dt)
                decisions += 1
                sel = obs.get("select") or {}
                n = len(sel.get("option", []))
                lo, hi = int(sel.get("minCount", 1)), int(sel.get("maxCount", 1))
                if (not isinstance(choice, list) or len(set(choice)) != len(choice)
                        or any(not isinstance(i, int) or i < 0 or i >= n for i in choice)
                        or not (lo <= len(choice) <= hi)):
                    raise ValueError(f"不正手 {choice} (n={n}, [{lo},{hi}])")
                obs = _game.battle_select(choice)
            res = int((obs.get("current") or {}).get("result", -1))
        finally:
            _game.battle_finish()
        games.append({"result": res, "decisions": decisions,
                      "agent_total_s": round(agent_s, 3)})
    out["games"] = games
    out["max_decision_s"] = round(max_dec_s, 4)
    out["ok"] = True
except Exception as e:
    import traceback
    out["error"] = f"{type(e).__name__}: {e}"
    out["traceback"] = traceback.format_exc()[-1500:]
print(json.dumps(out))
'''


def standalone_check(agent_dir: Path, n_games: int = 2) -> dict:
    """リポジトリを見ない別プロセスで import → ミラー戦完走まで確認する。

    2026-07-27 の `Validation Episode failed`（cg/未同梱によるImportError）は、
    リポジトリのSDKに寄りかかった検証では原理的に検出できなかった。
    ここを提出前の最初の関門にすることが再発防止になる。
    """
    import subprocess
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
    r = subprocess.run([sys.executable, "-c", STANDALONE_PROBE,
                        str(agent_dir), str(n_games)],
                       capture_output=True, text=True, cwd=str(agent_dir),
                       env=env, timeout=900)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": "プローブ出力を解釈できません",
                "stdout": r.stdout[-800:], "stderr": r.stderr[-800:]}


def check_format(pkg: Path) -> dict:
    r: dict = {"package": str(pkg), "errors": [], "warnings": []}
    size_mib = pkg.stat().st_size / 1048576
    r["size_mib"] = round(size_mib, 3)
    if size_mib > SIZE_LIMIT_MIB:
        r["errors"].append(f"サイズ超過 {size_mib:.1f} > {SIZE_LIMIT_MIB} MiB")
    if not pkg.name.endswith(".tar.gz"):
        r["errors"].append(f"拡張子が .tar.gz ではない: {pkg.name}")
    try:
        with tarfile.open(pkg) as tf:
            names = [m.name for m in tf.getmembers() if m.isfile()]
    except Exception as e:
        r["errors"].append(f"tar.gzとして開けない: {e}")
        return r
    r["members"] = names
    if "main.py" not in names:
        r["errors"].append("main.py がトップレベルにない")
    if "deck.csv" not in names:
        r["errors"].append("deck.csv がない")
    if not any(n == "cg/api.py" or n.endswith("/cg/api.py") for n in names):
        r["errors"].append("cg/ が同梱されていない（本番はcgを提供しない→ImportErrorでValidation Episode failed）")
    if not any(n.endswith("cg/libcg.so") for n in names):
        r["errors"].append("cg/libcg.so がない（本番はLinux）")
    if any(n.startswith("/") or ".." in n.split("/") for n in names):
        r["errors"].append("絶対パス/親参照を含むメンバがある")
    if any("__pycache__" in n or n.endswith(".pyc") for n in names):
        r["warnings"].append("__pycache__/.pyc が同梱されている")

    # main.py の静的検査（本番のexecロードで壊れる書き方を弾く）
    with tarfile.open(pkg) as tf:
        src = tf.extractfile("main.py").read().decode()  # type: ignore[union-attr]
    import ast
    bad = sorted({n.lineno for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.Name) and n.id == "__file__"})
    if bad:
        r["errors"].append(
            f"main.py が __file__ を直接参照している（行 {bad}）。本番は "
            "exec(compile(raw), {}) で読むため __file__ は未定義 → NameError で "
            "Validation Episode failed")
    if "/kaggle_simulations/agent" not in src:
        r["warnings"].append(
            "/kaggle_simulations/agent/ フォールバックが無い（cwdが展開先でない場合に落ちる）")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--games", type=int, default=3, help="相手ごとの試合数")
    ap.add_argument("--mirror-games", type=int, default=2)
    ap.add_argument("--standalone-games", type=int, default=3,
                    help="同梱ファイルのみで走らせるミラー戦数（本番Validation Episode相当）")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    pkg = (REPO / args.package).resolve() if not Path(args.package).is_absolute() \
        else Path(args.package)
    report = check_format(pkg)
    print(f"[1/6] 形式チェック: {pkg.name} {report['size_mib']} MiB")
    for e in report["errors"]:
        print(f"      [ERROR] {e}")
    for w in report["warnings"]:
        print(f"      [WARN ] {w}")
    if report["errors"]:
        sys.exit(1)
    print(f"      メンバ: {', '.join(report['members'])}")

    # --- リポジトリ外へ展開（本番の /kaggle_simulations/agent/ を模す） ---
    tmp = tempfile.mkdtemp(prefix="kaggle_sim_agent_")
    agent_dir = Path(tmp) / "agent"
    agent_dir.mkdir()
    with tarfile.open(pkg) as tf:
        tf.extractall(agent_dir)
    deck_lines = [x for x in (agent_dir / "deck.csv").read_text().split() if x.strip()]
    report["deck_cards"] = len(deck_lines)
    print(f"[2/6] 展開: {agent_dir}（deck.csv {len(deck_lines)}枚）")
    if len(deck_lines) != 60:
        print("      [ERROR] deck.csv が60枚でない")
        sys.exit(1)

    # --- 本番相当の単独実行（リポジトリを一切見ない別プロセス・同梱cgのみ） ---
    print(f"[3/6] 単独実行チェック（同梱ファイルのみでミラー戦 ×{args.standalone_games}）")
    probe = standalone_check(agent_dir, args.standalone_games)
    report["standalone"] = probe
    if not probe.get("ok"):
        print("      [ERROR] リポジトリ非依存の実行に失敗＝本番と同じ落ち方をする")
        print("      " + str(probe.get("error")))
        if probe.get("traceback"):
            print(probe["traceback"])
        report["verdict"] = "FAIL"
        if args.out_json:
            out = Path(args.out_json)
            (out if out.is_absolute() else REPO / out).write_text(
                json.dumps(report, ensure_ascii=False, indent=2))
        sys.exit(1)
    print(f"      同梱cg = {probe['cg_file']}")
    for i, g in enumerate(probe["games"]):
        print(f"      ミラー#{i+1} result={g['result']} 決定{g['decisions']} "
              f"消費{g['agent_total_s']}s")
    print(f"      import {probe['import_s']}s / 最大1手 {probe['max_decision_s']*1000:.1f} ms")

    # 以降はリポジトリのSDKを使った対局検証（別cwdでのパス依存も見る）
    os.chdir(tmp)
    t0 = time.perf_counter()
    a0 = load_agent_from(agent_dir, "a")
    import_s = time.perf_counter() - t0
    report["import_s"] = round(import_s, 2)
    print(f"      リポジトリ外・別cwdから import 成功（{import_s:.2f}s）")

    from ptcg_rl.eval.cabt_replay import run_cabt
    sys.path.insert(0, str(REPO / "scripts"))
    from replay_turn_search import load_opponent_agent

    wrapped = TimedAgent(a0, "submission")
    games: list[dict] = []

    def play(opp_name: str, opp_agent, tag: str, side: int = 0) -> dict:
        """side=0: 提出エージェントが先手 / side=1: 後手。本番は両側を引くので交互に取る。"""
        wrapped.reset_game()
        t = time.perf_counter()
        me = wrapped.as_fn()
        env = run_cabt(me, opp_agent) if side == 0 else run_cabt(opp_agent, me)
        wall = time.perf_counter() - t
        rw = env.steps[-1][side].get("reward")
        g = {"opponent": tag, "side": side,
             "reward": rw, "won": bool(rw is not None and rw > 0),
             "decisions": wrapped.calls,
             "agent_total_s": round(wrapped.total_s, 2),
             "agent_max_decision_s": round(wrapped.max_s, 4),
             "wall_s": round(wall, 1)}
        games.append(g)
        print(f"      {tag:16s} {'先手' if side == 0 else '後手'} "
              f"reward={str(rw):>4} 決定{g['decisions']:4d} "
              f"消費{g['agent_total_s']:6.2f}s 最大{g['agent_max_decision_s']:.3f}s")
        return g

    # --- ミラー戦（Validation Episode 同型・独立2インスタンス） ---
    print(f"[4/6] ミラー戦 ×{args.mirror_games}（本番Validation Episodeと同型）")
    a1 = load_agent_from(agent_dir, "b")
    for i in range(args.mirror_games):
        play("mirror", a1, "mirror", side=i % 2)

    # --- 公式サンプル相手（先後を交互に取る） ---
    print(f"[5/6] 公式サンプル相手 ×{args.games}試合")
    for name in OPPONENTS:
        opp = load_opponent_agent(name)
        for i in range(args.games):
            play(name, opp, name, side=i % 2)

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    worst_total = max(g["agent_total_s"] for g in games)
    worst_dec = max(g["agent_max_decision_s"] for g in games)
    crashes = len(wrapped.errors)
    illegal = len(wrapped.illegal)
    wins = sum(1 for g in games if g["won"] and g["opponent"] != "mirror")
    played = sum(1 for g in games if g["opponent"] != "mirror")

    report.update({
        "games": games, "peak_rss_mib": round(peak_mib, 1),
        "worst_agent_total_s": worst_total,
        "worst_decision_s": worst_dec,
        "crashes": crashes, "illegal_moves": illegal,
        "wins": wins, "played": played,
        "time_bank_s": TIME_BANK_S,
        "bank_headroom_x": round(TIME_BANK_S / max(worst_total, 1e-9), 1),
    })

    print(f"[6/6] 集計")
    print(f"      クラッシュ {crashes} / 不正手 {illegal}")
    print(f"      最悪の1試合消費 {worst_total:.2f}s（バンク600s → 余裕 "
          f"{report['bank_headroom_x']}倍）")
    print(f"      最悪の1手 {worst_dec*1000:.1f} ms")
    print(f"      ピークRSS {peak_mib:.0f} MiB（本番8GB）")
    print(f"      サンプル相手 {wins}/{played} 勝")
    print("      ※ローカルは本番(1.6 vCPU)より高速なため、消費時間は保守側に見積もること")

    ok = crashes == 0 and illegal == 0 and worst_total < TIME_BANK_S * 0.5
    report["verdict"] = "PASS" if ok else "FAIL"
    print(f"\n判定: {report['verdict']}")
    if wrapped.errors:
        print(wrapped.errors[0])
    if wrapped.illegal:
        print("不正手例:", wrapped.illegal[:3])

    if args.out_json:
        out = Path(args.out_json)
        if not out.is_absolute():
            out = REPO / out
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"レポート -> {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
