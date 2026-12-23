#!/usr/bin/env python3
"""Kaggle提出パッケージビルダー（tar.gz）。

コンペ規約（Overview「How to Submit」）:
  - **tar.gz** を提出。展開先は /kaggle_simulations/agent/
  - `main.py` を**トップレベル**に置き、`agent(obs_dict) -> list[int]` を定義する
  - `deck.csv`（60行のカードID）を同梱する
  - サイズ上限 **197.7 MiB**
  - **`cg/` を同梱する**。公式サンプルノートブックの提出セルが正解:
        tar.add("main.py", arcname="main.py")
        tar.add(glob.glob('/kaggle/input/**/cg-lib/cg', recursive=True)[0], arcname="cg")
        tar.add(glob.glob('/kaggle/input/**/deck.csv', recursive=True)[0], arcname="deck.csv")
    実行環境は `cg` を提供しないため、同梱しないと `from cg.api import ...` が
    ImportError になり **Validation Episode failed** で提出が落ちる（2026-07-27 実測）。
    kaggle_environments はファイル指定エージェントの**ディレクトリを sys.path 先頭に挿す**ので、
    /kaggle_simulations/agent/cg が解決される。

2種類のエージェントに対応する:

  --agent rulebase … ルールベース教師をそのまま提出（torch非依存・数十KB）
      .venv/bin/python scripts/build_submission.py --deck Dragapult \\
          --agent rulebase --rulebase-dir decks/Dragapult/rulebase_v2 \\
          --version v1 --name rulebase-v2 --from-head

  --agent policy   … 学習済みポリシー（PointerActorCritic 推論・torch依存）
      .venv/bin/python scripts/build_submission.py --deck Dragapult \\
          --agent policy --model decks/Dragapult/models/userdeck_ppo5m/soft_ppo_latest.pt \\
          --version v2 --name ppo5m

生成物: submissions/<tag>.tar.gz と submissions/<tag>.meta.json（来歴・sha256・中身一覧）。
**提出そのものは行わない**（要件 Q2: Kaggleアップロードはユーザー承認・ユーザー操作）。
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIZE_LIMIT_BYTES = int(197.7 * 1024 * 1024)

# 同梱する cg SDK。既定はコンペ配布の最新版を置いた packaging 専用ミラー。
# 学習/評価が使う data/raw/sample_submission/cg とは意図的に分離している
# （学習側SDKを差し替えると実行中の全実験のエンジンが変わるため）。
DEFAULT_CG_DIR = REPO / "data" / "raw" / "kaggle_cg" / "cg"
FALLBACK_CG_DIR = REPO / "data" / "raw" / "sample_submission" / "cg"


def uses_bare_dunder_file(src: str) -> list[int]:
    """`__file__` を**名前として**参照している行番号を返す。

    本番は exec(compile(raw, path, "exec"), {}) で読むため __file__ は未定義。
    `globals().get("__file__")` は文字列リテラルなので安全＝ここでは検出されない。
    """
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        sys.exit(f"[ERROR] main.py が構文エラーです: {e}")
    return sorted({n.lineno for n in ast.walk(tree)
                   if isinstance(n, ast.Name) and n.id == "__file__"})


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _stage_cg(work: Path, cg_dir: Path | None) -> dict:
    """`cg/` をパッケージ直下へ配置する（__pycache__/.pyc は除外）。"""
    src = cg_dir or (DEFAULT_CG_DIR if DEFAULT_CG_DIR.exists() else FALLBACK_CG_DIR)
    if not (src / "api.py").exists():
        sys.exit(f"[ERROR] cg SDK が見つかりません: {src}\n"
                 f"        kaggle competitions download -c pokemon-tcg-ai-battle "
                 f"-f sample_submission/sample_submission/cg/... で取得してください。")
    dst = work / "cg"
    dst.mkdir(parents=True, exist_ok=True)
    names = []
    for item in sorted(src.iterdir()):
        if item.name == "__pycache__" or item.suffix == ".pyc" or item.is_dir():
            continue
        shutil.copy2(item, dst / item.name)
        names.append(item.name)
    if "libcg.so" not in names:
        sys.exit(f"[ERROR] {src} に libcg.so がありません（本番はLinux）。")
    return {"cg_dir": str(src.relative_to(REPO)), "cg_files": names,
            "cg_libcg_so_sha256": _sha256(dst / "libcg.so")[:16]}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True).stdout


def _is_dirty(rel: str) -> bool:
    return bool(_git("status", "--porcelain", "--", rel).strip())


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# エージェント種別ごとの中身作り
# --------------------------------------------------------------------------
def _stage_rulebase(work: Path, rulebase_dir: Path, from_head: bool,
                    allow_dirty: bool) -> dict:
    """ルールベース教師を main.py + deck.csv として配置する。

    rule_agent_*.py は `agent(obs_dict) -> list[int]` を定義し
    `__file__` 相対で deck.csv を読むため、main.py へ改名するだけで提出契約を満たす。
    """
    cands = sorted(rulebase_dir.glob("rule_agent_*.py"))
    if not cands:
        sys.exit(f"[ERROR] {rulebase_dir}/rule_agent_*.py が見つかりません。")
    src = cands[0]
    deck_csv = rulebase_dir / "deck.csv"
    if not deck_csv.exists():
        sys.exit(f"[ERROR] {deck_csv} が見つかりません。")

    rel = str(src.relative_to(REPO))
    dirty = _is_dirty(rel)
    if from_head:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                             capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(f"[ERROR] git HEAD から取得できません: {rel}")
        (work / "main.py").write_text(out.stdout)
        source = f"git HEAD:{rel}"
    else:
        if dirty and not allow_dirty:
            sys.exit(f"[ERROR] {rel} に未コミットの変更があります。\n"
                     f"        提出物の来歴を確定させるため --from-head か "
                     f"--allow-dirty を明示してください。")
        _copy(src, work / "main.py")
        source = f"worktree:{rel}" + ("（dirty）" if dirty else "")

    _copy(deck_csv, work / "deck.csv")
    return {"agent_kind": "rulebase", "agent_source": source,
            "rulebase_dir": str(rulebase_dir.relative_to(REPO)),
            "worktree_dirty": dirty}


def _stage_policy(work: Path, deck: str, model: Path | None) -> dict:
    """学習済みポリシー（torch推論）を配置する。"""
    deck_root = REPO / "decks" / deck
    deck_csv = deck_root / "deck.csv"
    model_path = model if model else deck_root / "models" / "policy_latest.pt"
    missing = [p for p in (deck_csv, model_path) if not p.exists()]
    if missing:
        sys.exit("[ERROR] 見つかりません: " + ", ".join(str(p) for p in missing))

    _copy(REPO / "submission" / "main.py", work / "main.py")
    _copy(deck_csv, work / "deck.csv")
    _copy(model_path, work / "models" / "policy_latest.pt")

    src = REPO / "src" / "ptcg_rl"
    for rel in ("__init__.py", "features.py",
                "envs/__init__.py", "envs/sdk_adapter.py",
                "agents/__init__.py", "agents/pointer_policy.py"):
        _copy(src / rel, work / "ptcg_rl" / rel)

    return {"agent_kind": "policy",
            "model": str(model_path.relative_to(REPO)),
            "model_sha256": _sha256(model_path)[:16]}


SOFT_MAIN_TEMPLATE = '''"""Kaggle提出用エージェント: Soft Distillation v3 (SoftDistillV3) 推論。

契約:
  - obs.select が None のとき: デッキ（60枚のカードID list）を返す
  - それ以外: 選択肢インデックスの list（minCount以上 maxCount以下・重複なし）

方策は貪欲（count head で枚数k、候補logitの上位k個）。試合内の公開ログ履歴を
HistoryTracker が保持するため、**同一プロセスで複数試合を跨ぐ場合は turn の
巻き戻りで自動リセット**される（HistoryTracker.observe の実装）。
"""
from __future__ import annotations

import os
import sys

def _find_agent_dir():
    """同梱物が実際に置かれているディレクトリを突き止める。

    **本番は `exec(compile(raw, path, "exec"), {})` で読むため `__file__` が
    未定義**になる。`globals().get("__file__", ".")` のような既定値を
    `os.path.dirname()` に通すと *cwdの親* を指してしまい、model/deck の
    パスが全部外れる（2026-08-08 の提出で実際に踏んだ。安全ラッパが例外を
    握り潰すため、外からは「弱いエージェント」にしか見えなかった）。
    そこで**実在確認をしながら候補を順に試す**。
    """
    marker = os.path.join("models", "soft_policy.pt")
    cands = []
    _f = globals().get("__file__")
    if _f:
        cands.append(os.path.dirname(os.path.abspath(_f)))
    cands.append("/kaggle_simulations/agent")
    cands.append(os.getcwd())
    cands.extend(p for p in sys.path if p)
    for d in cands:
        try:
            if os.path.exists(os.path.join(d, marker)):
                return os.path.abspath(d)
        except OSError:
            continue
    return os.getcwd()


_AGENT_DIR = _find_agent_dir()
os.environ.setdefault("PTCG_SDK_DIR", _AGENT_DIR)
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

import torch  # noqa: E402

torch.set_num_threads(1)

from ptcg_rl.soft_distill_v3.model import (  # noqa: E402
    SoftDistillPolicy, load_checkpoint,
)

_MODEL_PATH = os.path.join(_AGENT_DIR, "models", "soft_policy.pt")
_DECK_PATH = os.path.join(_AGENT_DIR, "deck.csv")
_policy = None


def _read_deck():
    with open(_DECK_PATH) as f:
        return [int(x.strip()) for x in f if x.strip()][:60]


def _get_policy():
    global _policy
    if _policy is None:
        net, _ = load_checkpoint(_MODEL_PATH, "cpu")
        _policy = SoftDistillPolicy(net, device="cpu", history_events=96)
    return _policy


def agent(obs_dict):
    if obs_dict.get("select") is None:
        return _read_deck()
    return _get_policy()(obs_dict)
'''


RESIDUAL_PREAMBLE = '''# --- 同梱物の位置を先に確定させるプリアンブル（builderが付与） -------------
# 本番は exec(compile(raw, path, "exec"), {}) で読むため `__file__` が未定義になる。
# 直下のルールベースは deck.csv を「__file__の隣 → cwd → /kaggle_simulations/agent」
# の順で探すので、__file__ が無く cwd も違う環境では最後の候補頼みになる。
# ここで **deck.csv が実在するディレクトリを先に見つけて __file__ を定義**しておくと、
# その不確実性が消える（見つからなければ何もしないので、従来と完全に同じ挙動）。
import os as _pre_os
import sys as _pre_sys

if "__file__" not in globals():
    for _pre_d in (["/kaggle_simulations/agent", _pre_os.getcwd()]
                   + [p for p in _pre_sys.path if p]):
        try:
            if _pre_os.path.exists(_pre_os.path.join(_pre_d, "deck.csv")):
                globals()["__file__"] = _pre_os.path.join(
                    _pre_os.path.abspath(_pre_d), "main.py")
                break
        except OSError:
            continue

'''


RESIDUAL_NN_LAYER = '''

# ==========================================================================
# 残差NN層（scripts/build_submission.py が **ルールベース本体の後ろ** へ連結）
#
# 設計の要点（2026-08-09 に2回失敗して確定した教訓）:
#   v3/v5 は「新しい main.py が別ファイルのルールベースを importlib で読む」形だった。
#   その読み込みが本番でだけ失敗し、**torch非依存の教師まで道連れ**になって
#   全決定が安全ラッパの list(range(minCount)) に落ちた（v3=189/189, v5=772/772）。
#   ローカルでは同条件で再現できず、原因を静的に特定できなかった。
#
#   そこで**推測をやめ、失敗クラスごと消す**。この main.py は
#   レート733の実績がある v2 のルールベース本体を**そのまま冒頭に置いた**もので、
#   NNはその後ろに乗るだけ。importlib も os.chdir も別ファイルも使わない
#   ＝ v2 に無かった操作が1つも増えない。
#   NN層が何をしようと、上の `agent`（＝v2と同一コード）は既に定義済みで動く。
# ==========================================================================
_ptcg_rule_agent = agent          # ← 直上のルールベース（安全ラッパ込み）
del agent

import os as _os
import sys as _sys

_NN_STATS = {"decisions": 0, "nn": 0, "rule": 0, "load_fail": 0,
             "call_fail": 0, "identity_mismatch": 0, "divergence": 0,
             "error": ""}
_nn_policy = None
_nn_dead = False
_last_rule_out = None       # プロキシ経由で得た直近のルールベースの答え


def _nn_dir():
    """同梱物の場所。models/soft_policy.pt の実在で確認する。"""
    marker = _os.path.join("models", "soft_policy.pt")
    cands = []
    _f = globals().get("__file__")
    if _f:
        cands.append(_os.path.dirname(_os.path.abspath(_f)))
    cands.append("/kaggle_simulations/agent")
    cands.append(_os.getcwd())
    cands.extend(p for p in _sys.path if p)
    for d in cands:
        try:
            if _os.path.exists(_os.path.join(d, marker)):
                return _os.path.abspath(d)
        except OSError:
            continue
    return None


def _nn_config(agent_dir):
    try:
        import json as _json
        with open(_os.path.join(agent_dir, "agent_config.json")) as f:
            return _json.load(f)
    except Exception:      # noqa: BLE001
        return {}


def _nn_get():
    """NN方策。1度でも失敗したら以後は永久にNone（ルールベースで戦う）。"""
    global _nn_policy, _nn_dead
    if _nn_dead:
        return None
    if _nn_policy is None:
        try:
            d = _nn_dir()
            if d is None:
                raise RuntimeError("agent dir not found")
            if d not in _sys.path:
                _sys.path.insert(0, d)
            _os.environ.setdefault("PTCG_SDK_DIR", d)
            import torch
            torch.set_num_threads(1)
            from ptcg_rl.soft_distill_v3.model import (SoftDistillPolicy,
                                                       load_checkpoint)
            net, _ = load_checkpoint(_os.path.join(d, "models", "soft_policy.pt"),
                                     "cpu")
            cfg = _nn_config(d)
            globals()["_NN_IDENTITY_CHECK"] = bool(cfg.get("identity_check", True))
            globals()["_NN_MAX_DIV"] = float(cfg.get("max_divergence", 0.9))
            globals()["_NN_WARMUP"] = int(cfg.get("divergence_warmup", 100))
            # 教師は**このモジュール自身**（別ファイルではない）。
            # `_sys.modules[__name__]` は使えない: 本番は exec(compile(...), {}) で
            # 読まれるため __name__ が "builtins" になり、まったく別のモジュールを
            # 掴む（実測: AttributeError: module 'builtins' has no attribute 'agent'）。
            # 常に自前プロキシで globals() を直接見る。
            _nn_policy = SoftDistillPolicy(net, device="cpu", history_events=96,
                                           teacher=_TeacherProxy())
        except BaseException as e:      # noqa: BLE001
            _nn_dead = True
            _NN_STATS["load_fail"] += 1
            _NN_STATS["error"] = "%s: %s" % (type(e).__name__, e)
            return None
    return _nn_policy


class _TeacherProxy:
    """このモジュール自身をSoftDistillPolicyへ教師として渡すための薄い窓。

    agent は**安全ラッパ込みの方**を呼ぶ（素のinnerを呼ぶと例外がNN側へ伝播し、
    こちらの後始末でもう一度ルールベースを呼ぶことになって内部簿記が二重に進む）。
    """

    def agent(self, obs_dict):
        out = _ptcg_rule_agent(obs_dict)
        globals()["_last_rule_out"] = list(out)
        return out

    @property
    def last_option_scores(self):
        return globals().get("last_option_scores", [])

    @property
    def last_option_output(self):
        return globals().get("last_option_output", [])

    @last_option_output.setter
    def last_option_output(self, v):
        globals()["last_option_output"] = v


def _nn_agent_body(obs_dict):
    """NNを試し、少しでも怪しければ**上のルールベースの答え**を返す本体。"""
    try:
        if obs_dict.get("select") is None:
            return _ptcg_rule_agent(obs_dict)
    except Exception:      # noqa: BLE001
        return _ptcg_rule_agent(obs_dict)

    _NN_STATS["decisions"] += 1
    policy = _nn_get()
    if policy is None:
        _NN_STATS["rule"] += 1
        return _ptcg_rule_agent(obs_dict)

    globals()["last_option_output"] = None
    try:
        out = list(policy(obs_dict))
        expert = list(globals().get("last_option_output") or [])
        differs = bool(expert) and sorted(out) != sorted(expert)
        if differs:
            _NN_STATS["divergence"] += 1
        if globals().get("_NN_IDENTITY_CHECK", True) and differs:
            _NN_STATS["identity_mismatch"] += 1
            _NN_STATS["rule"] += 1
            return expert
        if (not globals().get("_NN_IDENTITY_CHECK", True)
                and _NN_STATS["decisions"] >= globals().get("_NN_WARMUP", 100)
                and _NN_STATS["divergence"]
                > globals().get("_NN_MAX_DIV", 0.9) * _NN_STATS["decisions"]):
            global _nn_dead
            _nn_dead = True
            _NN_STATS["rule"] += 1
            return expert if expert else _ptcg_rule_agent(obs_dict)
        _NN_STATS["nn"] += 1
        return out
    except BaseException as e:      # noqa: BLE001
        globals()["_nn_dead"] = True
        _NN_STATS["call_fail"] += 1
        if not _NN_STATS["error"]:
            _NN_STATS["error"] = "%s: %s" % (type(e).__name__, e)
        expert = (list(globals().get("last_option_output") or [])
                  or list(globals().get("_last_rule_out") or []))
        _NN_STATS["rule"] += 1
        return expert if expert else _ptcg_rule_agent(obs_dict)


def agent(obs_dict):
    """**最外殻**。main.py の一番最後に定義すること。

    本番は `[v for v in env.values() if callable(v)][-1]` を採用するので、
    この後ろに関数やクラスを足してはいけない（実測: 後ろに本体関数を置いたら
    validate_submission が「採用されるのは _nn_agent_body」と検出した）。

    builderの安全ラッパは付けない設計なので、ここから例外を漏らしてはならない。
    漏らすと本番でエージェントがError扱いになる。全体を BaseException で覆い、
    最後は必ず上のルールベース（v2と同一コード・自前の安全弁つき）へ落とす
    ＝ v2 の最悪ケースと同じ場所に着地する。
    """
    try:
        return _nn_agent_body(obs_dict)
    except BaseException:      # noqa: BLE001
        return _ptcg_rule_agent(obs_dict)
'''


LETHAL_INLINE_HEADER = '''
# ==========================================================================
# 確定リーサル・オーバーライド層（scripts/build_submission.py が連結）
#
# 構造は v6 と同一: 上に v2 系ルールベース本体（レート733の実績）がそのまま置かれ、
# この層はその後ろに乗るだけ。**importlib も os.chdir も別ファイル参照も使わない**
# （v3/v5 はそれで本番だけ落ち、torch非依存の教師まで道連れになった）。
# NN は載せない ＝ torch 依存ゼロ。オラクルは純算術で、同梱 cg のカード表だけを使う。
#
# 構造保証: 決定ごとに try/except で包み、**何かあれば教師の選択をそのまま返す**。
# したがって最悪ケースは v6 と同一挙動になる。
#
# オラクル本体は3モジュールのソースを**文字列として埋め込み**、ModuleType へ
# exec して組み立てる。ファイルを読まないので v3/v5 の失敗クラスは持ち込まない。
# ==========================================================================
_ptcg_rule_agent = agent          # ← 直上のルールベース（安全ラッパ込み）
del agent

_LETHAL_STATS = {"decisions": 0, "forced": 0, "build_fail": 0, "call_fail": 0,
                 "rejected": 0, "error": ""}
_lethal_hook = None
_lethal_dead = False
_lethal_last_turn = -1
_lethal_index = 0


class _LethalView:
    """フックが触るフィールドだけを持つ窓（carrier.DecisionView と同じ契約）。"""

    __slots__ = ("obs", "chosen", "context", "index", "turn", "side")

    def __init__(self, obs, chosen, index):
        cur = (obs or {}).get("current") or {}
        self.obs = obs
        self.chosen = list(chosen or [])
        self.context = int(((obs or {}).get("select") or {}).get("context", -1))
        self.index = int(index)
        self.turn = int(cur.get("turn", 0) or 0)
        self.side = int(cur.get("yourIndex", 0) or 0)


def _lethal_build():
    """3モジュールを ModuleType へ exec して組み立て、フックを返す。"""
    import types as _t
    mods = {}
    for _name, _src in (("lethal_oracle", _LETHAL_SRC_ORACLE),
                        ("tier2_lethal", _LETHAL_SRC_TIER2),
                        ("lethal_override", _LETHAL_SRC_OVERRIDE)):
        m = _t.ModuleType("_ptcg_" + _name)
        m.__dict__["LO"] = mods.get("lethal_oracle")
        m.__dict__["T2"] = mods.get("tier2_lethal")
        exec(compile(_src, "<" + _name + ">", "exec"), m.__dict__)
        mods[_name] = m
    return mods["lethal_override"].LethalOverride(enabled=True)


def _lethal_get(turn):
    """フック。1度でも失敗したら以後は永久に None（＝v6 と同一挙動へ落ちる）。"""
    global _lethal_hook, _lethal_dead, _lethal_last_turn
    if _lethal_dead:
        return None
    # ターンが巻き戻ったら新しい試合。1プロセスが複数エピソードを捌く場合に
    # 前の試合の簿記（にげる計画・自己軽減の追跡）を持ち越さないための再生成。
    if _lethal_hook is not None and turn < _lethal_last_turn:
        _lethal_hook = None
    _lethal_last_turn = turn
    if _lethal_hook is None:
        try:
            _lethal_hook = _lethal_build()
        except BaseException as e:      # noqa: BLE001
            _lethal_dead = True
            _LETHAL_STATS["build_fail"] += 1
            _LETHAL_STATS["error"] = "%s: %s" % (type(e).__name__, e)
            return None
    return _lethal_hook


def _lethal_legal(forced, sel):
    """強制した選択が**そのまま提出できる形か**を確かめる最後の安全弁。

    範囲外の添字・重複・個数違反を返すと本番で不正手になる。
    少しでも怪しければ False を返し、呼び出し側は教師の答えへ戻す。
    """
    opts = (sel or {}).get("option") or []
    lo = int((sel or {}).get("minCount", 1) or 0)
    hi = int((sel or {}).get("maxCount", 1) or 0)
    if not forced:
        return False
    idx = []
    for i in forced:
        j = int(i)
        if j < 0 or j >= len(opts) or j in idx:
            return False
        idx.append(j)
    return lo <= len(idx) <= max(hi, lo)


def _lethal_agent_body(obs_dict):
    """教師の答えを**必ず先に**得てから、確定リーサルのときだけ差し替える。"""
    global _lethal_index
    out = _ptcg_rule_agent(obs_dict)
    try:
        sel = (obs_dict or {}).get("select")
        if not sel:
            return out
        _LETHAL_STATS["decisions"] += 1
        cur = (obs_dict or {}).get("current") or {}
        hook = _lethal_get(int(cur.get("turn", 0) or 0))
        if hook is None:
            return out
        forced = hook(_LethalView(obs_dict, out, _lethal_index))
        _lethal_index += 1
        if forced is None:
            return out
        if not _lethal_legal(forced, sel):
            _LETHAL_STATS["rejected"] += 1
            return out
        _LETHAL_STATS["forced"] += 1
        return [int(i) for i in forced]
    except BaseException as e:      # noqa: BLE001
        _LETHAL_STATS["call_fail"] += 1
        if not _LETHAL_STATS["error"]:
            _LETHAL_STATS["error"] = "%s: %s" % (type(e).__name__, e)
        return out


def agent(obs_dict):
    """**最外殻**。main.py の一番最後に定義すること（後ろに callable を置かない）。

    本番は `[v for v in env.values() if callable(v)][-1]` を採用する。
    ここから例外を漏らすとエージェントが Error 扱いになるので、
    全体を BaseException で覆い、最後は必ず上のルールベースへ落とす。
    """
    try:
        return _lethal_agent_body(obs_dict)
    except BaseException:      # noqa: BLE001
        return _ptcg_rule_agent(obs_dict)
'''


#: 二部マッチングのコスト支払い判定。`arithmetic_labels` の実装をそのまま持ち込む
#: （提出物から board_reading パッケージへの参照を消すため）。
LETHAL_CANPAY_SRC = '''
E_COLORLESS, E_PSYCHIC, E_DARKNESS = 0, 5, 7
E_RAINBOW, E_TEAM_ROCKET = 10, 11


def _can_pay_one(attached, cost):
    if cost == E_COLORLESS:
        return True
    if attached == cost:
        return True
    if attached == E_RAINBOW:
        return True
    if attached == E_TEAM_ROCKET and cost in (E_PSYCHIC, E_DARKNESS):
        return True
    return False


def _cp(cost, attached):
    if not cost:
        return True
    if len(attached) < len(cost):
        return False
    match_of_attached = {}

    def augment(ci, seen):
        for ai, a in enumerate(attached):
            if ai in seen or not _can_pay_one(int(a), int(cost[ci])):
                continue
            seen.add(ai)
            if ai not in match_of_attached or augment(match_of_attached[ai], seen):
                match_of_attached[ai] = ci
                return True
        return False

    for ci in range(len(cost)):
        if not augment(ci, set()):
            return False
    return True

'''


def _lethal_sources() -> dict:
    """3モジュールのソースを提出用に自己完結化する（置換は全件 assert する）。"""
    root = REPO / "src" / "ptcg_rl" / "board_reading"
    lo = (root / "lethal_oracle.py").read_text()
    t2 = (root / "tier2_lethal.py").read_text()
    ov = (root / "lethal_override.py").read_text()

    def sub(src, old, new, name=""):
        if old not in src:
            sys.exit(f"[ERROR] インライン化の置換対象が見つかりません({name}): "
                     f"{old[:70]!r}")
        return src.replace(old, new)

    # (1) カード表は sdk_adapter 経由をやめ、同梱 cg から直接引く
    lo = sub(lo,
             "    from ..envs import sdk_adapter\n"
             "    return sdk_adapter.card_table(), sdk_adapter.attack_table()",
             "    import cg.api as _api\n"
             "    return ({c.cardId: c for c in _api.all_card_data()},\n"
             "            {a.attackId: a for a in _api.all_attack()})",
             name="card_table")
    # (2) can_pay は arithmetic_labels への相対importをやめ、冒頭へ inline する
    # **順序が重要**: 4スペース版は12スペース版の部分文字列なので、
    # 深い方から消さないと 12スペース行の後半だけが消えて壊れる。
    lo = sub(lo, "            from .arithmetic_labels import can_pay as _cp\n", "",
             name="can_pay(indent12)")
    lo = sub(lo, "    from .arithmetic_labels import can_pay as _cp\n", "",
             name="can_pay(indent4)")
    lo = lo.replace("from functools import lru_cache",
                    "from functools import lru_cache\n" + LETHAL_CANPAY_SRC, 1)
    # (3) モジュール間の相対importは、exec 時に注入済みの LO/T2 を使う
    t2 = sub(t2, "from . import lethal_oracle as LO\n", "", name="t2->LO")
    ov = sub(ov, "from . import lethal_oracle as LO\n", "", name="ov->LO")
    ov = sub(ov, "from . import tier2_lethal as T2\n", "", name="ov->T2")
    for name, src in (("lethal_oracle", lo), ("tier2_lethal", t2),
                      ("lethal_override", ov)):
        for bad in ("from .", "importlib", "os.chdir"):
            if bad in src:
                sys.exit(f"[ERROR] {name} に {bad!r} が残っています（提出不可）")
    return {"lethal_oracle": lo, "tier2_lethal": t2, "lethal_override": ov}


def _stage_lethal(work: Path, deck: str, rulebase_dir: Path | None) -> dict:
    """教師ルールベース＋確定リーサル・オーバーライド（torch非依存）を配置する。"""
    deck_root = REPO / "decks" / deck
    deck_csv = deck_root / "deck.csv"
    rb = rulebase_dir or (deck_root / "rulebase")
    rb_files = sorted(rb.glob("rule_agent_*.py")) if rb.exists() else []
    if not rb_files:
        sys.exit(f"[ERROR] 教師ルールベースが見つかりません: {rb}/rule_agent_*.py")
    if not deck_csv.exists():
        sys.exit(f"[ERROR] 見つかりません: {deck_csv}")
    rule_src = rb_files[0].read_text()
    if "def agent(" not in rule_src or "_ptcg_inner_agent" not in rule_src:
        sys.exit("[ERROR] 受領ルールベースの形が想定と違います（agent/安全ラッパ）")

    srcs = _lethal_sources()
    embed = "".join(
        "_LETHAL_SRC_%s = %r\n\n" % (tag, srcs[key])
        for tag, key in (("ORACLE", "lethal_oracle"),
                         ("TIER2", "tier2_lethal"),
                         ("OVERRIDE", "lethal_override")))
    layer = LETHAL_INLINE_HEADER.replace(
        "_LETHAL_STATS = {", embed + "_LETHAL_STATS = {", 1)
    (work / "main.py").write_text(RESIDUAL_PREAMBLE + rule_src + layer)
    _copy(deck_csv, work / "deck.csv")
    return {"agent_kind": "lethal_override",
            "torch_free": True,
            "nn_included": False,
            "teacher_inlined_from": str(rb_files[0].relative_to(REPO)),
            "teacher_sha256": _sha256(rb_files[0])[:16],
            "oracle_modules": {
                k: hashlib.sha256(v.encode()).hexdigest()[:16]
                for k, v in srcs.items()}}


def _residual_delta_is_zero(payload: dict) -> bool | None:
    """残差Δ（score/count_head の最終層）が完全にゼロか判定する。

    Δ=0 なら方策は教師と厳密一致する＝**まだ何も学習していない土台**。
    Δ≠0 なら学習済みで、教師と違う手を打つのが正常。
    identity_check（教師と違ったら教師を採る）はこの判定から**自動で**決める。
    人間が `--no-identity-check` を思い出す設計にすると、忘れた瞬間に
    学習成果が無言で全部捨てられる（2026-08-09 の事故と同じ種類の罠）。
    """
    sd = payload.get("model")
    if not isinstance(sd, dict):
        return None
    zero = True
    for head in ("score", "count_head"):
        keys = sorted(
            (k for k in sd
             if k.startswith(head + ".") and k.endswith(".weight")
             and hasattr(sd[k], "dim") and sd[k].dim() == 2),
            key=lambda k: int(k.split(".")[1]))
        if not keys:
            return None
        last_w = keys[-1]
        last_b = last_w[:-len("weight")] + "bias"
        zero = zero and bool((sd[last_w] == 0).all())
        if last_b in sd:
            zero = zero and bool((sd[last_b] == 0).all())
    return zero


def _stage_residual(work: Path, deck: str, model: Path | None,
                    rulebase_dir: Path | None,
                    identity_check: str = "auto",
                    max_divergence: float = 0.9) -> dict:
    """残差蒸留（教師ルールベース同梱 + NN補正）を配置する。

    `--agent soft` との違いは教師ルールベースを同梱し、推論時に毎決定呼ぶこと。
    教師が居ないと残差重みは意味を成さない（logitsから教師バイアスが消える）ので、
    重みが residual_teacher=True なら教師の同梱は必須。
    """
    deck_root = REPO / "decks" / deck
    deck_csv = deck_root / "deck.csv"
    rb = rulebase_dir or (deck_root / "rulebase")
    if model is None:
        sys.exit("[ERROR] --agent residual には --model が必須です。")
    rb_files = sorted(rb.glob("rule_agent_*.py")) if rb.exists() else []
    if not rb_files:
        sys.exit(f"[ERROR] 教師ルールベースが見つかりません: {rb}/rule_agent_*.py")
    missing = [p for p in (deck_csv, model) if not p.exists()]
    if missing:
        sys.exit("[ERROR] 見つかりません: " + ", ".join(str(p) for p in missing))

    # **v2(レート733)のルールベース本体をそのまま冒頭に置き**、NN層を後ろへ連結する。
    # 別ファイル化して importlib で読む形は本番で2回落ちた（v3/v5とも全決定が
    # 安全ラッパの range(minCount)）。読み込み経路を増やさないのが唯一確実な対策。
    rule_src = rb_files[0].read_text()
    if "def agent(" not in rule_src:
        sys.exit(f"[ERROR] {rb_files[0]} に agent() がありません")
    if "_ptcg_inner_agent" not in rule_src:
        sys.exit("[ERROR] 受領ルールベースに安全ラッパ(_ptcg_inner_agent)がありません。"
                 "NN層は素のagentを直接呼ぶ前提なので、想定と違う実装です")
    (work / "main.py").write_text(
        RESIDUAL_PREAMBLE + rule_src + RESIDUAL_NN_LAYER)
    _copy(deck_csv, work / "deck.csv")
    _copy(model, work / "models" / "soft_policy.pt")
    # identity_check は**重みから自動で決める**（下記 _residual_delta_is_zero）。
    #   Δ=0（未学習の土台）  → ON : 教師と違ったら教師を採る＝異常検知として働く
    #   Δ≠0（学習済み）      → OFF: NNの判断をそのまま使う＝学習成果を殺さない
    # 明示指定（--identity-check on/off）があればそちらを優先する。
    payload = None
    try:
        import torch as _torch
        try:
            payload = _torch.load(model, map_location="cpu", weights_only=False)
        except TypeError:
            payload = _torch.load(model, map_location="cpu")
    except Exception:      # noqa: BLE001
        payload = None
    delta_zero = _residual_delta_is_zero(payload) if payload else None
    if identity_check == "auto":
        if delta_zero is None:
            sys.exit("[ERROR] 重みからΔ=0かを判定できませんでした。"
                     "--identity-check on/off を明示してください。")
        resolved = bool(delta_zero)
    else:
        resolved = (identity_check == "on")
    if resolved and delta_zero is False:
        print("[WARN] Δ≠0（学習済み）なのに identity_check=on です。"
              "NNが教師と違う手を打つたびに教師で上書きされ、学習成果は出ません。")
    print(f"[residual] Δ=0(未学習の土台)={delta_zero} → identity_check={resolved}"
          + ("（自動判定）" if identity_check == "auto" else "（明示指定）"))
    (work / "agent_config.json").write_text(json.dumps(
        {"identity_check": resolved,
         "delta_is_zero": delta_zero,
         "max_divergence": max_divergence,
         "divergence_warmup": 100}, ensure_ascii=False, indent=2))

    src = REPO / "src" / "ptcg_rl"
    # decision_gate.py は model.py が import する（決定クラス・ゲートの述語）。
    # 落とすと同梱コードが import 時に落ち、本番で安全ラッパの
    # range(minCount) へ直行する（v3/v5 の全滅と同じ壊れ方）。
    for rel in ("__init__.py", "features.py",
                "envs/sdk_adapter.py",
                "soft_distill_v3/features.py", "soft_distill_v3/model.py",
                "soft_distill_v3/decision_gate.py"):
        _copy(src / rel, work / "ptcg_rl" / rel)
    (work / "ptcg_rl" / "envs" / "__init__.py").write_text(
        '"""提出用の最小パッケージ（学習用importは含めない）。"""\n')
    (work / "ptcg_rl" / "soft_distill_v3" / "__init__.py").write_text(
        '"""提出用の最小パッケージ（学習用importは含めない）。"""\n')

    info = {"agent_kind": "residual_distill",
            "identity_check": resolved,
            "delta_is_zero": delta_zero,
            "max_divergence": max_divergence,
            "model": str(model.relative_to(REPO)),
            "model_sha256": _sha256(model)[:16],
            "teacher_inlined_from": str(rb_files[0].relative_to(REPO)),
            "teacher_sha256": _sha256(rb_files[0])[:16]}
    try:
        cfg = (payload or {}).get("model_config") or {}
        info["model_schema"] = (payload or {}).get("schema")
        info["residual_teacher"] = bool(cfg.get("residual_teacher"))
        info["teacher_dropout"] = cfg.get("teacher_dropout")
        info["residual_alpha_init"] = cfg.get("residual_alpha_init")
        if not info["residual_teacher"]:
            sys.exit("[ERROR] この重みは residual_teacher=False です。"
                     "--agent soft で提出してください（教師同梱は無意味）")
    except SystemExit:
        raise
    except Exception:      # noqa: BLE001
        pass
    return info


def _stage_soft(work: Path, deck: str, model: Path | None) -> dict:
    """Soft Distillation v3 の方策（LoRA微調整済みを含む）を配置する。

    LoRA学習済みcheckpointは保存時に**merge済み**なので、ここでは素の
    SoftDistillV3 として読める（提出経路にLoRAのコードは要らない）。
    """
    deck_root = REPO / "decks" / deck
    deck_csv = deck_root / "deck.csv"
    if model is None:
        sys.exit("[ERROR] --agent soft には --model が必須です。")
    missing = [p for p in (deck_csv, model) if not p.exists()]
    if missing:
        sys.exit("[ERROR] 見つかりません: " + ", ".join(str(p) for p in missing))

    (work / "main.py").write_text(SOFT_MAIN_TEMPLATE)
    _copy(deck_csv, work / "deck.csv")
    _copy(model, work / "models" / "soft_policy.pt")

    src = REPO / "src" / "ptcg_rl"
    # decision_gate.py は model.py が import する（決定クラス・ゲートの述語）。
    # 落とすと同梱コードが import 時に落ち、本番で安全ラッパの
    # range(minCount) へ直行する（v3/v5 の全滅と同じ壊れ方）。
    for rel in ("__init__.py", "features.py",
                "envs/sdk_adapter.py",
                "soft_distill_v3/features.py", "soft_distill_v3/model.py",
                "soft_distill_v3/decision_gate.py"):
        _copy(src / rel, work / "ptcg_rl" / rel)
    # envs/__init__.py と soft_distill_v3/__init__.py は学習用の重い import を
    # 引き込む（dummy_env / train 系）。提出物では空パッケージにして、
    # `from ..envs import sdk_adapter` だけが解決されれば十分にする。
    (work / "ptcg_rl" / "envs" / "__init__.py").write_text(
        '"""提出用の最小パッケージ（学習用importは含めない）。"""\n')
    (work / "ptcg_rl" / "soft_distill_v3" / "__init__.py").write_text(
        '"""提出用の最小パッケージ（学習用importは含めない）。"""\n')

    payload = None
    try:
        import torch as _torch
        payload = _torch.load(model, map_location="cpu", weights_only=False)
    except Exception:      # noqa: BLE001
        pass
    info = {"agent_kind": "soft_distill_v3",
            "model": str(model.relative_to(REPO)),
            "model_sha256": _sha256(model)[:16]}
    if isinstance(payload, dict):
        info["model_schema"] = (payload or {}).get("schema")
        info["model_epoch"] = payload.get("epoch")
        info["model_best_val"] = payload.get("best_val")
        info["lora_merged"] = "lora" in payload
        if "lora" in payload:
            info["lora_layers"] = payload["lora"].get("layers")
    return info


KAIHARA_CLONE = Path("/home/nakamura/kaihara-ptcg-ai-battle")

KAIHARA_MAIN_TEMPLATE = '''"""Kaggle提出用エージェント: kaihara系NN (greedy policy_agent)。

- THREAT_GUARD=0 固定: ローカル9体プール測定と同一の推論経路にする
  (threat_model.py も同梱しないため二重に無効)。
- スキーマは model.json (sidecar) から実行時に読む。
"""
import json
import os
import sys
from pathlib import Path

os.environ["THREAT_GUARD"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def _base_dir() -> Path:
    f = globals().get("__file__")
    if f:
        return Path(f).resolve().parent
    for c in (Path("/kaggle_simulations/agent"), Path.cwd()):
        if (c / "deck.csv").exists():
            return c
    return Path.cwd()


_BASE = _base_dir()
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

import torch  # noqa: E402

torch.set_num_threads(2)

from mcts_agent import load_model, policy_agent  # noqa: E402

_DECK = [int(x) for x in (_BASE / "deck.csv").read_text().split() if x.strip()][:60]
_CFG = json.loads((_BASE / "model.json").read_text())
_ENUM_SCHEMA = int(_CFG.get("enumeration_schema", 1))
_FEAT_SCHEMA = int(_CFG.get("feature_schema", 1))
_MODEL = load_model(_BASE / "model.pth", device="cpu")
_MODEL.eval()


def agent(obs_dict):
    if obs_dict.get("select") is None:
        return list(_DECK)
    with torch.inference_mode():
        return policy_agent(obs_dict, _DECK, _MODEL,
                            enumeration_schema=_ENUM_SCHEMA,
                            feature_schema=_FEAT_SCHEMA)
'''


def _stage_kaihara(work: Path, deck: str, model: Path | None) -> dict:
    """kaihara系NN（lib/mcts_agent.py の MyModel + policy_agent）を配置する。

    同梱物: main.py / mcts_agent.py（クローンからコピー・stdlib+torch+cg.apiのみに依存）/
    model.pth + model.json（sidecar必須: enum/featスキーマをここから読む）/ deck.csv。
    """
    deck_csv = REPO / "decks" / deck / "deck.csv"
    if model is None:
        sys.exit("[ERROR] --agent kaihara には --model が必須です。")
    sidecar = model.with_suffix(".json")
    mcts_src = KAIHARA_CLONE / "lib" / "mcts_agent.py"
    missing = [p for p in (deck_csv, model, sidecar, mcts_src) if not p.exists()]
    if missing:
        sys.exit("[ERROR] 見つかりません: " + ", ".join(str(p) for p in missing))

    (work / "main.py").write_text(KAIHARA_MAIN_TEMPLATE)
    _copy(deck_csv, work / "deck.csv")
    _copy(model, work / "model.pth")
    _copy(sidecar, work / "model.json")
    _copy(mcts_src, work / "mcts_agent.py")

    clone_head = subprocess.run(["git", "-C", str(KAIHARA_CLONE), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    clone_dirty = bool(subprocess.run(
        ["git", "-C", str(KAIHARA_CLONE), "status", "--porcelain", "lib/mcts_agent.py"],
        capture_output=True, text=True).stdout.strip())
    return {"agent_kind": "kaihara",
            "model": str(model),
            "model_sha256": _sha256(model)[:16],
            "sidecar": json.loads(sidecar.read_text()),
            "mcts_agent_source": f"{KAIHARA_CLONE}/lib/mcts_agent.py@{clone_head[:12]}"
                                 + ("（dirty）" if clone_dirty else ""),
            "threat_guard": "0（測定時と同一経路）"}


SAFETY_WRAPPER = '''

# ============================================================================
# 提出用セーフティラッパ（scripts/build_submission.py が付与・編集不要）
#
# 本番は未知の相手デッキと当たるため、ローカルで踏んでいない状態で例外が出うる。
# エージェントが1度でも送出すると即Error（提出枠を失う）ので、必ず合法手を返す。
#
# 定義順の注意: kaggle_environments は `[v for v in env.values() if callable(v)][-1]`
# を採用する。dictは再代入で挿入位置が変わらないため `agent = wrapper` では
# 元の位置のままになり最後のcallableが別物になる。`del agent` してから
# `def agent` で定義し直すことで、確実に最後へ挿入する。
# ============================================================================
# 名前は絶対に _ptcg_inner_agent にしないこと: インライン展開されたルールベース自身の
# 安全ラッパが同名グローバルを呼び出し時に引くため、再束縛すると無限再帰で全決定が
# 縮退する（2026-08-10 C5検出・BROKEN_v7dry_recursion）。
_ptcg_submission_wrapped = agent
del agent


def _ptcg_fallback(obs_dict):
    """例外時に必ず合法な選択を返す。"""
    sel = obs_dict.get("select") if hasattr(obs_dict, "get") else None
    if sel is None:  # デッキ選択フェーズ
        import pathlib as _p
        for _c in (_p.Path("deck.csv"), _p.Path("/kaggle_simulations/agent/deck.csv")):
            if _c.exists():
                return [int(x) for x in _c.read_text().split() if x.strip()][:60]
        raise
    n = len(sel.get("option", []))
    lo, hi = int(sel.get("minCount", 1)), int(sel.get("maxCount", 1))
    if n <= 0:
        return []
    return list(range(min(max(lo, 0), hi, n)))


def agent(obs_dict):
    try:
        return _ptcg_submission_wrapped(obs_dict)
    except Exception:
        return _ptcg_fallback(obs_dict)
'''


_LOAD_PROBE = r'''
import json, os, sys
work = sys.argv[1]
os.chdir(sys.argv[2])          # 本番の cwd はパッケージ直下とは限らない
# kaggle_environments はファイル指定エージェントのディレクトリを sys.path 先頭へ
# 挿す。本番に忠実に合わせる（唯一まともに残る自己位置の手掛かり）。
sys.path.insert(0, work)
raw = open(os.path.join(work, "main.py")).read()
ns = {}
# 本番と同じ読み込み: __file__ を **与えない**
exec(compile(raw, os.path.join(work, "main.py"), "exec"), ns)
out = {"has_agent": callable(ns.get("agent"))}
for key in ("_AGENT_DIR", "_MODEL_PATH", "_DECK_PATH"):
    if key in ns:
        out[key] = ns[key]
        if key.endswith("_PATH"):
            out[key + "_exists"] = os.path.exists(ns[key])
print(json.dumps(out))
'''


def _assert_loads_like_kaggle(work: Path) -> None:
    """**本番と同じ読み込み方**（`__file__` 無し・別cwd）で自己参照が解決するか検査する。

    ここを見落とすと、安全ラッパが初期化例外を握り潰して「毎回 minCount 個だけ
    選ぶだけのbot」に成り下がったまま提出が通ってしまう。実際 2026-08-08 の
    v2 提出がこれで、リーダーボード上は単に弱いエージェントに見えていた
    （validate_submission は合法手・時間・RSSしか見ないので PASS する）。
    """
    import tempfile
    with tempfile.TemporaryDirectory() as neutral:
        proc = subprocess.run(
            [sys.executable, "-c", _LOAD_PROBE, str(work), neutral],
            capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit("[ERROR] main.py が本番と同じ読み込み方（__file__無し）で失敗します:\n"
                 + (proc.stderr or "")[-2000:])
    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:      # noqa: BLE001
        sys.exit(f"[ERROR] 読み込み検査の出力を解釈できません: {proc.stdout[-500:]}")
    if not info.get("has_agent"):
        sys.exit("[ERROR] agent() が定義されていません。")
    for key in ("_MODEL_PATH", "_DECK_PATH"):
        if key in info and not info.get(key + "_exists"):
            sys.exit(
                f"[ERROR] {key} が本番の読み込み方で解決できません: {info[key]}\n"
                f"        _AGENT_DIR={info.get('_AGENT_DIR')}\n"
                f"        exec(compile(...), {{}}) では __file__ が未定義です。"
                f"同梱物の実在を確認しながら候補を試す形にしてください。")
    print(f"[check] 本番同等の読み込みOK（_AGENT_DIR={info.get('_AGENT_DIR')}）")


def _members(path: Path, fmt: str) -> list[tuple[str, int]]:
    if fmt == "targz":
        with tarfile.open(path) as tf:
            return [(m.name, m.size) for m in tf.getmembers() if m.isfile()]
    with zipfile.ZipFile(path) as zf:
        return [(i.filename, i.file_size) for i in zf.infolist()]


# --------------------------------------------------------------------------
def build(deck: str, version: str, name: str, agent_kind: str,
          rulebase_dir: Path | None, model: Path | None,
          fmt: str, out_dir: Path, from_head: bool,
          allow_dirty: bool, cg_dir: Path | None = None,
          safety_wrapper: bool = True,
          identity_check: str = "auto",
          max_divergence: float = 0.9) -> tuple[Path, dict]:
    tag = f"{version}_{name}"
    work = REPO / "submissions" / f"_build_{tag}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    if agent_kind == "rulebase":
        rb = rulebase_dir or (REPO / "decks" / deck / "rulebase")
        meta = _stage_rulebase(work, rb, from_head, allow_dirty)
    elif agent_kind == "kaihara":
        meta = _stage_kaihara(work, deck, model)
    elif agent_kind == "soft":
        meta = _stage_soft(work, deck, model)
    elif agent_kind == "lethal":
        meta = _stage_lethal(work, deck, rulebase_dir)
    elif agent_kind == "residual":
        meta = _stage_residual(work, deck, model, rulebase_dir,
                               identity_check, max_divergence)
    else:
        meta = _stage_policy(work, deck, model)

    meta.update(_stage_cg(work, cg_dir))  # cg/ は両方式で必須

    # --- 提出契約の静的チェック ---
    main_src = (work / "main.py").read_text()
    if "def agent(" not in main_src:
        sys.exit("[ERROR] main.py に agent() が定義されていません。")
    bad = uses_bare_dunder_file(main_src)
    if bad:
        sys.exit(f"[ERROR] main.py が __file__ を直接参照しています（行 {bad}）。本番は "
                 "exec(compile(raw), {}) で読むため __file__ は未定義で NameError になります。\n"
                 "        globals().get(\"__file__\") で存在確認してから使ってください。")
    if safety_wrapper:
        (work / "main.py").write_text(main_src + SAFETY_WRAPPER)
        main_src = (work / "main.py").read_text()
    meta["safety_wrapper"] = safety_wrapper
    deck_lines = [x for x in (work / "deck.csv").read_text().split() if x.strip()]
    if len(deck_lines) != 60:
        sys.exit(f"[ERROR] deck.csv が60行ではありません（{len(deck_lines)}行）。")
    _assert_loads_like_kaggle(work)

    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in work.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix != ".pyc")

    if fmt == "targz":
        out_path = out_dir / f"{tag}.tar.gz"
        with tarfile.open(out_path, "w:gz") as tf:
            for f in files:
                # arcname は必ずトップレベル相対（先頭に余計なディレクトリを作らない）
                tf.add(f, arcname=str(f.relative_to(work)))
    else:
        out_path = out_dir / f"{tag}.zip"
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.relative_to(work))

    shutil.rmtree(work)

    size = out_path.stat().st_size
    if size > SIZE_LIMIT_BYTES:
        sys.exit(f"[ERROR] サイズ超過 {size/1048576:.1f} MiB > 197.7 MiB 上限")

    meta.update({
        "tag": tag, "deck": deck, "format": fmt,
        "file": str(out_path.relative_to(REPO)),
        "size_bytes": size, "size_mib": round(size / 1048576, 3),
        "sha256": _sha256(out_path),
        "head_commit": _git("rev-parse", "HEAD").strip(),
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "members": [{"name": n, "size": s} for n, s in _members(out_path, fmt)],
    })
    return out_path, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Kaggle提出パッケージビルダー（既定 tar.gz）")
    ap.add_argument("--deck", required=True, help="デッキ名 (例: Dragapult)")
    ap.add_argument("--version", required=True, help="バージョン識別子 (例: v1)")
    ap.add_argument("--name", required=True, help="説明用の名前 (例: rulebase-v2)")
    ap.add_argument("--agent",
                    choices=["rulebase", "policy", "kaihara", "soft", "residual",
                             "lethal"],
                    default="policy",
                    help="rulebase=ルールベース教師 / policy=旧PointerActorCritic / "
                         "kaihara=kaihara系NN / soft=Soft Distillation v3"
                         "（LoRA微調整済みもmerge済みなのでこれ）/ "
                         "residual=残差蒸留（教師ルールベース同梱+NN補正・"
                         "--model と --rulebase-dir の両方を使う）")
    ap.add_argument("--rulebase-dir", default=None,
                    help="--agent rulebase のとき使う教師ディレクトリ")
    ap.add_argument("--model", default=None,
                    help="--agent policy/kaihara/soft のときのチェックポイント")
    ap.add_argument("--format", choices=["targz", "zip"], default="targz",
                    help="提出は targz（コンペ規約）。zip は互換用")
    ap.add_argument("--from-head", action="store_true",
                    help="作業ツリーではなく git HEAD の内容でビルドする")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="未コミット変更があってもビルドする（来歴は meta に記録）")
    ap.add_argument("--no-safety-wrapper", action="store_true",
                    help="例外時フォールバックのラッパを付けない（非推奨）")
    ap.add_argument("--cg-dir", default=None,
                    help=f"同梱する cg SDK ディレクトリ（既定 {DEFAULT_CG_DIR.relative_to(REPO)}）")
    ap.add_argument("--max-divergence", type=float, default=0.9,
                    help="学習済み(Δ≠0)提出の粗い安全網。教師との乖離率がこれを"
                         "超え続けたら教師へ恒久縮退する。**ローカルで実測した"
                         "乖離率+0.2 程度**を入れること。既定0.9は『完全に別物に"
                         "なった』しか捕まえない（ランダムなΔでも78%だった実測あり）")
    ap.add_argument("--identity-check", choices=["auto", "on", "off"],
                    default="auto",
                    help="--agent residual 用。NN出力が教師と違うとき教師を採るか。"
                         "既定 auto は**重みのΔがゼロか**で自動決定する"
                         "（Δ=0の土台→on / 学習済み→off）。人間が切り忘れて"
                         "学習成果を無言で捨てる事故を防ぐため auto を推奨")
    ap.add_argument("--out-dir", default="submissions")
    args = ap.parse_args()

    out_path, meta = build(
        deck=args.deck, version=args.version, name=args.name,
        agent_kind=args.agent,
        rulebase_dir=Path(args.rulebase_dir).resolve() if args.rulebase_dir else None,
        model=Path(args.model).resolve() if args.model else None,
        fmt=args.format, out_dir=REPO / args.out_dir,
        from_head=args.from_head, allow_dirty=args.allow_dirty,
        cg_dir=Path(args.cg_dir).resolve() if args.cg_dir else None,
        safety_wrapper=not args.no_safety_wrapper,
        identity_check=args.identity_check,
        max_divergence=args.max_divergence,
    )

    meta_path = out_path.parent / f"{meta['tag']}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    print(f"\n提出パッケージを生成しました: {out_path.relative_to(REPO)} "
          f"({meta['size_mib']} MiB / 上限 197.7 MiB)")
    print(f"sha256: {meta['sha256']}")
    print(f"由来  : {meta.get('agent_source', meta.get('model'))}")
    print("\n内容（展開後 = /kaggle_simulations/agent/ 直下）:")
    for m in meta["members"]:
        s = m["size"]
        unit = f"{s/1024:.0f} KB" if s >= 1024 else f"{s} B"
        print(f"  {m['name']:<50} {unit:>9}")
    print(f"\nメタ: {meta_path.relative_to(REPO)}")
    print("次: .venv/bin/python scripts/validate_submission.py "
          f"--package {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
