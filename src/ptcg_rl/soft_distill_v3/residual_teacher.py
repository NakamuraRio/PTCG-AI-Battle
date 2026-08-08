"""残差蒸留で使う教師ルールベースの読み込み。

ルールベースは `pre_turn_log` / `use_support` / `prize` 等の**モジュール全域変数**で
試合状態を持つ。したがって同時進行する席の数だけ**別モジュールとして読み直す**
必要がある（同じモジュールを2席で共有すると、互いの簿記を上書きして教師自身の
判断が壊れる）。importlib は同名specでも module_from_spec ごとに独立の
モジュールオブジェクトを作るので、それを人数分作る。
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
from pathlib import Path
from types import ModuleType

_REPO = Path(__file__).resolve().parents[3]


@contextlib.contextmanager
def _chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_teacher_instances(rel: str, n: int = 2) -> list[ModuleType]:
    """`decks/<rel>/rule_agent_*.py` を独立インスタンスとして n 体読む。

    rel は "HydrapplePathA/rulebase" のような decks/ 配下の相対パス。
    計測口 `last_option_scores` が無い実装は残差の教師にできないので弾く。
    """
    # ルールベースは `from cg.api import ...` を持つ。SDKのパス解決は
    # sdk_adapter が担うので、教師を読む前に必ず通しておく。
    from ..envs import sdk_adapter
    sdk_adapter.load_sdk()

    root = _REPO / "decks" / rel
    cands = sorted(root.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(f"{root}/rule_agent_*.py が見つかりません")
    mods: list[ModuleType] = []
    for i in range(max(1, n)):
        with _chdir(root):          # rule_agent は cwd の deck.csv を読む
            spec = importlib.util.spec_from_file_location(
                f"_residual_teacher_{rel.replace('/', '_')}_{i}", cands[0])
            if spec is None or spec.loader is None:
                raise ImportError(str(cands[0]))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        if not hasattr(mod, "last_option_scores"):
            raise RuntimeError(
                f"{cands[0].name} に計測口 last_option_scores がありません。"
                "残差蒸留の教師には計測口が必須です")
        mods.append(mod)
    return mods
