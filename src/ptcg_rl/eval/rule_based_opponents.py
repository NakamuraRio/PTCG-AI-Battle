"""公式サンプルルールベースエージェントのローダー。

opponents/<name>/main.py と opponents/<name>/deck.csv を動的にロードし、
評価・リプレイ生成で利用できる Policy 関数を返す。

各エージェントはゲーム終端後の次ゲームに備えてグローバル状態をリセットする
必要があるため、select=None（初期デッキ返却フェーズ）時に自動でリセットする。
"""
from __future__ import annotations
import importlib.util
import types
from pathlib import Path
from typing import Callable

Policy = Callable[[dict], list[int]]

REPO_ROOT = Path(__file__).resolve().parents[3]
OPPONENTS_DIR = REPO_ROOT / "opponents"

# 対戦相手の正式名称 → ディレクトリ名のマッピング
OPPONENT_NAMES: dict[str, str] = {
    "mega_lucario":   "mega_lucario",
    "ionos":          "ionos",
    "dragapult":      "dragapult",
    "mega_abomasnow": "mega_abomasnow",
}

# ゲーム間でリセットが必要なモジュールレベルの状態変数名
_RESET_VARS: dict[str, dict[str, object]] = {
    "mega_lucario":   {"pre_turn": 0, "ability_used": False},
    "ionos":          {},
    "dragapult":      {"pre_turn": 0},
    "mega_abomasnow": {},
}


def _load_module(name: str) -> types.ModuleType:
    main_py = OPPONENTS_DIR / name / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(
            f"opponents/{name}/main.py が見つかりません。"
            f"`python scripts/setup_opponents.py` を実行してください。"
        )
    # 対戦相手コードは `cg` SDK を直接 import するため、先にロードして sys.path を通す
    from ..envs import sdk_adapter
    sdk_adapter.load_sdk()

    # 同名モジュールが複数ロードされないよう一意な名前を使う
    spec = importlib.util.spec_from_file_location(f"_opp_{name}", main_py)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _make_policy(name: str, mod: types.ModuleType) -> Policy:
    """ゲーム開始（select=None）時にグローバル状態をリセットするラッパを返す。"""
    reset_defaults = _RESET_VARS.get(name, {})

    def _reset() -> None:
        for var, default in reset_defaults.items():
            if hasattr(mod, var):
                setattr(mod, var, default)
        # plan オブジェクトが存在するなら初期化クラスで作り直す
        if hasattr(mod, "plan") and hasattr(mod, "AttackPlan"):
            mod.plan = mod.AttackPlan()

    def policy(obs_dict: dict) -> list[int]:
        if obs_dict.get("select") is None:
            # 新ゲーム開始: 状態変数をリセット
            _reset()
        return mod.agent(obs_dict)

    # ゲーム途中の状態から使う場合（探索内ロールアウト等）の明示リセット用。
    # select=None を経由しない呼び出し元は開始前にこれを呼ぶこと。
    policy.reset = _reset  # type: ignore[attr-defined]
    return policy


def load_opponent(name: str) -> tuple[list[int], Policy]:
    """指定した対戦相手の (deck, policy) を返す。

    deck: 60枚のカードIDリスト
    policy: obs_dict -> list[int] のルールベースエージェント
    """
    if name not in OPPONENT_NAMES:
        raise ValueError(f"未知の対戦相手: {name!r}. 有効名: {list(OPPONENT_NAMES)}")
    dir_name = OPPONENT_NAMES[name]
    mod = _load_module(dir_name)
    deck_path = OPPONENTS_DIR / dir_name / "deck.csv"
    deck = [int(x) for x in deck_path.read_text().split() if x.strip()][:60]
    policy = _make_policy(dir_name, mod)
    return deck, policy


def load_all_opponents() -> dict[str, tuple[list[int], Policy]]:
    """全対戦相手を {name: (deck, policy)} の辞書で返す。"""
    return {name: load_opponent(name) for name in OPPONENT_NAMES}
