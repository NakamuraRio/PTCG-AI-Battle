"""kaihara-ptcg-ai-battle の ppo_v9_train.py --external-opponents 用の相手供給モジュール。

呼び出し側（クローンのPPOプロセス）では vendor/cg-lib の cg が既に import 済み。
本モジュールは自リポジトリの src を path に足すが、`cg` は sys.modules 経由で
先方のインスタンスがそのまま使われる（同一コンペSDKなのでAPI互換）。

契約（OpponentSpec docstring 準拠）:
  - factory は引数なし callable。呼ばれるたびに agent(obs_dict)->list[int] を返す
  - agent は select is None のとき60枚デッキを返す
  - 状態リセット: rb_hydrapple は turn==0 自己リセット、SoftDistillPolicy は
    HistoryTracker の turn 逆行検知で自動リセット（1インスタンス使い回しで安全）

使用例（ppo_v9_train.py 側）:
  --external-opponents "rb_hydrapple:/home/nakamura/PTCG-AI-Battle/decks/Hydrapple/deck.csv:/home/nakamura/PTCG-AI-Battle/scripts/external_opponents_for_kaihara_ppo.py:make_rb_hydrapple"
"""
import os
import sys

_OUR_ROOT = "/home/nakamura/PTCG-AI-Battle"
if _OUR_ROOT + "/src" not in sys.path:
    sys.path.insert(0, _OUR_ROOT + "/src")

_POOL_YAML = _OUR_ROOT + "/configs/opponent_pool.yaml"

_cache: dict = {}


def _load(name: str):
    """(deck, policy) を1度だけロードして使い回す（各エージェントは自己リセット型）。

    opponent_pool.yaml 内のパスは自リポジトリからの相対パスなので、
    ロード中だけ cwd を自リポジトリへ移す（呼び出し元のcwdは復元）。
    """
    if name not in _cache:
        old_cwd = os.getcwd()
        try:
            os.chdir(_OUR_ROOT)
            from ptcg_rl.eval.opponent_pool import load_any_opponent
            _cache[name] = load_any_opponent(name, pool_path=_POOL_YAML)
        finally:
            os.chdir(old_cwd)
    return _cache[name]


def _make(name: str):
    deck, policy = _load(name)

    def agent(obs_dict):
        if obs_dict.get("select") is None:
            return list(deck)
        return policy(obs_dict)

    return agent


def make_rb_hydrapple():
    return _make("rb_hydrapple")


def make_rb_hydrapple_v31():
    """V31移植版rulebase_port（≈49.7%・Q採用済み）。opponent_pool.yamlを経由せず
    直接ロードする（進行中の評価プール母集団を汚さないため・2026-08-05）。"""
    if "rb_hydrapple_v31" not in _cache:
        import glob
        import importlib.util
        rb = _OUR_ROOT + "/decks/HydrappleV31/rulebase_port"
        old_cwd = os.getcwd()
        try:
            os.chdir(rb)
            path = sorted(glob.glob("rule_agent_*.py"))[0]
            spec = importlib.util.spec_from_file_location("_rb_hyd_v31_ext", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            deck = [int(x) for x in open("deck.csv").read().split() if x.strip()][:60]
        finally:
            os.chdir(old_cwd)
        _cache["rb_hydrapple_v31"] = (deck, mod.agent)
    deck, policy = _cache["rb_hydrapple_v31"]

    def agent(obs_dict):
        if obs_dict.get("select") is None:
            return list(deck)
        return policy(obs_dict)

    return agent


def make_bc_marnies():
    return _make("bc_marnies_grimmsnarl")


def make_bc_kangaskhan():
    return _make("bc_mega_kangaskhan")


def make_bc_mewtwo():
    return _make("bc_rockets_mewtwo")


def make_bc_dudunsparce():
    return _make("bc_dudunsparce")


def make_bc_archaludon():
    return _make("bc_archaludon")
