"""提供シミュレータSDK (`cg`) → Python からの利用を薄く橋渡しするアダプタ。

`cg` は data/raw/sample_submission/cg にあるネイティブ(`libcg.so`/`cg.dll`)＋
ctypes ラッパで、git管理外（コンペデータ）。本モジュールが import パスと
カード/ワザ特徴テーブル、選択肢→カード解決などSDK固有の知識を1か所に集約する。
"""
from __future__ import annotations
import functools
import os
import sys
from pathlib import Path
from typing import Any

# AreaType（api.py と一致）: index参照の解決に使う
AREA_KEY = {
    1: "deck", 2: "hand", 3: "discard", 4: "active", 5: "bench",
    6: "prize", 7: "stadium", 8: "energy", 9: "tool",
    10: "preEvolution", 11: "player", 12: "looking",
}


class SDKNotAvailable(RuntimeError):
    pass


def _repo_root() -> Path:
    # src/ptcg_rl/envs/sdk_adapter.py -> repo root
    return Path(__file__).resolve().parents[3]


def sdk_dir() -> str:
    """`cg` パッケージを含むディレクトリ。環境変数 PTCG_SDK_DIR で上書き可。"""
    env = os.environ.get("PTCG_SDK_DIR")
    if env:
        return env
    return str(_repo_root() / "data" / "raw" / "sample_submission")


@functools.lru_cache(maxsize=1)
def load_sdk():
    """`cg.api` と `cg.game` を import して返す。未取得なら明示的に失敗。"""
    d = sdk_dir()
    if not os.path.isdir(os.path.join(d, "cg")):
        raise SDKNotAvailable(
            f"`cg` SDK が {d} に見つかりません。data/README.md の手順でデータを取得するか、"
            f"PTCG_SDK_DIR を設定してください。"
        )
    if d not in sys.path:
        sys.path.insert(0, d)
    import cg.api as api  # noqa: E402
    import cg.game as game  # noqa: E402
    return api, game


@functools.lru_cache(maxsize=1)
def card_table() -> dict[int, Any]:
    """cardId -> CardData。"""
    api, _ = load_sdk()
    return {c.cardId: c for c in api.all_card_data()}


@functools.lru_cache(maxsize=1)
def attack_table() -> dict[int, Any]:
    """attackId -> Attack。"""
    api, _ = load_sdk()
    return {a.attackId: a for a in api.all_attack()}


def _card_at(state: dict, player_index: int, area: int, index: int) -> dict | None:
    """current.players[player_index][area][index] のカード dict を返す（無ければ None）。"""
    key = AREA_KEY.get(area)
    if key is None or state is None:
        return None
    if key == "stadium":
        arr = state.get("stadium", [])
    elif key == "looking":
        arr = state.get("looking") or []
    else:
        players = state.get("players") or []
        if player_index is None or player_index >= len(players):
            return None
        arr = players[player_index].get(key) or []
    if 0 <= index < len(arr):
        return arr[index]
    return None


def option_card_id(option: dict, state: dict, acting_player: int) -> int:
    """選択肢が参照するカードの cardId を解決する（特徴量化の基盤）。

    解決できない型（YES/NO/NUMBER/END/RETREAT 等）は 0 を返す。
    ATTACK は attackId は持つが cardId は場のポケモンから引く必要があるため、
    ここでは inPlay 参照があればそれを、無ければ 0 を返す。
    """
    t = option.get("type")
    pi = option.get("playerIndex", acting_player)
    if pi is None:  # 探索の asdict は未設定フィールドを None で直列化する
        pi = acting_player
    area = option.get("area")
    index = option.get("index")
    # PLAY(7) は area を持たず index は手札内index（仕様）
    if t == 7 and index is not None:
        c = _card_at(state, pi, 2, index)  # 2 = HAND
        if c:
            return int(c.get("id", 0))
    # CARD/TOOL_CARD/ENERGY_CARD/ENERGY/DISCARD/ABILITY 等は area+index で直接参照
    if area is not None and index is not None:
        c = _card_at(state, pi, area, index)
        if c:
            return int(c.get("id", 0))
    # ATTACH/EVOLVE は inPlay 側のポケモンを参照することがある
    in_area = option.get("inPlayArea")
    in_index = option.get("inPlayIndex")
    if in_area is not None and in_index is not None:
        c = _card_at(state, pi, in_area, in_index)
        if c:
            return int(c.get("id", 0))
    # ATTACK(13)/RETREAT(12): 行為主体はバトル場のポケモン
    if t in (13, 12):
        c = _card_at(state, pi, 4, 0)  # 4 = ACTIVE
        if c:
            return int(c.get("id", 0))
    return 0
