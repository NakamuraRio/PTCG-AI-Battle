"""H5 手順キャッシュ（REQUIREMENTS §8.7.6）の安全性テスト。

_has_new_information はホワイトリスト方式（安全と確認された型以外は全て
「新情報あり」）。ここが1つでも間違うと「改善の意味が無くなる」ため、
危険な型を個別に、安全な型もまとめて、正確に検知できることを検証する。
"""
from __future__ import annotations

from ptcg_rl.mcts_expert.turn_puct import (
    _SAFE_LOG_TYPES,
    _has_new_information,
    _option_descriptor,
)


def _obs_with_logs(logs: list[dict]) -> dict:
    return {"current": {"turn": 1}, "logs": logs}


def test_no_logs_is_no_new_information():
    assert _has_new_information(_obs_with_logs([])) is False
    assert _has_new_information({"current": {"turn": 1}}) is False


def test_all_safe_types_is_no_new_information():
    logs = [{"type": t, "playerIndex": 0} for t in sorted(_SAFE_LOG_TYPES)]
    assert _has_new_information(_obs_with_logs(logs)) is False


# cg.api.LogType の危険な型（隠れ情報を明かす／既存の決定化を無効化しうる）を
# 1つずつ個別にテストする。将来これらのどれかを誤って安全リストへ混入させて
# しまう変更があれば、このテストのいずれかが確実に落ちる。
_DANGEROUS_TYPES = {
    0: "SHUFFLE",
    1: "HAS_BASIC_POKEMON",
    4: "DRAW",
    5: "DRAW_REVERSE",
    6: "MOVE_CARD",
    7: "MOVE_CARD_REVERSE",
    22: "COIN",
    23: "RESULT",
}


def test_each_dangerous_type_triggers_new_information():
    for typ, name in _DANGEROUS_TYPES.items():
        logs = [{"type": typ, "playerIndex": 0}]
        assert _has_new_information(_obs_with_logs(logs)) is True, (
            f"{name}(type={typ}) は新情報として検知されるべき"
        )


def test_dangerous_type_mixed_with_safe_types_still_triggers():
    logs = [{"type": 11}, {"type": 15}, {"type": 4, "cardId": 123}, {"type": 16}]
    assert _has_new_information(_obs_with_logs(logs)) is True


def test_unknown_future_type_is_treated_as_new_information():
    """SDKへ将来追加される未知の型は、ホワイトリストに無いため安全側に倒れる。"""
    logs = [{"type": 99, "playerIndex": 0}]
    assert _has_new_information(_obs_with_logs(logs)) is True


def test_malformed_type_is_treated_as_new_information():
    logs = [{"type": None}]
    assert _has_new_information(_obs_with_logs(logs)) is True
    logs2 = [{}]  # type キー自体が無い
    assert _has_new_information(_obs_with_logs(logs2)) is True


def _sel(options: list[dict], min_count: int = 0, max_count: int = 1) -> dict:
    return {"option": options, "minCount": min_count, "maxCount": max_count}


def test_option_descriptor_identical_options_match():
    sel1 = _sel([{"type": 8, "area": 5, "index": 0}, {"type": 14}])
    sel2 = _sel([{"type": 8, "area": 5, "index": 0}, {"type": 14}])
    assert _option_descriptor(sel1) == _option_descriptor(sel2)


def test_option_descriptor_detects_field_difference():
    sel1 = _sel([{"type": 8, "area": 5, "index": 0}])
    sel2 = _sel([{"type": 8, "area": 5, "index": 1}])  # index違い
    assert _option_descriptor(sel1) != _option_descriptor(sel2)


def test_option_descriptor_detects_length_difference():
    sel1 = _sel([{"type": 8}])
    sel2 = _sel([{"type": 8}, {"type": 14}])
    assert _option_descriptor(sel1) != _option_descriptor(sel2)


def test_option_descriptor_ignores_explicit_none_vs_omitted_key():
    """探索木側(asdict由来)は全フィールドをNone込みで持ち、実ゲーム側は省略する
    （実測で確認済みの表記ゆれ）。意味的に同一の選択肢は一致と判定されるべき。"""
    sel_tree = _sel([{
        "type": 7, "index": 0, "area": None, "cardId": None,
        "playerIndex": None, "inPlayArea": None, "inPlayIndex": None,
    }])
    sel_live = _sel([{"type": 7, "index": 0}])
    assert _option_descriptor(sel_tree) == _option_descriptor(sel_live)


def test_option_descriptor_still_detects_real_value_difference_amid_none_noise():
    sel1 = _sel([{"type": 8, "area": 2, "inPlayArea": 4, "extra": None}])
    sel2 = _sel([{"type": 8, "area": 2, "inPlayArea": 5, "extra": None}])  # inPlayArea違い
    assert _option_descriptor(sel1) != _option_descriptor(sel2)


def test_option_descriptor_detects_count_bounds_difference():
    sel1 = _sel([{"type": 8}], min_count=0, max_count=1)
    sel2 = _sel([{"type": 8}], min_count=1, max_count=1)
    assert _option_descriptor(sel1) != _option_descriptor(sel2)


def test_option_descriptor_none_sel_is_stable():
    assert _option_descriptor(None) == _option_descriptor(None)
