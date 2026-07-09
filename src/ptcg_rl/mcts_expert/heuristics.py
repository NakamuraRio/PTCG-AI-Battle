"""デッキ非依存の盤面ヒューリスティック。search.py(旧hybrid)・turn_puct.py(H5)で共有。

Alakazam側の決定データのみで学習された審判V(soft_distill_v3 value_head)を、未知の
相手アーキタイプの視点で分布外(OOD)呼び出しすることを避けるための代替評価。本番
(Kaggle)では相手の打ち筋を知る手段がなく、相手デッキのカード構成はbeliefで推定
できても「どう打つか」は推定できないため、相手ターンの探索ノードにはこの汎用指標
のみを用い、学習済みネットワークは呼ばない。
"""
from __future__ import annotations

from .actions import _static_score

# REQUIREMENTS §8.7.8（2026-07-10）: 相手ターンの候補手優先度を、固定の型別順位
# (_static_score, ATTACK=常に5.0)から「実際に致命傷(KO)になるか」で動的に変える。
# 弱点(weakness)による倍率は正確な計算式が未確認のため計算しない（誤った係数で
# 逆効果になるリスクを避けるため素のdamageのみで判定する＝弱点で強化された攻撃は
# 多少過小評価されるが、危険な攻撃を完全に見落とすよりは安全側という判断）。
_LETHAL_SCORE = 50.0        # damage >= target_hp（致命的）
_DAMAGING_SCORE = 5.0       # 0 < damage < target_hp（効く）＝旧ATTACK固定値と同じ
_INEFFECTIVE_SCORE = 1.0    # damage == 0（効かない）＝_static_scoreの既定値と同じ


def _resolve_attack_threat(option: dict, obs: dict) -> tuple[int, int] | None:
    """ATTACK選択肢の (damage, target_hp) を解決する。解決不能ならNone。"""
    from ..envs import sdk_adapter

    attack_id = int(option.get("attackId") or 0)
    if attack_id <= 0:
        return None
    attack = sdk_adapter.attack_table().get(attack_id)
    if attack is None:
        return None
    cur = obs.get("current") or {}
    mover = int(cur.get("yourIndex", 0))
    target_player = 1 - mover
    players = cur.get("players") or []
    if not 0 <= target_player < len(players):
        return None
    active = players[target_player].get("active") or []
    if not active or active[0] is None:
        return None
    target_hp = int(active[0].get("hp", 0) or 0)
    return int(attack.damage), target_hp


def opponent_action_score(option: dict, obs: dict) -> float:
    """相手ターン専用の候補手優先度。ATTACKは実際の脅威度（致命的/効く/効かない）で
    動的に決め、それ以外は search.py と同じ固定順位(_static_score)のまま。
    generate_actions(..., static_score_fn=opponent_action_score) として使う。
    """
    if int(option.get("type", -1)) == 13:  # ATTACK
        threat = _resolve_attack_threat(option, obs)
        if threat is not None:
            damage, target_hp = threat
            if damage >= target_hp:
                return _LETHAL_SCORE
            if damage > 0:
                return _DAMAGING_SCORE
            return _INEFFECTIVE_SCORE
    return _static_score(option)


def state_value(obs: dict, root_index: int) -> float:
    """root_index視点の盤面評価（サイド差0.75 + HP/エネルギー差0.20 + 山札差0.05）。"""
    cur = obs.get("current") or {}
    players = cur.get("players") or [{}, {}]
    me = players[root_index]
    opp = players[1 - root_index]
    prize = (len(opp.get("prize") or []) - len(me.get("prize") or [])) / 6.0

    def board(ps: dict) -> float:
        value = 0.0
        for key in ("active", "bench"):
            for pokemon in ps.get(key) or []:
                if pokemon:
                    value += float(pokemon.get("hp", 0))
                    value += 25.0 * len(pokemon.get("energies") or [])
        return value

    board_term = (board(me) - board(opp)) / 1500.0
    deck_term = (
        int(me.get("deckCount", 0)) - int(opp.get("deckCount", 0))
    ) / 120.0
    return max(-0.99, min(0.99, 0.75 * prize + 0.20 * board_term + 0.05 * deck_term))
