"""T3: 単調性違反率 — ルール上向きが自明な盤面編集に価値予測が正しく反応するか。

編集は **obs 辞書の書き換えのみ**（エンジン再実行なし）。value_head の入力は
state（エンティティ＋global＋履歴）だけで候補特徴を経由しないため、編集で
select 側の索引整合が崩れても価値予測には影響しない（logits は使わない）。
履歴は編集前と同一のものを使う（「同じ経緯で今の盤面だけ違う」反実仮想）。

編集がルール上無意味になる盤面は除外し、除外率を報告する（指令書 T3）。
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..soft_distill_v3 import features as V3

CTX_MAIN = 0
_ENERGY_TYPES = (5, 6)      # CT_BASIC_ENERGY / CT_SPECIAL_ENERGY


def _card_types() -> dict[int, int]:
    from ..envs import sdk_adapter
    return {c.cardId: int(c.cardType) for c in sdk_adapter.card_table().values()}


def _me(obs: dict) -> tuple[dict, int]:
    cur = obs["current"]
    return cur, int(cur["yourIndex"])


# ---------------------------------------------------------------- 編集（None=除外）

def edit_opp_active_damage(obs: dict, amount: int = 60) -> dict | None:
    """相手アクティブにダメカン+amount。既にKO圏（hp<=amount）なら除外。"""
    cur, me = _me(obs)
    act = cur["players"][1 - me].get("active") or []
    card = act[0] if act else None
    if not card or not card.get("maxHp"):
        return None
    hp = int(card.get("hp") or 0)
    if hp <= amount:
        return None
    new = copy.deepcopy(obs)
    new["current"]["players"][1 - me]["active"][0]["hp"] = hp - amount
    return new


def edit_my_prize_minus(obs: dict) -> dict | None:
    """自分の残りサイド−1。残り1（→0は勝利＝終局）なら除外。"""
    cur, me = _me(obs)
    prize = cur["players"][me].get("prize") or []
    if len(prize) < 2:
        return None
    new = copy.deepcopy(obs)
    new["current"]["players"][me]["prize"].pop()
    return new


def edit_opp_prize_minus(obs: dict) -> dict | None:
    cur, me = _me(obs)
    prize = cur["players"][1 - me].get("prize") or []
    if len(prize) < 2:
        return None
    new = copy.deepcopy(obs)
    new["current"]["players"][1 - me]["prize"].pop()
    return new


def edit_remove_hand_energy(obs: dict, types: dict[int, int] | None = None) -> dict | None:
    """自分の手札からエネルギーを1枚除去（最後尾のエネ）。手札にエネが無ければ除外。"""
    cur, me = _me(obs)
    hand = cur["players"][me].get("hand") or []
    tt = types if types is not None else _card_types()
    idx = None
    for i, c in enumerate(hand):
        if c and tt.get(int(c.get("id", 0))) in _ENERGY_TYPES:
            idx = i
    if idx is None:
        return None
    new = copy.deepcopy(obs)
    ps = new["current"]["players"][me]
    del ps["hand"][idx]
    if ps.get("handCount") is not None:
        ps["handCount"] = max(0, int(ps["handCount"]) - 1)
    return new


def edit_my_deck_minus(obs: dict, k: int = 10) -> dict | None:
    """自分の山札−10。LO圧が現実に効く終盤帯（残り11〜25枚）だけを対象にする。"""
    cur, me = _me(obs)
    dc = cur["players"][me].get("deckCount")
    if dc is None or not (k + 1 <= int(dc) <= 25):
        return None
    new = copy.deepcopy(obs)
    new["current"]["players"][me]["deckCount"] = int(dc) - k
    return new


# (名前, 編集関数, あるべき符号: +1=自分の価値が上がる)
EDITS: list[tuple[str, object, int]] = [
    ("opp_active_dmg_plus60", edit_opp_active_damage, +1),
    ("my_prize_minus1", edit_my_prize_minus, +1),
    ("opp_prize_minus1", edit_opp_prize_minus, -1),
    ("remove_hand_energy", edit_remove_hand_energy, -1),
    ("my_deck_minus10_endgame", edit_my_deck_minus, -1),
]


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def run_monotonicity(recs: list[dict], encoder, ablate_history: bool = False,
                     max_per_game: int = 30, l4_probe: dict | None = None,
                     log=print) -> dict:
    """test 分割の試合群に対して編集ごとの違反率を測る。

    対象は MAIN 文脈の決定のみ（編集と決定文脈の直交性が保てるため）。
    強度チェック: ダメカン+60 の価値変化 > +30 の価値変化（両編集が可能な盤面で対比較）。

    **2系統測定**（orders/C1.md REV3）: value_head は BC の補助重み 0.1 でしか学習されて
    いないため、逆応答が「頭の問題」か「表現の問題」か分離できない。l4_probe
    （凍結 h 上で L4 勝敗を学習した線形プローブ。battery.fit_l4_probe_np で作る）を
    渡すと、同じ編集に対するプローブスコアの応答も並走して測る。
      value_head 逆応答 ∧ プローブ正応答 → 頭の問題（表現は無罪）
      両方逆応答                       → 表現の問題（層2の必要性を支持）
    """
    types = _card_types()
    systems = ["value_head"] + (["l4_probe"] if l4_probe is not None else [])
    per_edit: dict[str, dict] = {
        name: {"n": 0, "excluded": 0, "games": [],
               **{s: {"violations": 0, "zeros": 0, "dvs": []} for s in systems}}
        for name, _, _ in EDITS
    }
    strength: dict[str, list[tuple[float, float, str]]] = {s: [] for s in systems}

    def probe_score(h: np.ndarray) -> np.ndarray:
        """L4 線形プローブの P(win) ロジット（単調変換なので符号判定に十分）。"""
        z = (h - l4_probe["mu"]) / l4_probe["sd"]
        return z @ l4_probe["w"] + l4_probe["b"]

    for rec in recs:
        gk = rec["meta"]["game_key"]
        tracker = V3.HistoryTracker(max_events=96)
        pend: list[tuple[str, dict, dict, int]] = []  # (edit名, orig_s, edit_s, ...)
        origs: list[dict] = []
        pair60_30: list[tuple[int, int, int]] = []    # (orig_idx, i60, i30)
        taken = 0
        for dec in rec["decisions"]:
            obs = dec["obs"]
            hist = tracker.observe(obs)
            if dec["context"] != CTX_MAIN or taken >= max_per_game:
                continue
            taken += 1
            orig_s = V3.encode_observation_v3(obs, hist)
            oi = len(origs)
            origs.append(orig_s)
            e_idx: dict[str, int] = {}
            for name, fn, _sign in EDITS:
                edited = (fn(obs, types) if name == "remove_hand_energy"
                          else fn(obs))
                if edited is None:
                    per_edit[name]["excluded"] += 1
                    continue
                e_idx[name] = len(pend)
                pend.append((name, oi, V3.encode_observation_v3(edited, hist), gk))
            # 強度チェック用の +30（+60 が可能な盤面でのみ）
            if "opp_active_dmg_plus60" in e_idx:
                edited30 = edit_opp_active_damage(obs, amount=30)
                if edited30 is not None:
                    i30 = len(pend)
                    pend.append(("_dmg_plus30", oi,
                                 V3.encode_observation_v3(edited30, hist), gk))
                    pair60_30.append((oi, e_idx["opp_active_dmg_plus60"], i30))

        if not origs or not pend:
            continue
        h_orig, v_orig = encoder.h_and_value(origs)
        h_edit, v_edit = encoder.h_and_value([p[2] for p in pend])
        scores = {"value_head": (v_orig, v_edit)}
        if l4_probe is not None:
            scores["l4_probe"] = (probe_score(h_orig), probe_score(h_edit))
        for j, (name, oi, _s, g) in enumerate(pend):
            if name == "_dmg_plus30":
                continue
            sign = next(s for n2, _f, s in EDITS if n2 == name)
            st = per_edit[name]
            st["n"] += 1
            st["games"].append(g)
            for sysname in systems:
                so, se = scores[sysname]
                dv = float(se[j] - so[oi])
                sub = st[sysname]
                sub["dvs"].append(dv)
                if dv == 0.0:
                    sub["zeros"] += 1
                    sub["violations"] += 1   # 反応ゼロも「正しい向きに動かない」
                elif dv * sign < 0:
                    sub["violations"] += 1
        for oi, i60, i30 in pair60_30:
            for sysname in systems:
                so, se = scores[sysname]
                strength[sysname].append((float(se[i60] - so[oi]),
                                          float(se[i30] - so[oi]), gk))

    out: dict = {"edits": {}, "ablate_history": ablate_history,
                 "systems": systems}
    for name, _fn, sign in EDITS:
        st = per_edit[name]
        n = st["n"]
        row: dict = {
            "expected_sign": sign,
            "n": n,
            "excluded": st["excluded"],
            "excluded_rate": round(st["excluded"] / (n + st["excluded"]), 4)
            if (n + st["excluded"]) else None,
        }
        for sysname in systems:
            sub = st[sysname]
            v = sub["violations"]
            row[sysname] = {
                "violation_rate": round(v / n, 4) if n else None,
                "violation_ci95": _wilson(v, n) if n else None,
                "zero_rate": round(sub["zeros"] / n, 4) if n else None,
                "mean_dv": round(float(np.mean(sub["dvs"])), 5) if n else None,
            }
        out["edits"][name] = row
    for sysname in systems:
        rows = strength[sysname]
        if not rows:
            continue
        d60 = np.array([a for a, _b, _g in rows])
        d30 = np.array([b for _a, b, _g in rows])
        games = np.array([g for _a, _b, g in rows])
        diff = d60 - d30
        rng = np.random.default_rng(0)
        uniq = np.unique(games)
        boots, boots_frac = [], []
        for _ in range(1000):
            gs = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(games == g)[0] for g in gs])
            boots.append(float(diff[idx].mean()))
            boots_frac.append(float((d60[idx] > d30[idx]).mean()))
        out[f"strength_dmg60_vs_30_{sysname}"] = {
            "n": int(len(diff)),
            "mean_dv60": round(float(d60.mean()), 5),
            "mean_dv30": round(float(d30.mean()), 5),
            "mean_diff": round(float(diff.mean()), 5),
            "mean_diff_ci95": [round(float(np.percentile(boots, 2.5)), 5),
                               round(float(np.percentile(boots, 97.5)), 5)],
            "frac_dv60_gt_dv30": round(float((d60 > d30).mean()), 4),
            "frac_dv60_gt_dv30_ci95": [
                round(float(np.percentile(boots_frac, 2.5)), 4),
                round(float(np.percentile(boots_frac, 97.5)), 4)],
        }
    return out
