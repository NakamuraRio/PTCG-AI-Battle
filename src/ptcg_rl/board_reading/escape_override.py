"""フェーズ7 T25: **逃げオーバーライド**（②-a 束縛のみ・orders REV:23/24）。

`lethal_override.LethalOverride` の構造をそのまま継承する（決定ごと try/except・
例外時は教師の選択・介入の全記録）。違うのは発火条件だけ:

    リーサル … 「勝てる」ので介入は**副作用ゼロの構造保証**がある
    逃げ     … 「損を減らす」だけで**正解が証明できない**。逃げは打点を捨てる
               （実測: 交代による打点低下の中央値 60＝みつあめ2発ぶん）

したがって本モジュールは**リーサルより厳しく絞る**。判定条件は
`results/prereg/2026-08-11_escape-override.yaml` で確定済みで、**後付けの調整は禁止**。

    (1) threat_bound(obs).ko_now            束縛で今のバトル場は確実に落ちる
    (2) あるベンチ i で交代すれば確実には落ちない
    (3) 保守化ゲート: (1)(2) に has_unknown が混じらない（混じれば**逃げない**）
    (4) 損失閾値: prize_value >= 2（ex以上） または 積んだ実効エネ >= 3
    (5) 交代先は「安全な候補のうち交代後の最大打点が最大」（打点損失を最小化）
    (6) 確定リーサルが今あるなら**逃げない**（勝ちを捨てない）

**攻撃・進化・装着・ボス・サポートには一切介入しない。** にげるとその従属決定
（捨てエネ・昇格先）だけを触る。

脅威の束縛は C7 所有の `attack_table.threat_bound`（`main_bound` 側）、
反実仮想盤面は C1 所有の `tier2_lethal.obs_with_my_active`（T23・D28）を使う。
どちらも読み取り専用の import で、同機能を再実装しない。
"""

from __future__ import annotations

from typing import Any

from . import lethal_oracle as LO
from . import lethal_override as OV
from . import tier2_lethal as T2

#: 損失閾値（事前登録で確定・変更禁止）
MIN_PRIZE_VALUE = 2       # ex 以上
MIN_ENERGY = 3            # 積んだ実効エネ


class EscapeOverride(OV.LethalOverride):
    """逃げだけを差し込むフック。**試合ごとに作り直すこと**。

    `LethalOverride` から受け継ぐのは
    「捨てエネの逐次選択」「昇格先の執行」「例外時は教師」「介入の全記録」の4点。
    発火判断（`_main_step`）とボス対象の扱い（`_switch_step`）は差し替える。
    """

    def __init__(self, enabled: bool = True, shield_lookup: Any = None,
                 min_prize: int = MIN_PRIZE_VALUE,
                 min_energy: int = MIN_ENERGY) -> None:
        super().__init__(enabled=enabled, shield_lookup=shield_lookup)
        self.min_prize = int(min_prize)
        self.min_energy = int(min_energy)
        #: 保守化ゲートの発火記録（REV:24 条件2・報告必須）
        self.gate = {"candidates": 0, "unknown_skipped": 0,
                     "no_safe_bench": 0, "below_threshold": 0,
                     "lethal_first": 0, "fired": 0}

    # ------------------------------------------------------------- MAIN の判断
    def _main_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        # 教師が**このターンを閉じよう**としている瞬間だけ評価する。
        # 組み立て中に割り込むと教師の簿記を壊す（リーサル側で確立した設計）。
        closing = any(OV._opt_type(opts[i]) in (OV.OPT_ATTACK, OV.OPT_END_TURN)
                      for i in view.chosen if i < len(opts))
        if not closing:
            return None
        idx = next((i for i, o in enumerate(opts)
                    if OV._opt_type(o) == OV.OPT_RETREAT), None)
        if idx is None:
            return None
        ok, _why = T2.can_retreat(obs)
        if not ok:
            return None

        from . import attack_table as AT
        b0 = AT.threat_bound(obs)
        if not b0.get("ko_now"):
            return None                       # (1) 落ちないなら逃げる理由が無い
        self.gate["candidates"] += 1
        if b0.get("has_unknown"):
            # (3) 未知が混じる＝「確実に落ちる」を主張できない。**逃げない**。
            # 被覆不足は「逃げ損ね」にしかならず「誤って逃げる」を作らない。
            self.gate["unknown_skipped"] += 1
            return None

        me, ps, op = OV._my(obs)
        active = (ps.get("active") or [None])[0]
        if active is None:
            return None
        # (6) 今このターン勝てるなら逃げない（勝ちを捨てない）
        try:
            if LO.lethal(obs, shield_lookup=self.shield_lookup).get(
                    "certain_lethal_strict"):
                self.gate["lethal_first"] += 1
                return None
        except Exception:                      # noqa: BLE001
            pass
        # (4) 損失閾値
        prize = LO.prize_value(int(active.get("id", 0)))
        energy = len(active.get("energies") or [])
        if not (prize >= self.min_prize or energy >= self.min_energy):
            self.gate["below_threshold"] += 1
            return None

        # (2)(5) 安全なベンチのうち、交代後の最大打点が最大のものを選ぶ
        opp_active = (op.get("active") or [None])[0]
        sh = (int(self.shield_lookup(opp_active.get("serial")))
              if (self.shield_lookup and opp_active) else 0)
        bench = [b for b in (ps.get("bench") or []) if b]
        best: tuple[int, int, dict] | None = None
        unknown_seen = False
        for bi in range(len(bench)):
            nxt = T2.obs_with_my_active(obs, bi)
            bb = AT.threat_bound(nxt)
            if bb.get("has_unknown"):
                unknown_seen = True
                continue
            if bb.get("ko_now"):
                continue                       # そこへ逃げても落ちる
            dmg = 0
            if opp_active is not None:
                dmg = max((LO.damage_against(a, nxt, opp_active, False, shield=sh)
                           for a in LO.usable_attacks(nxt)), default=0)
            if best is None or dmg > best[1]:
                best = (bi, dmg, bb)
        if best is None:
            self.gate["unknown_skipped" if unknown_seen
                      else "no_safe_bench"] += 1
            return None

        bi, dmg, bb = best
        cards, _ = LO._tables()
        bcd = cards.get(int(bench[bi].get("id", 0)))
        self._plan = {"bench_index": bi,
                      "promoted": bcd.name if bcd else "?",
                      "turn": self._turn}
        self.gate["fired"] += 1
        self._forced_this_turn += 1
        return self._record(view, "e_retreat", [idx], {
            "threat_now": b0.get("max_now"), "my_hp": b0.get("my_active_hp"),
            "loss_prize": prize, "loss_energy": energy,
            "to_bench": bi, "promoted": self._plan["promoted"],
            "damage_after": dmg, "threat_after": bb.get("max_now")})

    # --------------------------------------------------- ctx=3 は自分側のみ扱う
    def _switch_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        """にげた後の昇格だけを執行する。**ボスの対象選択には触らない**。

        親クラスは ctx=3 の相手側（＝ボス対象）も差し替えるが、
        逃げルールの指令は「ボスには絶対に触らない」なので無効化する。
        """
        me, _ps, _op = OV._my(obs)
        mine = all(int((o or {}).get("playerIndex", -1)) == me for o in opts)
        if not mine:
            return None
        return super()._switch_step(view, obs, opts)
