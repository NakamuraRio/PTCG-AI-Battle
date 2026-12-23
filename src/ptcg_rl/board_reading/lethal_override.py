"""フェーズ5b T17: 教師ルールベースに **確定リーサル・オーバーライド** を被せるラッパ。

学習を挟まずに「オラクルが見つけた確定リーサルを実際に執行したら勝率がどれだけ動くか」
を直接測るための装置。`layer3/carrier.py` の強制 hook（C5 所有・読み取り専用で import）
に差す `Callable[[DecisionView], list[int] | None]` として使う。

設計の芯: **介入は最小限**にする
--------------------------------
毎決定でオラクルを回して片っ端から差し替えると、教師の簿記（ルールベースはモジュール
全域変数で状態を持つ）と盤面がずれ、勝てるはずの試合を落とす。そこで介入の発火点を
**「教師がそのターンを閉じようとした瞬間」** に絞る:

  (a) 即攻撃      … 今この場で確定リーサルの技が撃てる。勝てば即終局なので副作用が無く、
                     教師が何を選んでいようと即座に奪ってよい
  (b) 閉包リーサル … 装着すれば勝てる。教師が「攻撃 or 終了」を選んだ＝このターンを
                     閉じる瞬間にだけ、装着/特性を1手ぶん差し込む。engine は装着ごとに
                     MAIN を返すので、次の決定で再評価して (a) に落ちるまで繰り返す
  (c) 交代リーサル … にげれば勝てる。同じく閉じる瞬間にだけ にげるを差し込み、
                     続く捨てエネ・昇格先の従属決定を計画どおり執行する
  (d) ボス対象    … 教師がボスの指令を打った後の対象選択で、確定リーサル対象がいれば
                     そちらへ差し替える（教師のボスを打つ判断自体には介入しない）

**可能リーサル（コイン依存・引き次第）には一切介入しない。** 介入するのは
`lethal_oracle` / `tier2_lethal` が「確定」と言った経路だけ。

文脈ID・選択肢型は**すべて実測で同定**した（コードを読んで推測しない）。
`ctx=3` は「にげる後の昇格」と「ボスの対象選択」の**両方**に使われており、
判別子は `option.playerIndex == current.yourIndex` か否か。200試合の実測で
にげる由来 141 件が全て playerIndex==自分、ボス由来 130 件が全て playerIndex==相手、
交差 0 件で完全に分離した。
"""

from __future__ import annotations

from typing import Any, Callable

from . import lethal_oracle as LO
from . import tier2_lethal as T2

# --------------------------------------------------------------- 実測で同定した定数

CTX_MAIN = 0
CTX_SWITCH = 3              # にげる後の昇格(playerIndex==自分) / ボス対象(==相手)
CTX_TO_ACTIVE = 4           # KO後の昇格
CTX_DISCARD_ENERGY = 30     # にげるコストで捨てるエネの選択（コスト回だけ連続する）

OPT_PLAY_CARD = 7           # 手札からカードを出す（サポート/スタジアム/たね）
OPT_ATTACH = 8              # 手札のエネを場に付ける（area=2手札 → inPlayArea 4活/5ベ）
OPT_EVOLVE = 9
OPT_ABILITY = 10            # 場のポケモンの特性（area=4活/5ベ, index）
OPT_RETREAT = 12
OPT_ATTACK = 13             # {"type":13,"attackId":…}
OPT_END_TURN = 14

AREA_HAND = 2
AREA_ACTIVE = 4
AREA_BENCH = 5

#: 1ターンに差し込む強制手数の上限。これを超えたらそのターンは介入を諦めて
#: 教師に返す（閉包が実は詰まっていた場合に無限ループしないための安全弁）。
MAX_FORCED_STEPS_PER_TURN = 12


def _opt_type(o: Any) -> int:
    return int((o or {}).get("type", -1))


def _my(obs: dict) -> tuple[int, dict, dict]:
    cur = obs["current"]
    me = int(cur["yourIndex"])
    return me, cur["players"][me], cur["players"][1 - me]


class LethalOverride:
    """1試合ぶんの状態を持つ強制 hook。**試合ごとに作り直すこと**。

    `enabled=False` にすると常に None を返す（＝教師そのまま）。OFF 時の
    教師同一性（分岐0）を測るための不変条件チェックに使う。
    """

    def __init__(self, enabled: bool = True,
                 shield_lookup: Callable[[Any], int] | None = None) -> None:
        self.enabled = bool(enabled)
        #: 相手が張った自己軽減（Frost Barrier 等）は**観測に載らない**。
        #: レベル1が 99.63% → 100.00% になったのはこれを公開ログから復元してから。
        #: 渡されなければ hook 自身が `obs["logs"]` を食って追跡する
        #: （渡し忘れると打点をちょうど軽減量ぶん過大評価し、
        #: 「打点300 vs HP300」型の偽陽性を作る）。
        self._explicit_shield = shield_lookup
        self._shield: LO.SelfShieldTracker | None = None
        self.log: list[dict] = []
        self._plan: dict | None = None       # にげる計画（従属決定の執行に使う）
        self._turn = -1
        self._forced_this_turn = 0
        self._given_up_turns: set[int] = set()

    # ------------------------------------------------------------------ 記録
    def _record(self, view: Any, kind: str, forced: list[int],
                detail: dict | None = None) -> list[int]:
        self.log.append({
            "decision": int(getattr(view, "index", -1)),
            "turn": int(getattr(view, "turn", -1)),
            "context": int(getattr(view, "context", -1)),
            "kind": kind,
            "teacher": list(getattr(view, "chosen", []) or []),
            "forced": list(forced),
            "detail": detail or {},
        })
        return forced

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.log:
            out[r["kind"]] = out.get(r["kind"], 0) + 1
        return out

    # ------------------------------------------------------------------ 本体
    @property
    def shield_lookup(self) -> Callable[[Any], int] | None:
        if self._explicit_shield is not None:
            return self._explicit_shield
        return self._shield.reduction_for if self._shield else None

    def _feed_logs(self, view: Any, obs: dict) -> None:
        """公開ログの**差分**を自己軽減追跡器に流す。

        `obs["logs"]` はその視点が前回観測して以降の新着ぶんだけ入っている
        （`rollout.TimelineRecorder` の位置合わせと同じ前提）。hook は自分の決定でしか
        呼ばれないので、ここで流せば相手の攻撃イベントも漏れなく通る。
        """
        if self._explicit_shield is not None:
            return
        if self._shield is None:
            self._shield = LO.SelfShieldTracker(int(getattr(view, "side", 0)))
        for ev in (obs.get("logs") or []):
            self._shield.feed(ev)

    def __call__(self, view: Any) -> list[int] | None:
        if not self.enabled:
            return None
        obs = view.obs
        cur = obs.get("current") or {}
        if not cur.get("players"):
            return None
        self._feed_logs(view, obs)
        opts = (obs.get("select") or {}).get("option") or []
        if not opts:
            return None

        turn = int(cur.get("turn", 0) or 0)
        if turn != self._turn:
            self._turn = turn
            self._forced_this_turn = 0
            self._plan = None

        ctx = int(view.context)
        try:
            if ctx == CTX_DISCARD_ENERGY:
                return self._discard_step(view, obs, opts)
            if ctx == CTX_SWITCH:
                return self._switch_step(view, obs, opts)
            if ctx == CTX_MAIN:
                return self._main_step(view, obs, opts)
        except Exception as exc:                      # noqa: BLE001
            # オラクルが落ちても対局は続ける（教師にそのまま返す）。
            # 握り潰さずに件数を残す — 落ちた回数はゲートで確認する。
            self.log.append({"decision": int(getattr(view, "index", -1)),
                             "turn": turn, "context": ctx, "kind": "error",
                             "teacher": list(view.chosen or []), "forced": [],
                             "detail": {"exc": f"{type(exc).__name__}: {exc}"}})
        return None

    # ------------------------------------------------------------- MAIN の判断
    def _main_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        # (a) 今すぐ勝てる技があるなら、教師が何をしようとしていても奪う。
        #     勝てばそこで終局するので、教師の簿記が壊れる心配が無い。
        win = self._winning_attack(obs, opts)
        if win is not None:
            idx, info = win
            if list(view.chosen) == [idx]:
                return None                    # 教師が既に同じ手 → 介入しない
            return self._record(view, "a_attack_now", [idx], info)

        if self._turn in self._given_up_turns:
            return None
        # 教師が**このターンを閉じよう**としているか（攻撃 or 終了）。
        # 閉じないなら教師の組み立てを邪魔しない。
        closing = any(_opt_type(opts[i]) in (OPT_ATTACK, OPT_END_TURN)
                      for i in view.chosen if i < len(opts))
        if not closing:
            return None
        if self._forced_this_turn >= MAX_FORCED_STEPS_PER_TURN:
            self._given_up_turns.add(self._turn)
            return None

        # (b) 装着すれば勝てる（確定閉包）→ 加速を1手ぶん差し込む
        step = self._closure_step(obs, opts)
        if step is not None:
            idx, info = step
            self._forced_this_turn += 1
            return self._record(view, "b_closure_step", [idx], info)

        # (c) にげれば勝てる → にげるを差し込み、従属決定の計画を持つ
        rt = self._retreat_step(obs, opts)
        if rt is not None:
            idx, info = rt
            self._forced_this_turn += 1
            return self._record(view, "c_retreat", [idx], info)
        return None

    # ------------------------------------------------------------ (a) 即攻撃
    def _winning_attack(self, obs: dict, opts: list) -> tuple[int, dict] | None:
        """今の盤面で**確定リーサル**になる攻撃の選択肢番号。

        条件は `lethal_oracle.lethal` の certain_strict と同じ:
        打点 ≥ HP ∧ 防御効果なし ∧ そのKOで取れるサイド ≥ 自分の残りサイド。
        """
        me, ps, op = _my(obs)
        my_prizes = len(ps.get("prize") or [])
        if my_prizes <= 0:
            return None
        arr = op.get("active") or []
        defender = arr[0] if arr else None
        if defender is None:
            return None
        hp = int(defender.get("hp") or 0)
        if hp <= 0:
            return None
        gain = LO.effective_prize_gain(defender)
        if gain < my_prizes:
            return None
        my_arr = ps.get("active") or []
        attacker = my_arr[0] if my_arr else None
        if attacker is None:
            return None
        sh = int(self.shield_lookup(defender.get("serial"))) \
            if self.shield_lookup else 0
        best: tuple[int, dict] | None = None
        for i, o in enumerate(opts):
            if _opt_type(o) != OPT_ATTACK:
                continue
            aid = int(o.get("attackId", 0))
            dmg = LO.damage_against(aid, obs, defender, False, shield=sh)
            if dmg < hp:
                continue
            if LO._defensive_shield(defender, int(attacker.get("id", 0)),
                                    dmg, obs=obs) is not None:
                continue
            info = {"attack_id": aid, "damage": dmg, "target_hp": hp,
                    "prize_gain": gain, "my_prizes": my_prizes}
            if best is None or dmg > best[1]["damage"]:
                best = (i, info)
        return best

    # -------------------------------------------------------- (b) 閉包リーサル
    def _closure_step(self, obs: dict, opts: list) -> tuple[int, dict] | None:
        """装着で届く確定リーサルがあるなら、加速を1手ぶん進める選択肢を返す。

        1手進めるたびに engine が MAIN を返すので、次の決定でまた評価される。
        全部を先に計画せず**毎回作り直す**ことで、途中でずれても自己修復する。
        """
        res = LO.lethal(obs, shield_lookup=self.shield_lookup)
        if not res.get("certain_lethal"):
            return None
        route = None
        for r in res.get("routes") or []:
            if r.get("certain_closure") and not r.get("needs_boss"):
                route = r
                break
        if route is None:
            return None

        # 加速の優先順: ①特性（無料・手札を消費しない） ②手札の草エネを場に付ける。
        # みつあめストームは**場の草エネ総数**で伸びるので、付け先はどこでもよい。
        for i, o in enumerate(opts):
            if _opt_type(o) == OPT_ABILITY and self._is_energy_ability(obs, o):
                return i, {"via": "ability", "route": route}
        for want_area in (AREA_ACTIVE, AREA_BENCH):
            for i, o in enumerate(opts):
                if _opt_type(o) != OPT_ATTACH:
                    continue
                if int(o.get("inPlayArea", -1)) != want_area:
                    continue
                return i, {"via": "attach", "area": want_area, "route": route}
        return None

    def _is_energy_ability(self, obs: dict, o: dict) -> bool:
        """その特性がエネ加速か（じゅくせいチャージ / みどりのまい）。

        カード知識ベース正典の記載に対応する ID だけを許可する。
        キチキギスex の特性は**ドロー**なので加速には数えない
        （引き次第＝確定でないものを確定側に混ぜない）。
        """
        me, ps, _ = _my(obs)
        area = int(o.get("area", -1))
        arr = (ps.get("active") or []) if area == AREA_ACTIVE \
            else (ps.get("bench") or [])
        j = int(o.get("index", -1))
        if not (0 <= j < len(arr)) or not arr[j]:
            return False
        return int(arr[j].get("id", 0)) in (LO.HYDRAPPLE_EX, LO.OGERPON_EX)

    # -------------------------------------------------------- (c) 交代リーサル
    def _retreat_step(self, obs: dict, opts: list) -> tuple[int, dict] | None:
        idx = next((i for i, o in enumerate(opts)
                    if _opt_type(o) == OPT_RETREAT), None)
        if idx is None:
            return None
        rr = T2.retreat_lethal(obs, shield_lookup=self.shield_lookup)
        if not rr.get("lethal"):
            return None
        best = rr.get("best") or {}
        self._plan = {"bench_index": int(best.get("bench_index", -1)),
                      "promoted": best.get("promoted"),
                      "turn": self._turn}
        return idx, {"via": "retreat", "route": best,
                     "retreat_cost": rr.get("retreat_cost")}

    # --------------------------------------------------- にげるの従属決定を執行
    def _discard_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        """捨てエネの選択。**1枚ずつ**聞かれるので毎回その場で最適な1枚を選ぶ。

        支払いは1枚=1（おいしげるの倍化は支払いに乗らない・実測）なので、
        枚数は選べない。選べるのは「どれを捨てるか」だけで、
        失う実効草エネが最小のカード＝非草を優先するのが厳密最適。
        """
        if self._plan is None or self._plan.get("turn") != self._turn:
            return None
        me, ps, _ = _my(obs)
        arr = ps.get("active") or []
        if not arr or not arr[0]:
            return None
        plan = T2.plan_retreat_discard(arr[0], 1, LO.meganium_in_play(ps))
        if not plan or not plan["discard"]:
            return None
        pick = int(plan["discard"][0])
        cs = [c for c in (arr[0].get("energyCards") or []) if c]
        # **実測**: 捨てエネ選択の選択肢が持つのは `index` ではなく `energyIndex`。
        # `index` は場の位置（0=バトル場）で全選択肢が同じ値になるため、
        # そちらを見ると常に候補が見つからない。
        cand = [i for i, o in enumerate(opts)
                if int(o.get("energyIndex", -1)) == pick]
        if not cand or pick >= len(cs):
            return None
        if list(view.chosen) == [cand[0]]:
            return None
        return self._record(view, "c_discard", [cand[0]],
                            {"grass_lost": plan["grass_lost"]})

    def _switch_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        """ctx=3 の二役を playerIndex で判別して処理する。

        playerIndex == 自分 → にげた後の昇格先（計画どおりのベンチを出す）
        playerIndex != 自分 → ボスの指令の対象（確定リーサル対象へ差し替える＝(d)）
        """
        me, ps, op = _my(obs)
        mine = all(int((o or {}).get("playerIndex", -1)) == me for o in opts)
        if mine:
            if self._plan is None or self._plan.get("turn") != self._turn:
                return None
            want = int(self._plan.get("bench_index", -1))
            for i, o in enumerate(opts):
                if int(o.get("area", -1)) == AREA_BENCH \
                        and int(o.get("index", -1)) == want:
                    if list(view.chosen) == [i]:
                        return None
                    return self._record(view, "c_promote", [i],
                                        {"promoted": self._plan.get("promoted")})
            return None
        return self._boss_target(view, obs, opts)

    # ---------------------------------------------------------- (d) ボス対象
    def _boss_target(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        """教師がボスを打った後の対象選択だけを、確定リーサル対象へ寄せる。

        ボスを打つか否かの判断自体には介入しない（指令どおり対象のみ）。
        """
        me, ps, op = _my(obs)
        my_prizes = len(ps.get("prize") or [])
        if my_prizes <= 0:
            return None
        my_arr = ps.get("active") or []
        attacker = my_arr[0] if my_arr else None
        if attacker is None:
            return None
        bench = op.get("bench") or []
        usable = LO.usable_attacks(obs)
        if not usable:
            return None
        best: tuple[int, dict] | None = None
        for i, o in enumerate(opts):
            if int(o.get("area", -1)) != AREA_BENCH:
                continue
            j = int(o.get("index", -1))
            if not (0 <= j < len(bench)) or not bench[j]:
                continue
            tgt = bench[j]
            hp = int(tgt.get("hp") or 0)
            gain = LO.effective_prize_gain(tgt)
            if hp <= 0 or gain < my_prizes:
                continue
            sh = int(self.shield_lookup(tgt.get("serial"))) \
                if self.shield_lookup else 0
            # 引きずり出した**後**の盤面で測る（`obs_with_opponent_active` の
            # docstring にある通り、前の盤面で測ると出ない打点を確定と誤る）
            board = LO.obs_with_opponent_active(obs, j)
            dmg = max((LO.damage_against(a, board, tgt, False, shield=sh)
                       for a in usable), default=0)
            if dmg < hp:
                continue
            if LO._defensive_shield(tgt, int(attacker.get("id", 0)),
                                    dmg, obs=board) is not None:
                continue
            info = {"target_id": int(tgt.get("id", 0)), "damage": dmg,
                    "target_hp": hp, "prize_gain": gain}
            if best is None or dmg > best[1]["damage"]:
                best = (i, info)
        if best is None:
            return None
        if list(view.chosen) == [best[0]]:
            return None
        return self._record(view, "d_boss_target", [best[0]], best[1])
