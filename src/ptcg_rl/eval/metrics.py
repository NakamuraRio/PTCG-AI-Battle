"""試合ログからのコア指標収集（デッキ非依存）＋デッキ別プラグイン。

なぜ勝率だけでは足りないか
--------------------------
勝率は「そのエージェントが何をしたか」を1bit に潰した要約でしかない。
同じ勝率でも「サイドを取り切って勝った」のか「相手のデッキ切れで拾った」のかは
まったく別の実力であり、変更の是非を判断する材料にならない。
実際、当プロジェクトではローカル勝率と Kaggle LB の不整合が繰り返し観測されている
（同一ファイルで LB が 42〜59pt 動く / 軸跨ぎは無相関）。

そこで評価の一次情報を **勝敗ではなく行動そのもの** に置く。本モジュールは
1試合の観測ストリームから、どのデッキでも意味を持つコア指標を機械的に抽出する。

イベント統合の契約
------------------
`obs["logs"]` は「その obs の視点プレイヤーが前回観測して以降の増分」であり、
両プレイヤーの obs を素朴に連結すると約2倍に重複する。視点ごとの観測位置を
持てば `新規分 = logs[(全体位置 - _pos[視点]):]` で厳密に統合できる
（scripts/analyze_battle_logs.py で検証済みの方式をそのまま踏襲）。

使い方
------
    rec = GameMetrics(learner_side=0)
    obs = game.reset(); rec.ingest(obs)
    while not game.is_terminal():
        if game.acting_player == learner:
            a = policy(obs); rec.observe_decision(obs, a); obs = game.step(a)
        else:
            obs = game.step(opp(obs))
        rec.ingest(obs)
    m = rec.finalize(winner=game.winner(), turns=..., steps=...)

デッキ別プラグイン
------------------
`decks/<Deck>/eval_plugin.py` に以下を置くと自動で合流する（無ければコアのみ）。

    NAME = "HydrappleCoronel"
    DIRECTIONS = {"R1_teal_dance_rate": "up", ...}   # 事前登録の既定方向（任意）
    def create(ctx: dict) -> Recorder:               # ctx: {"learner": int, "deck": [int]}
        ...
    # Recorder は ingest(obs) / observe_decision(obs, chosen) / finalize() -> dict を持つ
    # finalize() の返す辞書のキーはそのまま指標名になる（衝突回避のため接頭辞推奨）
"""
from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

# ---- SDK 列挙（cg/api.py と同値。import 順に依存しないよう定数で持つ） ----
LOG_TURN_START, LOG_TURN_END = 2, 3
LOG_DRAW, LOG_MOVE_CARD = 4, 6
LOG_PLAY, LOG_ATTACH, LOG_EVOLVE = 10, 11, 12
LOG_ATTACK, LOG_HP_CHANGE, LOG_RESULT = 15, 16, 23

OPT_PLAY, OPT_ATTACH, OPT_EVOLVE = 7, 8, 9
OPT_ABILITY, OPT_RETREAT, OPT_ATTACK, OPT_END = 10, 12, 13, 14

CTX_MAIN = 0
AREA_HAND, AREA_ACTIVE, AREA_BENCH = 2, 4, 5
AREA_KEY = {1: "deck", 2: "hand", 3: "discard", 4: "active", 5: "bench",
            6: "prize", 7: "stadium", 8: "energy", 9: "tool",
            10: "preEvolution", 11: "player", 12: "looking"}

CT_POKEMON, CT_ITEM, CT_TOOL, CT_SUPPORTER, CT_STADIUM = 0, 1, 2, 3, 4
CT_BASIC_ENERGY, CT_SPECIAL_ENERGY = 5, 6

# RESULT ログの reason（api.py の定義）
REASON = {1: "サイド0", 2: "デッキ切れ", 3: "場のポケモン枯渇", 4: "カード効果"}


class Recorder(Protocol):
    def ingest(self, obs: dict) -> None: ...
    def observe_decision(self, obs: dict, chosen: list[int]) -> None: ...
    def finalize(self) -> dict: ...


# --------------------------------------------------------------------------- 補助

def _card_types() -> dict[int, int]:
    """cardId -> CardType。SDK 未ロード環境でも落ちないようにする。"""
    try:
        from ..envs import sdk_adapter
        return {c.cardId: int(c.cardType) for c in sdk_adapter.card_table().values()}
    except Exception:
        return {}


def _card_names() -> dict[int, str]:
    try:
        from ..envs import sdk_adapter
        return {c.cardId: c.name for c in sdk_adapter.card_table().values()}
    except Exception:
        return {}


def _mons(ps: dict) -> list[dict]:
    return [p for p in (ps.get("active") or []) if p] + [p for p in (ps.get("bench") or []) if p]


def _card_id_at(cur: dict, sel: dict, player: int, area: int, index: int) -> int:
    """選択肢が指す (area, index) のカードIDを引く（0=解決不能）。

    山札(area=1)は players 辞書に無く、開示された中身が `select["deck"]` に入る
    （features.py / eval_plugin.py と同じ扱い）。場のポケモンは Pokemon dataclass だが
    `id` に最上段の cardId が入るので同じ経路で読める。
    """
    key = AREA_KEY.get(int(area))
    if key is None:
        return 0
    if key == "deck":
        arr = sel.get("deck") or []
    elif key == "stadium":
        arr = cur.get("stadium") or []
    elif key == "looking":
        arr = cur.get("looking") or []
    else:
        players = cur.get("players") or []
        if not 0 <= player < len(players):
            return 0
        arr = players[player].get(key) or []
    if not 0 <= int(index) < len(arr):
        return 0
    card = arr[int(index)]
    return int(card.get("id", 0) or 0) if card else 0


def _active_intact(ps: dict) -> bool | None:
    """自分のバトル場が無傷（HP満タン）か。場が空 or 情報欠落なら None。"""
    act = (ps.get("active") or [None])[0]
    if not act:
        return None
    hp, mx = act.get("hp"), act.get("maxHp")
    if hp is None or mx is None or int(mx) <= 0:
        return None
    return int(hp) >= int(mx)


# --------------------------------------------------------------------------- コア

class GameMetrics:
    """1試合ぶんのコア指標。デッキ知識を一切使わない。"""

    def __init__(self, learner_side: int, plugin: Recorder | None = None) -> None:
        self.me = int(learner_side)
        self.opp = 1 - self.me
        self.plugin = plugin
        self.types = _card_types()

        # イベント統合
        self._pos = {0: 0, 1: 0}
        self._n_events = 0
        self.turn_now = 0
        self.first_player: int | None = None
        self.result_reason: int | None = None

        # 盤面時系列
        self.prize_taken_at: list[tuple[int, int, int]] = []   # (turn, 自取得, 相手取得)
        self.deck_min = {0: 60, 1: 60}
        self.hand_end_of_my_turn: list[int] = []
        self.bench_end_of_my_turn: list[int] = []
        self._last_turn_seen = -1

        # ログ由来
        self.dmg_dealt = 0
        self.dmg_taken = 0
        self.heal_self = 0
        self.attacks = {0: 0, 1: 0}
        self.attack_ids: Counter = Counter()          # 自分の attackId 使用回数
        self.use: dict[int, Counter] = {0: Counter(), 1: Counter()}  # PLAY/ATTACH/EVOLVE の cardId
        self.draws = {0: 0, 1: 0}
        self.ko_taken_by_me = 0      # 相手ポケモンが場から消えた回数（きぜつ）
        self.ko_taken_by_opp = 0
        self._in_play: dict[int, set[int]] = {0: set(), 1: set()}
        self.turn_starts = {0: 0, 1: 0}

        # 決定由来（自分の MAIN ターン単位）
        self._turn: dict[int, dict] = {}     # global turn -> ターン集計（MAIN のみ）
        self.decisions = 0

        # 特性使用のカード別内訳（2026-08-12 追加・デッキ非依存）
        self.ability_use: Counter = Counter()            # cardId -> 使用回数
        self._ability_turn_ids: dict[int, set[int]] = {}  # turn -> その番に使った cardId
        self._ability_avail_turn_ids: dict[int, set[int]] = {}  # turn -> 使えた cardId
        self._play_avail_turn_ids: dict[int, set[int]] = {}     # turn -> 出せた cardId
        self._play_turn_ids: dict[int, set[int]] = {}           # turn -> 実際に出した cardId

    # -------------------------------------------------- 観測（全 obs を一度ずつ）
    def ingest(self, obs: dict) -> None:
        cur = obs.get("current") or {}
        if not cur:
            return
        if self.first_player is None and int(cur.get("firstPlayer", -1)) in (0, 1):
            self.first_player = int(cur["firstPlayer"])
        viewer = int(cur.get("yourIndex", 0))

        logs = obs.get("logs") or []
        skip = max(0, min(self._n_events - self._pos[viewer], len(logs)))
        for log in logs[skip:]:
            self._on_log(log)
            self._n_events += 1
        self._pos[viewer] = self._n_events

        turn = int(cur.get("turn", 0) or 0)
        players = cur.get("players") or []
        if len(players) < 2:
            return
        me, opp = players[self.me], players[self.opp]

        for pi, ps in ((self.me, me), (self.opp, opp)):
            dc = ps.get("deckCount")
            if dc is not None:
                self.deck_min[pi] = min(self.deck_min[pi], int(dc))

        if turn >= 1:
            self.prize_taken_at.append(
                (turn, 6 - len(me.get("prize") or []), 6 - len(opp.get("prize") or [])))

        # 場のポケモン消失＝きぜつ。進化すると最上段の serial が変わるが、進化元は
        # `preEvolution` に残るため、「最上段 ∪ 進化元」の集合から消えたものだけを
        # きぜつとみなす（そうしないと進化のたびに誤カウントする）。
        for pi, ps in ((self.me, me), (self.opp, opp)):
            tops, alive = set(), set()
            for p in _mons(ps):
                s = p.get("serial")
                if s is None:
                    continue
                tops.add(int(s))
                alive.add(int(s))
                for pre in (p.get("preEvolution") or []):
                    if pre and pre.get("serial") is not None:
                        alive.add(int(pre["serial"]))
            gone = self._in_play[pi] - alive
            if gone and self._in_play[pi]:
                if pi == self.opp:
                    self.ko_taken_by_me += len(gone)
                else:
                    self.ko_taken_by_opp += len(gone)
            self._in_play[pi] = tops

        # 自分のターンの終わり際の手札/ベンチ（最後に観測した値で上書きされる）
        if self._is_my_turn(turn):
            hc = me.get("handCount")
            if hc is not None:
                if turn != self._last_turn_seen:
                    self.hand_end_of_my_turn.append(int(hc))
                    self.bench_end_of_my_turn.append(len(me.get("bench") or []))
                    self._last_turn_seen = turn
                else:
                    self.hand_end_of_my_turn[-1] = int(hc)
                    self.bench_end_of_my_turn[-1] = len(me.get("bench") or [])

        if self.plugin is not None:
            self.plugin.ingest(obs)

    def _on_log(self, log: dict) -> None:
        t = int(log.get("type", -1))
        pi = log.get("playerIndex")
        pi = int(pi) if pi is not None else None
        if t == LOG_TURN_START:
            self.turn_now += 1
            if pi is not None:
                self.turn_starts[pi] += 1
            return
        if t == LOG_RESULT:
            self.result_reason = log.get("reason")
            return
        if t == LOG_HP_CHANGE and pi is not None:
            v = int(log.get("value") or 0)
            if v < 0:
                if pi == self.opp:
                    self.dmg_dealt += -v
                else:
                    self.dmg_taken += -v
            elif v > 0 and pi == self.me:
                self.heal_self += v
            return
        if t == LOG_ATTACK and pi is not None:
            self.attacks[pi] += 1
            if pi == self.me and log.get("attackId"):
                self.attack_ids[int(log["attackId"])] += 1
            return
        if t == LOG_DRAW and pi is not None:
            self.draws[pi] += 1
            return
        if t in (LOG_PLAY, LOG_ATTACH, LOG_EVOLVE) and pi is not None and log.get("cardId"):
            self.use[pi][int(log["cardId"])] += 1
            return

    def _is_my_turn(self, turn: int) -> bool:
        if self.first_player is None or turn < 1:
            return False
        # turn=1 は先攻の1手目。奇数ターン＝先攻の手番。
        return (turn % 2 == 1) == (self.first_player == self.me)

    # -------------------------------------------------- 自分の決定
    def observe_decision(self, obs: dict, chosen: list[int]) -> None:
        self.decisions += 1
        cur = obs.get("current") or {}
        sel = obs.get("select") or {}
        turn = int(cur.get("turn", 0) or 0)
        opts = sel.get("option") or []
        ctx = int(sel.get("context", -1))
        me_state = (cur.get("players") or [{}, {}])[int(cur.get("yourIndex", self.me))]

        # ターン集計は MAIN のみで作る。相手ターン中の強制選択（きぜつ後の入替など）を
        # 混ぜると「行動0のターン」が水増しされ、pass率や機会率が壊れる。
        if ctx != CTX_MAIN:
            if self.plugin is not None:
                self.plugin.observe_decision(obs, chosen)
            return

        ts = self._turn.setdefault(turn, {
            "attack_avail": False, "attacked": False,
            "supporter_avail": False, "supporter_used": False,
            "attach_avail": False, "attach_used": False,
            "actions": 0, "attaches": 0, "evolves": 0, "abilities": 0,
            "retreats": 0, "plays": 0, "decisions": 0,
            # --- 2026-08-12 追加（人間ログLoRAライン: にげる関連） ---
            "retreat_avail": False,          # にげるが選択肢に並んだ
            "retreat_intact_avail": False,   # 並んだ時点でバトル場が無傷だった
            "retreat_intact": 0,             # 無傷のまま逃げた回数
        })
        ts["decisions"] += 1

        hand = me_state.get("hand") or []

        def hand_card_type(i: int | None) -> int | None:
            if i is None or i >= len(hand) or not hand[i]:
                return None
            return self.types.get(int(hand[i].get("id", -1)))

        # 「にげる」の機会と、その時点の自バトル場の傷み具合。
        # 分子（逃げた）と分母（逃げられた）を**同じ決定**から取ることで、
        # 母集団の食い違い（2026-08-11 D30 の罠）を避ける。
        intact = _active_intact(me_state)

        for o in opts:
            ot = o.get("type")
            if ot == OPT_ATTACK:
                ts["attack_avail"] = True
            elif ot == OPT_ATTACH:
                ts["attach_avail"] = True
            elif ot == OPT_RETREAT:
                ts["retreat_avail"] = True
                if intact:
                    ts["retreat_intact_avail"] = True
            elif ot == OPT_ABILITY:
                # 特性が「使える状態で並んだ」ターンをカード別に数える。
                # これが無いと「使った回数」が増減した理由を、機会の増減と
                # 判断の変化に切り分けられない。
                acid = _card_id_at(cur, sel, int(o.get("playerIndex")
                                                 if o.get("playerIndex") is not None
                                                 else cur.get("yourIndex", self.me)),
                                   int(o.get("area") or 0), int(o.get("index") or 0))
                if acid:
                    self._ability_avail_turn_ids.setdefault(turn, set()).add(acid)
            elif ot == OPT_PLAY and hand_card_type(o.get("index")) == CT_SUPPORTER:
                ts["supporter_avail"] = True

        # 手札から「出せた」札をカード別・ターン別に数える（機会の分母。2026-08-12 追加）。
        # 上のループに混ぜず独立させているのは、既存キーの計算に一切触れないため。
        for o in opts:
            if o.get("type") != OPT_PLAY:
                continue
            i_ = o.get("index")
            if i_ is None or not 0 <= int(i_) < len(hand) or not hand[int(i_)]:
                continue
            pcid = int(hand[int(i_)].get("id", 0) or 0)
            if pcid:
                self._play_avail_turn_ids.setdefault(turn, set()).add(pcid)

        for i in chosen:
            if i >= len(opts):
                continue
            ot = opts[i].get("type")
            if ot == OPT_END:
                continue
            ts["actions"] += 1
            if ot == OPT_ATTACK:
                ts["attacked"] = True
            elif ot == OPT_ATTACH:
                ts["attaches"] += 1
                ts["attach_used"] = True
            elif ot == OPT_EVOLVE:
                ts["evolves"] += 1
            elif ot == OPT_ABILITY:
                ts["abilities"] += 1
                # どのカードの特性かを記録する（デッキ非依存。デッキ固有の集計は
                # 呼び出し側が cardId で切り出す）。ABILITY は area/index で
                # 場のポケモンや手札のカードを指す。
                cid = _card_id_at(cur, sel, int(opts[i].get("playerIndex") if
                                                opts[i].get("playerIndex") is not None
                                                else cur.get("yourIndex", self.me)),
                                  int(opts[i].get("area") or 0),
                                  int(opts[i].get("index") or 0))
                if cid:
                    self.ability_use[cid] += 1
                    self._ability_turn_ids.setdefault(turn, set()).add(cid)
            elif ot == OPT_RETREAT:
                ts["retreats"] += 1
                if intact:
                    ts["retreat_intact"] += 1
            elif ot == OPT_PLAY:
                ts["plays"] += 1
                if hand_card_type(opts[i].get("index")) == CT_SUPPORTER:
                    ts["supporter_used"] = True

        # 実際に手札から出した札をカード別・ターン別に数える（2026-08-12 追加。
        # `_play_avail_turn_ids` と対になる分子。既存の chosen ループには触れず
        # 独立させることで、既存キーの計算に一切影響を与えない）。
        for i in chosen:
            if i >= len(opts) or opts[i].get("type") != OPT_PLAY:
                continue
            i_ = opts[i].get("index")
            if i_ is None or not 0 <= int(i_) < len(hand) or not hand[int(i_)]:
                continue
            pcid = int(hand[int(i_)].get("id", 0) or 0)
            if pcid:
                self._play_turn_ids.setdefault(turn, set()).add(pcid)

        if self.plugin is not None:
            self.plugin.observe_decision(obs, chosen)

    # -------------------------------------------------- 集計
    def finalize(self, winner: int, turns: int, steps: int) -> dict:
        me_taken = self.prize_taken_at[-1][1] if self.prize_taken_at else 0
        opp_taken = self.prize_taken_at[-1][2] if self.prize_taken_at else 0
        leads = [a - b for _, a, b in self.prize_taken_at]
        first_mine = next((t for t, a, _ in self.prize_taken_at if a >= 1), None)
        first_opp = next((t for t, _, b in self.prize_taken_at if b >= 1), None)

        win = int(winner == self.me)
        draw = int(winner < 0)
        reason = self.result_reason
        outcome = "draw" if draw else ("win" if win else "loss")

        # 自ターン数は TURN_START ログを正とする（決定の有無に依存しない）
        n_my_turns = self.turn_starts[self.me]
        my_turns = n_my_turns or 1
        tv = list(self._turn.values())
        atk_avail = sum(1 for t in tv if t["attack_avail"])
        sup_avail = sum(1 for t in tv if t["supporter_avail"])
        att_avail = sum(1 for t in tv if t["attach_avail"])

        def rate(num: int, den: int) -> float | None:
            return round(num / den, 6) if den else None

        # にげる・特性のターン単位集計（2026-08-12 追加）
        n_retreat_turns = sum(1 for t in tv if t["retreats"] > 0)
        n_intact_turns = sum(1 for t in tv if t["retreat_intact"] > 0)
        ret_avail = sum(1 for t in tv if t["retreat_avail"])
        ret_intact_avail = sum(1 for t in tv if t["retreat_intact_avail"])
        n_ability_turns = sum(1 for t in tv if t["abilities"] > 0)
        ability_turn_use: Counter = Counter()
        for ids in self._ability_turn_ids.values():
            for cid in ids:
                ability_turn_use[cid] += 1
        ability_avail_turn_use: Counter = Counter()
        for ids in self._ability_avail_turn_ids.values():
            for cid in ids:
                ability_avail_turn_use[cid] += 1
        play_avail_turn_use: Counter = Counter()
        for ids in self._play_avail_turn_ids.values():
            for cid in ids:
                play_avail_turn_use[cid] += 1
        play_turn_use: Counter = Counter()
        for ids in self._play_turn_ids.values():
            for cid in ids:
                play_turn_use[cid] += 1

        m: dict[str, Any] = {
            # --- 結果 ---
            "outcome": outcome,
            "win": win,
            "draw": draw,
            "result_reason": reason,
            "result_reason_name": REASON.get(int(reason)) if reason is not None else None,
            "end_class": self._end_class(outcome, reason, me_taken, opp_taken, leads),
            "went_first": int(self.first_player == self.me) if self.first_player is not None else None,
            # --- 試合の形 ---
            "turns_global": int(turns),
            "my_turns": n_my_turns,
            # 自分が MAIN の決定を1つ以上行ったターン数。既存の率指標
            # （attack_turn_rate / pass_turn_rate など）が暗黙に使っている分母を
            # 明示的に出す（2026-08-12 追加。率の再計算・検算のため）。
            "main_turns": len(tv),
            "steps": int(steps),
            "decisions": self.decisions,
            "decisions_per_my_turn": round(self.decisions / my_turns, 4),
            # --- サイドレース ---
            "prizes_taken": me_taken,
            "prizes_lost": opp_taken,
            "prize_diff": me_taken - opp_taken,
            "prizes_per_my_turn": round(me_taken / my_turns, 4),
            "max_prize_lead": max(leads) if leads else 0,
            "max_prize_deficit": -min(leads) if leads else 0,
            "first_prize_turn": first_mine,
            "opp_first_prize_turn": first_opp,
            "prize_race_won_first": (
                None if first_mine is None and first_opp is None
                else int((first_mine or 99) < (first_opp or 99))),
            # --- 攻撃とダメージ ---
            "attacks": self.attacks[self.me],
            "opp_attacks": self.attacks[self.opp],
            "attack_turn_rate": rate(sum(1 for t in tv if t["attacked"]), atk_avail),
            "attack_missed_turns": atk_avail - sum(1 for t in tv if t["attacked"]),
            # attack_turn_rate の分子と分母（2026-08-12 追加）。既存キーからは
            # 復元できない（率だけでは機会数が割り出せない）ので明示的に出す。
            "attack_turns": sum(1 for t in tv if t["attacked"]),
            "attack_avail_turns": atk_avail,
            "damage_dealt": self.dmg_dealt,
            "damage_taken": self.dmg_taken,
            "damage_per_attack": round(self.dmg_dealt / self.attacks[self.me], 2)
            if self.attacks[self.me] else None,
            "heal_self": self.heal_self,
            "ko_dealt": self.ko_taken_by_me,
            "ko_conceded": self.ko_taken_by_opp,
            # --- リソース運用 ---
            "supporter_turn_rate": rate(sum(1 for t in tv if t["supporter_used"]), sup_avail),
            "supporter_wasted_turns": sup_avail - sum(1 for t in tv if t["supporter_used"]),
            "attach_turn_rate": rate(sum(1 for t in tv if t["attach_used"]), att_avail),
            "attach_missed_turns": att_avail - sum(1 for t in tv if t["attach_used"]),
            "attaches": sum(t["attaches"] for t in tv),
            "evolves": sum(t["evolves"] for t in tv),
            "abilities": sum(t["abilities"] for t in tv),
            "retreats": sum(t["retreats"] for t in tv),
            "plays": sum(t["plays"] for t in tv),
            # --- にげる（2026-08-12 追加・人間ログLoRAライン） ---
            # 率の分母は「自MAINターン数」= len(tv)。既存の pass_turn_rate と同じ流儀。
            # 分母0（自分のMAIN決定が一度も無い試合）では None を返す。
            "retreat_turns": n_retreat_turns,
            "retreat_turn_rate": rate(n_retreat_turns, len(tv)),
            "retreat_avail_turns": ret_avail,
            "retreat_take_rate": rate(n_retreat_turns, ret_avail),
            "retreat_intact": sum(t["retreat_intact"] for t in tv),
            "retreat_intact_turns": n_intact_turns,
            "retreat_intact_turn_rate": rate(n_intact_turns, len(tv)),
            "retreat_intact_avail_turns": ret_intact_avail,
            "retreat_intact_take_rate": rate(n_intact_turns, ret_intact_avail),
            "retreat_intact_share": rate(sum(t["retreat_intact"] for t in tv),
                                         sum(t["retreats"] for t in tv)),
            # --- 特性（2026-08-12 追加） ---
            "ability_turns": n_ability_turns,
            "ability_turn_rate": rate(n_ability_turns, len(tv)),
            "ability_use": {str(k): v for k, v in self.ability_use.items()},
            "ability_turn_use": {str(k): v for k, v in ability_turn_use.items()},
            "ability_avail_turn_use": {str(k): v
                                       for k, v in ability_avail_turn_use.items()},
            "play_avail_turn_use": {str(k): v for k, v in play_avail_turn_use.items()},
            "play_turn_use": {str(k): v for k, v in play_turn_use.items()},
            "actions_per_my_turn": round(sum(t["actions"] for t in tv) / my_turns, 4),
            "pass_turn_rate": rate(sum(1 for t in tv if t["actions"] == 0), len(tv)),
            # pass_turn_rate の分子（2026-08-12 追加）。率だけでは分子を復元できず、
            # 非退行ガードをプール比で検算できないため明示的に出す。
            "pass_turns": sum(1 for t in tv if t["actions"] == 0),
            "draws": self.draws[self.me],
            "hand_end_mean": round(sum(self.hand_end_of_my_turn) / len(self.hand_end_of_my_turn), 3)
            if self.hand_end_of_my_turn else None,
            "bench_end_mean": round(sum(self.bench_end_of_my_turn) / len(self.bench_end_of_my_turn), 3)
            if self.bench_end_of_my_turn else None,
            # --- デッキ枯渇（LO）リスク ---
            "my_deck_min": self.deck_min[self.me],
            "opp_deck_min": self.deck_min[self.opp],
            "deckout_loss": int(outcome == "loss" and reason == 2),
            "deckout_win": int(outcome == "win" and reason == 2),
            "benchout_loss": int(outcome == "loss" and reason == 3),
            "benchout_win": int(outcome == "win" and reason == 3),
            # --- カード使用（後段で使用率に変換） ---
            "card_use": {str(k): v for k, v in self.use[self.me].items()},
            "opp_card_use": {str(k): v for k, v in self.use[self.opp].items()},
            "attack_use": {str(k): v for k, v in self.attack_ids.items()},
        }
        if self.plugin is not None:
            try:
                m.update(self.plugin.finalize())
            except Exception as e:  # プラグイン不具合でコア測定を落とさない
                m["plugin_error"] = f"{type(e).__name__}: {e}"
        return m

    @staticmethod
    def _end_class(outcome: str, reason: int | None, taken: int, lost: int,
                   leads: list[int]) -> str:
        """勝ち方/負け方の分類。デッキ非依存の粒度に留める。"""
        if outcome == "draw":
            return "引き分け"
        side = "勝ち" if outcome == "win" else "負け"
        if reason == 2:
            return f"{side}:デッキ切れ"
        if reason == 3:
            return f"{side}:場のポケモン枯渇"
        if reason == 4:
            return f"{side}:カード効果"
        # reason == 1（サイド0）＝通常のサイドレース決着
        if outcome == "win":
            if lost <= 1:
                return "勝ち:圧勝(被サイド1以下)"
            if leads and min(leads) <= -2:
                return "勝ち:逆転(一時2枚以上ビハインド)"
            return "勝ち:サイドレース"
        if taken <= 1:
            return "負け:一方的(取得サイド1以下)"
        if leads and max(leads) >= 2:
            return "負け:逆転され(一時2枚以上リード)"
        return "負け:サイドレース"


# --------------------------------------------------------------------------- プラグイン

def load_plugin(deck_dir: str | Path | None, ctx: dict) -> tuple[Recorder | None, dict]:
    """`decks/<Deck>/eval_plugin.py` を読み、Recorder と DIRECTIONS を返す。

    見つからない/読めない場合は (None, {}) を返す（コア指標だけで評価は成立する）。
    """
    if not deck_dir:
        return None, {}
    path = Path(deck_dir) / "eval_plugin.py"
    if not path.exists():
        return None, {}
    spec = importlib.util.spec_from_file_location(f"_eval_plugin_{Path(deck_dir).name}", path)
    if spec is None or spec.loader is None:
        return None, {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    directions = dict(getattr(mod, "DIRECTIONS", {}) or {})
    creator = getattr(mod, "create", None)
    return (creator(ctx) if creator else None), directions


# --------------------------------------------------------------------------- 名前解決

def card_name_map() -> dict[str, str]:
    """"cardId文字列" -> カード名。レポート表示用。"""
    return {str(k): v for k, v in _card_names().items()}


def attack_name_map() -> dict[str, str]:
    try:
        from ..envs import sdk_adapter
        return {str(a.attackId): a.name for a in sdk_adapter.attack_table().values()}
    except Exception:
        return {}
