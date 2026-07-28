#!/usr/bin/env python
"""現行ベストDragapultエージェントの対戦ログ大量採取＋ドメイン指標の定量集計。

目的:
  soft_ppo_best.pt (userdeck_ppo2m) を4ルールベース各N戦（先後交互）で走らせ、
  「ドラパルト＋マシマシラの正しい戦い方」をどこまで再現できているかを
  ドメイン指標（展開・攻撃・マシマシラ運用・リソース・敗因）で数値化する。

出力:
  - logs/battle_logs_userdeck_2m.jsonl : 全決定の構造化ログ（後段の質的分析用）
      1行 = 1意思決定。game_id / turn / 手番側 / 盤面要約 / 選択肢 / 選んだ行動。
      学習側の決定には serialize.render_board() の英文盤面も併記する。
      各試合の末尾に {"kind":"game_end", ...} の試合サマリ行を書く。
  - results/battle_analysis_userdeck_2m.json : 全ドメイン指標
      勝ち試合 vs 負け試合の対比を必ず含む（aggregate.win / aggregate.loss）。

実行例（CPU強制・学習ジョブと干渉しないようスレッドは絞る）:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 10 \
    .venv/bin/python -u scripts/analyze_battle_logs.py --games 25 --workers 4

設計メモ:
  - play_game() は使わず PTCCGame を直接回す。各 obs の logs は
    「前回選択からの増分イベント」(cg/game.py) なので、全obsを一度ずつ
    取り込めば中立視点の完全なイベント列になる（二重計上なし）。
  - ターン帰属: TURN_START(type=2) ログの出現回数 = グローバルターン番号。
    学習側の「自分のNターン目」へは先手/後手で変換する。
  - 指標はテキストではなく構造化データ（logs/decisions/盤面dict）から計測する。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# ---------------------------------------------------------------------------
# デッキ固有のカード知識（ユーザー原案Dragapult・マシマシラ悪タッチ型）
# ---------------------------------------------------------------------------
CID = {
    "dragapult_ex": 121,
    "drakloak": 120,
    "dreepy": 119,
    "munkidori": 112,     # マシマシラ
    "fezandipiti": 140,   # キチキギスex
    "budew": 235,         # スボミー
    "shaymin": 343,
    "meowth_ex": 1071,    # ニャースex
    "rare_candy": 1079,   # ふしぎなアメ
    "akamatsu": 1198,     # アカマツ
    "ruins": 1260,        # 危ない廃墟
    "tower": 1256,        # ロケット団の監視塔
    "energy_fire": 2,
    "energy_psychic": 5,
    "energy_dark": 7,
}
SUPPORTER_IDS = {1227, 1231, 1182, 1198, 1213}  # リーリエの決心/ヒカリ/ボス/アカマツ/ジャッジマン
STADIUM_IDS = {1256, 1260}
BASIC_ENERGY_IDS = {2, 5, 7}
ATTACK_PHANTOM_DIVE = 154   # ドラパルトex「ファントムダイブ」
ATTACK_JET_HEADBUTT = 153   # ドラパルトex「ジェットずつき」
LOW_HP_THRESHOLD = 60       # 「低HP」分類の残りHP閾値（ダメカン6個=60で取り切れる圏）

# ログ種別（cg/api.py LogType）
LOG_TURN_START, LOG_TURN_END = 2, 3
LOG_MOVE_CARD, LOG_PLAY, LOG_ATTACH, LOG_EVOLVE = 6, 10, 11, 12
LOG_ATTACK, LOG_HP_CHANGE, LOG_RESULT = 15, 16, 23

# SelectContext（serialize.CONTEXT_NAME と同一）
CTX_MAIN = 0
CTX_PLACE_DMG = {13, 14, 15}      # ダメカンを置く/ダメージを与える対象の選択
CTX_REMOVE_DMG = 16               # ダメカンを取り除く対象（アドレナブレインの移動元）
CTX_ATTACH_TARGET = 21            # カードを付けるポケモンの選択（アカマツの付け先）
CTX_ATTACH_CARD = 22
CTX_N_PLACE, CTX_N_REMOVE = 39, 40  # 置く/取り除くダメカン個数


def _learner_turn_no(global_turn: int, learner_first: bool) -> int:
    """グローバルターン番号 → 学習側の「自分のNターン目」（0=まだ手番なし）。"""
    if global_turn <= 0:
        return 0
    return (global_turn + 1) // 2 if learner_first else global_turn // 2


def _is_learner_turn(global_turn: int, learner_first: bool) -> bool:
    if global_turn <= 0:
        return False
    return (global_turn % 2 == 1) == learner_first


class CardInfo:
    """カードDB（SDK CardData）から引く分類ヘルパ。worker内で一度だけ構築。"""

    def __init__(self) -> None:
        from ptcg_rl.envs import sdk_adapter

        self.cards = sdk_adapter.card_table()
        self.attacks = sdk_adapter.attack_table()
        # 「進化前」= 他カードの evolvesFrom に名前が挙がっているカード名の集合
        self.evolving_names = {
            c.evolvesFrom for c in self.cards.values() if getattr(c, "evolvesFrom", None)
        }

    def name(self, cid: int | None) -> str:
        c = self.cards.get(int(cid)) if cid else None
        return getattr(c, "name", f"card#{cid}") if c else f"card#{cid}"

    def attack_name(self, aid: int | None) -> str:
        a = self.attacks.get(int(aid)) if aid else None
        return getattr(a, "name", f"attack#{aid}") if a else f"attack#{aid}"

    def is_ex(self, cid: int | None) -> bool:
        c = self.cards.get(int(cid)) if cid else None
        return bool(c and (getattr(c, "ex", False) or getattr(c, "megaEx", False)))

    def is_evolving(self, cid: int | None) -> bool:
        """進化前ポケモン（＝将来進化して脅威になる駒）か。"""
        c = self.cards.get(int(cid)) if cid else None
        return bool(c and getattr(c, "name", None) in self.evolving_names)


def resolve_option_card(opt: dict, cur: dict, me: int, sel: dict | None) -> int:
    """選択肢が参照するカードIDを解決する。

    sdk_adapter.option_card_id と違い、山札からの選択(area=DECK)を
    sel["deck"]（今めくって見せている実体）から解決できる
    （serialize._card_at と同じ流儀。アカマツのエネ選択等で必須）。
    """
    from ptcg_rl.llm_agent.serialize import _card_at

    t = opt.get("type")
    pi = opt.get("playerIndex")
    pi = me if pi is None else int(pi)
    if t == 7:  # PLAY: index は手札内index
        c = _card_at(cur, pi, 2, opt.get("index"), sel)
        return int(c.get("id", 0)) if c else 0
    area, idx = opt.get("area"), opt.get("index")
    if area is not None and idx is not None:
        c = _card_at(cur, pi, area, idx, sel)
        if c:
            return int(c.get("id", 0))
    in_area, in_idx = opt.get("inPlayArea"), opt.get("inPlayIndex")
    if in_area is not None and in_idx is not None:
        c = _card_at(cur, pi, in_area, in_idx, sel)
        if c:
            return int(c.get("id", 0))
    if t in (12, 13):  # RETREAT/ATTACK: 行為主体はバトル場
        c = _card_at(cur, pi, 4, 0, sel)
        if c:
            return int(c.get("id", 0))
    return 0


def _mon_dict(p: dict | None, info: CardInfo) -> dict | None:
    if not p:
        return None
    return {
        "id": p.get("id"),
        "name": info.name(p.get("id")),
        "hp": p.get("hp"),
        "max_hp": p.get("maxHp"),
        "energies": list(p.get("energies") or []),
        "tools": [t.get("id") for t in (p.get("tools") or [])],
    }


def compact_board(cur: dict, learner: int, info: CardInfo) -> dict:
    """学習側視点の軽量盤面要約（指標計測・後段分析の両方で使う）。"""

    def side(ps: dict, visible_hand: bool) -> dict:
        active = (ps.get("active") or [None])
        hand = ps.get("hand")
        d = {
            "active": _mon_dict(active[0] if active else None, info),
            "bench": [_mon_dict(b, info) for b in (ps.get("bench") or [])],
            "prizes_left": len(ps.get("prize") or []),
            "deck_count": ps.get("deckCount", 0),
            "hand_count": len(hand) if hand is not None else ps.get("handCount", 0),
        }
        if visible_hand and hand is not None:
            d["hand"] = [c.get("id") for c in hand]
        return d

    players = cur.get("players") or [{}, {}]
    me = int(cur.get("yourIndex", 0))
    stadium = cur.get("stadium") or []
    return {
        "turn": cur.get("turn", 0),
        "learner": side(players[learner], visible_hand=(me == learner)),
        "opponent": side(players[1 - learner], visible_hand=False),
        "stadium": stadium[0].get("id") if stadium and stadium[0] else None,
        "flags": {
            k: bool(cur.get(k))
            for k in ("supporterPlayed", "stadiumPlayed", "energyAttached", "retreated")
        },
    }


class GameAnalyzer:
    """1試合ぶんの中立イベント列＋学習側決定からドメイン指標を計測する。"""

    def __init__(self, game_id: str, opponent: str, learner: int, info: CardInfo) -> None:
        self.game_id = game_id
        self.opponent = opponent
        self.learner = learner
        self.info = info
        self.turn_now = 0               # 統合ストリームで数えた現在のグローバルターン
        self.first_player: int | None = None
        self.result_reason: int | None = None
        self.logs: list[tuple[int, dict]] = []      # (global_turn, log) 重複除去済み
        # obs["logs"] は「そのobsの視点プレイヤーが前回観測して以降の増分」なので、
        # 素朴に連結すると約2倍に重複する（実測済み）。両視点は同一のグローバル
        # イベント列のタイル張りなので、視点ごとの観測位置 _pos を持てば
        # 新規分 = logs[(全体位置 - _pos[視点]):] で厳密に統合できる
        # （ランダム6試合で TURN_START数==最終turn・重複区間の型完全一致を検証済み）。
        self._pos = {0: 0, 1: 0}
        self._n_events = 0
        self.first_cur_after_turn: dict[int, dict] = {}  # turn -> そのターン最初の盤面要約
        self.prize_timeline: list[tuple[int, int, int]] = []  # (turn, 自取得, 相手取得)
        # 学習側の場に見えたカードID -> 初出グローバルターン。
        # PLAYログは初期配置（セットアップ）を含まないため、登場率は盤面観測で取る。
        self.learner_first_seen: dict[int, int] = {}
        # 学習側決定から埋める
        self.manual_attach_turns: set[int] = set()
        self.turn_end_hand: dict[int, tuple[list[int], bool]] = {}  # turn -> (手札, サポ済)
        self.ability_uses: Counter = Counter()      # cardId -> 発動回数
        self.dive_targets: list[dict] = []
        self.adrena_moves: list[dict] = []
        self.akamatsu_events: list[dict] = []
        self._dive_last: dict | None = None
        self._adrena_cur: dict | None = None
        self._akamatsu_cur: dict | None = None

    # ---- 中立イベント列（全obsを一度ずつ通し、視点重複を位置演算で除去） ----
    def ingest(self, obs: dict) -> None:
        cur = obs.get("current") or {}
        if self.first_player is None and cur.get("firstPlayer", -1) in (0, 1):
            self.first_player = int(cur["firstPlayer"])
        viewer = int(cur.get("yourIndex", 0))
        logs = obs.get("logs") or []
        skip = max(0, min(self._n_events - self._pos[viewer], len(logs)))
        for log in logs[skip:]:
            t = int(log.get("type", -1))
            if t == LOG_TURN_START:
                self.turn_now += 1
            self.logs.append((self.turn_now, log))
            if t == LOG_RESULT:
                self.result_reason = log.get("reason")
            self._n_events += 1
        self._pos[viewer] = self._n_events

        turn = int(cur.get("turn", 0) or 0)  # ターンキーは状態フィールドを正とする
        board = compact_board(cur, self.learner, self.info)
        if turn not in self.first_cur_after_turn:
            self.first_cur_after_turn[turn] = board
        if turn >= 1:  # セットアップ中(turn=0)はサイド未配置で prize=[] のため除外
            self.prize_timeline.append(
                (turn, 6 - board["learner"]["prizes_left"],
                 6 - board["opponent"]["prizes_left"])
            )
        side = board["learner"]
        for mon in [side["active"], *side["bench"]]:
            if mon and mon["id"] not in self.learner_first_seen:
                self.learner_first_seen[int(mon["id"])] = turn

    # ---- 学習側の決定（JSONL記録と同じ素材から指標を抽出） ----
    def observe_learner_decision(self, obs: dict, chosen: list[int]) -> None:
        cur = obs["current"]
        sel = obs["select"]
        ctx = int(sel.get("context", 0))
        eff_id = (sel.get("effect") or {}).get("id")
        eff_id = int(eff_id) if eff_id else None
        turn = int(cur.get("turn", 0) or 0)
        options = sel.get("option") or []
        me = int(cur["yourIndex"])
        opp_pi = 1 - self.learner

        def _opt_card(i: int) -> int:
            try:
                return resolve_option_card(options[i], cur, me, sel)
            except Exception:
                return 0

        def _target_mon(opt: dict) -> dict | None:
            """選択肢が指す場のポケモンdict（相手/自分どちらでも）。"""
            pi = opt.get("playerIndex")
            pi = me if pi is None else int(pi)
            area, idx = opt.get("area"), opt.get("index")
            if area not in (4, 5) or idx is None:
                return None
            players = cur.get("players") or []
            if pi >= len(players):
                return None
            key = "active" if area == 4 else "bench"
            arr = players[pi].get(key) or []
            mon = arr[int(idx)] if 0 <= int(idx) < len(arr) else None
            if not mon:
                return None
            d = _mon_dict(mon, self.info)
            d["owner"] = "opponent" if pi == opp_pi else "learner"
            d["zone"] = key
            return d

        # (1) メイン行動: 手貼り／特性発動
        if ctx == CTX_MAIN:
            for i in chosen:
                opt = options[i]
                t = opt.get("type")
                if t == 8 and opt.get("area") == 2:  # ATTACH: 手札から
                    self.manual_attach_turns.add(turn)
                elif t == 10:  # ABILITY
                    self.ability_uses[_opt_card(i)] += 1
            # ターン末の手札/サポ済フラグ（このターン最後の決定で上書き）
            ps = (cur.get("players") or [{}, {}])[self.learner]
            hand = [c.get("id") for c in (ps.get("hand") or [])]
            self.turn_end_hand[turn] = (hand, bool(cur.get("supporterPlayed")))

        # (2) ファントムダイブのばら撒き先（effect=ドラパルトex のダメカン配置）
        if eff_id == CID["dragapult_ex"] and ctx in CTX_PLACE_DMG:
            for i in chosen:
                mon = _target_mon(options[i])
                if mon is None:
                    continue
                entry = {
                    "turn": turn,
                    "target_id": mon["id"],
                    "target_name": mon["name"],
                    "target_hp": mon["hp"],
                    "target_max_hp": mon["max_hp"],
                    "owner": mon["owner"],
                    "zone": mon["zone"],
                    "is_ex": self.info.is_ex(mon["id"]),
                    "is_evolving": self.info.is_evolving(mon["id"]),
                    "counters": None,
                    "remain_before": sel.get("remainDamageCounter"),
                }
                self.dive_targets.append(entry)
                self._dive_last = entry
        elif eff_id == CID["dragapult_ex"] and ctx == CTX_N_PLACE and self._dive_last:
            for i in chosen:
                n = options[i].get("number")
                if n is not None:
                    self._dive_last["counters"] = int(n)

        # (3) アドレナブレイン（effect=マシマシラ のダメカン移動）
        #     サブ選択の到来順（移動元→個数→移動先）が仕様と多少ずれても
        #     取りこぼさないよう、必要になった時点でエントリを遅延生成する。
        if eff_id == CID["munkidori"] and (
            ctx == CTX_REMOVE_DMG or ctx in CTX_PLACE_DMG
            or ctx in (CTX_N_REMOVE, CTX_N_PLACE)
        ):
            def _new_entry() -> dict:
                e = {"turn": turn, "src_id": None, "src_name": None, "src_hp": None,
                     "n": None, "dst_id": None, "dst_name": None, "dst_hp": None,
                     "dst_is_ex": None, "dst_zone": None}
                self.adrena_moves.append(e)
                return e

            if ctx == CTX_REMOVE_DMG:  # 移動元（自分の場）→ 新しい発動の開始
                for i in chosen:
                    mon = _target_mon(options[i])
                    self._adrena_cur = _new_entry()
                    if mon:
                        self._adrena_cur.update(
                            src_id=mon["id"], src_name=mon["name"], src_hp=mon["hp"])
            elif ctx in (CTX_N_REMOVE, CTX_N_PLACE):
                if self._adrena_cur is None:
                    self._adrena_cur = _new_entry()
                for i in chosen:
                    n = options[i].get("number")
                    if n is not None:
                        self._adrena_cur["n"] = int(n)
            elif ctx in CTX_PLACE_DMG:
                if self._adrena_cur is None:
                    self._adrena_cur = _new_entry()
                for i in chosen:
                    mon = _target_mon(options[i])
                    if mon is None:
                        continue
                    self._adrena_cur.update(
                        dst_id=mon["id"], dst_name=mon["name"], dst_hp=mon["hp"],
                        dst_is_ex=self.info.is_ex(mon["id"]), dst_zone=mon["zone"],
                    )
                self._adrena_cur = None  # 移動先確定で1発動ぶん完結

        # (4) アカマツ（effect=アカマツ の山札エネ選択→付け先）
        #     実測フロー: ctx=7(手札に加える1枚) → ctx=22(付ける1枚) →
        #     ctx=21(付け先ポケモン, contextCard=付けるエネのカードID)
        if eff_id == CID["akamatsu"]:
            if self._akamatsu_cur is None or self._akamatsu_cur["turn"] != turn:
                self._akamatsu_cur = {"turn": turn, "energies": [],
                                      "attach_energy_id": None,
                                      "attach_target_id": None,
                                      "attach_target_name": None}
                self.akamatsu_events.append(self._akamatsu_cur)
            if ctx == CTX_ATTACH_TARGET:
                ctx_card = (sel.get("contextCard") or {}).get("id")
                if ctx_card:
                    self._akamatsu_cur["attach_energy_id"] = int(ctx_card)
                for i in chosen:
                    mon = _target_mon(options[i])
                    if mon:
                        self._akamatsu_cur["attach_target_id"] = mon["id"]
                        self._akamatsu_cur["attach_target_name"] = mon["name"]
            else:
                for i in chosen:
                    cid = _opt_card(i)
                    if cid in BASIC_ENERGY_IDS:
                        self._akamatsu_cur["energies"].append(cid)

    # ---- 試合終了後の集計 ----
    def finalize(self, winner: int, turns_global: int, steps: int) -> dict:
        learner_first = (self.first_player == self.learner)
        lt = lambda g: _learner_turn_no(g, learner_first)  # noqa: E731
        my_logs = [
            (g, lg) for g, lg in self.logs
            if lg.get("playerIndex") is not None and int(lg["playerIndex"]) == self.learner
        ]

        # 展開系 --------------------------------------------------------
        t_l1 = 1 if learner_first else 2  # 学習側1ターン目のグローバル番号
        board_after_t1 = self.first_cur_after_turn.get(t_l1 + 1)
        t1_bench = t1_dreepy = None
        if board_after_t1:
            side = board_after_t1["learner"]
            bench = [b for b in side["bench"] if b]
            t1_bench = len(bench)
            in_play = bench + ([side["active"]] if side["active"] else [])
            t1_dreepy = sum(1 for m in in_play if m and m["id"] == CID["dreepy"])

        drakloak_turns = [lt(g) for g, lg in my_logs
                          if int(lg.get("type", -1)) == LOG_EVOLVE
                          and lg.get("cardId") == CID["drakloak"]]
        dpt_landings = [(g, lg) for g, lg in my_logs
                        if int(lg.get("type", -1)) == LOG_EVOLVE
                        and lg.get("cardId") == CID["dragapult_ex"]]
        dpt_first = lt(dpt_landings[0][0]) if dpt_landings else None
        candy_landings = sum(1 for _, lg in dpt_landings
                             if lg.get("cardIdTarget") == CID["dreepy"])
        dpt_first_via_candy = (
            dpt_landings[0][1].get("cardIdTarget") == CID["dreepy"] if dpt_landings else None
        )

        # 攻撃系 --------------------------------------------------------
        my_attacks = [(g, lg) for g, lg in my_logs if int(lg.get("type", -1)) == LOG_ATTACK]
        dive_turns = [lt(g) for g, lg in my_attacks
                      if lg.get("attackId") == ATTACK_PHANTOM_DIVE]
        jet_count = sum(1 for _, lg in my_attacks
                        if lg.get("attackId") == ATTACK_JET_HEADBUTT)
        attack_counter = Counter(
            self.info.attack_name(lg.get("attackId")) for _, lg in my_attacks
        )

        # マシマシラ系 --------------------------------------------------
        # 登場はPLAYログではなく盤面観測で判定（初期配置はPLAYログに残らないため）。
        # 登場ターンは学習側ターン換算・0=初期配置。
        my_plays = [(g, lg) for g, lg in my_logs if int(lg.get("type", -1)) == LOG_PLAY]
        munki_seen = self.learner_first_seen.get(CID["munkidori"])
        munki_first = lt(munki_seen) if munki_seen else (0 if munki_seen == 0 else None)
        dark_attach = [
            {"turn": lt(g), "target_id": lg.get("cardIdTarget"),
             "target_name": self.info.name(lg.get("cardIdTarget"))}
            for g, lg in my_logs
            if int(lg.get("type", -1)) == LOG_ATTACH and lg.get("cardId") == CID["energy_dark"]
        ]
        energy_attach = [
            {"turn": lt(g), "energy_id": lg.get("cardId"),
             "target_id": lg.get("cardIdTarget"),
             "target_name": self.info.name(lg.get("cardIdTarget"))}
            for g, lg in my_logs
            if int(lg.get("type", -1)) == LOG_ATTACH and lg.get("cardId") in BASIC_ENERGY_IDS
        ]

        # リソース系 ----------------------------------------------------
        learner_turn_count = sum(
            1 for g in range(1, max(self.turn_now, turns_global) + 1)
            if _is_learner_turn(g, learner_first)
        )
        supporter_plays = [
            {"turn": lt(g), "id": lg.get("cardId"), "name": self.info.name(lg.get("cardId"))}
            for g, lg in my_plays if lg.get("cardId") in SUPPORTER_IDS
        ]
        stadium_plays = [
            {"turn": lt(g), "id": lg.get("cardId"), "name": self.info.name(lg.get("cardId"))}
            for g, lg in my_plays if lg.get("cardId") in STADIUM_IDS
        ]
        # 「サポートを持っていたのに使わずターンを渡した」回数
        held_unused = 0
        for g, (hand, sup_played) in self.turn_end_hand.items():
            if not sup_played and any(c in SUPPORTER_IDS for c in hand):
                held_unused += 1

        # 敗因系 --------------------------------------------------------
        result = "draw" if winner < 0 else ("win" if winner == self.learner else "loss")
        prizes_taken = self.prize_timeline[-1][1] if self.prize_timeline else 0
        prizes_lost = self.prize_timeline[-1][2] if self.prize_timeline else 0
        max_lead = max((p - q for _, p, q in self.prize_timeline), default=0)
        opp_prizes_at_landing = None
        if dpt_landings:
            g_land = dpt_landings[0][0]
            opp_prizes_at_landing = max(
                (q for g, _, q in self.prize_timeline if g <= g_land), default=0
            )
        loss_class = None
        if result == "loss":
            if self.result_reason == 2:
                loss_class = "デッキ切れ"
            elif self.result_reason == 3:
                loss_class = "場に出すポケモン枯渇"
            elif dpt_first is None:
                loss_class = "ドラパルト不着地"
            elif (opp_prizes_at_landing or 0) >= 3:
                loss_class = "着地前に主力壊滅（着地までにサイド3枚以上献上）"
            elif max_lead >= 1:
                loss_class = "終盤逆転され（一時サイドリード後に敗北）"
            else:
                loss_class = "サイドレース負け"

        return {
            "game_id": self.game_id,
            "opponent": self.opponent,
            "learner_side": self.learner,
            "learner_first": learner_first,
            "result": result,
            "result_reason": self.result_reason,
            "turns_global": turns_global,
            "learner_turns": learner_turn_count,
            "steps": steps,
            "prizes_taken": prizes_taken,
            "prizes_lost": prizes_lost,
            "max_prize_lead": max_lead,
            # 展開系
            "t1_bench": t1_bench,
            "t1_dreepy": t1_dreepy,
            "drakloak_evolve_turns": drakloak_turns,
            "dragapult_first_turn": dpt_first,
            "dragapult_first_via_candy": dpt_first_via_candy,
            "dragapult_landings": len(dpt_landings),
            "dragapult_candy_landings": candy_landings,
            "dragapult_by_t3": bool(dpt_first is not None and dpt_first <= 3),
            "opp_prizes_at_first_landing": opp_prizes_at_landing,
            # 攻撃系
            "dive_first_turn": dive_turns[0] if dive_turns else None,
            "dive_count": len(dive_turns),
            "jet_headbutt_count": jet_count,
            "attack_usage": dict(attack_counter),
            "dive_targets": self.dive_targets,
            # マシマシラ系
            "munkidori_played": munki_seen is not None,
            "munkidori_first_turn": munki_first,
            "first_seen_in_play": {
                int(k): int(v) for k, v in sorted(self.learner_first_seen.items())
            },
            "dark_attach": dark_attach,
            "energy_attach": energy_attach,
            "adrena_uses": int(self.ability_uses.get(CID["munkidori"], 0)),
            "adrena_moves": self.adrena_moves,
            "ability_uses": {int(k): int(v) for k, v in self.ability_uses.items()},
            # リソース系
            "manual_attach_turn_count": len(self.manual_attach_turns),
            "supporter_plays": supporter_plays,
            "supporter_held_unused_turns": held_unused,
            "stadium_plays": stadium_plays,
            "akamatsu_events": self.akamatsu_events,
            # 敗因系
            "loss_class": loss_class,
        }


# ---------------------------------------------------------------------------
# 1ワーカー = 1対戦相手（プロセス分離: SDKはグローバル状態を持つため）
# ---------------------------------------------------------------------------

def run_opponent(opponent: str, games: int, checkpoint: str, deck_path: str,
                 history_events: int, shard_path: str,
                 max_steps: int = 20000, use_guards: bool = False,
                 opponent_pool: str | None = None) -> list[dict]:
    """指定相手と games 戦して per-game 指標リストを返す。JSONLはシャードへ書く。"""
    import torch

    torch.set_num_threads(1)
    from ptcg_rl.envs import load_deck
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.llm_agent.serialize import (
        CONTEXT_NAME, describe_option, render_board,
    )
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint

    info = CardInfo()
    deck = load_deck(deck_path)
    net, _ = load_checkpoint(checkpoint, "cpu")
    if use_guards:  # 知識ガード付き方策のドメイン指標を測る場合
        from ptcg_rl.soft_distill_v3.guarded_policy import GuardedPolicy

        learner = GuardedPolicy(net, device="cpu", history_events=history_events)
    else:
        learner = SoftDistillPolicy(net, device="cpu", history_events=history_events)
    # BC相手（他デッキ）もルールベースと同じ契約で解決する。訓練プールと評価
    # プールが一致していないと「BC相手だけ強くなった」場合に効果なしと誤判定する。
    opp_deck, opp_policy = load_any_opponent(
        opponent, pool_path=opponent_pool, history_events=history_events)

    per_game: list[dict] = []
    with open(shard_path, "w", encoding="utf-8") as fh:
        for gi in range(games):
            game_id = f"{opponent}_g{gi:03d}"
            learner.reset()
            side = gi % 2  # 偶数ゲーム=学習側が先攻側スロット（先後交互）
            game = PTCGGame(deck if side == 0 else opp_deck,
                            opp_deck if side == 0 else deck)
            analyzer = GameAnalyzer(game_id, opponent, side, info)
            obs = game.reset()
            analyzer.ingest(obs)
            steps = 0
            while not game.is_terminal() and steps < max_steps:
                sel = obs.get("select")
                if sel is None:
                    obs = game.step([])
                    analyzer.ingest(obs)
                    steps += 1
                    continue
                p = game.acting_player
                is_learner = (p == side)
                chosen = (learner if is_learner else opp_policy)(obs)
                cur = obs["current"]
                options = sel.get("option") or []
                learner_first = (analyzer.first_player == side)
                rec = {
                    "kind": "decision",
                    "game_id": game_id,
                    "opponent": opponent,
                    "step": steps,
                    "turn": int(cur.get("turn", 0) or 0),
                    "learner_turn": _learner_turn_no(
                        int(cur.get("turn", 0) or 0), learner_first),
                    "actor": "learner" if is_learner else "opponent",
                    "context": sel.get("context"),
                    "context_name": CONTEXT_NAME.get(int(sel.get("context", 0)), "?"),
                    "effect_card": (sel.get("effect") or {}).get("id"),
                    "effect_card_name": (
                        info.name((sel.get("effect") or {}).get("id"))
                        if sel.get("effect") else None
                    ),
                    "min_count": sel.get("minCount"),
                    "max_count": sel.get("maxCount"),
                    "remain_damage": sel.get("remainDamageCounter"),
                    "board": compact_board(cur, side, info),
                    "options": [
                        {
                            "i": i,
                            "type": o.get("type"),
                            "card_id": resolve_option_card(o, cur, p, sel),
                            "desc": describe_option(o, cur, p, sel),
                        }
                        for i, o in enumerate(options)
                    ],
                    "chosen": list(chosen),
                    "chosen_desc": [
                        describe_option(options[i], cur, p, sel)
                        for i in chosen if 0 <= i < len(options)
                    ],
                }
                if is_learner:
                    rec["board_text"] = render_board(cur)
                    analyzer.observe_learner_decision(obs, list(chosen))
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                obs = game.step(chosen)
                analyzer.ingest(obs)
                steps += 1
            winner = game.winner()
            turns_global = int(game.current["turn"]) if game.current else 0
            game.finish()
            metrics = analyzer.finalize(winner, turns_global, steps)
            metrics["step_capped"] = bool(steps >= max_steps)
            per_game.append(metrics)
            fh.write(json.dumps({"kind": "game_end", **metrics}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{opponent}] game {gi + 1}/{games} -> {metrics['result']}"
                  f" (turns={turns_global})", flush=True)
    return per_game


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------

def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def _hist(xs) -> dict:
    return dict(sorted(Counter(x for x in xs if x is not None).items(),
                       key=lambda kv: (kv[0] is None, kv[0])))


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(games: list[dict]) -> dict:
    """試合リスト → ドメイン指標のまとめ（勝敗別サブセットにも同関数を使う）。"""
    n = len(games)
    if n == 0:
        return {"games": 0}
    dive_targets = [t for g in games for t in g["dive_targets"]
                    if t.get("owner") == "opponent"]
    dark = [a for g in games for a in g["dark_attach"]]
    adrena = [m for g in games for m in g["adrena_moves"]]
    aka = [e for g in games for e in g["akamatsu_events"]]
    learner_turns = sum(g["learner_turns"] for g in games)
    landings = sum(g["dragapult_landings"] for g in games)
    candy = sum(g["dragapult_candy_landings"] for g in games)

    def _dive_share(pred) -> float | None:
        return _rate(sum(1 for t in dive_targets if pred(t)), len(dive_targets))

    return {
        "games": n,
        "winrate": _rate(sum(1 for g in games if g["result"] == "win"), n),
        "mean_turns_global": _mean([g["turns_global"] for g in games]),
        "mean_prizes_taken": _mean([g["prizes_taken"] for g in games]),
        "mean_prizes_lost": _mean([g["prizes_lost"] for g in games]),
        "展開": {
            "T1終了時ベンチ数_mean": _mean([g["t1_bench"] for g in games]),
            "T1終了時ベンチ数_hist": _hist([g["t1_bench"] for g in games]),
            "T1終了時ドラメシヤ数_mean": _mean([g["t1_dreepy"] for g in games]),
            "T1終了時ドラメシヤ数_hist": _hist([g["t1_dreepy"] for g in games]),
            "ドロンチ進化ターン_hist": _hist(
                [t for g in games for t in g["drakloak_evolve_turns"]]),
            "ドロンチ初進化ターン_mean": _mean(
                [g["drakloak_evolve_turns"][0] if g["drakloak_evolve_turns"] else None
                 for g in games]),
            "ドラパルト初着地ターン_hist": _hist(
                [g["dragapult_first_turn"] for g in games]),
            "ドラパルト初着地ターン_mean": _mean(
                [g["dragapult_first_turn"] for g in games]),
            "ドラパルト不着地率": _rate(
                sum(1 for g in games if g["dragapult_first_turn"] is None), n),
            "T3までに着地した試合率": _rate(
                sum(1 for g in games if g["dragapult_by_t3"]), n),
            "アメ経由率(全着地)": _rate(candy, landings),
            "初着地がアメ経由の率": _rate(
                sum(1 for g in games if g["dragapult_first_via_candy"]),
                sum(1 for g in games if g["dragapult_first_turn"] is not None)),
        },
        "攻撃": {
            "ダイブ初発動ターン_hist": _hist([g["dive_first_turn"] for g in games]),
            "ダイブ初発動ターン_mean": _mean([g["dive_first_turn"] for g in games]),
            "ダイブ発動回数/試合_mean": _mean([g["dive_count"] for g in games]),
            "ダイブ未発動試合率": _rate(
                sum(1 for g in games if g["dive_count"] == 0), n),
            "ジェットずつき回数/試合_mean": _mean(
                [g["jet_headbutt_count"] for g in games]),
            "ベンチ配分先_標本数": len(dive_targets),
            "配分先_進化前率": _dive_share(lambda t: t["is_evolving"]),
            "配分先_ex率": _dive_share(lambda t: t["is_ex"]),
            "配分先_低HP率(残60以下)": _dive_share(
                lambda t: t.get("target_hp") is not None
                and t["target_hp"] <= LOW_HP_THRESHOLD),
            "配分先内訳": _hist([t["target_name"] for t in dive_targets]),
        },
        "マシマシラ": {
            "ベンチ登場率": _rate(
                sum(1 for g in games if g["munkidori_played"]), n),
            "登場ターン_hist": _hist([g["munkidori_first_turn"] for g in games]),
            "悪エネ装着回数": len(dark),
            "悪エネ→マシマシラ率": _rate(
                sum(1 for a in dark if a["target_id"] == CID["munkidori"]), len(dark)),
            "悪エネ誤装着先内訳": _hist(
                [a["target_name"] for a in dark if a["target_id"] != CID["munkidori"]]),
            "アドレナブレイン発動/試合_mean": _mean([g["adrena_uses"] for g in games]),
            "アドレナブレイン発動試合率": _rate(
                sum(1 for g in games if g["adrena_uses"] > 0), n),
            "移動先内訳": _hist([m["dst_name"] for m in adrena if m["dst_name"]]),
            "移動先_ex率": _rate(
                sum(1 for m in adrena if m.get("dst_is_ex")),
                sum(1 for m in adrena if m.get("dst_id") is not None)),
            "移動元内訳": _hist([m["src_name"] for m in adrena if m["src_name"]]),
        },
        "リソース": {
            "エネ手貼りターン率": _rate(
                sum(g["manual_attach_turn_count"] for g in games), learner_turns),
            "サポート使用ターン率": _rate(
                sum(len(g["supporter_plays"]) for g in games), learner_turns),
            "サポート内訳": _hist(
                [s["name"] for g in games for s in g["supporter_plays"]]),
            "サポート持ち腐れターン率": _rate(
                sum(g["supporter_held_unused_turns"] for g in games), learner_turns),
            "アカマツ使用回数": len(aka),
            "アカマツ付け先内訳": _hist(
                [e["attach_target_name"] for e in aka if e["attach_target_name"]]),
            "アカマツで付けたエネ内訳": _hist(
                [{2: "炎", 5: "超", 7: "悪"}.get(e["attach_energy_id"],
                                                 str(e["attach_energy_id"]))
                 for e in aka if e.get("attach_energy_id")]),
            "アカマツ選択エネ内訳": _hist(
                [info_name for e in aka for info_name in
                 ({2: "炎", 5: "超", 7: "悪"}.get(c, str(c)) for c in e["energies"])]),
            "危ない廃墟設置ターン_hist": _hist(
                [s["turn"] for g in games for s in g["stadium_plays"]
                 if s["id"] == CID["ruins"]]),
            "スタジアム設置数/試合_mean": _mean(
                [len(g["stadium_plays"]) for g in games]),
            "エネ装着先内訳(全エネ)": _hist(
                [f"{ {2:'炎',5:'超',7:'悪'}.get(a['energy_id'], a['energy_id']) }→{a['target_name']}"
                 for g in games for a in g["energy_attach"]]),
        },
        "敗因": _hist([g["loss_class"] for g in games if g["loss_class"]]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", default="decks/Dragapult/deck.csv")
    parser.add_argument(
        "--checkpoint",
        default="decks/Dragapult/models/userdeck_ppo2m/soft_ppo_best.pt")
    parser.add_argument("--games", type=int, default=25, help="対戦相手ごとの試合数")
    parser.add_argument("--history-events", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=20000,
                        help="1試合の決定数上限（超過は引き分け扱い・step_capped記録）")
    parser.add_argument("--out-json", default="results/battle_analysis_userdeck_2m.json")
    parser.add_argument("--out-jsonl", default="logs/battle_logs_userdeck_2m.jsonl")
    parser.add_argument("--opponents", nargs="*",
                        default=["mega_lucario", "ionos", "dragapult", "mega_abomasnow"])
    parser.add_argument("--guards", choices=["on", "off"], default="off",
                        help="on で知識ガード付き方策(GuardedPolicy)を測る")
    parser.add_argument("--opponent-pool", default=None,
                        help="BC相手プールの宣言yaml。--opponents にBC相手名を"
                             "書く場合に必須（例 configs/opponent_pool.yaml）")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # 分析はCPUで（GPUは学習中）
    t0 = time.time()
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(args.out_jsonl).parent / "_shards_analyze"
    shard_dir.mkdir(parents=True, exist_ok=True)

    import concurrent.futures as cf
    import multiprocessing as mp

    shard_paths = {name: str(shard_dir / f"{name}.jsonl") for name in args.opponents}
    per_game: list[dict] = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {
            ex.submit(run_opponent, name, args.games, args.checkpoint, args.deck,
                      args.history_events, shard_paths[name], args.max_steps,
                      args.guards == "on", args.opponent_pool): name
            for name in args.opponents
        }
        for fut in cf.as_completed(futs):
            name = futs[fut]
            games = fut.result()
            per_game.extend(games)
            print(f"=== {name} 完了: "
                  f"{sum(1 for g in games if g['result'] == 'win')}/{len(games)}勝 ===",
                  flush=True)

    # シャードを1本のJSONLへ結合（相手順・試合順で決定的に）して削除
    with open(args.out_jsonl, "w", encoding="utf-8") as out:
        for name in args.opponents:
            with open(shard_paths[name], encoding="utf-8") as fh:
                for line in fh:
                    out.write(line)
            os.unlink(shard_paths[name])
    try:
        shard_dir.rmdir()
    except OSError:
        pass

    per_game.sort(key=lambda g: g["game_id"])
    wins = [g for g in per_game if g["result"] == "win"]
    losses = [g for g in per_game if g["result"] == "loss"]
    result = {
        "meta": {
            "checkpoint": args.checkpoint,
            "deck": args.deck,
            "games_per_opponent": args.games,
            "opponents": args.opponents,
            "guards": args.guards,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "turn_convention": "ターンは学習側の自分Nターン目（先後で換算済み）",
            "jsonl": args.out_jsonl,
        },
        "per_opponent": {
            name: aggregate([g for g in per_game if g["opponent"] == name])
            for name in args.opponents
        },
        "aggregate": {
            "all": aggregate(per_game),
            "win": aggregate(wins),
            "loss": aggregate(losses),
        },
        "per_game": per_game,
    }
    Path(args.out_json).write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved -> {args.out_json}")
    print(f"raw logs -> {args.out_jsonl}")
    print(f"総合勝率: {len(wins)}/{len(per_game)}"
          f" ({len(wins) / max(len(per_game), 1):.1%}), elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
