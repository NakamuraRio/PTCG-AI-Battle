#!/usr/bin/env python
"""リプレイコーパス → 層2事前学習データ造成（盤面読みライン C3/T1）。

入力:  data/episodes/pokemon-tcg-ai-battle/_topband_stage/*.json （16,759試合）
       data/episodes/pokemon-tcg-ai-battle/_palsystem_stage/*.json（全量 test 隔離）
出力:  data/board_reading/pretrain/{train,val,test,test_palsystem}/shard_*.pt
       data/board_reading/pretrain/manifest.json

1試合から両プレイヤー視点の2系列を作り、視点プレイヤーの MAIN 決定
（select.context==0）ごとに1レコードを出す。レコード =
encode_observation_v3 の観測・履歴テンソル一式 + 補助ラベル(a)〜(d) + メタ。

補助ラベルの取り方:
  (a) 相手デッキアーキタイプ … リプレイ先頭のデッキ提出60枚（両者とも平文で
      記録されている）を deck_archetype_census.archetype_of で分類。C2 と同じ
      分類器なので実メタ分布と突き合わせ可能。
  (b) 相手の隠れ手札 … 相手自身の新鮮観測（status==ACTIVE の step の観測は
      その agent の真の手札を serial 付きで含む）をスナップショットとし、
      相手側ログの手札出入りイベントでイベントソーシングして自分の決定時刻の
      相手手札を復元する。時刻対応は「自分のストリームに映る同イベントの
      マスク版（DRAW_REVERSE 等）」との k番目↔k番目対応で取り、署名不一致・
      スナップショット照合不一致・handCount 不一致はすべて欠測に落とす
      （推測で正例を作らない）。
  (c) 相手の次の公開行動 … 自分のストリームで現在決定より後に現れる最初の
      相手帰属の行動的イベント（TURN_END/SWITCH/CHANGE/PLAY/ATTACH/EVOLVE/
      DEVOLVE/ATTACK）。type / cardId / attackId を保存。
  (d) nターン後のサイド収支（n=2,4）＋最終勝敗 … 自分の新鮮観測列の
      prize 残数時系列から差分を取る。ターンは player-turn 単位。

リーク検査（設計）:
  (b) 決定時観測の players[相手].hand が常に None であることを全レコードで
      検証（観測テンソルに相手手札が構造的に入り得ないことの確認）。
  (c) ラベル元イベントのストリーム位置が現在決定の chunk より後であることを
      構築時に assert。
  (d) ラベルは未来観測のみから計算（現在観測の prize 残数は特徴量にも入るが
      「差分」ラベルには現在値が打ち消しで入るのみ）。
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

from deck_archetype_census import archetype_of, load_card_meta  # noqa: E402
from ptcg_rl.data.episode_convert import episode_meta, iter_decisions  # noqa: E402
from ptcg_rl.soft_distill_v3.features import (  # noqa: E402
    SCHEMA_VERSION,
    HistoryTracker,
    encode_observation_v3,
)

SCHEMA_PRETRAIN = "board_reading_pretrain_v1"
CARD_CSV = _REPO / "data" / "raw" / "JP_Card_Data.csv"

HAND_AREA = 2
# LogType: DRAW=4 DRAW_REVERSE=5 MOVE_CARD=6 MOVE_CARD_REVERSE=7 PLAY=10
# ATTACH=11 EVOLVE=12（いずれも手札の出入りに関与し得る）
_REVERSE_NORM = {5: 4, 7: 6}
# (c) の「行動的イベント」: TURN_END, SWITCH, CHANGE, PLAY, ATTACH, EVOLVE,
# DEVOLVE, ATTACK
NEXT_ACTION_TYPES = (3, 8, 9, 10, 11, 12, 13, 15)


# ---------------------------------------------------------------------------
# ストリーム抽出
# ---------------------------------------------------------------------------

def fresh_obs_stream(steps: list, agent: int) -> list[tuple[int, dict, bool]]:
    """agent の「新鮮な」観測列 [(step, obs, is_final)]。

    観測が更新されるのは status==ACTIVE の step のみ（INACTIVE 中は前回の
    コピーが載る）。最終 step(DONE) の観測は残りイベントを含む「新鮮」な
    場合と、直前 ACTIVE 観測の完全コピー（stale）の場合の両方が実在する
    （80246556 は前者・80246717 は後者）。コピーを二重計上するとイベント列が
    壊れるため、logs が直前チャンクと同一なら最終観測を除外する。
    """
    out: list[tuple[int, dict, bool]] = []
    last = len(steps) - 1
    for t in range(len(steps)):
        rec = steps[t][agent]
        obs = rec.get("observation") or {}
        if rec.get("status") == "ACTIVE":
            out.append((t, obs, False))
        elif t == last:
            if out and (obs.get("logs") or []) == (
                out[-1][1].get("logs") or []
            ):
                continue
            out.append((t, obs, True))
    return out


def hand_snapshot(obs: dict) -> frozenset | None:
    """観測者自身の手札 {(serial, cardId)}。取れなければ None。"""
    cur = obs.get("current") or {}
    me = cur.get("yourIndex")
    players = cur.get("players")
    if me is None or not players:
        return None
    hand = players[me].get("hand")
    if hand is None:
        return None
    return frozenset((c["serial"], c["id"]) for c in hand if c)


# ---------------------------------------------------------------------------
# (b) 相手手札の復元
# ---------------------------------------------------------------------------

def _is_hand_traffic(ev: dict, p: int) -> bool:
    """プレイヤー p の手札枚数を変え得るイベントか（マスク版も含む）。"""
    if ev.get("playerIndex") != p:
        return False
    t = ev.get("type")
    if t in (4, 5):
        return True
    if t in (6, 7):
        return ev.get("fromArea") == HAND_AREA or ev.get("toArea") == HAND_AREA
    return t in (10, 11, 12)


def _traffic_sig(ev: dict) -> tuple:
    """両ストリームで一致するべき署名（マスクを正規化）。"""
    t = ev.get("type")
    return (_REVERSE_NORM.get(t, t), ev.get("fromArea"), ev.get("toArea"))


def _apply_traffic(hand: set, ev: dict) -> None:
    """p 自身視点（非マスク）のイベントで手札 set を更新する。

    ATTACH/EVOLVE がトラッシュ等の手札外から行われた場合、(serial,cardId) が
    hand に無いので discard は no-op になり正しく振る舞う。取りこぼしは
    スナップショット照合で検出される。
    """
    t = ev.get("type")
    key = (ev.get("serial"), ev.get("cardId"))
    if t == 4:
        hand.add(key)
    elif t == 6:
        fa, ta = ev.get("fromArea"), ev.get("toArea")
        if ta == HAND_AREA and fa != HAND_AREA:
            hand.add(key)
        elif fa == HAND_AREA and ta != HAND_AREA:
            hand.discard(key)
    elif t in (10, 11, 12):
        hand.discard(key)


@dataclass
class HandRecon:
    """視点 me から見た相手 p の手札を、me の各決定 step で復元する。"""

    traffic: list[tuple[int, dict]]          # (pの全イベント列内の位置, イベント)
    snapshots: list[tuple[int, int, frozenset]]  # (traffic消費数, step, 手札)
    report_steps: list[int]                  # k番目traffic が me に映った step
    first_bad: int                           # 署名不一致が始まる traffic 番号
    sig_diverged: bool                       # 実際に署名が食い違ったか
    dirty_after: list[tuple[int, int]]       # スナップ照合NGの traffic 区間
    snap_checked: int = 0
    snap_failed: int = 0

    @classmethod
    def build(cls, steps: list, me: int) -> "HandRecon":
        p = 1 - me
        p_stream = fresh_obs_stream(steps, p)
        me_stream = fresh_obs_stream(steps, me)

        p_events: list[dict] = []
        snapshots: list[tuple[int, int, frozenset]] = []
        for t, obs, _fin in p_stream:
            p_events.extend(obs.get("logs") or [])
            snap = hand_snapshot(obs)
            if snap is not None:
                snapshots.append((len(p_events), t, snap))

        traffic = [
            (i, ev) for i, ev in enumerate(p_events) if _is_hand_traffic(ev, p)
        ]
        # スナップショット位置を traffic 消費数へ変換
        pos_to_consumed: dict[int, int] = {}
        snap_final: list[tuple[int, int, frozenset]] = []
        for pos, t, snap in snapshots:
            consumed = sum(1 for i, _ in traffic if i < pos)
            snap_final.append((consumed, t, snap))

        # me 側に映った同イベント（マスク版）の報告 step と署名対応
        me_traffic: list[tuple[int, dict]] = []
        for t, obs, _fin in me_stream:
            for ev in obs.get("logs") or []:
                if _is_hand_traffic(ev, p):
                    me_traffic.append((t, ev))
        first_bad = min(len(me_traffic), len(traffic))
        sig_diverged = False
        for k in range(first_bad):
            if _traffic_sig(me_traffic[k][1]) != _traffic_sig(traffic[k][1]):
                first_bad = k
                sig_diverged = True
                break
        report_steps = [t for t, _ in me_traffic]

        # スナップショット間のイベントソーシング自己検証 → NG区間は dirty
        dirty: list[tuple[int, int]] = []
        checked = failed = 0
        for j in range(len(snap_final) - 1):
            c0, _t0, h0 = snap_final[j]
            c1, _t1, h1 = snap_final[j + 1]
            hand = set(h0)
            for k in range(c0, c1):
                _apply_traffic(hand, traffic[k][1])
            checked += 1
            if frozenset(hand) != h1:
                failed += 1
                dirty.append((c0, c1))
        return cls(
            traffic=traffic,
            snapshots=snap_final,
            report_steps=report_steps,
            first_bad=first_bad,
            sig_diverged=sig_diverged,
            dirty_after=dirty,
            snap_checked=checked,
            snap_failed=failed,
        )

    def hand_at(self, me_step: int) -> tuple[list[tuple[int, int]] | None, str]:
        """me の step 時点の相手手札 [(serial, cardId)] または (None, 理由)。"""
        # me に映った traffic のうち step<=me_step のものが「発生済み」
        k = 0
        for t in self.report_steps:
            if t <= me_step:
                k += 1
            else:
                break
        if k > self.first_bad:
            # 実署名不一致（アルゴリズム異常の疑い）と、相手側ストリームが
            # 末尾で切れていて真値が記録に存在しないケースを区別する
            return None, (
                "sig_mismatch" if self.sig_diverged else "tail_unrecorded"
            )
        base = None
        for consumed, _t, snap in self.snapshots:
            if consumed <= k:
                base = (consumed, snap)
            else:
                break
        if base is None:
            return None, "before_first_snapshot"
        c0, snap = base
        for lo, hi in self.dirty_after:
            if lo < k and c0 < hi:
                return None, "dirty_interval"
        hand = set(snap)
        for i in range(c0, k):
            _apply_traffic(hand, self.traffic[i][1])
        return sorted(hand), ""


# ---------------------------------------------------------------------------
# (c) 次の相手公開行動 / (d) サイド収支
# ---------------------------------------------------------------------------

def next_opp_action_index(
    me_stream: list[tuple[int, dict, bool]], me: int, p: int
) -> list[tuple[int, dict, bool]]:
    """me ストリーム上の相手帰属の行動的イベント列 [(報告step, イベント, forced)]。

    forced = そのイベントが**自分のターン中**に発生した（TURN_START の
    playerIndex で所有者を追跡）。自分のターン中の相手帰属イベントは
    ボスの指令等「自分が強制した相手の行動」である可能性が高い（REV2-5）。
    """
    out: list[tuple[int, dict, bool]] = []
    owner: int | None = None
    for t, obs, _fin in me_stream:
        for ev in obs.get("logs") or []:
            if ev.get("type") == 2:  # TURN_START
                owner = ev.get("playerIndex")
            if ev.get("playerIndex") == p and ev.get("type") in NEXT_ACTION_TYPES:
                out.append((t, ev, owner == me))
    return out


def next_opp_action_at(
    actions: list[tuple[int, dict, bool]], me_step: int
) -> tuple[int, int, int, bool]:
    """me_step より後に報告される最初の相手行動 (type, cardId, attackId, forced)。

    報告 step が me_step より大きい ⇔ 決定より未来のイベント（chunk は
    「前回選択以降・観測時点まで」を含むため、同 step 報告分は過去）。
    """
    for t, ev, forced in actions:
        if t > me_step:
            typ = int(ev.get("type"))
            card = int(
                ev.get("cardId")
                or ev.get("cardIdActive")
                or ev.get("cardIdAfter")
                or 0
            )
            return typ, card, int(ev.get("attackId") or 0), forced
    return -1, 0, 0, False


def prize_timeline(
    me_stream: list[tuple[int, dict, bool]], me: int
) -> list[tuple[int, int, int]]:
    """[(turn, 自分の残プライズ, 相手の残プライズ)] を新鮮観測列から。"""
    out: list[tuple[int, int, int]] = []
    for _t, obs, _fin in me_stream:
        cur = obs.get("current") or {}
        players = cur.get("players")
        if not players or cur.get("turn") is None:
            continue
        mine = players[me].get("prize")
        opp = players[1 - me].get("prize")
        if mine is None or opp is None:
            continue
        out.append((int(cur["turn"]), len(mine), len(opp)))
    return out


def prize_delta(
    timeline: list[tuple[int, int, int]],
    turn_now: int,
    horizon: int,
    now_mine: int,
    now_opp: int,
) -> tuple[int, bool]:
    """turn_now から horizon player-turn 後までのサイド収支変化。

    収支 = (自分が取った枚数) - (相手が取った枚数)。取った枚数 = 6 - 残数。
    「現在」は決定時観測の残数（now_mine/now_opp）をそのまま使う。
    「horizon 後」は turn > turn_now+horizon になった最初の自観測
    （= その horizon が完了した直後の状態）。それが無ければゲームが
    horizon 内に終わっており、最終観測の状態を使って ended=True を返す。
    """
    target = turn_now + horizon
    fut = None
    for turn, mine, opp in timeline:
        if turn > target:
            fut = (mine, opp)
            break
    ended = fut is None
    if fut is None:
        if not timeline:
            return 0, True
        fut = (timeline[-1][1], timeline[-1][2])
    balance_now = (6 - now_mine) - (6 - now_opp)
    balance_fut = (6 - fut[0]) - (6 - fut[1])
    return balance_fut - balance_now, ended


# ---------------------------------------------------------------------------
# 1試合 → レコード列
# ---------------------------------------------------------------------------

def turn_band(turn: int) -> str:
    if turn <= 3:
        return "T1-3"
    if turn <= 8:
        return "T4-8"
    return "T9+"


@dataclass
class GameStats:
    decisions_main: int = 0
    hand_known: int = 0
    hand_missing: Counter = field(default_factory=Counter)
    handcount_mismatch: int = 0
    snap_checked: int = 0
    snap_failed: int = 0
    opp_hand_visible_leak: int = 0
    # --- T2 用のラベル分布集計（REV2 追加要求含む） ---
    band_hand: Counter = field(default_factory=Counter)   # (帯, known/理由)
    hand_kind_pos: Counter = field(default_factory=Counter)  # cardId->正例record数
    next_type: Counter = field(default_factory=Counter)   # (c) type 分布
    next_forced: int = 0                                  # (c) 強制フラグ数
    result_dist: Counter = field(default_factory=Counter)  # (d) 勝敗
    prize_d2: Counter = field(default_factory=Counter)    # (d) Δ分布 n=2
    prize_d4: Counter = field(default_factory=Counter)    # (d) Δ分布 n=4


def convert_game(
    path: str, cards_meta: dict
) -> tuple[list[dict], dict, GameStats] | tuple[None, str, None]:
    """1試合を両視点のレコード列へ変換。失敗は (None, 理由, None)。"""
    try:
        with open(path, encoding="utf-8") as f:
            episode = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return None, f"parse_error:{type(e).__name__}", None
    try:
        meta = episode_meta(episode)
        steps = episode.get("steps") or []
        if len(steps) < 3:
            return None, "too_few_steps", None
        if meta.decks[0] is None or meta.decks[1] is None:
            return None, "no_decklist", None
        arch = [
            archetype_of(meta.decks[i], cards_meta) for i in (0, 1)
        ]
        records: list[dict] = []
        stats = GameStats()
        for me in (0, 1):
            p = 1 - me
            recon = HandRecon.build(steps, me)
            stats.snap_checked += recon.snap_checked
            stats.snap_failed += recon.snap_failed
            me_stream = fresh_obs_stream(steps, me)
            actions = next_opp_action_index(me_stream, me, p)
            timeline = prize_timeline(me_stream, me)
            tracker = HistoryTracker(max_events=96)
            main_index = 0
            for dec in iter_decisions(episode, me):
                obs = dec.observation
                history = tracker.observe(obs)
                sel = obs.get("select") or {}
                if int(sel.get("context", -1) or 0) != 0:
                    continue  # MAIN 決定のみレコード化（履歴は全決定で更新）
                cur = obs["current"]
                turn_now = int(cur.get("turn", 0))
                me_step = dec.step - 1  # 観測が載っていた step
                # リーク検査(b): 相手手札が観測に存在しないことの構造確認
                if cur["players"][p].get("hand") is not None:
                    stats.opp_hand_visible_leak += 1
                hand, reason = recon.hand_at(me_step)
                opp_hand_count = cur["players"][p].get("handCount")
                if hand is not None and opp_hand_count is not None:
                    if len(hand) != opp_hand_count:
                        stats.handcount_mismatch += 1
                        hand, reason = None, "handcount_mismatch"
                band = turn_band(turn_now)
                if hand is not None:
                    stats.hand_known += 1
                    stats.band_hand[(band, "known")] += 1
                    for cid in {c for _s, c in hand}:
                        stats.hand_kind_pos[cid] += 1
                else:
                    stats.hand_missing[reason] += 1
                    stats.band_hand[(band, reason)] += 1
                typ, card, attack, forced = next_opp_action_at(actions, me_step)
                stats.next_type[typ] += 1
                stats.next_forced += int(forced)
                now_mine = len(cur["players"][me].get("prize") or [None] * 6)
                now_opp = len(cur["players"][p].get("prize") or [None] * 6)
                d2, e2 = prize_delta(timeline, turn_now, 2, now_mine, now_opp)
                d4, e4 = prize_delta(timeline, turn_now, 4, now_mine, now_opp)
                stats.prize_d2[d2] += 1
                stats.prize_d4[d4] += 1
                r_me = meta.rewards[me]
                r_op = meta.rewards[p]
                result = 1.0 if r_me > r_op else (0.0 if r_me < r_op else 0.5)
                stats.result_dist[result] += 1
                encoded = encode_observation_v3(obs, history)
                records.append({
                    **encoded,
                    "selected": dec.action,
                    # --- 補助ラベル ---
                    "lab_opp_archetype": arch[p][0],
                    "lab_opp_archetype_pair": arch[p][1],
                    "lab_my_archetype": arch[me][0],
                    "lab_opp_hand_ids": (
                        [cid for _s, cid in hand] if hand is not None else None
                    ),
                    "lab_opp_hand_missing": reason if hand is None else "",
                    "opp_hand_count": int(opp_hand_count or 0),
                    "lab_next_opp_type": typ,
                    "lab_next_opp_card": card,
                    "lab_next_opp_attack": attack,
                    "lab_next_opp_forced": forced,
                    "lab_prize_delta_2": d2,
                    "lab_prize_ended_2": e2,
                    "lab_prize_delta_4": d4,
                    "lab_prize_ended_4": e4,
                    "lab_final_result": result,
                    # --- メタ ---
                    "game_id": meta.episode_id,
                    "side": me,
                    "turn": turn_now,
                    "decision_index": dec.decision_index,
                    "main_index": main_index,
                    "team": meta.teams[me],
                    "opponent": meta.teams[p],
                    "deck_fp": meta.deck_fp(me),
                    "opponent_deck_fp": meta.deck_fp(p),
                    "won": bool(meta.won(me)),
                })
                stats.decisions_main += 1
                main_index += 1
        game_meta = {
            "episode_id": meta.episode_id,
            "teams": meta.teams,
            "archetypes": [arch[0][0], arch[1][0]],
            "n_records": len(records),
        }
        return records, game_meta, stats
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return None, f"convert_error:{type(e).__name__}:{e}", None


def _worker(path: str) -> tuple[str, object, object, object]:
    global _CARDS
    res = convert_game(path, _CARDS)
    return (path, *res)


_CARDS: dict = {}


def _init_worker(card_csv: str) -> None:
    global _CARDS
    _CARDS = load_card_meta(Path(card_csv))


# ---------------------------------------------------------------------------
# 分割・shard 書き出し
# ---------------------------------------------------------------------------

def split_of(episode_id: int, is_palsystem: bool, val_pct: int, test_pct: int
             ) -> str:
    if is_palsystem:
        return "test_palsystem"
    h = int(hashlib.sha256(f"ep{episode_id}".encode()).hexdigest(), 16) % 100
    if h < val_pct:
        return "val"
    if h < val_pct + test_pct:
        return "test"
    return "train"


class ShardWriter:
    def __init__(self, out_dir: Path, split: str, shard_size: int) -> None:
        self.dir = out_dir / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_size = shard_size
        self.buffer: list[dict] = []
        self.index = 0
        self.total = 0
        self.episode_ids: list[int] = []

    def add(self, records: list[dict], episode_id: int) -> None:
        self.buffer.extend(records)
        self.total += len(records)
        self.episode_ids.append(episode_id)
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        path = self.dir / f"shard_{self.index:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({
            "schema": SCHEMA_PRETRAIN,
            "obs_schema": SCHEMA_VERSION,
            "split": self.split,
            "samples": self.buffer,
        }, tmp)
        os.replace(tmp, path)
        print(f"[build] {self.split}/shard_{self.index:04d}.pt "
              f"samples={len(self.buffer)}", flush=True)
        self.index += 1
        self.buffer = []


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    base = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle"
    ap.add_argument("--episodes-dir", default=str(base / "_topband_stage"))
    ap.add_argument("--palsystem-dir", default=str(base / "_palsystem_stage"))
    ap.add_argument("--out-dir",
                    default=str(_REPO / "data" / "board_reading" / "pretrain"))
    ap.add_argument("--cards", default=str(CARD_CSV))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=10000)
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="スモーク用: 先頭 n 試合のみ変換")
    ap.add_argument("--val-pct", type=int, default=5)
    ap.add_argument("--test-pct", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if out.exists() and any(out.rglob("shard_*.pt")) and not args.overwrite:
        raise SystemExit(f"{out} に既存shardあり。--overwrite を明示すること。")
    out.mkdir(parents=True, exist_ok=True)

    top_files = sorted(Path(args.episodes_dir).glob("*.json"))
    pal_files = sorted(Path(args.palsystem_dir).glob("*.json"))
    pal_resolved = []
    pal_broken = 0
    for p in pal_files:
        if p.resolve().exists():
            pal_resolved.append(p)
        else:
            pal_broken += 1
    if args.max_episodes is not None:
        top_files = top_files[: args.max_episodes]
        # スモークでも palsystem 側パスの動作を数件は確認する
        pal_resolved = pal_resolved[: max(2, args.max_episodes // 10)]
    tasks = [(str(p), False) for p in top_files] + [
        (str(p), True) for p in pal_resolved
    ]
    print(f"[build] topband={len(top_files)} palsystem={len(pal_resolved)} "
          f"(broken symlink={pal_broken})", flush=True)

    writers = {
        s: ShardWriter(out, s, args.shard_size)
        for s in ("train", "val", "test", "test_palsystem")
    }
    agg = GameStats()
    skip_reasons: Counter = Counter()
    arch_dist: Counter = Counter()
    n_ok = n_fail = 0
    is_pal = {p: pal for p, pal in tasks}
    t0 = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.cards,),
    ) as pool:
        for path, records, game_meta, stats in pool.map(
            _worker, [p for p, _ in tasks], chunksize=4
        ):
            if records is None:
                n_fail += 1
                skip_reasons[str(game_meta)] += 1
                continue
            n_ok += 1
            agg.decisions_main += stats.decisions_main
            agg.hand_known += stats.hand_known
            agg.hand_missing.update(stats.hand_missing)
            agg.handcount_mismatch += stats.handcount_mismatch
            agg.snap_checked += stats.snap_checked
            agg.snap_failed += stats.snap_failed
            agg.opp_hand_visible_leak += stats.opp_hand_visible_leak
            agg.band_hand.update(stats.band_hand)
            agg.hand_kind_pos.update(stats.hand_kind_pos)
            agg.next_type.update(stats.next_type)
            agg.next_forced += stats.next_forced
            agg.result_dist.update(stats.result_dist)
            agg.prize_d2.update(stats.prize_d2)
            agg.prize_d4.update(stats.prize_d4)
            for a in game_meta["archetypes"]:
                arch_dist[a] += 1
            split = split_of(
                game_meta["episode_id"], is_pal[path],
                args.val_pct, args.test_pct,
            )
            writers[split].add(records, game_meta["episode_id"])
            if n_ok % 200 == 0:
                el = time.time() - t0
                print(f"[build] {n_ok}/{len(tasks)} games "
                      f"({el:.0f}s, {el / n_ok:.2f}s/game) "
                      f"records={agg.decisions_main}", flush=True)

    for w in writers.values():
        w.flush()

    known_rate = agg.hand_known / max(agg.decisions_main, 1)
    manifest = {
        "schema": SCHEMA_PRETRAIN,
        "obs_schema": SCHEMA_VERSION,
        "sources": {
            "topband": str(args.episodes_dir),
            "palsystem": str(args.palsystem_dir),
        },
        "games_converted": n_ok,
        "games_failed": n_fail,
        "skip_reasons": dict(skip_reasons),
        "records_total": agg.decisions_main,
        "splits": {
            s: {
                "records": w.total,
                "games": len(w.episode_ids),
                "episode_ids_sha256": hashlib.sha256(
                    json.dumps(sorted(w.episode_ids)).encode()
                ).hexdigest(),
            }
            for s, w in writers.items()
        },
        "label_quality": {
            "opp_hand_known": agg.hand_known,
            "opp_hand_known_rate": round(known_rate, 4),
            "opp_hand_missing_reasons": dict(agg.hand_missing),
            "handcount_mismatch": agg.handcount_mismatch,
            "snapshots_checked": agg.snap_checked,
            "snapshots_failed": agg.snap_failed,
            "opp_hand_visible_leak_records": agg.opp_hand_visible_leak,
        },
        "label_specs": {
            "lab_opp_archetype": "相手デッキ主軸1体（deck_archetype_census."
                "archetype_of, C2と同一分類器）。pair は主軸2体正規化",
            "lab_opp_hand_ids": "復元成功時: 相手手札のカードIDリスト（正例も"
                "負例も確定）。None=欠測（理由は lab_opp_hand_missing）。"
                "欠測レコードでも (a)(c)(d) ラベルは有効（捨てるな）",
            "lab_next_opp_type": "次の相手帰属の行動的イベントの LogType "
                "(3/8/9/10/11/12/13/15)。**-1 = センチネル: 以降に該当イベント"
                "無し（ゲーム終了間際）。学習時は必ずマスクすること**。"
                "card/attack は該当フィールド無しなら 0",
            "lab_next_opp_forced": "true = そのイベントが自分のターン中に発生"
                "（ボスの指令等、自分の効果で強制した行動の可能性が高い）。"
                "意図予測に使う場合は true をフィルタ可能",
            "lab_prize_delta_n": "n player-turn 後までのサイド収支変化 = "
                "Δ(自分の獲得) - Δ(相手の獲得)。lab_prize_ended_n=true は"
                "ホライズン前にゲーム終了（最終状態で計算）",
            "lab_final_result": "1.0=勝ち / 0.0=負け / 0.5=引き分け",
        },
        "label_dists": {
            "opp_hand_by_turn_band": {
                f"{band}/{outcome}": n
                for (band, outcome), n in sorted(agg.band_hand.items())
            },
            "next_opp_type": {
                str(k): v for k, v in agg.next_type.most_common()
            },
            "next_opp_forced": agg.next_forced,
            "final_result": {str(k): v for k, v in agg.result_dist.items()},
            "prize_delta_2": {
                str(k): v for k, v in sorted(agg.prize_d2.items())
            },
            "prize_delta_4": {
                str(k): v for k, v in sorted(agg.prize_d4.items())
            },
            "hand_kind_positive_top60": {
                str(cid): n for cid, n in agg.hand_kind_pos.most_common(60)
            },
        },
        "opp_archetype_dist_by_game_side": dict(arch_dist.most_common()),
        "params": {
            "shard_size": args.shard_size,
            "val_pct": args.val_pct,
            "test_pct": args.test_pct,
            "max_episodes": args.max_episodes,
            "history_events": 96,
        },
    }
    mpath = out / "manifest.json"
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(tmp, mpath)
    print(json.dumps(manifest["label_quality"], ensure_ascii=False, indent=2))
    print(f"[build] done: games={n_ok} fail={n_fail} "
          f"records={agg.decisions_main} -> {out}", flush=True)


if __name__ == "__main__":
    main()
