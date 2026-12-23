"""T1: 記録済みロールアウトから後知恵ラベル L1〜L4 を生成する。

- L1: 相手デッキの正体（@legacy9 の9クラス。試合メタから自明）
- L2: 「その決定時点で」相手手札にボスの指令(1182)があるか。
      両視点タイムライン＋相手決定時の手札スナップショット（同期点）から復元する。
      確定できない決定は None（欠測）にして、率を報告する。
- L3: その決定時点の自アクティブが「自分の次の TURN_START まで」に気絶するか
      （HP_CHANGE の累積で HP<=0 到達を判定。次の相手ターンの脅威圏の代理変数）
- L4: 最終勝敗（引き分けは None）

ラベルは**後知恵の真値**であり、モデル入力には一切使わない。
"""
from __future__ import annotations

from .rollout import LEGACY9

BOSS_ID = 1182

# LogType（cg/api.py と同値）
_T_TURN_START = 2
_T_DRAW = 4
_T_DRAW_REVERSE = 5
_T_MOVE = 6
_T_MOVE_REVERSE = 7
_T_CHANGE = 9
_T_PLAY = 10
_T_ATTACH = 11
_T_EVOLVE = 12
_T_DEVOLVE = 13
_T_HP_CHANGE = 16
_AREA_HAND = 2


def _ev(pair: list, prefer: int) -> dict | None:
    """タイムライン1要素から視点 prefer の版を優先して返す。"""
    return pair[prefer] if pair[prefer] is not None else pair[1 - prefer]


# ---------------------------------------------------------------- L2

class OppHandState:
    """相手手札の追跡状態。

    known  : serial -> cardId（確実に手札にある札）
    tokens : 正体不明のまま手札に入った札の枚数（相手視点ログが届いていない窓で発生）
    dirty  : 正体不明の札が手札から出て行った（known のどれかが消えた可能性がある）

    確定規則:
      present（ボス有り）… known にボスがあり dirty でない
      absent（ボス無し）… known にボスが無く tokens == 0
        （dirty は「出て行っただけ」なのでボスが増える方向には働かない）
      それ以外 … 欠測
    """

    def __init__(self) -> None:
        self.known: dict[int, int] = {}
        self.tokens = 0
        self.dirty = False
        self._recently_left: set[int] = set()
        self.sync_checks = 0
        self.sync_mismatches = 0

    # -------------------------------------------- イベント適用
    def apply(self, ev: dict, opp: int) -> None:
        if ev is None:
            return
        pi = ev.get("playerIndex")
        if pi is None or int(pi) != opp:
            return
        t = int(ev.get("type", -1))
        if t == _T_DRAW:
            self.known[int(ev["serial"])] = int(ev["cardId"])
        elif t == _T_DRAW_REVERSE:
            self.tokens += 1
        elif t == _T_MOVE:
            serial = int(ev.get("serial", -1))
            if int(ev.get("toArea", -1)) == _AREA_HAND:
                self.known[serial] = int(ev.get("cardId", 0))
            elif int(ev.get("fromArea", -1)) == _AREA_HAND:
                self._leave(serial)
        elif t == _T_MOVE_REVERSE:
            if int(ev.get("toArea", -1)) == _AREA_HAND:
                self.tokens += 1
            elif int(ev.get("fromArea", -1)) == _AREA_HAND:
                # 裏向きで手札から出た＝どれが出たか不明
                if self.tokens > 0:
                    self.tokens -= 1
                else:
                    self.dirty = True
        elif t in (_T_PLAY, _T_ATTACH, _T_EVOLVE):
            # 手札から出るのが通常だが、ATTACH 等は山札/トラッシュ起点もあるため
            # 「手札にあると分かっている札」だけ取り除く（無ければ手札由来でない）
            serial = int(ev.get("serial", -1))
            if serial in self.known:
                self._leave(serial)

    def _leave(self, serial: int) -> None:
        if serial in self.known:
            del self.known[serial]
            self._recently_left.add(serial)
        elif serial in self._recently_left:
            pass                      # PLAY と MOVE_CARD の二重通知
        elif self.tokens > 0:
            self.tokens -= 1          # 正体不明で入った札が表で出た
        else:
            self.sync_mismatches += 1  # 追跡が壊れている（同期で回復する）

    # -------------------------------------------- 同期（相手視点の手札真値）
    def sync(self, hand: list[tuple[int, int]]) -> None:
        self.sync_checks += 1
        serials = {s for s, _ in hand}
        ok = (set(self.known).issubset(serials)
              and len(hand) == len(self.known) + self.tokens
              and not self.dirty)
        if not ok:
            self.sync_mismatches += 1
        self.known = {int(s): int(c) for s, c in hand}
        self.tokens = 0
        self.dirty = False
        self._recently_left.clear()

    # -------------------------------------------- ラベル
    def boss_label(self) -> int | None:
        n_boss = sum(1 for c in self.known.values() if c == BOSS_ID)
        if n_boss >= 1 and not self.dirty:
            return 1
        if n_boss == 0 and self.tokens == 0:
            return 0
        return None


def compute_l2(rec: dict) -> tuple[list[int | None], dict]:
    """決定ごとのボス在否ラベルと復元統計を返す。"""
    side = rec["meta"]["side"]
    opp = 1 - side
    timeline = rec["timeline"]
    state = OppHandState()

    syncs = sorted(rec["opp_sync"], key=lambda s: s["pos"])
    decisions = rec["decisions"]
    dec_order = sorted(range(len(decisions)), key=lambda i: decisions[i]["pos"])
    labels: list[int | None] = [None] * len(decisions)

    si = di = 0
    for p in range(len(timeline) + 1):
        while si < len(syncs) and syncs[si]["pos"] == p:
            state.sync(syncs[si]["hand"])
            si += 1
        while di < len(dec_order) and decisions[dec_order[di]]["pos"] == p:
            labels[dec_order[di]] = state.boss_label()
            di += 1
        if p < len(timeline):
            state.apply(_ev(timeline[p], prefer=opp), opp)

    n = len(decisions)
    n_missing = sum(1 for x in labels if x is None)
    stats = {
        "n_decisions": n,
        "l2_missing": n_missing,
        "l2_missing_rate": n_missing / n if n else 0.0,
        "l2_sync_checks": state.sync_checks,
        "l2_sync_mismatches": state.sync_mismatches,
    }
    return labels, stats


# ---------------------------------------------------------------- L3

def compute_l3(rec: dict) -> list[int | None]:
    """自アクティブ（決定時点）が自分の次の TURN_START までに気絶するか。

    判定は HP_CHANGE の累積（decision 時点の hp + Σvalue <= 0）。CHANGE / DEVOLVE で
    最上段の serial が変わった場合は追跡対象 serial を引き継ぐ。
    アクティブ不在（きぜつ後の入替選択中など）や hp 欠損は None。
    """
    side = rec["meta"]["side"]
    timeline = rec["timeline"]
    my_turn_starts = [
        p for p, pair in enumerate(timeline)
        if any(e and int(e.get("type", -1)) == _T_TURN_START
               and int(e.get("playerIndex", -1)) == side for e in pair)
    ]

    labels: list[int | None] = []
    for dec in rec["decisions"]:
        serial = dec.get("active_serial")
        hp = dec.get("active_hp")
        if serial is None or hp is None or hp <= 0:
            labels.append(None)
            continue
        end = next((q for q in my_turn_starts if q > dec["pos"]), len(timeline))
        serials = {serial}
        cur_hp = hp
        ko = 0
        for p in range(dec["pos"], end):
            ev = _ev(timeline[p], prefer=side)
            if ev is None:
                continue
            t = int(ev.get("type", -1))
            if t in (_T_CHANGE, _T_DEVOLVE):
                if int(ev.get("serialBefore", -2)) in serials \
                        and ev.get("serialAfter") is not None:
                    serials.add(int(ev["serialAfter"]))
            elif t == _T_HP_CHANGE and int(ev.get("serial", -2)) in serials:
                cur_hp += int(ev.get("value", 0) or 0)
                if cur_hp <= 0:
                    ko = 1
                    break
        labels.append(ko)
    return labels


# ---------------------------------------------------------------- 全ラベル

def compute_labels(rec: dict) -> tuple[list[dict], dict]:
    """決定ごとのラベル辞書（rec["decisions"] と同順）と統計を返す。"""
    meta = rec["meta"]
    l1 = LEGACY9.index(meta["opponent"])
    winner = meta["winner"]
    l4 = None if winner < 0 else int(winner == meta["side"])
    l2, stats = compute_l2(rec)
    l3 = compute_l3(rec)
    out = []
    for i, dec in enumerate(rec["decisions"]):
        out.append({
            "l1_opp_deck": l1,
            "l2_boss_in_opp_hand": l2[i],
            "l3_active_koed": l3[i],
            "l4_win": l4,
            "turn": dec["turn"],
            "context": dec["context"],
            "pos": dec["pos"],
        })
    stats["l3_missing"] = sum(1 for x in l3 if x is None)
    stats["l4_is_draw"] = int(l4 is None)
    return out, stats
