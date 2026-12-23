"""C6 T4（orders REV:3 / D21）: 教師に **節約オーバーライド** を被せるラッパ。

「山札切れが見えているターンに、任意の山札消費を止めたら救えるのか」を学習を挟まずに
直接測るための装置。C5 `layer3/carrier.py` の強制 hook に差す
`Callable[[DecisionView], list[int] | None]` で、C1 `lethal_override.py` の構造
（決定ごと try/except・例外時は教師の選択・OFFで完全同一）を踏襲する。

═══════════════════════════════════════════════════════════════════════════
設計の芯: **引く手（マスク）であって、指す手（強制）ではない**
═══════════════════════════════════════════════════════════════════════════

リーサル・オーバーライド（C1）は「勝てる手を奪う」ので副作用が原理的に無い
（勝てばそこで終局する）。**節約オーバーライドにその保証は無い。**
止めた消費はそのまま盤面の組み立ての遅れになるので、救う側と失う側を同格に測る必要がある
（親の明示指示）。そこで介入は次の形に限定する:

  1. 発火は `deckout_risk().level ∈ {CRITICAL, ACT_NOW}` のときだけ
  2. 教師が選んだ手が「山札を減らす**任意**手」のときだけ
  3. その手（と同種の他候補）を候補から外し、**残りの中で教師スコア最上位**へ差し替える
     （並びは C5 `teacher_state.stable_rank` ＝教師の tie-break と厳密同一）
  4. 差し替え先が無い（全候補がマスク対象）なら**介入しない**

═══════════════════════════════════════════════════════════════════════════
マスクする手（消費分類が正典 = `deckout_oracle`）
═══════════════════════════════════════════════════════════════════════════

| 手 | 消費 | 扱い |
|---|---|---|
| むしとりセット1094 / ポケパッド1152 / ハイパーボール1121 / テラスタルオーブ1127 / ポケギア1122 | −2/−1 | **マスク** |
| ヒカリ1231（サポート・たね/1進化/2進化を1枚ずつ） | −3 | **マスク** |
| リーリエ1227 / ジャッジマン1213 / アンフェアスタンプ1080 | (H−1)−draw | **ネット増のみ温存**・ネット減と**ネット0はマスク** |
| さかてにとる（キチキギスex140・純ドロー3枚） | −3 | **マスク** |
| **みどりのまい（オーガポンex96）** | −1 | **既定はマスクしない**（下記） |
| 攻撃 / 進化 / エネ装着 / にげる / ターン終了 / ボス（使用も対象選択も） | — | **絶対に触らない** |
| サーチのサブ選択（ctx=7 TO_HAND 等で何枚取るか） | — | **触らない**（H2） |
| 複数選択（min_count か max_count が 1 でない決定） | — | **触らない** |

**みどりのまいの扱いは指令の2条件が衝突する**（Q-C6-002）。
指令は (a)「消費分類を正典に」＝1ドローなので任意消費、(b)「エネ装着は絶対に触らない」
の両方を書いているが、みどりのまいは**手札の基本草を自身につけて1枚引く**＝
装着とドローが一体の特性なので両方に当たる。900試合で 6,266回使われる最頻の消費要素で、
かつこのデッキ唯一の加速手段なので、影響は大きい。
**既定は (b) の明示的な保護リストを優先して触らない**。`mask_green_dance=True` で
マスク側にも切り替えられるようにし、スモークで両腕を測って親裁定の材料にする。
"""
from __future__ import annotations

from typing import Any, Callable

from . import deckout_oracle as DO

# --------------------------------------------------------------- 選択肢型・文脈
CTX_MAIN = 0
OPT_PLAY = 7            # 手札からカードを出す
OPT_ATTACH = 8          # エネ装着（絶対に触らない）
OPT_EVOLVE = 9          # 進化（絶対に触らない）
OPT_ABILITY = 10        # 場のポケモンの特性（area=4活/5ベ, index）
OPT_RETREAT = 12        # にげる（絶対に触らない）
OPT_ATTACK = 13         # 攻撃（絶対に触らない）
OPT_END_TURN = 14

AREA_ACTIVE = 4
AREA_BENCH = 5

#: 手を差し替える対象になる「サーチ系」カード。`deckout_oracle.SEARCH_COST` から引く
#: （ここで独自に列挙し直すと正典が二重化するので参照する）。
SEARCH_CARDS = frozenset(DO.SEARCH_COST)
#: 手札を山札へ戻して引き直す札（ネット増なら温存する）
REFRESH_CARDS = frozenset(DO.REFRESH_DRAW)
#: 純ドローの特性（装着を伴わない）。みどりのまいは別扱い（上記）。
PURE_DRAW_ABILITIES = frozenset({DO.FEZANDIPITI_EX})

FIRE_LEVELS = frozenset({"CRITICAL", "ACT_NOW"})

#: 1ターンに差し替える上限。超えたらそのターンは介入を諦めて教師に返す
#: （マスク→再質問のループを原理的に止めるための安全弁。C1 と同じ思想）。
MAX_SWAPS_PER_TURN = 8


def _opt_type(o: Any) -> int:
    return int((o or {}).get("type", -1))


def _my(obs: dict) -> tuple[int, dict, dict]:
    cur = obs["current"]
    me = int(cur["yourIndex"])
    return me, cur["players"][me], cur["players"][1 - me]


def _stable_rank(scores: list[float]) -> list[int]:
    """スコア降順・同点は小さい index 優先（教師の `sorted_scores` と厳密同一）。

    C5 `teacher_state.stable_rank` と同じ規則を**同じ式で**持つ。
    import ではなく再実装しているのは、C5 所有物への依存を1本増やさないため
    （規則は1行で、両者が食い違えば単体テストで落ちる）。
    """
    return [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1],
                                 reverse=True)]


def refresh_is_net_gain(obs: dict, card_id: int) -> tuple[bool, int, int]:
    """手札を戻して引き直す札が「山札のネット増」になるか。

    `deckout_oracle.after_refresh` を正典として使う。返り値は
    (ネット増か, 現在の山札, 打った後の山札)。
    **ネット0は「増」に含めない**（指令の「ネット増になる場合のみ温存」の字義どおり）。
    """
    me, ps, _ = _my(obs)
    deck = int(ps.get("deckCount", 0))
    hand = int(ps.get("handCount", 0))
    prizes = len(ps.get("prize") or [])
    after = DO.after_refresh(deck, hand, DO.refresh_draw_count(card_id, prizes))
    return (after > deck, deck, after)


class FrugalOverride:
    """1試合ぶんの状態を持つ強制 hook。**試合ごとに作り直すこと**。

    `enabled=False` で常に None を返す（＝教師そのまま）。OFF 時の教師同一性
    （分岐0）を測る不変条件チェックに使う。
    """

    def __init__(self, enabled: bool = True,
                 mask_green_dance: bool = False,
                 mask_refresh_net_zero: bool = True,
                 fire_levels: frozenset[str] = FIRE_LEVELS,
                 risk_fn: Callable[[dict], dict] | None = None) -> None:
        self.enabled = bool(enabled)
        #: Q-C6-002。既定 False（みどりのまいは装着なので触らない）
        self.mask_green_dance = bool(mask_green_dance)
        #: 指令は「ネット増のみ温存 / ネット減は任意手」と書いており、
        #: **ネット0はどちらの節にも当たらない**。既定 True は事前登録した
        #: 字義解釈（増でないならマスク）。False にすると net==0 も温存する。
        #: 実測（900試合の試走）では発火21件のうち **8件が net0 の局面**で、
        #: そこをマスクしても山札は1枚も増えない（＝上積みゼロで手札更新だけ失う）。
        #: 対照腕として測るために切替式にしてある。
        self.mask_refresh_net_zero = bool(mask_refresh_net_zero)
        self.fire_levels = frozenset(fire_levels)
        self._risk_fn = risk_fn
        self.log: list[dict] = []
        self._turn = -1
        self._swaps_this_turn = 0
        self._given_up_turns: set[int] = set()
        #: 発火判定の回数（介入しなかった発火も数える。空振り率の分母）
        self.n_fired = 0
        self.n_decisions = 0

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

    @property
    def swaps(self) -> list[dict]:
        return [r for r in self.log if r["kind"] == "frugal_swap"]

    # ------------------------------------------------------------------ 本体
    def __call__(self, view: Any) -> list[int] | None:
        if not self.enabled:
            return None
        obs = getattr(view, "obs", None) or {}
        cur = obs.get("current") or {}
        if not cur.get("players"):
            return None
        opts = (obs.get("select") or {}).get("option") or []
        if not opts:
            return None
        self.n_decisions += 1

        turn = int(cur.get("turn", 0) or 0)
        if turn != self._turn:
            self._turn = turn
            self._swaps_this_turn = 0

        ctx = int(getattr(view, "context", -1))
        try:
            if ctx != CTX_MAIN:
                return None                        # MAIN 以外には触らない
            return self._main_step(view, obs, opts)
        except Exception as exc:                   # noqa: BLE001
            # オラクルが落ちても対局は続ける（教師にそのまま返す）。
            # 握り潰さずに件数を残す — 落ちた回数はゲートで確認する。
            self.log.append({
                "decision": int(getattr(view, "index", -1)), "turn": turn,
                "context": ctx, "kind": "error",
                "teacher": list(getattr(view, "chosen", []) or []),
                "forced": [], "detail": {"exc": f"{type(exc).__name__}: {exc}"}})
        return None

    # --------------------------------------------------------------- MAIN
    def _main_step(self, view: Any, obs: dict, opts: list) -> list[int] | None:
        # 複数選択には触らない（差し替えの意味が組合せになるため）
        if int(getattr(view, "min_count", 1)) != 1 \
                or int(getattr(view, "max_count", 1)) != 1:
            return None
        chosen = list(getattr(view, "chosen", []) or [])
        if len(chosen) != 1:
            return None
        pick = int(chosen[0])
        if not (0 <= pick < len(opts)):
            return None

        # そもそも教師の手が「山札を減らす任意手」でなければ何もしない。
        # **リスク判定より先にこれを見る**（オラクルを回す回数を減らし、
        # 攻撃・装着・進化の決定に一切触らないことを構造で保証する）
        why = self._consuming_reason(obs, opts[pick])
        if why is None:
            return None

        risk = self._risk(obs)
        if risk.get("level") not in self.fire_levels:
            return None
        self.n_fired += 1

        if self._turn in self._given_up_turns:
            return None
        if self._swaps_this_turn >= MAX_SWAPS_PER_TURN:
            self._given_up_turns.add(self._turn)
            return None

        masked = {i for i, o in enumerate(opts)
                  if self._consuming_reason(obs, o) is not None}
        scores = [float(s) for s in (getattr(view, "scores", None) or [])]
        if len(scores) != len(opts):
            return None                            # スコアが取れない決定は触らない
        alt = next((i for i in _stable_rank(scores) if i not in masked), None)
        if alt is None or alt == pick:
            return None                            # 差し替え先が無い
        self._swaps_this_turn += 1
        me, ps, _ = _my(obs)
        return self._record(view, "frugal_swap", [alt], {
            "reason": why,
            "risk_level": risk.get("level"),
            "deck": int(ps.get("deckCount", 0)),
            "hand": int(ps.get("handCount", 0)),
            "risk_default": risk.get("default"),
            "risk_max": risk.get("max"),
            "teacher_option": _describe(obs, opts[pick]),
            "alt_option": _describe(obs, opts[alt]),
            "teacher_score": scores[pick], "alt_score": scores[alt],
            "n_masked": len(masked), "n_options": len(opts),
        })

    # ------------------------------------------------------- 消費分類（正典）
    def _consuming_reason(self, obs: dict, o: dict) -> str | None:
        """その選択肢が「山札を減らす**任意**手」なら理由文字列、違えば None。

        攻撃・進化・装着・にげる・ターン終了は**この関数が構造的に None を返す**
        （＝絶対に触らない保証をここ1か所に集約する）。
        """
        t = _opt_type(o)
        if t == OPT_PLAY:
            cid = _hand_card_id(obs, o)
            if cid is None:
                return None
            if cid in SEARCH_CARDS:
                return f"search:{cid}"
            if cid in REFRESH_CARDS:
                gain, deck, after = refresh_is_net_gain(obs, cid)
                if gain:
                    return None                    # ネット増は温存
                if after == deck and not self.mask_refresh_net_zero:
                    return None                    # ネット0を温存する腕
                return f"refresh_net_loss:{cid}({deck}->{after})"
            return None                            # ポケモン/エネ/スタジアム等
        if t == OPT_ABILITY:
            cid = _ability_card_id(obs, o)
            if cid is None:
                return None
            if cid in PURE_DRAW_ABILITIES:
                return f"ability_draw:{cid}"
            if cid == DO.OGERPON_EX and self.mask_green_dance:
                return f"ability_draw:{cid}"
            return None                            # じゅくせいチャージ等は消費0
        return None

    # --------------------------------------------------------------- リスク
    def _risk(self, obs: dict) -> dict:
        if self._risk_fn is not None:
            return self._risk_fn(obs)
        # 後知恵なし（これから打つサポートを知らない）構成で判定する。
        # 公開ログ追跡器は渡さない（実測でフラグ性能が落ちないことを確認済み:
        # レベルが変わるのは 70/4,921 ターン・f7d は完全同一）。
        return DO.deckout_risk(obs, ctx=None, default_supporter=None,
                               draw_chain_rate=DO.DRAW_CHAIN_RATE)


# --------------------------------------------------------------- 選択肢の読み取り

def _hand_card_id(obs: dict, o: dict) -> int | None:
    """PLAY 選択肢が指す手札のカードID。"""
    me, ps, _ = _my(obs)
    hand = ps.get("hand") or []
    i = int(o.get("index", -1))
    if not (0 <= i < len(hand)) or not hand[i]:
        return None
    return int(hand[i].get("id", 0))


def _ability_card_id(obs: dict, o: dict) -> int | None:
    """ABILITY 選択肢が指す場のポケモンのカードID。"""
    me, ps, _ = _my(obs)
    area = int(o.get("area", -1))
    key = {AREA_ACTIVE: "active", AREA_BENCH: "bench"}.get(area)
    if key is None:
        return None
    arr = ps.get(key) or []
    i = int(o.get("index", -1))
    if not (0 <= i < len(arr)) or not arr[i]:
        return None
    return int(arr[i].get("id", 0))


def _describe(obs: dict, o: dict) -> dict:
    """ログ用の選択肢の要約（後から機構分類できる粒度で残す）。"""
    t = _opt_type(o)
    d: dict = {"type": t}
    if t == OPT_PLAY:
        d["card_id"] = _hand_card_id(obs, o)
    elif t == OPT_ABILITY:
        d["card_id"] = _ability_card_id(obs, o)
    elif t == OPT_ATTACK:
        d["attack_id"] = int(o.get("attackId", 0) or 0)
    elif t == OPT_END_TURN:
        d["end_turn"] = True
    return d
