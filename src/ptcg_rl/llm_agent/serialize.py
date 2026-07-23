"""obs → 英語テキスト直列化（LLMプロンプト生成）。

設計上の要点:
  - **合法手の並び順は `obs["select"]["option"]` の生順序をそのまま使う**。
    番号 = option配列のindex であり、`mcts_expert/actions.py` が扱うindexと完全一致する。
    後段の蒸留（案1: 候補ランカー）でLLMのスコア配列を既存エンコーダの候補次元へ
    そのまま貼れるようにするため、ここは絶対にソート・フィルタしない。
  - **隠れ情報は一切出さない**: 相手の手札中身・山札・サイド中身は渡さない（枚数のみ）。
  - SDKは attack名の解決にのみ使い、無ければ degrade する（CI/単体テストのため）。
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

from .card_text import card_name, load_card_texts, render_card_reference

# --- enum名（cg/api.py と一致） ---
AREA_NAME = {
    1: "deck", 2: "hand", 3: "discard", 4: "active", 5: "bench",
    6: "prize", 7: "stadium", 8: "energy", 9: "tool",
    10: "preEvolution", 11: "player", 12: "looking",
}
OPTION_NAME = {
    0: "NUMBER", 1: "YES", 2: "NO", 3: "CARD", 4: "TOOL_CARD", 5: "ENERGY_CARD",
    6: "ENERGY", 7: "PLAY", 8: "ATTACH", 9: "EVOLVE", 10: "ABILITY", 11: "DISCARD",
    12: "RETREAT", 13: "ATTACK", 14: "END", 15: "SKILL", 16: "SPECIAL_CONDITION",
}
ENERGY_NAME = {
    0: "C", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P",
    6: "F", 7: "D", 8: "M", 9: "N", 10: "Rainbow", 11: "TeamRocket",
}
# SelectContext: LLMに「今なにを選ばされているか」を伝える最重要情報
CONTEXT_NAME = {
    0: "main action", 1: "set up your Active Pokemon", 2: "set up your Bench Pokemon",
    3: "choose a Pokemon to switch with your Active", 4: "choose a Pokemon to move to Active",
    5: "choose a Pokemon to put on your Bench", 6: "choose a Pokemon to put into play",
    7: "choose a card to add to your hand", 8: "choose a card to discard",
    9: "choose a card to return to your deck", 10: "choose a card to put on the bottom of your deck",
    11: "choose a card to put in your prizes", 12: "choose a card to leave where it is",
    13: "choose a Pokemon to place damage counters on",
    14: "choose a Pokemon to place damage counters on (free placement)",
    15: "choose a Pokemon to damage", 16: "choose a Pokemon to remove damage counters from",
    17: "choose a Pokemon to heal", 18: "choose the Pokemon to evolve FROM",
    19: "choose the Pokemon to evolve INTO", 20: "choose a Pokemon to devolve",
    21: "choose the Pokemon to attach the card to", 22: "choose the card to attach",
    23: "choose the Pokemon to remove the card from", 24: "choose a card to look at",
    25: "choose the card to apply the effect to", 26: "choose an Energy card to discard",
    27: "choose a Pokemon Tool to discard", 28: "choose an Energy card to replace",
    29: "choose a card to discard", 30: "choose Energy to discard",
    31: "choose Energy to return to your hand", 32: "choose Energy to return to your deck",
    33: "choose Energy to switch", 34: "choose the order of effect activation",
    35: "choose an Attack to use", 36: "choose an Attack to disable",
    37: "choose the evolution source and target", 38: "choose how many cards to draw",
    39: "choose how many damage counters to place",
    40: "choose how many damage counters to remove", 41: "do you want to go first?",
    42: "do you want to redraw (mulligan)?", 43: "do you want to activate the effect?",
    44: "do you want to choose the first effect?", 45: "do you want to devolve further?",
    46: "do you want to call heads?", 47: "choose the Special Condition to affect",
    48: "choose the Special Condition to recover",
}
LOG_NAME = {
    0: "SHUFFLE", 1: "HAS_BASIC_POKEMON", 2: "TURN_START", 3: "TURN_END", 4: "DRAW",
    5: "DRAW_REVERSE", 6: "MOVE_CARD", 7: "MOVE_CARD_REVERSE", 8: "SWITCH", 9: "CHANGE",
    10: "PLAY", 11: "ATTACH", 12: "EVOLVE", 13: "DEVOLVE", 14: "MOVE_ATTACHED",
    15: "ATTACK", 16: "HP_CHANGE", 17: "POISONED", 18: "BURNED", 19: "ASLEEP",
    20: "PARALYZED", 21: "CONFUSED", 22: "COIN", 23: "RESULT",
}
SPECIAL_CONDITION_NAME = {0: "Poison", 1: "Burn", 2: "Sleep", 3: "Paralyze", 4: "Confuse"}

# 相手が使ったカードとして累積サマリに残すログ種別
_OPP_REVEAL_LOGS = (10, 11, 12, 15)  # PLAY / ATTACH / EVOLVE / ATTACK


@functools.lru_cache(maxsize=1)
def _attack_table() -> dict:
    """attackId -> Attack。SDK未取得の環境では空dictにdegradeする。"""
    try:
        from ..envs import sdk_adapter

        return sdk_adapter.attack_table()
    except Exception:
        return {}


def _attack_desc(attack_id: int | None) -> str:
    if attack_id is None:
        return "attack"
    a = _attack_table().get(int(attack_id))
    if a is None:
        return f"attack#{attack_id}"
    cost = "".join(ENERGY_NAME.get(int(e), "?") for e in (a.energies or []))
    dmg = getattr(a, "damage", 0)
    parts = [getattr(a, "name", f"attack#{attack_id}")]
    parts.append(f"cost {{{cost}}}" if cost else "cost none")
    if dmg:
        parts.append(f"base damage {dmg}")
    return ", ".join(parts)


# ---------- 盤面 ----------

def _card_at(cur: dict, player_index: int | None, area: int | None, index: int | None,
             sel: dict | None = None) -> dict | None:
    """current.players[pi][area][index] のカードdict。sdk_adapter._card_at のSDK非依存版。

    **DECK(=1) だけは例外**: PlayerState は山札を枚数(`deckCount`)でしか持たず、
    実体は「今めくって見せている分」として `select["deck"]` に入る。ここを参照しないと
    山札からのサーチ/選択でカード名が解決できず、LLMには `?` としか見えなくなる。
    """
    key = AREA_NAME.get(int(area)) if area is not None else None
    if key is None or index is None:
        return None
    if key == "deck":
        arr = (sel.get("deck") if sel else None) or []
    elif key == "stadium":
        arr = cur.get("stadium") or []
    elif key == "looking":
        arr = cur.get("looking") or []
    else:
        players = cur.get("players") or []
        if player_index is None or player_index >= len(players):
            return None
        arr = players[player_index].get(key) or []
    idx = int(index)
    return arr[idx] if 0 <= idx < len(arr) else None


def _energies_str(poke: dict) -> str:
    es = poke.get("energies") or []
    if not es:
        return "no energy"
    counts: dict[str, int] = {}
    for e in es:
        k = ENERGY_NAME.get(int(e), "?")
        counts[k] = counts.get(k, 0) + 1
    return "energy " + "".join(f"{{{k}}}x{v}" if v > 1 else f"{{{k}}}" for k, v in counts.items())


def _pokemon_str(poke: dict | None, slot: str) -> str:
    if not poke:
        return f"{slot}: (empty)"
    name = card_name(poke.get("id"))
    hp, maxhp = poke.get("hp"), poke.get("maxHp")
    bits = [f"{name}", f"HP {hp}/{maxhp}", _energies_str(poke)]
    tools = poke.get("tools") or []
    if tools:
        bits.append("tools: " + ", ".join(card_name(t.get("id")) for t in tools))
    pre = poke.get("preEvolution") or []
    if pre:
        bits.append("evolved from " + ", ".join(card_name(p.get("id")) for p in pre))
    if poke.get("appearThisTurn"):
        bits.append("played this turn")
    return f"{slot}: " + " | ".join(bits)


def _conditions_str(ps: dict) -> str:
    keys = [("poisoned", "Poisoned"), ("burned", "Burned"), ("asleep", "Asleep"),
            ("paralyzed", "Paralyzed"), ("confused", "Confused")]
    on = [label for k, label in keys if ps.get(k)]
    return ", ".join(on) if on else "none"


def _counted(card_ids: list[int]) -> str:
    """カードIDリスト -> 'Name x2, Other' の形。トラッシュ表示のトークン節約。"""
    counts: dict[str, int] = {}
    for cid in card_ids:
        n = card_name(cid)
        counts[n] = counts.get(n, 0) + 1
    return ", ".join(f"{n} x{c}" if c > 1 else n for n, c in sorted(counts.items())) or "(empty)"


def render_side(cur: dict, pi: int, is_me: bool) -> str:
    ps = (cur.get("players") or [])[pi]
    who = "YOU" if is_me else "OPPONENT"
    lines = [f"### {who}"]
    active = (ps.get("active") or [None])[0] if (ps.get("active") or []) else None
    lines.append("  " + _pokemon_str(active, "Active"))
    bench = ps.get("bench") or []
    if bench:
        for i, p in enumerate(bench):
            lines.append("  " + _pokemon_str(p, f"Bench#{i}"))
    else:
        lines.append("  Bench: (empty)")
    lines.append(f"  Special conditions on Active: {_conditions_str(ps)}")
    lines.append(f"  Prize cards left: {len(ps.get('prize') or [])}")
    lines.append(f"  Deck: {ps.get('deckCount', 0)} cards")
    if is_me:
        hand = ps.get("hand") or []
        lines.append(f"  Hand ({len(hand)} cards):")
        for i, c in enumerate(hand):
            lines.append(f"    hand#{i}: {card_name(c.get('id'))}")
    else:
        # 相手の手札は枚数のみ（隠れ情報を出さない）
        lines.append(f"  Hand: {ps.get('handCount', 0)} cards (contents hidden)")
    lines.append("  Discard: " + _counted([c.get("id") for c in (ps.get("discard") or [])]))
    return "\n".join(lines)


def render_board(cur: dict) -> str:
    me = int(cur["yourIndex"])
    opp = 1 - me
    head = [
        "## BOARD",
        f"Turn {cur.get('turn', 0)} (action #{cur.get('turnActionCount', 0)} this turn)"
        f" | you are player {me}"
        f" | {'you go first' if cur.get('firstPlayer', -1) == me else 'opponent goes first'}",
    ]
    flags = []
    for k, label in (("supporterPlayed", "Supporter already played"),
                     ("stadiumPlayed", "Stadium already played"),
                     ("energyAttached", "Energy already attached"),
                     ("retreated", "already retreated")):
        if cur.get(k):
            flags.append(label)
    head.append("This turn: " + (", ".join(flags) if flags else "nothing used yet"))
    stadium = cur.get("stadium") or []
    head.append("Stadium in play: " + (card_name(stadium[0].get("id")) if stadium else "none"))
    looking = cur.get("looking")
    if looking:
        head.append("Cards you are looking at: "
                    + ", ".join(card_name(c.get("id")) if c else "(face-down)" for c in looking))
    return "\n".join(head + ["", render_side(cur, me, True), "", render_side(cur, opp, False)])


# ---------- 合法手 ----------

def _slot_ref(cur: dict, pi: int | None, area: int | None, index: int | None, me: int,
              sel: dict | None = None) -> str:
    """カード参照を 'Name (your bench#1)' の形へ。"""
    card = _card_at(cur, pi, area, index, sel)
    area_label = AREA_NAME.get(int(area), f"area{area}") if area is not None else "?"
    owner = "your" if pi is None or int(pi) == me else "opponent's"
    loc = f"{owner} {area_label}#{index}"
    return f"{card_name(card.get('id')) if card else '?'} ({loc})"


def describe_option(opt: dict, cur: dict, me: int, sel: dict | None = None) -> str:
    """1つのoptionを人間可読な英語へ。未知typeでも落とさない。

    `sel` は山札からの選択(area=DECK)でカード実体を引くのに必要。省略すると
    その種の選択肢が `?` になるため、実運用では必ず渡すこと。
    """
    t = opt.get("type")
    tname = OPTION_NAME.get(int(t), f"TYPE{t}") if t is not None else "UNKNOWN"
    pi = opt.get("playerIndex")
    pi = me if pi is None else int(pi)

    if t == 0:  # NUMBER
        return f"{tname}: choose the number {opt.get('number')}"
    if t == 1:
        return "YES"
    if t == 2:
        return "NO"
    if t == 7:  # PLAY: index は手札内index、areaは持たない
        return f"{tname}: play {_slot_ref(cur, pi, 2, opt.get('index'), me, sel)} from your hand"
    if t == 8:  # ATTACH
        src = _slot_ref(cur, pi, opt.get("area"), opt.get("index"), me, sel)
        dst = _slot_ref(cur, pi, opt.get("inPlayArea"), opt.get("inPlayIndex"), me, sel)
        return f"{tname}: attach {src} to {dst}"
    if t == 9:  # EVOLVE
        src = _slot_ref(cur, pi, opt.get("area"), opt.get("index"), me, sel)
        dst = _slot_ref(cur, pi, opt.get("inPlayArea"), opt.get("inPlayIndex"), me, sel)
        return f"{tname}: evolve {dst} into {src}"
    if t == 10:  # ABILITY
        return f"{tname}: use the Ability of {_slot_ref(cur, pi, opt.get('area'), opt.get('index'), me, sel)}"
    if t == 11:  # DISCARD
        return f"{tname}: discard {_slot_ref(cur, pi, opt.get('area'), opt.get('index'), me, sel)}"
    if t == 12:
        return f"{tname}: retreat your Active Pokemon"
    if t == 13:  # ATTACK
        return f"{tname}: {_attack_desc(opt.get('attackId'))}"
    if t == 14:
        return f"{tname}: end your turn"
    if t == 15:  # SKILL
        cid = opt.get("cardId")
        target = card_name(cid) if cid else "a Special Condition"
        return f"{tname}: resolve the effect of {target}"
    if t == 16:  # SPECIAL_CONDITION
        sc = opt.get("specialConditionType")
        return f"{tname}: {SPECIAL_CONDITION_NAME.get(int(sc), '?') if sc is not None else '?'}"
    if t in (4, 5, 6):  # TOOL_CARD / ENERGY_CARD / ENERGY（場のポケモンに付いたカード）
        holder = _slot_ref(cur, pi, opt.get("area"), opt.get("index"), me, sel)
        sub = opt.get("toolIndex") if t == 4 else opt.get("energyIndex")
        extra = f", count {opt.get('count')}" if opt.get("count") else ""
        return f"{tname}: the card #{sub} attached to {holder}{extra}"
    # CARD(3) ほか
    return f"{tname}: {_slot_ref(cur, pi, opt.get('area'), opt.get('index'), me, sel)}"


def render_options(obs: dict) -> str:
    """合法手を **option配列の生順序のまま** 0-origin で列挙する（順序変更は禁止）。"""
    cur = obs["current"]
    sel = obs["select"]
    me = int(cur["yourIndex"])
    options = sel.get("option") or []
    n = len(options)
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    ctx = CONTEXT_NAME.get(int(sel.get("context", 0)), f"context{sel.get('context')}")

    lines = ["## DECISION", f"What is being decided: {ctx}"]
    eff = sel.get("effect")
    if eff:
        lines.append(f"This is caused by the effect of: {card_name(eff.get('id'))}")
    ctx_card = sel.get("contextCard")
    if ctx_card:
        lines.append(f"The card concerned is: {card_name(ctx_card.get('id'))}")
    if sel.get("remainEnergyCost"):
        lines.append(f"Remaining Energy cost to pay: {sel['remainEnergyCost']}")
    if sel.get("remainDamageCounter"):
        lines.append(f"Remaining damage counters to place: {sel['remainDamageCounter']}")
    deck_view = sel.get("deck")
    if deck_view:
        lines.append("Cards revealed from the deck: "
                     + _counted([c.get("id") for c in deck_view if c]))
    lines.append(f"Select between {lo} and {hi} option(s) by index.")
    lines.append("")
    lines.append("## LEGAL OPTIONS")
    for i, opt in enumerate(options):
        lines.append(f"[{i}] {describe_option(opt, cur, me, sel)}")
    return "\n".join(lines)


# ---------- 履歴 ----------

def _log_line(log: dict, me: int) -> str | None:
    """1ログ行を英語へ。ノイズの多い種別(SHUFFLE/DRAW_REVERSE等)は None で捨てる。"""
    t = log.get("type")
    if t is None:
        return None
    t = int(t)
    pi = log.get("playerIndex")
    who = "You" if pi is not None and int(pi) == me else "Opponent"
    if t in (0, 1, 5, 7):  # SHUFFLE / HAS_BASIC / DRAW_REVERSE / MOVE_CARD_REVERSE
        return None
    if t == 2:
        return f"-- {who} started a turn --"
    if t == 3:
        return f"-- {who} ended the turn --"
    if t == 4:  # DRAW: 自分のドローのみ意味がある（相手のは DRAW_REVERSE）
        return f"{who} drew {card_name(log.get('cardId'))}" if int(pi or 0) == me else None
    if t == 6:
        return (f"{who} moved {card_name(log.get('cardId'))} "
                f"from {AREA_NAME.get(log.get('fromArea'), '?')} "
                f"to {AREA_NAME.get(log.get('toArea'), '?')}")
    if t == 8:
        return (f"{who} switched Active {card_name(log.get('cardIdBench'))} "
                f"with Benched {card_name(log.get('cardIdActive'))}")
    if t == 9:
        return f"{who} changed {card_name(log.get('cardIdBefore'))} into {card_name(log.get('cardIdAfter'))}"
    if t == 10:
        return f"{who} played {card_name(log.get('cardId'))}"
    if t == 11:
        return f"{who} attached {card_name(log.get('cardId'))} to {card_name(log.get('cardIdTarget'))}"
    if t == 12:
        return f"{who} evolved {card_name(log.get('cardIdTarget'))} into {card_name(log.get('cardId'))}"
    if t == 13:
        return f"{who} devolved {card_name(log.get('cardIdTarget'))} into {card_name(log.get('cardId'))}"
    if t == 14:
        return (f"{who} moved attached {card_name(log.get('cardId'))} "
                f"from {card_name(log.get('cardIdBefore'))} to {card_name(log.get('cardIdAfter'))}")
    if t == 15:
        return f"{who} attacked with {card_name(log.get('cardId'))} ({_attack_desc(log.get('attackId'))})"
    if t == 16:
        v = log.get("value") or 0
        kind = "damage counters" if log.get("putDamageCounter") else "HP"
        verb = "healed" if v > 0 else "took"
        return f"{card_name(log.get('cardId'))} ({who.lower()}'s) {verb} {abs(v)} {kind}"
    if t in (17, 18, 19, 20, 21):
        name = {17: "Poisoned", 18: "Burned", 19: "Asleep", 20: "Paralyzed", 21: "Confused"}[t]
        recovered = " (recovered)" if log.get("isRecover") else ""
        return f"{card_name(log.get('cardId'))} ({who.lower()}'s) is {name}{recovered}"
    if t == 22:
        return f"{who} flipped a coin: {'HEADS' if log.get('head') else 'TAILS'}"
    if t == 23:
        r = log.get("result")
        reason = {1: "took all prizes", 2: "deck-out", 3: "no Pokemon in Active", 4: "card effect"}
        return (f"MATCH END: winner = player {r} ({reason.get(log.get('reason'), 'unknown')})")
    return f"{who}: {LOG_NAME.get(t, f'LOG{t}')}"


@dataclass
class MatchHistory:
    """試合を通じた公開イベント履歴。ターン境界で区切り、
    「直近Nターンの生ログ + それ以前の累積サマリ」を描画する（要件§4.2）。

    `mcts_expert/history.PublicHistory` は探索用に固定長イベント列を保持するが、
    こちらは**ターン単位の構造**と**相手の使用カード集計**が要るため別実装にする。
    """

    recent_turns: int = 2
    # turns[k] = (turn_number, [log dict, ...])
    turns: list[tuple[int, list[dict]]] = field(default_factory=list)
    opp_used: dict[str, int] = field(default_factory=dict)
    ko_events: list[str] = field(default_factory=list)
    _last_turn: int | None = None

    def reset(self) -> None:
        self.turns.clear()
        self.opp_used.clear()
        self.ko_events.clear()
        self._last_turn = None

    def observe(self, obs: dict) -> None:
        """1意思決定ぶんの obs["logs"] を取り込む。同じobsを二重投入しないこと。"""
        cur = obs.get("current") or {}
        turn = int(cur.get("turn", 0))
        if self._last_turn is not None and turn < self._last_turn:
            self.reset()  # 新しい試合
        self._last_turn = turn
        logs = obs.get("logs") or []
        if not self.turns:
            self.turns.append((turn, []))
        # TURN_START(=2) を見たらそこで新しいバケットを開く。obsの`turn`で束ねると
        # 「観測時点のターン番号」でラベルされ、実際の発生ターンとずれるため。
        for log in logs:
            if int(log.get("type", -1)) == 2:
                self.turns.append((turn, []))
            self.turns[-1][1].append(log)

        me = int(cur.get("yourIndex", 0))
        for log in logs:
            t = log.get("type")
            pi = log.get("playerIndex")
            if t is None or pi is None or int(pi) == me:
                continue
            if int(t) in _OPP_REVEAL_LOGS and log.get("cardId"):
                n = card_name(log.get("cardId"))
                self.opp_used[n] = self.opp_used.get(n, 0) + 1

    def render(self, me: int) -> str:
        recent = self.turns[-self.recent_turns:] if self.recent_turns else []
        older = self.turns[: len(self.turns) - len(recent)]

        lines = ["## HISTORY"]
        if self.opp_used:
            lines.append("Cards the opponent has revealed so far: "
                         + ", ".join(f"{n} x{c}" if c > 1 else n
                                     for n, c in sorted(self.opp_used.items())))
        if older:
            lines.append(f"(events up to turn {older[-1][0]} are only summarized above;"
                         f" the raw log of the most recent {len(recent)} turn(s) follows)")
        for turn, logs in recent:
            lines.append(f"### Turn {turn}")
            body = [s for s in (_log_line(lg, me) for lg in logs) if s]
            lines.extend("  " + s for s in body) if body else lines.append("  (no public events)")
        return "\n".join(lines)


# ---------- プロンプト組み立て ----------

RULES = """You are playing the Pokemon Trading Card Game (Scarlet & Violet era rules).

Core rules you must respect:
- You win by taking all your Prize cards, or if the opponent has no Pokemon in the
  Active Spot, or if the opponent must draw from an empty deck at the start of their turn.
- You take 1 Prize card when you Knock Out an opponent's Pokemon (2 for a Pokemon ex / Mega).
- Each turn you may attach only ONE Energy from your hand, play only ONE Supporter,
  and play only ONE Stadium. You may play any number of Item cards.
- A Pokemon cannot evolve on the turn it was played, and cannot evolve on your first turn.
- Attacking ends your turn.
- Retreating costs Energy and can only be done once per turn.
- Weakness multiplies damage by 2. Resistance reduces damage by 30.
- Damage counters are 10 HP each.

Your job is to choose the single best legal option (or set of options) at every decision
point in order to WIN the match."""

OUTPUT_SPEC = """## OUTPUT FORMAT
Respond with a single JSON object and nothing else:

{
  "indices": [<int>, ...],
  "scores": [<int 0-100>, ... one per legal option, in the same order],
  "reason": "<one or two sentences explaining your choice>",
  "plan": "<your short strategic plan for the next few turns>"
}

Rules for the output:
- "indices" must contain only indices that appear in LEGAL OPTIONS, with no duplicates,
  and its length must satisfy the min/max stated in DECISION.
- "scores" must have exactly one entry per legal option, scoring how good that option is
  right now (100 = clearly best, 0 = terrible). Score every option, not just your pick.
- Keep "reason" and "plan" short. Do not output anything outside the JSON object."""


def build_system_prompt(deck_csv: str) -> str:
    """試合間で完全に不変な部分（= vLLMのprefix cacheに載る部分）。"""
    from .card_text import deck_card_ids

    ids = deck_card_ids(deck_csv)
    deck_ref = render_card_reference(ids, "## YOUR DECK (all card texts)")
    return "\n\n".join([RULES, deck_ref, OUTPUT_SPEC])


def _foreign_card_ids(cur: dict, deck_ids: frozenset[int]) -> list[int]:
    """自デッキ外で盤面に見えているカードID（＝相手のカード）。効果文をuser側に動的追記する。"""
    found: list[int] = []
    seen: set[int] = set()

    def _add(cid) -> None:
        if not cid:
            return
        cid = int(cid)
        if cid in deck_ids or cid in seen:
            return
        seen.add(cid)
        found.append(cid)

    for ps in cur.get("players") or []:
        for zone in ("active", "bench"):
            for p in ps.get(zone) or []:
                if not p:
                    continue
                _add(p.get("id"))
                for t in p.get("tools") or []:
                    _add(t.get("id"))
                for e in p.get("energyCards") or []:
                    _add(e.get("id"))
                for pre in p.get("preEvolution") or []:
                    _add(pre.get("id"))
        for c in ps.get("discard") or []:
            _add(c.get("id"))
    for s in cur.get("stadium") or []:
        _add(s.get("id"))
    return found


def build_user_prompt(obs: dict, history: MatchHistory, deck_csv: str) -> str:
    """毎回変わる部分: 盤面 + 履歴 + 相手カードの効果文 + 合法手。"""
    from .card_text import deck_card_ids

    cur = obs["current"]
    me = int(cur["yourIndex"])
    deck_ids = frozenset(deck_card_ids(deck_csv))
    blocks = [render_board(cur), history.render(me)]
    foreign = _foreign_card_ids(cur, deck_ids)
    if foreign:
        blocks.append(render_card_reference(foreign, "## OPPONENT CARD TEXTS (seen in play)"))
    blocks.append(render_options(obs))
    return "\n\n".join(blocks)


def option_count_bounds(obs: dict) -> tuple[int, int]:
    """(minCount, maxCount) を実際のoption数でクランプして返す。検証側と共有する。"""
    sel = obs["select"]
    n = len(sel.get("option") or [])
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    return lo, hi


__all__ = [
    "MatchHistory",
    "build_system_prompt",
    "build_user_prompt",
    "describe_option",
    "option_count_bounds",
    "render_board",
    "render_options",
]
