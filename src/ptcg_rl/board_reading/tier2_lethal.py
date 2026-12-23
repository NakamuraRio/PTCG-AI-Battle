"""フェーズ5 (REV:17/D18): リーサル・オラクル Tier2 — 交代・昇格込みの完全化。

Tier1（`lethal_oracle`）は「今のアクティブで殴る」勝ち筋しか見ていない。
本モジュールはそれ以外の2経路を厳密に足す。

  T14 交代リーサル f4r … にげる → エネ破棄 → ベンチ昇格 → 昇格先の技でKO＋サイド取り切り
  T15 昇格リーサル f8  … 自アクティブがKOされた直後の「次に出す子」選択で、
                         その子を出せば今ターン勝てるかを候補ごとに判定

**torch 非依存**（`lethal_oracle` と同じ制約。提出インライン可能性を保つ）。

════════════════════════════════════════════════════════════════════
実測で確定した文脈ID（コードを読むだけでは誤る＝ボスゲート時代の教訓・指令の明示要求）
════════════════════════════════════════════════════════════════════

900試合データセットの実走から測った（200試合ぶんの集計）:

| 文脈 | ID | 根拠 |
|---|---|---|
| にげるの宣言 | 0（MAIN） | RETREAT 選択肢(type=12) は MAIN に出る |
| **捨てるエネの選択** | **30**（DISCARD_ENERGY） | にげる直後に必ず挟まる。ここで盤面のエネが減る |
| **にげる後の昇格** | **3**（SWITCH） | ctx30 の次。ここで初めてベンチと入れ替わる |
| **KO後の昇格** | **4**（TO_ACTIVE） | 自アクティブ不在の決定 337件中 **334件がKO直後**。
  ctx=1(SETUP_ACTIVE) は初期配置で 200件・KO直後は0件だった |

実測トレース例（`bc_archaludon_20261212_0` 決定#74〜77）:
```
#74 ctx=0  にげるを選択          Ogerpon: エネカード7 実効14
#75 ctx=30 捨てるエネを選択       （まだ7/14）
#76 ctx=3  昇格先を選択           **カード6 実効12**（1枚捨てて実効2減）
#77 ctx=0  新しいアクティブで MAIN  Ogerpon はベンチへ
```

**この「カード1枚 = 実効2の喪失」がメガニウム倍化との連動そのもの**である
（指令が名指しした論点）。逆に言うと、メガニウム在場ならカード1枚で
にげるコスト2を払えるので、**捨てる枚数は減るが1枚あたりの打点損失は倍**になる。
"""
from __future__ import annotations

from . import lethal_oracle as LO

# --- 実測で確定した SelectContext（上表の根拠つき） ---
CTX_MAIN = 0
CTX_SWITCH = 3              # にげる後の昇格
CTX_TO_ACTIVE = 4           # **KO後の昇格**（334/337 が KO 直後）
CTX_DISCARD_ENERGY = 30     # にげるコストで捨てるエネの選択

OPT_RETREAT = 12
E_GRASS = LO.E_GRASS


def _cards(mon: dict) -> list[dict]:
    return [c for c in (mon.get("energyCards") or []) if c]


def _retreat_pay_of_card(card: dict, meganium: bool) -> int:
    """そのエネカードが払える**にげるコスト**。実測により **1枚 = 1** で固定。

    **重要な実測結果（初版はここを間違えた）**: おいしげるの倍化は
    `energies`（＝ワザのコスト判定と みつあめ打点）にしか乗らず、
    **にげるコストの支払いには乗らない**。支払いはカード枚数で数える。

    証拠（`bc_marnies_grimmsnarl_20261420_0` #24-27）:

        #24 ctx=0   Meganium  energyCards=[草,草]  energies=[1,1,1,1]  ← 実効4
        #25 ctx=30            energyCards=[草,草]  chosen=[0]          ← 1枚目
        #26 ctx=30            energyCards=[草]     chosen=[0]          ← 2枚目
        #27 ctx=3             energyCards=[]                            ← 2枚とも消えた

    実効4もあるのに、にげる2の支払いでエンジンは**2回**捨てさせている。
    実効で払えるなら1枚で済むはずで、そうなっていない。
    900試合の照合でこの型は28件あり、全件が「予測1枚 / 実際2枚」だった。
    """
    _ = meganium                        # 倍化は支払いに影響しない（実測）
    _ = card
    return 1


def _grass_loss_of_card(card: dict, meganium: bool) -> int:
    """そのカードを捨てたときに失う**実効草エネ**（みつあめストームの打点に直結）。"""
    cid = int(card.get("id", 0))
    if cid == LO.BASIC_GRASS:
        return 2 if meganium else 1
    return 0            # 草を供給しない特殊エネなら みつあめ打点は減らない


def plan_retreat_discard(active: dict, cost: int, meganium: bool) -> dict | None:
    """にげるコスト `cost` を払う**最適な捨て方**を厳密に選ぶ。

    目的関数: 失う実効草エネを最小化（＝みつあめストームの打点損失を最小化）。
    支払いは **1枚 = 1**（`_retreat_pay_of_card` 参照）なので捨てる枚数は常に
    `cost` 枚で固定。よって選ぶ自由度は「どの `cost` 枚を捨てるか」だけになり、
    **草損失の少ない順**（非草 → 草）に貪欲で厳密最適になる
    （カードは「草(損失2 or 1)」「非草(損失0)」の2種しかないため）。

    返り値 None は「エネが足りず にげられない」。
    """
    cs = _cards(active)
    if cost <= 0:
        return {"discard": [], "grass_lost": 0, "cards": 0}
    order = sorted(range(len(cs)),
                   key=lambda i: _grass_loss_of_card(cs[i], meganium))
    paid = 0
    picked: list[int] = []
    for i in order:
        if paid >= cost:
            break
        paid += _retreat_pay_of_card(cs[i], meganium)
        picked.append(i)
    if paid < cost:
        return None
    return {"discard": picked,
            "grass_lost": sum(_grass_loss_of_card(cs[i], meganium) for i in picked),
            "cards": len(picked)}


def can_retreat(obs: dict) -> tuple[bool, str]:
    """にげられるか（理由つき）。**選択肢の実在**を最優先の根拠にする。"""
    cur = obs.get("current") or {}
    if cur.get("retreated"):
        return False, "already_retreated"
    me = int(cur.get("yourIndex", 0))
    ps = (cur.get("players") or [{}, {}])[me]
    if ps.get("asleep") or ps.get("paralyzed"):
        return False, "status_locked"
    arr = ps.get("active") or []
    if not (arr and arr[0]):
        return False, "no_active"
    bench = [b for b in (ps.get("bench") or []) if b]
    if not bench:
        return False, "no_bench"
    cards, _ = LO._tables()
    cd = cards.get(int(arr[0].get("id", 0)))
    if cd is None:
        return False, "unknown_card"
    meg = LO.meganium_in_play(ps)
    if plan_retreat_discard(arr[0], int(cd.retreatCost or 0), meg) is None:
        return False, "not_enough_energy"
    return True, "ok"


def obs_with_my_active(obs: dict, bench_index: int,
                       pay_retreat_cost: bool = True) -> dict:
    """**T23 反実仮想API**: 自分がベンチの `bench_index` と入れ替わった後の盤面を作る。

    相手側の `lethal_oracle.obs_with_opponent_active` と対になる自分側の版。
    C3/C6 はこれを import して使う（同機能を各自で持たない — D27 の一本化）。

    `pay_retreat_cost=True`（既定・にげる扱い）:
      にげるコストぶんのエネを**打点損失が最小になる捨て方**で破棄し
      （`plan_retreat_discard`＝みつあめストームの実効草の減りを最小化）、
      `current.retreated` を True にする。エネが足りず にげられない盤面では
      **入れ替えを行わず obs の複製をそのまま返す**（呼び出し側は
      `can_retreat()` で先に可否を見るのが安全）。

    `pay_retreat_cost=False`:
      コストを払わない素の入れ替え（KO後の昇格・仮想的な差し替えの検討用）。
      `retreated` は変更しない。

    **実測で確定した整合**（150試合・にげる99件の前後比較, 2026-08-11）:
      - `appearThisTurn` は **どの役割でも変化しない**（昇格した子 99件・
        元アクティブ 99件・その他 306件で、504件すべて値が保存された）。
        「場に出たターン」を表すフラグであって「バトル場に出たターン」ではない
      - `current.retreated` は **False→True が 99/99**（にげた場合のみ）

    盤面の書き換えは obs の深いコピーに対して行う。`energies`（実効リスト）と
    `energyCards`（実カード）の**両方**を整合させる — 片方だけ直すと
    みつあめ打点（energies 基準）とコスト支払い（カード基準）が食い違う。
    """
    cur0 = obs.get("current") or {}
    players = cur0.get("players") or []
    if len(players) < 2:
        return obs
    me = int(cur0.get("yourIndex", 0))
    ps0 = players[me]
    active0 = (ps0.get("active") or [None])[0]
    discard: list[int] = []
    if active0 is None:
        # **KO後（アクティブ不在）**。押し戻す相手が居ないので、にげるコストの
        # 概念自体が無い。昇格だけ行う（`promotion_lethal` と同じ状況）。
        return _obs_after_promote(obs, bench_index, [], set_retreated=False)
    if pay_retreat_cost:
        cards, _ = LO._tables()
        cd = cards.get(int(active0.get("id", 0)))
        if cd is None:
            return obs
        plan = plan_retreat_discard(active0, int(cd.retreatCost or 0),
                                    LO.meganium_in_play(ps0))
        if plan is None:
            return obs               # エネ不足＝にげられない。盤面は動かさない
        discard = plan["discard"]
    return _obs_after_promote(obs, bench_index, discard,
                              set_retreated=pay_retreat_cost)


def _obs_after_promote(obs: dict, bench_index: int, discard_idx: list[int],
                       set_retreated: bool = True) -> dict:
    """「にげる＋エネ破棄＋昇格」を適用した観測を作る（エンジン再実行なし）。

    捨てるエネの添字を**呼び出し側が決める**下位関数。公開APIは
    `obs_with_my_active`（そちらが最適な捨て方を自分で決める）。
    """
    import copy
    new = copy.deepcopy({k: v for k, v in obs.items() if k != "search_begin_input"})
    cur = new["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    active = (ps.get("active") or [None])[0]
    bench = [b for b in (ps.get("bench") or []) if b]
    if not (0 <= bench_index < len(bench)):
        return new
    if active is None:
        # アクティブ不在（KO後）: 押し戻すものが無いので昇格だけ
        promoted = bench[bench_index]
        ps["bench"] = [b for b in bench if b is not promoted]
        ps["active"] = [promoted]
        return new
    meg = LO.meganium_in_play(ps)
    cs = _cards(active)
    keep = [c for i, c in enumerate(cs) if i not in set(discard_idx)]
    # 捨てたカードが `energies` から何個消えるか。草は倍化ぶんまとめて消え、
    # 非草は1個。にげるコストの支払い単位（常に1）とは別物なので混同しない。
    lost_eff = sum(max(1, _grass_loss_of_card(cs[i], meg)) for i in discard_idx)
    active["energyCards"] = keep
    en = [int(e) for e in (active.get("energies") or [])]
    lost_grass = sum(_grass_loss_of_card(cs[i], meg) for i in discard_idx)
    for _ in range(lost_grass):
        if E_GRASS in en:
            en.remove(E_GRASS)
    for _ in range(max(0, lost_eff - lost_grass)):
        if en:
            en.pop()
    active["energies"] = en
    # 入れ替え
    promoted = bench[bench_index]
    ps["bench"] = [b for b in bench if b is not promoted] + [active]
    ps["active"] = [promoted]
    # `appearThisTurn` は触らない（実測: にげても値は保存される。504件でフリップ0）
    if set_retreated:
        cur["retreated"] = True
    return new


def retreat_lethal(obs: dict, shield_lookup=None) -> dict:
    """T14: 交代リーサル f4r。ベンチ × 捨て方 × 技 × 装着配分の有限全探索。

    捨て方は `plan_retreat_discard` が最適解を与えるので、探索は
    **ベンチ × （その盤面での最大打点）** に落ちる（技と装着配分は
    `lethal_oracle.best_damage_with_budget` が内部で全探索している）。
    """
    ok, why = can_retreat(obs)
    if not ok:
        return {"lethal": False, "reason": why, "routes": []}
    cur = obs["current"]
    me = int(cur["yourIndex"])
    ps, op = cur["players"][me], cur["players"][1 - me]
    opp_arr = op.get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    if opp_active is None:
        return {"lethal": False, "reason": "no_opponent_active", "routes": []}
    my_prizes = len(ps.get("prize") or [])
    hp = int(opp_active.get("hp") or 0)
    gain = LO.effective_prize_gain(opp_active)
    if hp <= 0 or gain <= 0 or gain < my_prizes or my_prizes <= 0:
        return {"lethal": False, "reason": "prize_not_enough", "routes": []}

    cards, _ = LO._tables()
    active = (ps.get("active") or [None])[0]
    cd = cards.get(int(active.get("id", 0)))
    cost = int(cd.retreatCost or 0)
    meg = LO.meganium_in_play(ps)
    plan = plan_retreat_discard(active, cost, meg)
    bench = [b for b in (ps.get("bench") or []) if b]
    sh = 0
    if shield_lookup is not None:
        sh = int(shield_lookup(opp_active.get("serial")))

    routes = []
    for bi, b in enumerate(bench):
        nxt = _obs_after_promote(obs, bi, plan["discard"])
        nps = nxt["current"]["players"][me]
        nplan = LO._attach_plan(nxt)
        d_now = LO.best_damage_with_budget(nxt, opp_active, False, 0, nplan, sh)
        d_clo = LO.best_damage_with_budget(
            nxt, opp_active, False, nplan["deterministic_attach"], nplan, sh)
        # **防御効果は「相手のバトル場」に付いているものを見る**。
        # 初版は自分の昇格先 `b` を防御側として渡しており、コイン護りを
        # まるごと取り逃していた（2026-08-11 の8,100ペア本測定で顕在化:
        # Hop's Phantump の Splashing Dodge 持ちを「確定」と判定して交代し、
        # 打点540の教師の手を打点300に落として負けた例が4件）。
        guard = LO._defensive_shield(opp_active, int(b.get("id", 0)), d_clo,
                                     obs=obs)
        bcd = cards.get(int(b.get("id", 0)))
        routes.append({
            "bench_index": bi, "promoted": bcd.name if bcd else "?",
            "discard_cards": plan["cards"], "grass_lost": plan["grass_lost"],
            "damage_now": d_now, "damage_closure": d_clo,
            "target_hp": hp, "prize_gain": gain,
            # **即時基準**（にげて出した子がその場で届く）だけを確定とする。
            # 閉包基準（追加装着が要る）は特性のエネ加速を当て込むが、
            # 「その特性を今ターン既に使ったか」は観測に載らないため執行できない
            # 実測: 閉包基準だけで立った交代リーサル4件は**全件**勝てなかった。
            "certain": bool(d_now >= hp and guard is None),
            "certain_closure": bool(d_clo >= hp and guard is None),
            "shield": guard,
        })
    certain = [r for r in routes if r["certain"]]
    return {"lethal": bool(certain), "reason": "ok" if certain else "no_route",
            "routes": routes, "best": (certain[0] if certain else None),
            "retreat_cost": cost, "meganium": meg,
            "discard_plan": plan}


def promotion_lethal(obs: dict, shield_lookup=None) -> dict:
    """T15: 昇格リーサル f8。KO直後の「次に出す子」候補ごとに今ターン勝てるかを判定。

    obs は**KO後の状態**（倒れた子のエネは既に喪失済み）なので、盤面の読み取りは
    そのままでよい。昇格後に自分の番が続く場合のフル閉包（装着→技）で判定する。

    **注意**: 相手のターン中にKOされた場合、昇格しても自分の番は来ないので勝てない。
    `current.turn` の偶奇と `firstPlayer` から自分の番かを判定する。
    """
    cur = obs.get("current") or {}
    sel = obs.get("select") or {}
    ctx = int(sel.get("context", -1))
    options = sel.get("option") or []
    out = {"context": ctx, "is_promotion": ctx in (CTX_TO_ACTIVE, CTX_SWITCH),
           "my_turn": None, "candidates": []}
    if not out["is_promotion"] or not (cur.get("players") or []):
        return out
    me = int(cur.get("yourIndex", 0))
    ps, op = cur["players"][me], cur["players"][1 - me]
    opp_arr = op.get("active") or []
    opp_active = opp_arr[0] if opp_arr else None
    turn = int(cur.get("turn", 0) or 0)
    first = int(cur.get("firstPlayer", -1))
    my_turn = (turn % 2 == 1) == (first == me) if first in (0, 1) else None
    out["my_turn"] = my_turn
    if opp_active is None or not my_turn:
        return out                      # 相手ターン中の昇格は今ターン勝てない
    my_prizes = len(ps.get("prize") or [])
    hp = int(opp_active.get("hp") or 0)
    gain = LO.effective_prize_gain(opp_active)
    sh = 0
    if shield_lookup is not None:
        sh = int(shield_lookup(opp_active.get("serial")))
    cards, _ = LO._tables()
    bench = [b for b in (ps.get("bench") or []) if b]

    for i, o in enumerate(options):
        idx = o.get("index")
        target = None
        if idx is not None and int(o.get("area", 5)) == 5 and 0 <= int(idx) < len(bench):
            target = bench[int(idx)]
        if target is None:
            continue
        nxt = _promote_only(obs, target)
        nplan = LO._attach_plan(nxt)
        d_clo = LO.best_damage_with_budget(
            nxt, opp_active, False, nplan["deterministic_attach"], nplan, sh)
        # 防御効果は相手のバトル場を見る（`retreat_lethal` と同じ誤りが
        # ここにもあった。自分の昇格先を防御側として渡していた）
        guard = LO._defensive_shield(opp_active, int(target.get("id", 0)),
                                     d_clo, obs=obs)
        ko = d_clo >= hp and hp > 0 and guard is None
        tcd = cards.get(int(target.get("id", 0)))
        out["candidates"].append({
            "option": i, "name": tcd.name if tcd else "?",
            "damage_closure": d_clo, "target_hp": hp,
            "margin": d_clo - hp,
            "lethal": bool(ko and gain > 0 and gain >= my_prizes > 0),
        })
    out["lethal"] = any(c["lethal"] for c in out["candidates"])
    return out


def _promote_only(obs: dict, target: dict) -> dict:
    """アクティブ不在の盤面で target を昇格させた観測を作る。

    T23 の一本化により、実体は `obs_with_my_active` に委譲する
    （同じ盤面変換を2箇所に持たない）。serial で候補の位置を引き直す。
    """
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return obs
    me = int(cur.get("yourIndex", 0))
    bench = [b for b in (players[me].get("bench") or []) if b]
    serial = int((target or {}).get("serial", -1))
    idx = next((i for i, b in enumerate(bench)
                if int(b.get("serial", -1)) == serial), None)
    if idx is None:
        import copy
        return copy.deepcopy({k: v for k, v in obs.items()
                              if k != "search_begin_input"})
    return obs_with_my_active(obs, idx, pay_retreat_cost=False)


def obs_after_closure(obs: dict) -> dict:
    """**T25-③ 反実仮想API（C3 依頼・orders REV:25 §2 / D35）**:
    自分のターンを**閉じた後**の盤面を返す。

    なぜ必要か（C3 の実測が根拠）:
      交代「前」の盤面で相手の脅威を判定すると **「逃げても危険」と3倍過大に言う**
      （平均予測 0.369 vs 実測 0.111 / AUC 0.6075→0.7838・ECE 0.2573→0.0544）。
      基準点をターン終了時点へ寄せるほど当たる。

    **何を閉じるか（決定的なものだけ）**:
      1. 基本草エネの装着 … `lethal_oracle._attach_plan` の `deterministic_attach`
         枚数ぶん。貼り先の規約もそのまま踏襲する:
           - 手貼り(1) と じゅくせいチャージ(カミツオロチex 1体につき1) は**任意の相手**へ
           - みどりのまい(オーガポンex) は**そのオーガポン自身**にしか貼れない
         貼り先は「バトル場優先 → 残りはオーガポン自身」。バトル場に寄せるのは
         打点・技コストに効くのがバトル場だから（`best_damage_with_budget` と同規約）。

    **何を閉じないか（引き次第・選択次第なので決定的でない）**:
      - 進化（手札の進化先が引けているかに依存し、`hand` は自分側しか見えないが
        「今この瞬間に手札にある」ことしか分からず、ドローで増える分は不定）
      - サポート/グッズによる盤面変化・ボスの指令
      - 相手の選択（ボスで引きずり出される等）
    返り値の `closure` にどれを何枚適用したかを入れるので、**呼び出し側は
    「閉じ切っていない」ことを前提に使うこと**（束縛側で使うなら安全側）。

    `obs_with_my_active`（T23）と同じ設計思想の延長で、盤面の深いコピーに対して
    `energies`（実効リスト）と `energyCards`（実カード）の**両方**を整合させる。
    """
    import copy
    cur0 = obs.get("current") or {}
    players = cur0.get("players") or []
    if len(players) < 2:
        return obs
    plan = LO._attach_plan(obs)
    n = int(plan["deterministic_attach"])
    new = copy.deepcopy({k: v for k, v in obs.items()
                         if k != "search_begin_input"})
    cur = new["current"]
    me = int(cur["yourIndex"])
    ps = cur["players"][me]
    meg = LO.meganium_in_play(ps)
    per_card = 2 if meg else 1          # おいしげるは `energies` 側に展開される
    applied = {"to_active": 0, "to_ogerpon": 0}

    def _attach(mon: dict) -> None:
        cards = mon.get("energyCards")
        if cards is None:
            cards = []
            mon["energyCards"] = cards
        cards.append({"id": LO.BASIC_GRASS, "serial": -1})
        en = [int(e) for e in (mon.get("energies") or [])]
        en.extend([E_GRASS] * per_card)
        mon["energies"] = en

    active = (ps.get("active") or [None])[0]
    free = int(plan["free_slots"])
    left = n
    # 手貼り＋じゅくせいチャージ ぶんはバトル場へ寄せる
    if active is not None:
        k = min(left, free)
        for _ in range(k):
            _attach(active)
        applied["to_active"] += k
        left -= k
    # みどりのまい ぶんは各オーガポン自身へ
    if left > 0:
        for p in LO.my_mons(ps):
            if left <= 0:
                break
            if int(p.get("id", 0)) == LO.OGERPON_EX:
                _attach(p)
                applied["to_ogerpon"] += 1
                left -= 1
    cur["energyAttached"] = True
    new["closure"] = {"deterministic_attach": n, "applied": applied,
                      "meganium": meg, "per_card_energies": per_card,
                      "not_modeled": ["evolution", "supporter", "item", "boss",
                                      "opponent_choice"]}
    return new
