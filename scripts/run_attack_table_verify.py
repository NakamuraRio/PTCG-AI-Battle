"""C7（旧C6・orders REV:10）: 技テーブル層1の**全コーパス照合**と T9 検証3本。

C6 がスクラッチで回していた照合器（2,500試合・単プロセス）を、
**リポジトリ資産へ昇格＋並列化＋T9の3検証を同一パスに統合**したもの。

═══════════════════════════════════════════════════════════════════════
このスクリプトが1パスで測るもの
═══════════════════════════════════════════════════════════════════════

| # | 検証 | 中身 |
|---|---|---|
| T9-① | **厳密式の全件照合** | `threat_damage()` の `main` vs 実現ダメージ本体成分。技ごと・残差の機構分類つき |
| T9-② | **経験上界の破れ率** | 実現 ≤ 上界か。**train 試合だけで作った表を test 試合で評価**（同梱表は in-sample なので破れ0は自明。out-of-sample が本当の数字） |
| T9-③ | **使われた技が全件 `usable_now` か** | 準備判定のバグ検出器。違反は攻撃側カード・道具別に分類 |
| T9-④ | **私物情報の非依存**（C7 追加） | 攻撃側の手札の**中身**・サイドを伏せた obs で再計算し、予測が一致するか。`threat_bound` は相手視点から呼ばれるので、ここが破れると本番で別の値になる |

**照合の視点について（設計上の注意・C6 の判断を踏襲する）**

照合は**攻撃側自身の視点**の観測（攻撃の直前の obs）で行う。防御側視点には
「相手ターン中の盤面」の観測が存在しない（相手の番は丸ごと2つの自観測の間で進む）ため、
防御側視点で測ると *式の誤り* ではなく *盤面の古さ* を測ることになる。
テーブルの契約は「**与えられた盤面に対して打点が厳密**」であり、
盤面の古さ（相手が次に何をするか）は呼び出し側＝C3 の予測問題である。
T9-④ はこの契約の裏側、「攻撃側の**非公開**情報に依存していないこと」を測る。

**照合は必ず `attack_table._norm()` を通す**（C6 が2件バグを踏んだ型。
`Hop's` は ASCII だが `Iono’s` は U+2019。静かに過小評価するので装置が要る）。
"""
from __future__ import annotations

import collections
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

OUT = _HERE / "results/board_reading"
EP = _HERE / "data/episodes/pokemon-tcg-ai-battle"
SOURCES = {
    "topband": EP / "_topband_stage",
    "palsystem": EP / "_palsystem_stage",
}

T_ATTACK, T_HP_CHANGE, T_TURN_START, T_TURN_END = 15, 16, 2, 3
T_RESULT, T_MOVE = 23, 6

#: 相手の**選択**・**乱数**で決まる技（点予測できない）。候補集合 or 上界で判定する。
CHOICE_ATTACKS = {608: (0, 1, 2)}          # 608: トラッシュするベンチのエネ 0〜2枚
COIN_ATTACKS = {1092}                      # 1092: 表が出続けた回数（上限なし）

#: T9-④ の私物マスク検定は重い（deepcopy）ので技ごとに上限を設ける
LEAK_CAP_PER_ATTACK = 300
#: 残差の実例保存の上限（技×残差の組ごと）
EXAMPLE_CAP = 8


def _c3():
    from importlib.machinery import SourceFileLoader
    global _C3
    try:
        return _C3
    except NameError:
        _C3 = SourceFileLoader(
            "_c3_pretrain", str(_HERE / "scripts/build_reading_pretrain.py")
        ).load_module()
        return _C3


def split_of(game_key: str) -> str:
    """**試合単位**の決定的ハッシュ分割 70/15/15。

    C1 `battery.split_of` と**同一規則**（同じ md5 と同じ閾値）。
    import ではなく再掲にしたのは `battery` が gymnasium/numpy を引き込み、
    torch非依存で回したいこの照合器の起動を壊すため。
    等価であることは `tests/test_deckout_oracle.py` で固定する。
    """
    import hashlib
    h = int(hashlib.md5(game_key.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def _mask_private(obs: dict, agent: int) -> dict:
    """攻撃側の**非公開**情報を伏せた観測（T9-④）。

    `cg/api.py` の `PlayerState` で相手から見えないのは `hand` の**中身**だけで、
    `handCount` は公開。サイドは両者とも中身が伏せられている。
    ここでは「相手視点から見えるもの」だけを残した観測を作り、
    予測が変わらないこと＝**私物情報に依存していないこと**を確かめる。
    """
    o = copy.deepcopy(obs)
    cur = o.get("current") or {}
    players = cur.get("players") or []
    if len(players) > agent:
        p = players[agent]
        p["hand"] = None                                  # 中身だけ伏せる（枚数は残す）
        p["prize"] = [{"id": 0} for _ in (p.get("prize") or [])]
    cur["looking"] = []
    return o


def _realized(logs: list, i: int, agent: int,
              main_serial: int | None = None) -> tuple[int | None, int, int]:
    """ATTACK（`logs[i]`）の実現ダメージを (本体, ベンチ, 対象数) で返す。

    分離規則は census（`run_attack_table.py`）と同一:
    **相手側で最初に HP が減った serial を本体対象**とし、それ以外をベンチ成分。

    ★C7 の修正（自己検査が拾った自分のバグ）: `logs` は**1視点の全イベントを
    連結したもの**を渡すこと。観測1個ぶんの `logs` だけで探すと、
    **対象選択をともなう技のダメージが次の観測に載る**ため取りこぼす。
    実測の被害は大きく、修正前は 34,551件（全体の20%）を「HP変化なし」として捨てており、
    183 クルーエルアロー（狙撃・要対象選択）は **766件すべてが落ちて照合 n=0** だった。
    """
    first = main_serial
    mv = bv = 0
    seen_any = False
    targets: set[int] = set()
    for e2 in logs[i + 1:]:
        t2 = int(e2.get("type", -1))
        if t2 in (T_ATTACK, T_TURN_END, T_RESULT):
            break
        if t2 != T_HP_CHANGE:
            continue
        v = int(e2.get("value", 0) or 0)
        q = e2.get("playerIndex")
        if v >= 0 or q is None or int(q) == agent:
            continue                       # 回復・自傷・自分側は数えない
        sr = int(e2.get("serial", -1))
        targets.add(sr)
        seen_any = True
        if first is None:
            first = sr
        if sr == first:
            mv += -v
        else:
            bv += -v
    if not seen_any:
        return (None, 0, 0)
    if main_serial is not None and main_serial not in targets:
        # 攻撃直前のバトル場が1度も傷ついていない＝**本体成分が観測できない**
        # （狙撃でベンチだけを撃った等）。本体の照合対象から外す。
        return (None, 0, bv)
    return (first, mv, bv) if first is not None else (None, 0, 0)


def _active_serial(obs: dict, side: int) -> int | None:
    """`obs` の side 側バトル場の serial。

    ★C7 の修正: 本体/ベンチの分離を「最初に傷ついた serial」で決めると、
    **ログがベンチのダメージを先に出す複合技**で本体とベンチが入れ替わる。
    実測で 937/154/1487 の残差 1,237件（全ミスマッチの 99.6%）がこれだった。
    攻撃**直前**の盤面は手元にあるので、バトル場の serial を正解として渡す。
    （`run_attack_table.py` の census も同じ「最初の serial」規則なので、
      同じ偏りが `EMPIRICAL` の bench 列に残っている。main 側は本体＋ベンチを
      取り違えても**上振れ方向**なので束縛としては保守側。）
    """
    cur = (obs or {}).get("current") or {}
    players = cur.get("players") or []
    if len(players) <= side:
        return None
    arr = players[side].get("active") or []
    a = arr[0] if arr else None
    if not a or a.get("serial") is None:
        return None
    return int(a["serial"])


class _KoTracker:
    """1267 ホラーリベンジの条件追跡（C6 実装をそのまま踏襲）。

    カード本文の2条件を公開ログから厳密に復元する:
    ①**前の相手の番**に ②**ワザのダメージで** ③自分の「ホップの」ポケモンがきぜつ。
    """

    def __init__(self, agent: int, cards: dict, norm):
        self.agent, self.cards, self.norm = agent, cards, norm
        self.flag = False        # 直前の相手の番に条件が成立したか
        self.seg = False         # 現在の番で条件が成立したか
        self.owner: int | None = None
        self.dmg_serials: set[int] = set()

    def feed(self, logs: list) -> None:
        for e in logs:
            t = int(e.get("type", -1))
            q = e.get("playerIndex")
            if t == T_TURN_START:
                if q is not None and int(q) == self.agent:
                    self.flag = self.seg
                self.seg = False
                self.owner = int(q) if q is not None else None
                self.dmg_serials = set()
            elif t == T_HP_CHANGE and q is not None and int(q) == self.agent:
                if int(e.get("value", 0) or 0) < 0 and not e.get("putDamageCounter"):
                    self.dmg_serials.add(int(e.get("serial", -1)))
            elif t == T_MOVE and q is not None and int(q) == self.agent:
                # 場(4,5) → トラッシュ(3) で、ワザのダメージを受けた serial なら「きぜつ」
                if int(e.get("fromArea", -1)) in (4, 5) and int(e.get("toArea", -1)) == 3:
                    sr = int(e.get("serial", -1))
                    cid = int(e.get("cardId", 0) or 0)
                    nm = self.norm(self.cards[cid].name) if cid in self.cards else ""
                    if (self.owner is not None and self.owner != self.agent
                            and sr in self.dmg_serials and "Hop's" in nm):
                        self.seg = True


def _new_acc() -> dict:
    return {
        # T9-① 厳密式
        "l1": collections.defaultdict(lambda: {"n": 0, "exact": 0,
                                               "resid": collections.Counter(),
                                               "by_split": collections.Counter()}),
        "l1_zero": collections.defaultdict(lambda: {"n": 0, "exact": 0,
                                                    "resid": collections.Counter(),
                                                    "by_split": collections.Counter()}),
        "l1_diag": collections.Counter(),      # (aid, resid, mods, wk) -> n
        "l1_examples": collections.defaultdict(list),
        "choice_hit": collections.Counter(),   # (aid, "in_set"/"n") 候補集合の被覆
        "coin": collections.Counter(),         # (aid, "le_bound"/"n")
        # T9-② 経験上界（train で作り test で評価するため split 別に貯める）
        "emp": collections.defaultdict(lambda: collections.defaultdict(list)),
        "empwf": collections.defaultdict(lambda: collections.defaultdict(list)),
        # T9-③ 準備判定
        "ready": collections.Counter(),        # "n" / "ok" / "cost_reduce" 等
        "ready_viol": collections.Counter(),   # (aid, attacker_id, tools) -> n
        # T9-④ 私物マスク
        "leak": collections.Counter(),         # (aid, "n"/"same") -> n
        "leak_examples": [],
        # 残差の機構分類
        "mech": collections.Counter(),
        "mech_by_attack": collections.Counter(),
        # 走査の自己検査（census との突き合わせ）
        "seen": collections.Counter(),      # 自視点で見た ATTACK 件数（技別）
        "nohp": collections.Counter(),      # うち相手側HP減少が無く落とした件数
        "meta": collections.Counter(),
    }


def scan_episode(path: Path, acc: dict) -> None:
    from ptcg_rl.board_reading import attack_table as AT
    cards, attacks = AT._tables()
    C3 = _c3()
    try:
        d = json.loads(path.read_text())
    except Exception:                                       # noqa: BLE001
        acc["meta"]["failed"] += 1
        return
    steps = d.get("steps") or []
    if len(steps) < 3 or not isinstance(steps[0], list) or len(steps[0]) < 2:
        acc["meta"]["skipped"] += 1
        return
    sp = split_of(path.stem)
    acc["meta"]["games"] += 1
    acc["meta"][f"games_{sp}"] += 1

    for agent in (0, 1):
        # 1視点のイベントを**全部連結**してから走る（観測をまたぐ取りこぼしを防ぐ）。
        # 各イベントには「それが起きる直前の観測」を添える＝攻撃の直前の盤面。
        stream: list[dict] = []
        owners: list[dict | None] = []
        kos: list[bool] = []
        prev = None
        ko = _KoTracker(agent, cards, AT._norm)
        for _t, obs, _f in C3.fresh_obs_stream(steps, agent):
            logs = obs.get("logs") or []
            for e in logs:
                stream.append(e)
                owners.append(prev)
                kos.append(ko.flag)
            ko.feed(logs)
            prev = obs
        for i, e in enumerate(stream):
            if int(e.get("type", -1)) != T_ATTACK:
                continue
            aid = int(e.get("attackId") or 0)
            pi = e.get("playerIndex")
            if aid <= 0 or pi is None or int(pi) != agent or owners[i] is None:
                continue          # 攻撃側自身の視点だけ（直前 obs が存在する側）
            acc["seen"][aid] += 1
            first, mv, bv = _realized(stream, i, agent,
                                      main_serial=_active_serial(owners[i], 1 - agent))
            if first is None:
                # 相手側の HP 減少が1件も無い＝**実現ダメージ 0**（census も 0 として数える）。
                # 「式も 0 と言ったか」は別枠で数える（0 は打点が無いのでダメージ照合とは
                # 性質が違う。混ぜて率を良く見せない）。
                acc["meta"]["no_hp_change"] += 1
                acc["nohp"][aid] += 1
            else:
                acc["meta"]["events"] += 1
            _one_event(acc, AT, attacks, owners[i], agent, aid, mv, bv, sp, kos[i],
                       no_hp=(first is None))


def _one_event(acc, AT, attacks, prev, agent, aid, mv, bv, sp, ko_flag,
               no_hp: bool = False) -> None:
    atk = attacks.get(aid)
    flags = {"attacker_ko_last_turn": ko_flag}

    # ---- T9-② の材料（層に関係なく全技の実現本体成分を split 別に貯める）----
    acc["emp"][aid][sp].append(mv)
    # **弱点を割り戻した素の打点**も貯める（層2を弱点抜きで持つための材料）。
    # 破れ8件が全件「train で弱点×2 を見ていない」機構だったので、
    # 弱点は表から外して盤面で掛け直す方が外挿が効く。
    mult, _res = AT.weakness_factors(prev, agent)
    acc["empwf"][aid][sp].append(mv // mult if mult > 1 and mv % mult == 0 else mv)

    # ---- T9-③ 準備判定（使われた技は usable_now のはず）----
    cur = (prev.get("current") or {})
    players = cur.get("players") or []
    a_act = None
    if len(players) > agent:
        arr = players[agent].get("active") or []
        a_act = arr[0] if arr else None
    if atk is not None and a_act is not None:
        rdy = AT.readiness(a_act, list(atk.energies or []))
        acc["ready"]["n"] += 1
        if rdy["usable_now"]:
            acc["ready"]["ok"] += 1
        else:
            tools = tuple(sorted(int(t.get("id", 0)) for t in (a_act.get("tools") or []) if t))
            acc["ready_viol"][(aid, int(a_act.get("id", 0)), tools, rdy["gap_k"])] += 1

    if aid not in AT.LAYER1:
        return

    # ---- T9-① 厳密式の照合 ----
    try:
        pred = AT.threat_damage(prev, agent, aid, flags=flags)
    except Exception as exc:                                # noqa: BLE001
        acc["l1"][aid]["resid"][f"ERR:{type(exc).__name__}"] += 1
        return
    if pred.get("main") is None:
        return
    st = acc["l1_zero"][aid] if no_hp else acc["l1"][aid]
    st["n"] += 1
    resid = mv - int(pred["main"])
    ok = (resid == 0)
    st["exact"] += ok
    st["resid"][resid] += 1
    st["by_split"][(sp, "n")] += 1
    st["by_split"][(sp, "ok")] += ok

    # 相手の選択・乱数で決まる技は候補集合／上界でも判定する
    if aid in CHOICE_ATTACKS:
        vals = set()
        for k in CHOICE_ATTACKS[aid]:
            p2 = AT.threat_damage(prev, agent, aid, flags={**flags, "erasure_discards": k})
            if p2.get("main") is not None:
                vals.add(int(p2["main"]))
        acc["choice_hit"][(aid, "n")] += 1
        acc["choice_hit"][(aid, "in_set")] += int(mv in vals)
    if aid in COIN_ATTACKS:
        eb = AT.empirical_bound(aid, int(atk.damage or 0) if atk else 0)
        b = eb.get("bound")
        acc["coin"][(aid, "n")] += 1
        acc["coin"][(aid, "le_bound")] += int(b is not None and mv <= b)

    if not ok:
        mods = tuple(pred.get("modifiers") or [])
        wk = int(pred["main"]) != int(pred.get("base", 0)) + int(pred.get("add", 0))
        key = (aid, resid, mods, wk)
        acc["l1_diag"][key] += 1
        mech = _mechanism(AT, prev, agent, aid, resid, pred, no_hp)
        acc["mech"][mech] += 1
        acc["mech_by_attack"][(aid, mech)] += 1
        ex = acc["l1_examples"][(aid, resid)]
        if len(ex) < EXAMPLE_CAP:
            ex.append(_context(prev, agent, aid, pred, mv, bv, ko_flag))

    # ---- T9-④ 私物マスク検定 ----
    if acc["leak"][(aid, "n")] < LEAK_CAP_PER_ATTACK:
        acc["leak"][(aid, "n")] += 1
        masked_main = None
        try:
            p2 = AT.threat_damage(_mask_private(prev, agent), agent, aid, flags=flags)
            masked_main = p2.get("main")
            same = (p2.get("main") == pred.get("main")
                    and p2.get("bench") == pred.get("bench"))
        except Exception as exc:                            # noqa: BLE001
            same, masked_main = False, f"ERR:{type(exc).__name__}"
        acc["leak"][(aid, "same")] += int(same)
        if not same and len(acc["leak_examples"]) < 20:
            acc["leak_examples"].append({"attack_id": aid, "masked": masked_main,
                                         "unmasked": pred.get("main")})


def _mechanism(AT, prev, agent, aid, resid, pred, no_hp: bool = False) -> str:
    """残差1件を**機構**へ分類する（後付けの言い訳ではなく、盤面にある札で説明する）。

    分類は上から順に排他。どれにも当たらなければ `unexplained` で、
    そこが次に潰すべき穴になる（隠さないことに意味がある）。
    """
    ent = AT.LAYER1.get(aid) or {}
    if no_hp:
        # 相手側の HP 減少が公開ログに1件も無い。**実現値が確定できない**ので
        # 「式が外れた」とは言えない（下記 §T9-① の注記）。別ラベルで隔離する。
        return "no_damage_logged"
    if ent.get("kind") == "snipe" and resid < 0 and int(pred.get("main", 0)) == -2 * resid:
        # 狙撃技が**ベンチ**を撃った（ベンチは弱点を計算しない）。
        # バトル場を撃たれた場合の束縛としては予測どおりで、誤りではない。
        return "snipe_hit_bench"
    if ent.get("kind") == "coin":
        return "coin_random"
    if ent.get("kind") == "scaling" and aid in CHOICE_ATTACKS:
        return "opponent_choice"
    cur = prev.get("current") or {}
    players = cur.get("players") or []
    dp = players[1 - agent] if len(players) > 1 - agent else {}
    d_arr = dp.get("active") or []
    d_act = d_arr[0] if d_arr else None
    # 防御側にある**軽減札**（親裁定 REV:7 で層1では実装しない側）
    present: list[int] = []
    for m in ([d_act] if d_act else []) + [b for b in (dp.get("bench") or []) if b]:
        present.append(int(m.get("id", 0)))
        for t in (m.get("tools") or []):
            if t:
                present.append(int(t.get("id", 0)))
    for s in (cur.get("stadium") or []):
        if s:
            present.append(int(s.get("id", 0)))
    subs = sorted({c for c in present if c in AT.SUB_MODIFIERS})
    if resid < 0 and subs:
        # 過大予測 かつ 軽減札が盤面にある → 未実装の軽減で説明できる
        if -resid in {AT.SUB_MODIFIERS[c]["n"] for c in subs}:
            return f"unimplemented_reduction:{subs[0]}"
        return "unimplemented_reduction:mixed"
    if resid > 0:
        d_cd = None
        cards, _ = AT._tables()
        if d_act is not None:
            d_cd = cards.get(int(d_act.get("id", 0)))
        vs_ex = bool(d_cd is not None and (getattr(d_cd, "ex", False)
                                           or getattr(d_cd, "megaEx", False)))
        if resid % 10 == 0 and vs_ex:
            return "turn_local_modifier_suspect(vs_ex)"
        if resid == int(pred.get("main", 0)):
            return "weakness_missed(x2)"
        return "turn_local_modifier_suspect"
    return "unexplained"


def _context(prev, agent, aid, pred, mv, bv, ko_flag) -> dict:
    """残差1件の文脈（機構分類のための材料）。"""
    from ptcg_rl.board_reading import attack_table as AT
    cards, _ = AT._tables()
    cur = prev.get("current") or {}
    players = cur.get("players") or []
    ap = players[agent] if len(players) > agent else {}
    dp = players[1 - agent] if len(players) > 1 - agent else {}
    a_arr, d_arr = ap.get("active") or [], dp.get("active") or []
    a_act = a_arr[0] if a_arr else None
    d_act = d_arr[0] if d_arr else None

    def _nm(m):
        i = int((m or {}).get("id", 0))
        return AT._norm(cards[i].name) if i in cards else "?"
    return {
        "attack_id": aid, "realized_main": mv, "realized_bench": bv,
        "pred_main": pred.get("main"), "base": pred.get("base"),
        "add": pred.get("add"), "modifiers": pred.get("modifiers"),
        "attacker": _nm(a_act), "attacker_id": int((a_act or {}).get("id", 0)),
        "attacker_dmg": (int((a_act or {}).get("maxHp", 0) or 0)
                         - int((a_act or {}).get("hp", 0) or 0)),
        "attacker_hand": int(ap.get("handCount", 0) or 0),
        "attacker_tools": [int(t.get("id", 0)) for t in ((a_act or {}).get("tools") or []) if t],
        "attacker_bench": [_nm(b) for b in (ap.get("bench") or []) if b],
        "defender": _nm(d_act), "defender_id": int((d_act or {}).get("id", 0)),
        "defender_tools": [int(t.get("id", 0)) for t in ((d_act or {}).get("tools") or []) if t],
        "stadium": [int(s.get("id", 0)) for s in (cur.get("stadium") or []) if s],
        "ko_flag": bool(ko_flag), "turn": cur.get("turn"),
    }


def scan_shard(paths: list[str]) -> dict:
    acc = _new_acc()
    for p in paths:
        scan_episode(Path(p), acc)
    return _to_plain(acc)


def _to_plain(acc: dict) -> dict:
    """プロセス間で渡せる素の型へ（Counter のキーは tuple なので文字列化）。"""
    return {
        "l1_zero": {int(a): {"n": v["n"], "exact": v["exact"],
                             "resid": {str(k): c for k, c in v["resid"].items()}}
                    for a, v in acc["l1_zero"].items()},
        "l1": {int(a): {"n": v["n"], "exact": v["exact"],
                        "resid": {str(k): c for k, c in v["resid"].items()},
                        "by_split": {f"{k[0]}|{k[1]}": c for k, c in v["by_split"].items()}}
               for a, v in acc["l1"].items()},
        "l1_diag": {json.dumps(k, default=str): c for k, c in acc["l1_diag"].items()},
        "l1_examples": {json.dumps(k): v for k, v in acc["l1_examples"].items()},
        "choice_hit": {f"{k[0]}|{k[1]}": c for k, c in acc["choice_hit"].items()},
        "coin": {f"{k[0]}|{k[1]}": c for k, c in acc["coin"].items()},
        "emp": {int(a): {s: v for s, v in d.items()} for a, d in acc["emp"].items()},
        "empwf": {int(a): {s: v for s, v in d.items()} for a, d in acc["empwf"].items()},
        "ready": dict(acc["ready"]),
        "ready_viol": {json.dumps(k, default=str): c for k, c in acc["ready_viol"].items()},
        "leak": {f"{k[0]}|{k[1]}": c for k, c in acc["leak"].items()},
        "leak_examples": acc["leak_examples"],
        "mech": dict(acc["mech"]),
        "mech_by_attack": {f"{k[0]}|{k[1]}": c for k, c in acc["mech_by_attack"].items()},
        "seen": dict(acc["seen"]), "nohp": dict(acc["nohp"]),
        "meta": dict(acc["meta"]),
    }


def merge(parts: list[dict]) -> dict:
    out = {"l1": {}, "l1_zero": {}, "l1_diag": collections.Counter(), "l1_examples": {},
           "choice_hit": collections.Counter(), "coin": collections.Counter(),
           "emp": collections.defaultdict(lambda: collections.defaultdict(list)),
           "empwf": collections.defaultdict(lambda: collections.defaultdict(list)),
        "empwf": collections.defaultdict(lambda: collections.defaultdict(list)),
           "ready": collections.Counter(), "ready_viol": collections.Counter(),
           "leak": collections.Counter(), "leak_examples": [],
           "mech": collections.Counter(), "mech_by_attack": collections.Counter(),
           "seen": collections.Counter(), "nohp": collections.Counter(),
           "meta": collections.Counter()}
    for p in parts:
        for a, v in p["l1"].items():
            a = int(a)
            cur = out["l1"].setdefault(a, {"n": 0, "exact": 0,
                                           "resid": collections.Counter(),
                                           "by_split": collections.Counter()})
            cur["n"] += v["n"]
            cur["exact"] += v["exact"]
            cur["resid"].update({k: c for k, c in v["resid"].items()})
            cur["by_split"].update({k: c for k, c in v["by_split"].items()})
        for a, v in p["l1_zero"].items():
            a = int(a)
            cur = out["l1_zero"].setdefault(a, {"n": 0, "exact": 0,
                                                "resid": collections.Counter()})
            cur["n"] += v["n"]
            cur["exact"] += v["exact"]
            cur["resid"].update({k: c for k, c in v["resid"].items()})
        out["l1_diag"].update(p["l1_diag"])
        for k, v in p["l1_examples"].items():
            out["l1_examples"].setdefault(k, [])
            out["l1_examples"][k].extend(v[:EXAMPLE_CAP])
        out["choice_hit"].update(p["choice_hit"])
        out["coin"].update(p["coin"])
        for a, d in p["emp"].items():
            for s, v in d.items():
                out["emp"][int(a)][s].extend(v)
        for a, d in p["empwf"].items():
            for s, v in d.items():
                out["empwf"][int(a)][s].extend(v)
        out["ready"].update(p["ready"])
        out["ready_viol"].update(p["ready_viol"])
        out["leak"].update(p["leak"])
        out["leak_examples"].extend(p["leak_examples"])
        out["mech"].update(p["mech"])
        out["mech_by_attack"].update(p["mech_by_attack"])
        out["seen"].update({int(k): v for k, v in p["seen"].items()})
        out["nohp"].update({int(k): v for k, v in p["nohp"].items()})
        out["meta"].update(p["meta"])
    return out


def _wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - r) / d, 4), round((c + r) / d, 4)]


def _emp_bound_from(mx: int, n: int, printed: int) -> int:
    """`attack_table.empirical_bound` と同一の余裕規則（train 表を作るために再掲）。"""
    if n >= 100:
        return mx
    if n >= 20:
        return mx + 30
    return max(mx, int(printed) * 2) + 60


def _p90(xs: list) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.9 * len(xs)))] if xs else 0


def _combined_holdout(m: dict, attacks: dict) -> dict:
    """**両方の上界の max** を取る案の holdout 評価。

    生の実測max（弱点込み）と、弱点を割り戻した max に盤面の弱点倍率を掛けたものの
    大きい方を採る。どちらの案も単独では破れが 0.03% 台で優劣がつかなかったので、
    「片方が見ていない上振れをもう片方が見ている」なら max が支配する、という仮説を測る。
    """
    n = ok = unknown = 0
    breaches = []
    for aid, d in m["emp"].items():
        tr, te = d.get("train", []), d.get("test", [])
        dw = m["empwf"].get(aid, {})
        trw, tew = dw.get("train", []), dw.get("test", [])
        if not te:
            continue
        printed = int(attacks[aid].damage or 0) if aid in attacks else 0
        n += len(te)
        if not tr:
            unknown += len(te)
            continue
        b_raw = _emp_bound_from(max(tr), len(tr), printed)
        b_wf = _emp_bound_from(max(trw), len(trw), printed) if trw else 0
        # test の各件について、その盤面の弱点倍率は `te/tew` の比で復元できる
        for raw, wf in zip(te, tew):
            mult = 2 if (wf and raw == 2 * wf) else 1
            bound = max(b_raw, b_wf * mult)
            if raw <= bound:
                ok += 1
            else:
                breaches.append({"attack_id": aid, "raw": raw, "bound": bound})
    return {"n": n, "covered": n - unknown, "within_bound": ok,
            "breach_n": (n - unknown) - ok,
            "breach_rate": round(1 - ok / max(1, n - unknown), 5),
            "unknown_n": unknown, "breaches": breaches[:20]}


def report(m: dict, census_use: dict, elapsed: float) -> dict:
    from ptcg_rl.board_reading import attack_table as AT
    _cards, attacks = AT._tables()
    tot_events = sum(census_use.values()) or 1

    # ---- T9-① ----
    rows, n_all, ok_all = [], 0, 0
    for aid, v in sorted(m["l1"].items(), key=lambda kv: -kv[1]["n"]):
        if not v["n"]:
            continue
        n_all += v["n"]
        ok_all += v["exact"]
        bs = v["by_split"]
        rows.append({
            "attack_id": aid,
            "name": AT.LAYER1.get(aid, {}).get("name")
                    or (attacks[aid].name if aid in attacks else "?"),
            "kind": AT.LAYER1.get(aid, {}).get("kind"),
            "n": v["n"], "exact": v["exact"],
            "rate": round(v["exact"] / v["n"], 4),
            "ci95": _wilson(v["exact"], v["n"]),
            "corpus_share": round(census_use.get(aid, 0) / tot_events, 4),
            "resid_top": collections.Counter(v["resid"]).most_common(6),
            "test_n": bs.get("test|n", 0), "test_ok": bs.get("test|ok", 0),
        })
    zn = sum(v["n"] for v in m["l1_zero"].values())
    zok = sum(v["exact"] for v in m["l1_zero"].values())
    t1 = {"n": n_all, "exact": ok_all,
          "zero_damage": {
              "n": zn, "exact": zok,
              "rate": round(zok / zn, 5) if zn else None,
              "per_attack": [{"attack_id": a, "n": v["n"], "exact": v["exact"],
                              "resid_top": collections.Counter(v["resid"]).most_common(4)}
                             for a, v in sorted(m["l1_zero"].items(),
                                                key=lambda kv: -kv[1]["n"])]},
          "rate": round(ok_all / n_all, 6) if n_all else None,
          "ci95": _wilson(ok_all, n_all), "per_attack": rows}

    # 被覆（コーパス全攻撃に対して「検証済み厳密式で当たる」割合）
    impl_share = sum(census_use.get(a, 0) for a in AT.LAYER1) / tot_events
    ver_share = sum(census_use.get(r["attack_id"], 0) for r in rows) / tot_events
    correct_share = sum(census_use.get(r["attack_id"], 0) * r["rate"] for r in rows) / tot_events
    t1["coverage"] = {
        "implemented_share": round(impl_share, 4),
        "verified_share": round(ver_share, 4),
        "verified_and_correct_share": round(correct_share, 4),
        "n_implemented": len(AT.LAYER1), "n_verified": len(rows),
    }

    # ---- T9-② 経験上界（train で作り test で評価）----
    breaches, in_sample = [], []
    n_test = n_test_ok = 0
    for aid, d in m["emp"].items():
        tr = d.get("train", [])
        te = d.get("test", [])
        printed = int(attacks[aid].damage or 0) if aid in attacks else 0
        # in-sample（同梱表・全件で作った表を全件で評価 = 破れ0が自明）
        shipped = AT.empirical_bound(aid, printed)
        allv = [x for s in d.values() for x in s]
        if shipped.get("bound") is not None:
            bad = [x for x in allv if x > shipped["bound"]]
            if bad:
                in_sample.append({"attack_id": aid, "bound": shipped["bound"],
                                  "n_breach": len(bad), "max_realized": max(bad)})
        if not te:
            continue
        if tr:
            b = _emp_bound_from(max(tr), len(tr), printed)
        else:
            b = None                    # train 未観測 → unknown（保守化・破れ扱いにしない）
        n_test += len(te)
        if b is None:
            continue
        okc = sum(1 for x in te if x <= b)
        n_test_ok += okc
        if okc < len(te):
            breaches.append({
                "attack_id": aid,
                "name": attacks[aid].name if aid in attacks else "?",
                "train_n": len(tr), "train_max": max(tr), "bound": b,
                "test_n": len(te), "n_breach": len(te) - okc,
                "max_test": max(te), "excess": max(te) - b})
    n_unknown = sum(len(d.get("test", [])) for a, d in m["emp"].items()
                    if not d.get("train"))
    # --- 弱点抜き表（`EMPIRICAL_WEAKNESS_FREE`）での holdout 評価 ---
    wf_n = wf_ok = wf_unknown = 0
    wf_breaches = []
    for aid, d in m["empwf"].items():
        tr, te = d.get("train", []), d.get("test", [])
        printed = int(attacks[aid].damage or 0) if aid in attacks else 0
        if not te:
            continue
        wf_n += len(te)
        if not tr:
            wf_unknown += len(te)
            continue
        b = _emp_bound_from(max(tr), len(tr), printed)
        okc = sum(1 for x in te if x <= b)
        wf_ok += okc
        if okc < len(te):
            wf_breaches.append({"attack_id": aid,
                                "name": attacks[aid].name if aid in attacks else "?",
                                "train_n": len(tr), "bound": b, "test_n": len(te),
                                "n_breach": len(te) - okc, "max_test": max(te)})
    t2 = {"holdout": {"n": n_test, "covered": n_test - n_unknown,
                      "within_bound": n_test_ok,
                      "breach_n": (n_test - n_unknown) - n_test_ok,
                      "breach_rate": round(1 - n_test_ok / max(1, n_test - n_unknown), 5),
                      "unknown_n": n_unknown},
          "breaches": sorted(breaches, key=lambda r: -r["n_breach"])[:40],
          "in_sample_breaches": in_sample,
          "weakness_free_holdout": {
              "n": wf_n, "covered": wf_n - wf_unknown, "within_bound": wf_ok,
              "breach_n": (wf_n - wf_unknown) - wf_ok,
              "breach_rate": round(1 - wf_ok / max(1, wf_n - wf_unknown), 5),
              "unknown_n": wf_unknown,
              "breaches": sorted(wf_breaches, key=lambda r: -r["n_breach"])[:20]},
          "combined_holdout": _combined_holdout(m, attacks),
          "new_table_raw": {
              int(a): [max(v for s in d.values() for v in s),
                       sum(len(s) for s in d.values()), 0,
                       _p90([v for s in d.values() for v in s])]
              for a, d in m["emp"].items()
              if sum(len(s) for s in d.values()) > 0},
          "new_table_weakness_free": {
              int(a): [max(v for s in d.values() for v in s),
                       sum(len(s) for s in d.values()),
                       0,
                       sorted(v for s in d.values() for v in s)[
                           int(0.9 * sum(len(s) for s in d.values()))
                           if int(0.9 * sum(len(s) for s in d.values()))
                           < sum(len(s) for s in d.values()) else -1]]
              for a, d in m["empwf"].items()
              if sum(len(s) for s in d.values()) > 0}}

    # ---- T9-③ 準備判定 ----
    viol = collections.Counter()
    for k, c in m["ready_viol"].items():
        viol[k] += c
    t3 = {"n": m["ready"].get("n", 0), "usable_now": m["ready"].get("ok", 0),
          "rate": round(m["ready"].get("ok", 0) / max(1, m["ready"].get("n", 0)), 5),
          "violations": [{"key": json.loads(k), "n": c}
                         for k, c in viol.most_common(40)]}

    # ---- T9-④ 私物マスク ----
    leak_rows = []
    for aid in sorted({int(k.split("|")[0]) for k in m["leak"]}):
        n = m["leak"].get(f"{aid}|n", 0)
        s = m["leak"].get(f"{aid}|same", 0)
        leak_rows.append({"attack_id": aid, "n": n, "same": s})
    t4 = {"n": sum(r["n"] for r in leak_rows), "same": sum(r["same"] for r in leak_rows),
          "per_attack": leak_rows, "examples": m["leak_examples"][:20]}

    return {
        "meta": dict(m["meta"]), "elapsed_sec": round(elapsed, 1),
        "T9_1_exact": t1, "T9_2_empirical": t2, "T9_3_readiness": t3,
        "T9_4_private_mask": t4,
        "choice": {k: v for k, v in m["choice_hit"].items()},
        "coin": {k: v for k, v in m["coin"].items()},
        "residual_mechanisms": [{"key": json.loads(k), "n": c}
                                for k, c in m["l1_diag"].most_common(60)],
        "mechanism_summary": dict(m["mech"].most_common()),
        "mechanism_by_attack": dict(m["mech_by_attack"].most_common(80)),
        "scan_selfcheck": {"seen_vs_census": [
            {"attack_id": a, "seen_own_view": m["seen"].get(a, 0),
             "dropped_no_hp_change": m["nohp"].get(a, 0),
             "census_total": census_use.get(a, 0)}
            for a in sorted(AT.LAYER1, key=lambda x: -census_use.get(x, 0))]},
        "residual_examples": {k: v for k, v in list(m["l1_examples"].items())},
    }


def main() -> None:
    workers = int(os.environ.get("ATK_WORKERS", "8"))
    limit = int(os.environ.get("ATK_LIMIT", "0"))
    tag = os.environ.get("ATK_TAG", "")
    fs: list[str] = []
    for name, d in SOURCES.items():
        if d.exists():
            g = sorted(str(p) for p in d.glob("*.json"))
            fs += g[:limit] if limit else g
    print(f"{len(fs)} 試合を {workers} ワーカで照合", flush=True)
    t0 = time.time()
    shards = [fs[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(scan_shard, shards))
    m = merge(parts)

    # 被覆の母数は T7 センサス（corpus_combined = topband + palsystem）の使用率。
    # 列挙されているのは上位技だけなので、**未列挙の尾部を差分で母数に足す**
    # （足さないと被覆率を過大に報告してしまう）。
    census = json.loads((OUT / "attack_table_census.json").read_text())
    cc = census.get("corpus_combined") or {}
    use = {int(r["attack_id"]): int(r["count"]) for r in (cc.get("top") or [])}
    for r in (census.get("tail_summary") or {}).get("examples", []):
        use.setdefault(int(r["attack_id"]), int(r["count"]))
    total_events = int((cc.get("coverage") or {}).get("n_events", sum(use.values())))
    other = max(0, total_events - sum(use.values()))
    if other:
        use[-1] = other          # 未列挙の尾部（母数合わせ・分子には入らない）

    rep = report(m, use, time.time() - t0)
    suffix = f"_{tag}" if tag else ""
    p = OUT / f"attack_table_verify{suffix}.json"
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    t1 = rep["T9_1_exact"]
    print(f"\nT9-① 厳密式: {t1['exact']}/{t1['n']} = {100*(t1['rate'] or 0):.2f}% "
          f"{t1['ci95']}  検証済み被覆 {100*t1['coverage']['verified_and_correct_share']:.1f}%")
    t2, t3, t4 = rep["T9_2_empirical"], rep["T9_3_readiness"], rep["T9_4_private_mask"]
    print(f"T9-② 経験上界(holdout): 破れ {t2['holdout']['breach_n']}/"
          f"{t2['holdout']['covered']} = {100*t2['holdout']['breach_rate']:.3f}%")
    print(f"T9-③ usable_now: {t3['usable_now']}/{t3['n']} = {100*t3['rate']:.3f}%")
    print(f"T9-④ 私物マスク一致: {t4['same']}/{t4['n']}")
    print(f"所要 {rep['elapsed_sec']}s / 保存: {p}")


if __name__ == "__main__":
    main()
