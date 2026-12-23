#!/usr/bin/env python
"""R2 / 関門 G0 — A(s) = Q(人間の手) − Q(教師の手) のラベル生成。

何を計算しているか
------------------
人間ログの1決定 s ごとに、**その盤面から**候補を2つだけ打ち分けて終局まで打ち切る。

    Q_teacher(s) = 教師の手を1手打ち → 以降 自席=教師 / 相手席=そのログの相手方策
    Q_human(s)   = 人間の手を1手打ち → 以降 同上
    A(s)         = Q_human − Q_teacher

**A(s) の推定は「対応のある差」で取る。** プレイアウト番号 j ごとに隠れゾーンの
決定化を1回だけ引き（`search_begin` を1回）、その1つのサンドボックスの中で
2候補を打ち分ける（＝共通乱数）。したがって

    Â(s) = mean_j  (outcome_human[j] − outcome_teacher[j]) / 2

は j ごとに同じ隠れ状態・同じ相手初期状態を共有した差であり、
「Q の差」を独立2標本で引くより分散が桁で小さい。

この器具は `src/ptcg_rl/board_reading/layer3/fork.py::label_decision` を
**そのまま再利用**する（改変しない）。fork.py は元々「教師スコア上位k候補」を
打ち分ける設計だが、`cands=` 引数で候補を明示指定できる口が開いている。
ここでは `cands=[(0, 教師の手, ...), (1, 人間の手, ...)]` を渡す。

なぜ人間の盤面から探索を開始できるか
------------------------------------
Kaggle リプレイJSONの各決定 obs は `search_begin_input` を持つ（実測: 112試合の
全決定で非 null）。両デッキの真値はリプレイのデッキ提出ステップから取れるので、
`mcts_expert.belief._sample_hidden_zones` による `true_decklist` 決定化が
そのまま使える（fork.py と同一経路）。

教師の簿記
----------
教師ルールベースは `pre_turn_log` 等の試合内簿記をモジュール全域変数で持つ。
`scripts/convert_human_logs.py` と同じ規約で「その試合の全決定を順番に」通し、
**各決定の直前**の簿記をスナップショットして、その決定のフォークに使う。
根の不変条件（サンドボックスの根が同じ決定を指しているか／簿記を戻した教師が
同じ判断をするか）は fork.py の `_check_root` が決定ごとに検査し、件数を出す。

サンドボックスが漏らす情報（実測して塞ぐ）
------------------------------------------
`search_begin` が返す観測は、実戦の観測と**サイド（prize）だけが違う**
（2026-08-12 実測: 実戦は両者とも `prize=[null,...]`、サンドボックスは決定化した
中身が dict で見える。`active`/`bench` の差は `playerIndex` キーの有無だけ、
`hand` は両方とも実戦と同じ）。つまりプレイアウト中の教師と相手は
**自分と相手のサイドの中身を見ながら打つ**。これは実戦の情報集合ではない。

対処は2つ:

1. `--mask-prizes`（既定 ON）: 方策へ渡す obs のサイドを実戦と同じ `None` に
   戻してから `agent()` を呼ぶ代理を噛ませる。API へ送る選択は変えない。
2. **サイドから取る決定（候補が全て area=prize）はラベル対象から外す**。
   実戦では伏せ札の中から選ぶ＝どの index も情報的に等価で、人間の選択も
   教師の選択（採点不能なので index 0 固定）も**中身を見ていない**。
   サンドボックスでは中身が見えるため、ここで A>0 が出ても
   **実戦で再現できない優位**になる。該当は不一致355件（実測）。

既知の限界（隠さない）
----------------------
- **相手方策は「そのログの相手と同じデッキを持つプール方策」への差し替え**である。
  本人の私設ボットそのものではない。デッキ重なりを実測して層に分け、
  重なりの小さい相手（lopunny / lop_live）は**ラベル対象から外す**。
- 決定化は両デッキの真値を使う**特権情報**。ラベル生成にだけ使い、推論には持ち込まない。
- 相手が BC（NN）のとき、プレイアウト開始時の履歴GRUは空になる。ログの相手席
  観測から履歴を復元して `carrier_opp` 経由で写す（写せた率を報告する）。
- Q の絶対値は「相手がプール方策である」条件つきの量。A の符号だけを使う。
- **一段先読みの近似**である。決定 t の A は「この1手だけ変えて以降は教師」で測るので、
  「t 以降ずっと人間の型で打つ」価値ではない。

使い方
------
  # 対象決定の層別件数だけ出す（ロールアウトなし・数秒）
  PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/advantage_labels.py census

  # 器具の退化検定（教師の手 vs 教師の手 → 全 j で差0 になるか）
  PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/advantage_labels.py selfcheck -n 8

  # ラベル生成（再開可能・試合単位）
  OMP_NUM_THREADS=1 PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python \
      scripts/advantage_labels.py label --workers 10 --m 32
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

RAW_DIR = _REPO / "data/human_replay/_raw_user112/hydrapple_user_20260808"
DECK_CSV = _REPO / "decks/HydrapplePathA/deck.csv"
POOL_YAML = _REPO / "configs/opponent_pool.yaml"
OUT_DIR = _REPO / "data/human_v2/r2_labels"
RULEBASE_REL = "HydrapplePathA/rulebase"

FILENAME_RE = re.compile(
    r"^episode-(?P<ts>\d{8}T\d{6})-(?P<seq>\d{4})-(?P<opp>.+)-replay\.json$")

OPT_RETREAT = 12          # eval/metrics.py と同値
OPT_NAME = {0: "NUMBER", 1: "YES", 2: "NO", 3: "CARD", 4: "TOOL_CARD",
            5: "ENERGY_CARD", 6: "ENERGY", 7: "PLAY", 8: "ATTACH", 9: "EVOLVE",
            10: "ABILITY", 12: "RETREAT", 13: "ATTACK", 14: "END"}
CTX_NAME = {
    0: "MAIN", 1: "SETUP_ACTIVE", 2: "SETUP_BENCH", 3: "SWITCH",
    4: "TO_ACTIVE", 5: "TO_BENCH", 7: "TO_HAND", 8: "DISCARD",
    9: "TO_DECK", 13: "DAMAGE_COUNTER", 15: "DAMAGE",
    21: "ATTACH_FROM", 22: "ATTACH_TO", 30: "DISCARD_ENERGY",
    34: "SKILL_ORDER", 38: "DRAW_COUNT", 41: "IS_FIRST",
}

# ログの相手キー → (プレイアウトで使う方策名, 期待するデッキ重なり)。
# 重なりは起動時に実測して照合する（宣言と食い違ったら止まる）。
# lopunny(26/60) / lop_live(24/60) は対応する方策が無いため**対象外**。
OPP_POLICY: dict[str, tuple[str, int]] = {
    "alakD":         ("rb_alakazam_dunsparce_meta", 60),
    "marnie":        ("bc_marnies_grimmsnarl", 60),
    "grimm_live":    ("bc_marnies_grimmsnarl", 60),
    "archaludon":    ("rb_archaludon_meta", 60),
    "lucario":       ("mega_lucario", 60),
    "kanga":         ("bc_mega_kangaskhan", 59),
    "kanga_doorman": ("bc_mega_kangaskhan", 59),
    "dragapult":     ("dragapult", 51),
    "drag_live":     ("dragapult", 51),
    "hydra_mirror":  ("rb_hydrapple", 47),
}
EXCLUDED_OPPONENTS = {"lopunny": 26, "lop_live": 24}

# デッキ重なりの層（報告を分けるため）
def opp_tier(overlap: int) -> str:
    if overlap >= 60:
        return "A_exact60"
    if overlap >= 51:
        return "B_near"
    return "C_partial"


_rb_counter = 0


def load_rulebase_fresh():
    """教師ルールベースを毎回新しいモジュール実体として読む（簿記の混線防止）。"""
    import importlib.util
    global _rb_counter
    rb = _REPO / "decks" / RULEBASE_REL
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise SystemExit(f"FAIL: {rb}/rule_agent_*.py が無い")
    old = os.getcwd()
    os.chdir(rb)                      # rule_agent は cwd の deck.csv を読む
    try:
        _rb_counter += 1
        spec = importlib.util.spec_from_file_location(
            f"_rb_r2_adv_{_rb_counter}", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
    return mod


def my_deck() -> tuple[int, ...]:
    return tuple(sorted(int(x) for x in DECK_CSV.read_text().split()))


def list_games() -> list[tuple[int, str, Path]]:
    """(game_id, 相手キー, パス) を game_id 昇順で返す。"""
    out = []
    for p in sorted(RAW_DIR.glob("*-replay.json")):
        m = FILENAME_RE.match(p.name)
        if m is None:
            raise SystemExit(f"FAIL: 想定外のファイル名 {p.name}")
        out.append((int(m["ts"].replace("T", "")), m["opp"], p))
    return sorted(out)


class _View:
    """fork.label_decision が参照する属性だけを持つ最小の view。"""
    __slots__ = ("obs", "scores", "chosen", "teacher")

    def __init__(self, obs, scores, chosen, teacher):
        self.obs, self.scores, self.chosen, self.teacher = obs, scores, chosen, teacher


class _OppCarrier:
    """`fork.carry_opponent_state` が読む `.history` だけを持つ運び屋。"""
    __slots__ = ("history",)

    def __init__(self, history):
        self.history = history


# ------------------------------------------------- サイドの伏せ直し（情報集合の復元）

AREA_PRIZE = 6


def mask_prizes(obs: dict) -> dict:
    """決定化で見えてしまった両者のサイドを、実戦と同じ `None` に戻す。

    `deepcopy` は使わない（1プレイアウトで数百回呼ばれる）。書き換える
    obs→current→players[i] の3階層だけ浅いコピーを作る。
    """
    cur = obs.get("current")
    if not cur:
        return obs
    players = cur.get("players")
    if not players:
        return obs
    if not any(p and any(c is not None for c in (p.get("prize") or []))
               for p in players):
        return obs
    new_players = []
    for p in players:
        pz = p.get("prize") if p else None
        if pz and any(c is not None for c in pz):
            q = dict(p)
            q["prize"] = [None] * len(pz)
            new_players.append(q)
        else:
            new_players.append(p)
    new_cur = dict(cur)
    new_cur["players"] = new_players
    new_obs = dict(obs)
    new_obs["current"] = new_cur
    return new_obs


class _MaskedTeacher:
    """教師モジュールの代理。属性は素通し、`agent()` の obs だけサイドを伏せ直す。

    `teacher_state.snapshot/restore` は `getattr`/`setattr` で簿記を読み書きするので、
    両方を実体へ委譲する必要がある。
    """

    def __init__(self, mod):
        object.__setattr__(self, "_mod", mod)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_mod"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_mod"), k, v)

    def agent(self, obs):
        return object.__getattribute__(self, "_mod").agent(mask_prizes(obs))


class _MaskedPolicy:
    """相手方策の代理。`history` は `fork.carry_opponent_state` が書くので委譲する。"""

    def __init__(self, policy):
        object.__setattr__(self, "_p", policy)

    def __call__(self, obs):
        return object.__getattribute__(self, "_p")(mask_prizes(obs))

    def reset(self):
        p = object.__getattribute__(self, "_p")
        if hasattr(p, "reset"):
            p.reset()

    @property
    def history(self):
        return object.__getattribute__(self, "_p").history

    @history.setter
    def history(self, v):
        object.__getattribute__(self, "_p").history = v


def is_prize_pick(opts: list) -> bool:
    """候補が全て自分の伏せサイドからの選択か（＝中身を見ずに選ぶ決定）。"""
    areas = {o.get("area") for o in opts}
    return bool(opts) and areas == {AREA_PRIZE}


def _decision_rows(ep: dict, me: int, decisions) -> list[dict]:
    """各決定の素の属性（にげるか・文脈・候補数など）。"""
    rows = []
    for d in decisions:
        sel = d.observation["select"]
        opts = sel.get("option") or []
        chosen_types = [opts[i].get("type") for i in d.action if i < len(opts)]
        cur = d.observation.get("current") or {}
        _tn = [OPT_NAME.get(t, f"T{t}") for t in chosen_types]
        rows.append({
            "decision_index": int(d.decision_index),
            "turn": int(cur.get("turn", 0) or 0),
            "context": int(sel.get("context", -1)),
            "context_name": CTX_NAME.get(int(sel.get("context", -1)), "CTX_?"),
            "n_options": len(opts),
            "min_count": int(sel.get("minCount", 0)),
            "max_count": int(sel.get("maxCount", 0)),
            "human_action": [int(a) for a in d.action],
            "human_retreat": OPT_RETREAT in chosen_types,
            "retreat_avail": any(o.get("type") == OPT_RETREAT for o in opts),
            "prize_pick": is_prize_pick(opts),
            "human_opt_types": _tn,
            "_opt_types": [o.get("type") for o in opts],
        })
    return rows


def _opponent_history(ep: dict, opp_seat: int, upto_step: int, max_events: int = 96):
    """相手席の公開ログ履歴を、相手自身の観測列から復元する。

    配備時の `SoftDistillPolicy` と同じ規約（自分の決定のときだけ observe）で
    相手席の `HistoryTracker` を作る。`upto_step` より前の相手決定だけを入れる。
    """
    from ptcg_rl.data.episode_convert import iter_decisions
    from ptcg_rl.soft_distill_v3 import features as V3
    tr = V3.HistoryTracker(max_events=max_events)
    for d in iter_decisions(ep, opp_seat):
        if d.step >= upto_step:
            break
        tr.observe(d.observation)
    return tr


# ------------------------------------------------------------------ census

def census(args) -> None:
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    import torch

    deck = my_deck()
    # 教師の手はすでに変換済み shard に入っている（teacher_selected）ので再計算しない
    tsel: dict[tuple[int, int], list[int]] = {}
    for p in sorted((_REPO / "data/human_replay/pathA_user112").glob("shard_*.pt")):
        for s in torch.load(p, weights_only=False)["samples"]:
            tsel[(int(s["game_id"]), int(s["decision_index"]))] = \
                [int(x) for x in s.get("teacher_selected", [])]

    per_opp = Counter()
    rows_all = []
    for gid, opp, path in list_games():
        ep = json.load(open(path, encoding="utf-8"))
        mm = episode_meta(ep)
        hits = [i for i in (0, 1) if mm.decks[i] == deck]
        if len(hits) != 1:
            raise SystemExit(f"FAIL: {path.name} 本人席が一意でない")
        me = hits[0]
        rows = _decision_rows(ep, me, list(iter_decisions(ep, me)))
        for r in rows:
            r["game_id"] = gid
            r["opponent"] = opp
            r["teacher_action"] = tsel.get((gid, r["decision_index"]))
            r["disagree"] = (r["teacher_action"] != r["human_action"])
            r["labelable"] = bool(r["disagree"] and opp in OPP_POLICY)
        per_opp[opp] += 1
        rows_all += rows

    n = len(rows_all)
    dis = [r for r in rows_all if r["disagree"]]
    lab = [r for r in rows_all if r["labelable"]]
    ret = [r for r in rows_all if r["human_retreat"]]
    ret_lab = [r for r in ret if r["labelable"]]
    print(f"決定 {n} / 不一致 {len(dis)} ({len(dis)/n:.4f}) / "
          f"ラベル対象 {len(lab)}")
    print(f"人間の にげる 決定 {len(ret)}  うち教師も同じ手 "
          f"{sum(1 for r in ret if not r['disagree'])}  "
          f"ラベル対象 {len(ret_lab)}")
    print("\n相手別（試合数 / 全決定 / 不一致 / にげる / ラベル対象）")
    for opp, g in per_opp.most_common():
        rs = [r for r in rows_all if r["opponent"] == opp]
        pol = OPP_POLICY.get(opp)
        tag = f"{pol[0]}({pol[1]}/60)" if pol else "— 対象外"
        print(f"  {opp:<15} {g:>3}試合 {len(rs):>5} "
              f"{sum(1 for r in rs if r['disagree']):>5} "
              f"{sum(1 for r in rs if r['human_retreat']):>4} "
              f"{sum(1 for r in rs if r['labelable']):>5}   {tag}")
    print("\nラベル対象の文脈内訳")
    for k, v in Counter(r["context_name"] for r in lab).most_common():
        print(f"  {k:<16} {v}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in r.items() if k != "_opt_types"}
                       for r in rows_all], f, ensure_ascii=False)
        print(f"\n[census] {args.out} に {len(rows_all)} 行")


# ------------------------------------------------------------------ label

def _prepare_game(path: Path, deck: tuple[int, ...]):
    """1試合を読み、教師を全決定に順番に通して (rows, 各決定直前の簿記) を作る。"""
    from ptcg_rl.data.episode_convert import episode_meta, iter_decisions
    from ptcg_rl.board_reading.layer3 import teacher_state as TS

    ep = json.load(open(path, encoding="utf-8"))
    mm = episode_meta(ep)
    hits = [i for i in (0, 1) if mm.decks[i] == deck]
    if len(hits) != 1:
        raise RuntimeError(f"{path.name}: 本人席が一意に決まらない")
    me = hits[0]
    decisions = list(iter_decisions(ep, me))
    rows = _decision_rows(ep, me, decisions)

    teacher = load_rulebase_fresh()
    pre_snaps = []
    for d, r in zip(decisions, rows):
        pre_snaps.append(TS.snapshot(teacher))      # ← 決定の**直前**
        out = [int(x) for x in teacher.agent(d.observation)]
        r["teacher_action"] = out
        r["teacher_scores"] = [float(s) for s in teacher.last_option_scores]
        r["disagree"] = (out != r["human_action"])
        r["step"] = int(d.step)
    return ep, mm, me, decisions, rows, pre_snaps, teacher


def label_game(job: dict) -> dict:
    """ワーカ本体。1試合ぶんのラベルを作って jsonl.gz に書く。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    gid, opp, path = int(job["game_id"]), job["opponent"], Path(job["path"])
    m, seed0 = int(job["m"]), int(job["seed0"])
    deck = my_deck()
    t_start = time.time()

    ep, mm, me, decisions, rows, pre_snaps, teacher = _prepare_game(path, deck)
    opp_deck = list(mm.decks[1 - me])
    pol_name, want_overlap = OPP_POLICY[opp]
    pool_deck, _probe = load_any_opponent(pol_name, pool_path=str(POOL_YAML))
    overlap = len(list((Counter(pool_deck) & Counter(opp_deck)).elements()))
    if overlap != want_overlap:
        raise RuntimeError(f"{path.name}: 相手デッキ重なり {overlap} != 宣言 {want_overlap}")

    mask = bool(job.get("mask_prizes", True))

    def opp_factory():
        _d, p = load_any_opponent(pol_name, pool_path=str(POOL_YAML))
        return _MaskedPolicy(p) if mask else p

    _rt_raw = load_rulebase_fresh()
    rollout_teacher = _MaskedTeacher(_rt_raw) if mask else _rt_raw
    st = FK.ForkStats()
    targets = [i for i, r in enumerate(rows)
               if r["disagree"] and not r["prize_pick"]
               and (not job.get("only_retreat") or r["human_retreat"])]
    n_prize_skipped = sum(1 for r in rows if r["disagree"] and r["prize_pick"])
    out_rows = []
    for i in targets:
        r, d = rows[i], decisions[i]
        TS.restore(teacher, pre_snaps[i])          # view.teacher を決定直前へ戻す
        view = _View(d.observation, r["teacher_scores"], r["teacher_action"], teacher)
        sc = r["teacher_scores"]
        t_act, h_act = list(r["teacher_action"]), list(r["human_action"])
        if job.get("null_arm"):
            # ヌル腕: 両候補とも教師の手。真の A は定義から 0 なので、
            # ここで出る Â の散らばりが**そのまま測定器のノイズ分布**になる。
            h_act = list(t_act)
        cands = [
            (0, t_act, float(sc[t_act[0]]) if t_act and t_act[0] < len(sc) else 0.0),
            (1, h_act, float(sc[h_act[0]]) if h_act and h_act[0] < len(sc) else 0.0),
        ]
        try:
            carrier = _OppCarrier(_opponent_history(ep, 1 - me, int(d.step)))
            n_hist = len(carrier.history.events)
        except Exception:                                        # noqa: BLE001
            carrier, n_hist = None, -1
        # **決定ごとに独立の ForkStats** を渡す。fork.py は根の不変条件を j==0 で
        # 検査して件数を積むだけなので、決定単位で受けないと「どの決定が壊れたか」
        # が分からなくなる（壊れた決定はラベルごと捨てられるようにする）。
        dst = FK.ForkStats()
        t_dec = time.time()
        res = FK.label_decision(
            view, list(mm.decks[me]), opp_deck, rollout_teacher, opp_factory,
            k=2, m=m, seed=seed0 + i * 131, max_decisions=int(job["max_decisions"]),
            stats=dst, cands=cands, selfcheck=int(job.get("selfcheck", 0)),
            carrier_opp=carrier)
        for kk in ("forks", "det_failures", "begin_failures", "playouts", "truncated",
                   "step_errors", "opp_fallbacks", "root_checked",
                   "root_select_mismatch", "root_teacher_mismatch"):
            setattr(st, kk, getattr(st, kk) + getattr(dst, kk))
        if res is None:
            continue
        c_t, c_h = res["candidates"][0], res["candidates"][1]
        out_rows.append({
            "root_select_mismatch": dst.root_select_mismatch,
            "root_teacher_mismatch": dst.root_teacher_mismatch,
            "opp_fallbacks": dst.opp_fallbacks,
            "opp_hist_events": n_hist,
            "seconds": round(time.time() - t_dec, 2),
            "game_id": gid, "opponent": opp, "policy": pol_name,
            "deck_overlap": overlap, "tier": opp_tier(overlap),
            "decision_index": r["decision_index"], "turn": r["turn"],
            "context": r["context"], "context_name": r["context_name"],
            "n_options": r["n_options"], "min_count": r["min_count"],
            "max_count": r["max_count"],
            "human_retreat": r["human_retreat"], "retreat_avail": r["retreat_avail"],
            "mask_prizes": mask,
            "teacher_action": t_act, "human_action": h_act,
            "human_opt_types": r["human_opt_types"],
            "teacher_opt_types": [OPT_NAME.get(r["_opt_types"][i],
                                               f"T{r['_opt_types'][i]}")
                                  for i in t_act if i < len(r["_opt_types"])],
            "teacher_score_gap": (float(sc[t_act[0]]) - float(sc[h_act[0]]))
                                 if (t_act and h_act and max(t_act[0], h_act[0]) < len(sc))
                                 else None,
            "out_teacher": list(c_t.outcomes),   # 添字 j を保つ（対応のある差のため）
            "out_human": list(c_h.outcomes),
            "trunc_teacher": c_t.truncated, "trunc_human": c_h.truncated,
            "err_teacher": c_t.errors, "err_human": c_h.errors,
            "selfcheck_same": res["selfcheck_same"], "selfcheck_total": res["selfcheck_total"],
        })

    out_p = OUT_DIR / job.get("subdir", "games") / f"{gid}.jsonl.gz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_p)

    return {
        "game_id": gid, "opponent": opp, "policy": pol_name, "overlap": overlap,
        "n_decisions": len(rows), "n_targets": len(targets), "n_labeled": len(out_rows),
        "n_prize_skipped": n_prize_skipped, "mask_prizes": mask,
        "seconds": round(time.time() - t_start, 1),
        "stats": {k: getattr(st, k) for k in
                  ("forks", "det_failures", "begin_failures", "playouts", "truncated",
                   "step_errors", "opp_fallbacks", "root_checked",
                   "root_select_mismatch", "root_teacher_mismatch")},
    }


def label(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    games = [(g, o, p) for g, o, p in list_games() if o in OPP_POLICY]
    if args.opponents:
        keep = set(args.opponents.split(","))
        games = [g for g in games if g[1] in keep]
    if args.max_games:
        games = games[:args.max_games]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [{"game_id": g, "opponent": o, "path": str(p), "m": args.m,
             "seed0": args.seed + (i * 1_000_003), "max_decisions": args.max_decisions,
             "selfcheck": args.selfcheck, "mask_prizes": not args.no_mask_prizes,
             "subdir": args.subdir, "null_arm": args.null_arm,
             "only_retreat": args.only_retreat}
            for i, (g, o, p) in enumerate(games)
            if args.overwrite or not (OUT_DIR / args.subdir / f"{g}.jsonl.gz").exists()]
    print(f"[label] 対象 {len(games)}試合 / 未処理 {len(todo)} / "
          f"m={args.m} workers={args.workers} "
          f"mask_prizes={not args.no_mask_prizes} subdir={args.subdir}", flush=True)
    t0 = time.time()
    reports = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(label_game, j) for j in todo]
            for k, fu in enumerate(futs, 1):
                rep = fu.result()
                reports.append(rep)
                print(f"[label] {k}/{len(todo)} game={rep['game_id']} "
                      f"{rep['opponent']} labeled={rep['n_labeled']} "
                      f"{rep['seconds']}s  経過{time.time()-t0:.0f}s", flush=True)
    rp = OUT_DIR / f"run_report_{args.tag}.json"
    rp.write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[label] 完了 {time.time()-t0:.0f}s  → {rp}")


# --------------------------------------------------------------- selfcheck

def selfcheck(args) -> None:
    """器具の退化検定。

    1. **同一候補を2回**打つ（fork の `selfcheck` 機構）。サンドボックス内に
       決定化以外の乱数が残っていなければ一致率は 1.0 になる。
    2. **教師の手 vs 教師の手** を2候補として渡す。共通乱数が効いていれば
       全ての j で結果が一致し、Â = 0 になるはず（＝A の測定器のゼロ点）。
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    from ptcg_rl.board_reading.layer3 import fork as FK
    from ptcg_rl.board_reading.layer3 import teacher_state as TS
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    deck = my_deck()
    games = [(g, o, p) for g, o, p in list_games() if o in OPP_POLICY]
    rng = random.Random(args.seed)
    picks = rng.sample(games, min(args.n, len(games)))
    st = FK.ForkStats()
    n_dec = 0
    zero = 0
    nonzero_detail = []
    for gid, opp, path in picks:
        ep, mm, me, decisions, rows, pre_snaps, teacher = _prepare_game(path, deck)
        pol_name, _ = OPP_POLICY[opp]

        mask = not args.no_mask_prizes

        def opp_factory():
            _d, p = load_any_opponent(pol_name, pool_path=str(POOL_YAML))
            return _MaskedPolicy(p) if mask else p

        _rt = load_rulebase_fresh()
        rollout_teacher = _MaskedTeacher(_rt) if mask else _rt
        targets = [i for i, r in enumerate(rows)
                   if r["disagree"] and not r["prize_pick"]]
        if not targets:
            continue
        i = targets[len(targets) // 2]
        r, d = rows[i], decisions[i]
        TS.restore(teacher, pre_snaps[i])
        view = _View(d.observation, r["teacher_scores"], r["teacher_action"], teacher)
        t_act = list(r["teacher_action"])
        sc = r["teacher_scores"]
        s = float(sc[t_act[0]]) if t_act and t_act[0] < len(sc) else 0.0
        res = FK.label_decision(view, list(mm.decks[me]), list(mm.decks[1 - me]),
                                rollout_teacher, opp_factory, k=2, m=args.m,
                                seed=7777 + gid % 1000, max_decisions=args.max_decisions,
                                stats=st, cands=[(0, t_act, s), (1, list(t_act), s)],
                                selfcheck=args.m,
                                carrier_opp=_OppCarrier(
                                    _opponent_history(ep, 1 - me, int(d.step))))
        c0, c1 = res["candidates"]
        diffs = [(c1.outcomes[j], c0.outcomes[j]) for j in range(args.m)
                 if c0.outcomes[j] is not None and c1.outcomes[j] is not None]
        bad = [(j, a, b) for j, (a, b) in enumerate(diffs) if a != b]
        n_dec += 1
        zero += int(not bad)
        if bad:
            nonzero_detail.append({"game": gid, "dec": i, "n_pair": len(diffs),
                                   "mismatch": len(bad)})
        print(f"  game={gid} {opp} dec={i} pairs={len(diffs)} 不一致={len(bad)} "
              f"selfcheck_same={res['selfcheck_same']}/{res['selfcheck_total']}")
    print(f"\n[selfcheck] 教師 vs 教師 が全 j で一致した決定: {zero}/{n_dec}")
    print(f"[selfcheck] stats: {st}")
    if nonzero_detail:
        print("[selfcheck] ★不一致あり（サンドボックス内に残余乱数がある）:",
              json.dumps(nonzero_detail, ensure_ascii=False))


# ------------------------------------------------------------------ report

def _load_rows(subdir: str) -> list[dict]:
    rows = []
    for p in sorted((OUT_DIR / subdir).glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _decorate(rows: list[dict]) -> list[dict]:
    """各行に Â（対応のある差の平均）・SE・分割半推定を付ける。

    d_j = (人間の手の結果[j] − 教師の手の結果[j]) / 2   ∈ {-1,-0.5,0,+0.5,+1}
    Â   = mean_j d_j                                   （+1 = 必勝化、-1 = 必敗化）
    SE  = sd(d_j) / √n_pair                            （そのまま「その決定の誤差」）
    """
    import numpy as np
    out = []
    for r in rows:
        ot, oh = r["out_teacher"], r["out_human"]
        m = len(ot)
        idx = [j for j in range(m) if ot[j] is not None and oh[j] is not None]
        if not idx:
            continue
        d = np.array([(oh[j] - ot[j]) / 2.0 for j in idx], dtype=float)
        half = m // 2
        i1 = [k for k, j in enumerate(idx) if j < half]
        i2 = [k for k, j in enumerate(idx) if j >= half]
        r = dict(r)
        r["n_pair"] = len(idx)
        r["A"] = float(d.mean())
        r["A_sd"] = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
        r["A_se"] = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        r["A_half1"] = float(d[i1].mean()) if i1 else float("nan")
        r["A_half2"] = float(d[i2].mean()) if i2 else float("nan")
        r["Q_teacher"] = float(np.mean([(ot[j] + 1) / 2 for j in idx]))
        r["Q_human"] = float(np.mean([(oh[j] + 1) / 2 for j in idx]))
        # 途中で OPT_NAME を拡充したため、古い行は "T3" のような素の型番で入っている。
        # 集計側で正規化する（同じ行動が2つの名前で並ぶのを防ぐ）。
        at = (r.get("human_opt_types") or ["?"])[0]
        if at.startswith("T") and at[1:].isdigit():
            at = OPT_NAME.get(int(at[1:]), at)
        r["act_type"] = at
        out.append(r)
    return out


def _cluster_ci(rows: list[dict], key: str = "A", n_boot: int = 2000,
                seed: int = 12345) -> tuple[float, float, float, int, int]:
    """試合単位のクラスタブートストラップ CI（決定単位のCIは狭く出るため）。"""
    import numpy as np
    if not rows:
        return (float("nan"),) * 3 + (0, 0)
    by_game: dict[int, list[float]] = {}
    for r in rows:
        by_game.setdefault(int(r["game_id"]), []).append(float(r[key]))
    games = list(by_game)
    vals = np.array([v for r in rows for v in [float(r[key])]])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    arrs = [np.array(by_game[g]) for g in games]
    for b in range(n_boot):
        pick = rng.integers(0, len(games), len(games))
        boots[b] = np.concatenate([arrs[i] for i in pick]).mean()
    return (float(vals.mean()), float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)), len(vals), len(games))


def _z_stats(rows: list[dict]) -> dict:
    """z = Â / SE の分布。真の A = 0 なら 平均0・sd1 になるはず。

    **sd(d_j)=0 の決定（全 j で結果が一致＝Â も厳密に0）は z が 0/0 で定義できない。**
    捨てると「ばらついた決定だけ」を見ることになり z の sd が上振れするので、
    件数を必ず併記する。
    """
    import numpy as np
    deg = [r for r in rows if not (r["A_sd"] > 0)]
    ok = [r for r in rows if r["A_sd"] > 0]
    if not ok:
        return {"n_all": len(rows), "n_degenerate_sd0": len(deg), "n_z": 0}
    z = np.array([r["A"] / r["A_se"] for r in ok])
    return {
        "n_all": len(rows), "n_degenerate_sd0": len(deg),
        "degenerate_rate": round(len(deg) / len(rows), 4),
        "n_z": len(z), "z_mean": round(float(z.mean()), 4),
        "z_sd": round(float(z.std(ddof=1)), 4),
        "z_quantiles": {q: round(float(np.quantile(z, q / 100)), 3)
                        for q in (1, 5, 25, 50, 75, 95, 99)},
        "abs_z_gt_2_rate": round(float((np.abs(z) > 2).mean()), 4),
        "abs_z_gt_2_n": int((np.abs(z) > 2).sum()),
    }


def _counts(rows: list[dict]) -> dict:
    pos = sum(1 for r in rows if r["A"] > 0)
    neg = sum(1 for r in rows if r["A"] < 0)
    zero = sum(1 for r in rows if r["A"] == 0)
    both = sum(1 for r in rows if r["A_half1"] > 0 and r["A_half2"] > 0)
    return {"n": len(rows), "A_gt0": pos, "A_eq0": zero, "A_lt0": neg,
            "A_gt0_rate": round(pos / len(rows), 4) if rows else None,
            "both_halves_gt0": both,
            "both_halves_gt0_rate": round(both / len(rows), 4) if rows else None}


def _stratum_line(name: str, rows: list[dict]) -> dict:
    mean, lo, hi, n, g = _cluster_ci(rows)
    c = _counts(rows)
    return {"stratum": name, "n": n, "games": g, "A_mean": round(mean, 4),
            "ci95": [round(lo, 4), round(hi, 4)], **c}


def report(args) -> None:
    import numpy as np
    all_rows = _decorate(_load_rows(args.subdir))
    if not all_rows:
        raise SystemExit(f"FAIL: {OUT_DIR/args.subdir} にラベルが無い")
    # 根の不変条件が崩れた決定は集計から外す（強制した手の意味が保証できない）。
    def _root_bad(r):
        return bool(r.get("root_select_mismatch", 0) or r.get("root_teacher_mismatch", 0))
    bad = [r for r in all_rows if _root_bad(r)]
    rows = [r for r in all_rows if not _root_bad(r)]
    null_rows = _decorate(_load_rows(args.null_subdir)) if args.null_subdir else []
    if null_rows:
        null_rows = [r for r in null_rows if not (r.get("root_select_mismatch", 0)
                                                 or r.get("root_teacher_mismatch", 0))]

    res: dict = {"subdir": args.subdir, "n_rows": len(rows),
                 "n_dropped_root_mismatch": len(bad),
                 "m_requested": len(rows[0]["out_teacher"]),
                 "mask_prizes": rows[0].get("mask_prizes")}

    # --- 器具の健全性 ---
    res["instrument"] = {
        "root_select_mismatch": sum(r.get("root_select_mismatch", 0) for r in all_rows),
        "root_teacher_mismatch": sum(r.get("root_teacher_mismatch", 0) for r in all_rows),
        "trunc_teacher": sum(r.get("trunc_teacher", 0) for r in rows),
        "trunc_human": sum(r.get("trunc_human", 0) for r in rows),
        "err_teacher": sum(r.get("err_teacher", 0) for r in rows),
        "err_human": sum(r.get("err_human", 0) for r in rows),
        "opp_fallbacks": sum(r.get("opp_fallbacks", 0) for r in rows),
        "n_pair_min": min(r["n_pair"] for r in rows),
        "n_pair_mean": round(float(np.mean([r["n_pair"] for r in rows])), 2),
        "opp_hist_carried": sum(1 for r in rows if r.get("opp_hist_events", -1) > 0),
    }

    # --- 誤差の大きさ（ノイズに埋もれていないか） ---
    se = np.array([r["A_se"] for r in rows if np.isfinite(r["A_se"])])
    a = np.array([r["A"] for r in rows])
    h1 = np.array([r["A_half1"] for r in rows])
    h2 = np.array([r["A_half2"] for r in rows])
    ok = np.isfinite(h1) & np.isfinite(h2)
    r_half = float(np.corrcoef(h1[ok], h2[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    var_noise = float(np.mean(se ** 2))
    var_total = float(a.var(ddof=1))
    res["noise"] = {
        "A_se_mean": round(float(se.mean()), 4),
        "A_se_median": round(float(np.median(se)), 4),
        "var_total": round(var_total, 5),
        "var_noise_mean_se2": round(var_noise, 5),
        "var_signal_est": round(max(0.0, var_total - var_noise), 5),
        "sd_signal_est": round(float(np.sqrt(max(0.0, var_total - var_noise))), 4),
        "signal_share": round(max(0.0, var_total - var_noise) / var_total, 4)
                        if var_total > 0 else None,
        "split_half_r": round(r_half, 4),
        "spearman_brown_reliability": round(2 * r_half / (1 + r_half), 4)
                                      if np.isfinite(r_half) and r_half > -1 else None,
    }
    res["z_real_arm"] = _z_stats(rows)

    # --- 「Â>0 で切る」と何が選ばれるか（勝者の呪い） ---
    # 経験ベイズ: 真の A ~ N(mu, tau^2)、観測 Â_i ~ N(A_i, se_i^2) と置くと
    #   縮小係数 b_i = tau^2/(tau^2+se_i^2)、事後平均 mu + b_i(Â_i-mu)、
    #   事後sd = sqrt(b_i)*se_i。ここから「Â>0 で選んだ決定のうち本当に A>0 の割合」
    # の期待値が出る。**これが低ければハードなフィルタはノイズを選んでいる。**
    from math import erf, sqrt as _sqrt
    tau2 = max(1e-9, var_total - var_noise)
    mu = float(a.mean())

    def _phi(z):
        return 0.5 * (1.0 + erf(z / _sqrt(2.0)))

    post = []
    for r in rows:
        s2 = r["A_se"] ** 2 if np.isfinite(r["A_se"]) else var_noise
        b = tau2 / (tau2 + s2)
        pm = mu + b * (r["A"] - mu)
        psd = _sqrt(max(1e-12, b * s2))
        post.append((r, pm, _phi(pm / psd)))
    sel = [p for p in post if p[0]["A"] > 0]
    res["selection"] = {
        "prior_sd_tau": round(_sqrt(tau2), 4),
        "prior_mean_mu": round(mu, 4),
        "n_A_gt0": len(sel),
        "mean_P_true_A_gt0_among_selected":
            round(float(np.mean([p[2] for p in sel])), 4) if sel else None,
        "mean_posterior_A_among_selected":
            round(float(np.mean([p[1] for p in sel])), 4) if sel else None,
        "mean_observed_A_among_selected":
            round(float(np.mean([p[0]["A"] for p in sel])), 4) if sel else None,
        "n_posterior_P_gt_0.75": sum(1 for p in post if p[2] > 0.75),
        "n_posterior_P_gt_0.90": sum(1 for p in post if p[2] > 0.90),
    }

    # --- 全体・層別 ---
    strata = [_stratum_line("ALL", rows)]
    strata.append(_stratum_line("retreat(人間がにげた)",
                                [r for r in rows if r["human_retreat"]]))
    strata.append(_stratum_line("non-retreat",
                                [r for r in rows if not r["human_retreat"]]))
    for key, label in (("context_name", "文脈"), ("act_type", "人間の手の種類"),
                       ("opponent", "相手"), ("tier", "デッキ重なり層")):
        for v in sorted({r[key] for r in rows}):
            sub = [r for r in rows if r[key] == v]
            if len(sub) >= args.min_stratum:
                strata.append(_stratum_line(f"{label}={v}", sub))
    for lo, hi in ((0, 3), (4, 7), (8, 11), (12, 99)):
        sub = [r for r in rows if lo <= r["turn"] <= hi]
        if len(sub) >= args.min_stratum:
            strata.append(_stratum_line(f"ターン{lo}-{hi}", sub))
    res["strata"] = strata

    # --- ヌル腕（教師 vs 教師）があれば、同じ集計を並べる ---
    if null_rows:
        na = np.array([r["A"] for r in null_rows])
        nse = np.array([r["A_se"] for r in null_rows if np.isfinite(r["A_se"])])
        mean, lo, hi, n, g = _cluster_ci(null_rows)
        res["null_arm"] = {
            "n": n, "games": g, "A_mean": round(mean, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "A_sd": round(float(na.std(ddof=1)), 4),
            "A_se_mean": round(float(nse.mean()), 4),
            **_counts(null_rows),
            # ★ R1 との突き合わせはここ。真の A=0 なので z は平均0・sd1 のはず。
            # sd が 1 から外れれば SE の推定に系統誤差があることになる。
            "z": _z_stats(null_rows),
        }

    # --- にげる194件の内訳（指令書の本命） ---
    cen_p = OUT_DIR / "census.json"
    if cen_p.exists():
        cen = json.loads(cen_p.read_text(encoding="utf-8"))
        ret = [c for c in cen if c["human_retreat"]]
        lab_ids = {(r["game_id"], r["decision_index"]) for r in rows}
        measured = [r for r in rows if r["human_retreat"]]
        cand = [c for c in ret if c["disagree"] and c["opponent"] in OPP_POLICY
                and not c.get("prize_pick", False)]
        res["retreat_breakdown"] = {
            "human_retreat_decisions_total": len(ret),
            "same_as_teacher_A_is_0_by_definition":
                sum(1 for c in ret if not c["disagree"]),
            "no_matching_opponent_policy":
                sum(1 for c in ret if c["disagree"] and c["opponent"] not in OPP_POLICY),
            "prize_pick_excluded":
                sum(1 for c in ret if c["disagree"] and c["opponent"] in OPP_POLICY
                    and c.get("prize_pick", False)),
            "labelable": len(cand),
            "not_yet_labeled":
                sum(1 for c in cand
                    if (c["game_id"], c["decision_index"]) not in lab_ids),
            "measured": len(measured),
            **{f"measured_{k}": v for k, v in _counts(measured).items()},
        }

    # --- 分布（ヒストグラム） ---
    edges = [-1.01, -0.5, -0.25, -0.125, -1e-9, 1e-9, 0.125, 0.25, 0.5, 1.01]
    hist, _ = np.histogram(a, bins=edges)
    res["histogram"] = {"edges": edges, "counts": [int(x) for x in hist]}
    res["quantiles"] = {q: round(float(np.quantile(a, q / 100)), 4)
                        for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)}

    # --- 裾（|A| が大きい決定が何件あるか）＝ 裁定器の上限を決める量 ---
    # 「実腕の件数」だけでは読めない。**同じ手続きのヌル腕（真のA=0）が同じ閾値で
    # 何件出すか**を並べて、超過分だけが実体である。
    # 併せて「その大きさの A の符号を 2σ で判定するのに必要な m」を出す
    #   m ≥ (2 * sd_pair / |A|)^2 、sd_pair は1ペアあたりの標準偏差
    sd_pair = float(np.mean([r["A_sd"] for r in rows if np.isfinite(r["A_sd"])]))
    na = np.array([r["A"] for r in null_rows]) if null_rows else None
    tail = []
    for t in (0.05, 0.10, 0.15, 0.25, 0.50):
        obs = int((np.abs(a) > t).sum())
        row = {"threshold": t, "n_obs": obs, "rate_obs": round(obs / len(a), 4),
               "m_for_2sigma_sign": int(math.ceil((2 * sd_pair / t) ** 2))}
        if na is not None and len(na):
            nn = int((np.abs(na) > t).sum())
            row["null_rate"] = round(nn / len(na), 4)
            row["expected_from_null"] = round(len(a) * nn / len(na), 1)
            row["excess_over_null"] = round(obs - len(a) * nn / len(na), 1)
        tail.append(row)
    res["tail"] = {"sd_per_pair": round(sd_pair, 4), "rows": tail}

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"=== A(s) 集計  n={len(rows)}決定 / {res['strata'][0]['games']}試合 "
          f"/ m={res['m_requested']} / mask_prizes={res['mask_prizes']} ===")
    print("器具:", json.dumps(res["instrument"], ensure_ascii=False))
    print("誤差:", json.dumps(res["noise"], ensure_ascii=False))
    print("選別:", json.dumps(res["selection"], ensure_ascii=False))
    print("z(実腕):", json.dumps(res["z_real_arm"], ensure_ascii=False))
    if null_rows:
        print("ヌル腕(教師vs教師):", json.dumps(res["null_arm"], ensure_ascii=False))
    print(f"\n{'層':<28} {'n':>5} {'試合':>4} {'Â平均':>8} {'95%CI(試合クラスタ)':>22} "
          f"{'Â>0':>6} {'Â=0':>6} {'Â<0':>6} {'両半>0':>7}")
    for s in res["strata"]:
        print(f"{s['stratum']:<28} {s['n']:>5} {s['games']:>4} {s['A_mean']:>+8.4f} "
              f"[{s['ci95'][0]:>+7.4f},{s['ci95'][1]:>+7.4f}] "
              f"{s['A_gt0']:>6} {s['A_eq0']:>6} {s['A_lt0']:>6} {s['both_halves_gt0']:>7}")
    print(f"\n=== |Â| の裾（1ペアあたり sd={res['tail']['sd_per_pair']}） ===")
    print(f"{'閾値':>6} {'実腕件数':>8} {'実腕率':>8} {'ヌル率':>8} "
          f"{'ヌル期待件数':>12} {'超過':>8} {'2σ判定に要るm':>14}")
    for t in res["tail"]["rows"]:
        print(f"{t['threshold']:>6.2f} {t['n_obs']:>8} {t['rate_obs']:>8.4f} "
              f"{t.get('null_rate', float('nan')):>8} "
              f"{t.get('expected_from_null', '-'):>12} "
              f"{t.get('excess_over_null', '-'):>8} {t['m_for_2sigma_sign']:>14}")
    if "retreat_breakdown" in res:
        print("\n=== 人間の にげる の内訳 ===")
        for k, v in res["retreat_breakdown"].items():
            print(f"  {k}: {v}")
    print(f"\n→ {outp}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("census", help="対象決定の層別件数（ロールアウトなし）")
    c.add_argument("--out", default=str(_REPO / "data/human_v2/r2_labels/census.json"))
    c.set_defaults(func=census)

    l = sub.add_parser("label", help="A(s) ラベル生成")
    l.add_argument("--m", type=int, default=32)
    l.add_argument("--workers", type=int, default=10)
    l.add_argument("--seed", type=int, default=20260812)
    l.add_argument("--max-decisions", type=int, default=600)
    l.add_argument("--max-games", type=int, default=None)
    l.add_argument("--opponents", default=None)
    l.add_argument("--selfcheck", type=int, default=0)
    l.add_argument("--overwrite", action="store_true")
    l.add_argument("--tag", default="main")
    l.add_argument("--subdir", default="games")
    l.add_argument("--no-mask-prizes", action="store_true",
                   help="決定化で見えるサイドを伏せ直さない（比較用）")
    l.add_argument("--null-arm", action="store_true",
                   help="両候補とも教師の手にする（測定器のノイズ分布を測る）")
    l.add_argument("--only-retreat", action="store_true",
                   help="人間が にげる を選んだ決定だけを深く測る")
    l.set_defaults(func=label)

    s = sub.add_parser("selfcheck", help="器具の退化検定（教師 vs 教師 → 差0）")
    s.add_argument("-n", type=int, default=8)
    s.add_argument("--m", type=int, default=8)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--max-decisions", type=int, default=600)
    s.add_argument("--no-mask-prizes", action="store_true")
    s.set_defaults(func=selfcheck)

    rp = sub.add_parser("report", help="A(s) の分布と層別集計")
    rp.add_argument("--subdir", default="games")
    rp.add_argument("--null-subdir", default=None,
                    help="ヌル腕（教師vs教師）のラベル置き場")
    rp.add_argument("--min-stratum", type=int, default=25)
    rp.add_argument("--out", default=str(_REPO / "results/human_v2/r2_advantage.json"))
    rp.set_defaults(func=report)

    args = ap.parse_args()
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    args.func(args)


if __name__ == "__main__":
    main()
