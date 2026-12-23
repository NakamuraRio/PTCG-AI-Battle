#!/usr/bin/env python
"""ライブ監査ループ 第1周ハーネス（要件書 改訂版F1' §5）。

  提出 → collect_self_episodes.py 回収 → **指紋同定** → **再投入乖離監査**
  → **種別別答え合わせ** → 検証履歴記帳

の中盤3工程を1コマンドで回す。提出物側のプランログは既定OFF（＝本番に副作用なし）
なので、シャドー宣言と乖離台帳は**決定論の再投入で事後復元**する
（観測再投入の再現率100%はv11監査で実証済み・§5）。

## 反実仮想の定義（2026-08-07 ユーザー確定）

ライブログから「シャドーの手を実際に指したら」のロールアウトは原理的に不可能
（記録された観測列は実手に依存し、逸脱した瞬間に以降が無効／相手ターンの
ロールアウトは負知見で禁止）。よって counterfactual は**同一観測の基底比較**とする:

    obs[k] ─┬─> v12複合      → 手A（tag: lethal / tiebreak / なし）
            ├─> 層2 OFF      → 手B（純基礎＝層1。対v10基底）
            └─> v8提出物     → 手C（旧ライブ基底。対v8基底）

正しさは**結果照合**で推定する: KO宣言 → 実際にサイドが増えたか（phantom KO）。

## 使い方

  # 提出翌日（24-48h後）: 回収から通しで
  .venv/bin/python scripts/live_audit_loop.py --collect --out-prefix results/live_audit

  # SIDを明示（既定は自チーム最新SID）
  .venv/bin/python scripts/live_audit_loop.py --sub 55302702

出力: <out-prefix>_<sid>.json（KPI一式）／ data/plan_logs/live_<sid>/dec_*.jsonl
（analyze_f1_gate.py にそのまま渡せる）／ data/s1_div/live_<sid>/*.jsonl
（analyze_s1_divergence.py にそのまま渡せる）。
"""
from __future__ import annotations

import argparse
import atexit
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

BASE = REPO / "data/episodes/pokemon-tcg-ai-battle"
RAW = BASE / "raw"
SELF_CSV = BASE / "meta/episode_agents_self.csv"
DEFAULT_RB = REPO / "decks/HydrappleV31/plan_probes/f1p_step1/rulebase_port"
DEFAULT_V8 = REPO / "submissions/v8_hydv31-port-q.tar.gz"

# 指紋同定の閾値。決定論エージェントなので、そのSIDが本当にこの実装なら
# 再投入の一致率はほぼ1.0になる（v11監査の実測は100%）。
FINGERPRINT_MIN = 0.98


# ---------------------------------------------------------------------------
# 工程1: 回収と指紋同定
# ---------------------------------------------------------------------------
def collect() -> None:
    """collect_self_episodes.py を回す（新SIDは自動発見される）。"""
    print("[1/4] 回収: collect_self_episodes.py")
    r = subprocess.run([sys.executable, str(REPO / "scripts/collect_self_episodes.py")],
                       cwd=REPO)
    if r.returncode != 0:
        sys.exit(f"[ERROR] 回収に失敗しました（rc={r.returncode}）")


def load_seat_map(sub: int | None) -> tuple[int, dict[str, list[int]]]:
    """episode_agents_self.csv から「対象SIDのエピソード→自席index」を引く。

    index列でなくSubmissionIdで引く（Coronel CSVフィルタのバグ教訓・§6）。
    自己対戦のエピソードは同一SIDが両席に出るため list で持つ。
    """
    if not SELF_CSV.exists():
        sys.exit(f"[ERROR] {SELF_CSV} がありません。--collect を先に回してください。")
    rows = list(csv.DictReader(SELF_CSV.open()))
    if sub is None:
        # 既定は「最新SID」＝自チーム提出は単調増加なので max で取れる
        sub = max(int(r["SubmissionId"]) for r in rows)
        print(f"      対象SID未指定 → 最新の自提出 {sub} を採用")
    seats: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if int(r["SubmissionId"]) == sub:
            seats[r["EpisodeId"]].append(int(r["Index"]))
    if not seats:
        sys.exit(f"[ERROR] SID {sub} のエピソードが CSV にありません。")
    return sub, {k: sorted(set(v)) for k, v in sorted(seats.items())}


# ---------------------------------------------------------------------------
# 変種ローダ（環境変数はモジュール読み込み時に固定されるので、変種ごとに再読込）
# ---------------------------------------------------------------------------
def load_variant(rb: Path, env: dict[str, str], name: str):
    """rulebase を**まっさらなモジュール**として読む。

    ルールベースはモジュールグローバルに対戦状態を持つ（validate_submission.py が
    ミラー戦で2インスタンス独立ロードするのと同じ理由）。エピソード間の状態漏れを
    防ぐため、本ハーネスは (変種 × エピソード × 席) ごとに読み直す（実測40ms）。
    """
    for k in ("PTCG_PLAN_LOG", "PTCG_S1_LOG", "PTCG_S1_OFF", "PTCG_PLAN_GAME"):
        os.environ.pop(k, None)
    os.environ.update(env)
    cands = sorted(rb.glob("rule_agent_*.py")) or sorted(rb.glob("main.py"))
    if not cands:
        sys.exit(f"[ERROR] {rb} にエージェント本体がありません。")
    old = os.getcwd()
    os.chdir(rb)                      # deck.csv を cwd から引かせる
    try:
        spec = importlib.util.spec_from_file_location(f"_lav_{name}", cands[0].name)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        os.chdir(old)
    return m


def stage_v8(pkg: Path) -> Path:
    """提出済み v8 の tar.gz を展開して「対v8基底」用の実体を作る。

    作業ツリーの rulebase_port ではなく**提出物そのもの**を使う（v8のmetaは
    worktree dirty でビルドされており、現在の作業ツリーとは一致しない）。
    """
    d = Path(tempfile.mkdtemp(prefix="lav_v8_"))
    atexit.register(shutil.rmtree, d, True)
    with tarfile.open(pkg) as tf:
        for n in ("main.py", "deck.csv"):
            tf.extract(n, d)
    (d / "main.py").rename(d / "rule_agent_v8.py")
    return d


# ---------------------------------------------------------------------------
# 工程2-3: 再投入と種別別答え合わせ
# ---------------------------------------------------------------------------
def opt_type_names(m) -> dict[int, str]:
    ot = getattr(m, "OptionType", None)
    return {int(v): v.name for v in ot} if ot is not None else {}


def self_decisions(steps: list, seat: int):
    """(step index, obs, 記録された行動) を自席の決定だけ返す。

    §6: 応答は steps[N+1].action / 自手番は status==ACTIVE かつ select あり。
    """
    for k in range(len(steps) - 1):
        pl = steps[k][seat] if seat < len(steps[k]) else None
        if not pl or pl.get("status") != "ACTIVE":
            continue
        obs = pl.get("observation") or {}
        if not obs.get("select"):
            continue
        nxt = steps[k + 1][seat] if seat < len(steps[k + 1]) else None
        yield k, obs, (nxt or {}).get("action")


def my_prizes(obs: dict) -> int | None:
    cur = obs.get("current") or {}
    pls = cur.get("players") or []
    yi = cur.get("yourIndex")
    if yi is None or yi >= len(pls):
        return None
    return len(pls[yi].get("prize") or [])


def run_episode(eid: str, seat: int, rb: Path, v8_dir: Path | None,
                plan_dir: Path, s1_dir: Path) -> dict:
    """1エピソード×1席を3系統へ再投入する。"""
    ep = json.loads((RAW / f"{eid}.json").read_text())
    steps = ep.get("steps") or []
    decs = list(self_decisions(steps, seat))
    if not decs:
        return {"episode": eid, "seat": seat, "decisions": 0}

    gid = f"{eid}_{seat}"
    s1_path = s1_dir / f"s1_{gid}.jsonl"
    comp = load_variant(rb, {"PTCG_PLAN_LOG": str(plan_dir / f"dec_{gid}.jsonl"),
                             "PTCG_S1_LOG": str(s1_path),
                             "PTCG_PLAN_GAME": gid}, "comp")
    base = load_variant(rb, {"PTCG_S1_OFF": "L2"}, "base")
    v8 = load_variant(v8_dir, {}, "v8") if v8_dir else None
    names = opt_type_names(comp)

    rows = []
    for k, obs, rec in decs:
        before = Counter(comp._s1_kpi.get("by_tag") or {})
        div_before = int(comp._s1_kpi.get("diverge", 0))
        a_comp = safe_call(comp, obs)
        after = Counter(comp._s1_kpi.get("by_tag") or {})
        tag = None
        if int(comp._s1_kpi.get("diverge", 0)) > div_before:
            delta = after - before
            tag = next(iter(delta), "UNTAGGED")
        a_base = safe_call(base, obs)
        a_v8 = safe_call(v8, obs) if v8 else None

        sel = obs["select"]
        opts = sel.get("option") or []
        kind = None
        if a_comp and 0 <= a_comp[0] < len(opts):
            kind = names.get(int(opts[a_comp[0]].get("type", -1)), "OPT?")

        # --- 結果照合の材料: 詰み証明つきのKO宣言と、その実現 ---
        pk = getattr(comp, "plan_k", None)
        ko_claim = bool(
            pk is not None and getattr(pk, "kind", None) == "one_step_kill"
            and kind == "ATTACK" and a_comp
            and int(opts[a_comp[0]].get("attackId") or 0) == int(getattr(pk, "attack_id", 0) or 0))
        rows.append({"step": k, "turn": int((obs.get("current") or {}).get("turn", -1)),
                     "ctx": int(sel.get("context", -1)), "kind": kind,
                     "rec": rec, "comp": a_comp, "base": a_base, "v8": a_v8,
                     "tag": tag, "ko_claim": ko_claim,
                     "prizes": my_prizes(obs)})

    annotate_ko(rows, steps, seat)
    s1_recs = [json.loads(l) for l in s1_path.read_text().splitlines()
               if l.strip()] if s1_path.exists() else []
    return {"episode": eid, "seat": seat, "decisions": len(rows),
            "rows": rows, "s1": [r for r in s1_recs if r.get("event") != "kpi_summary"],
            "eps": int(getattr(comp, "_S1_EPS", 5))}


def safe_call(m, obs: dict):
    try:
        out = m.agent(obs)
        return list(out) if out is not None else None
    except Exception:
        return None


def annotate_ko(rows: list[dict], steps: list, seat: int) -> None:
    """KO宣言の実現を「自分のサイド残数が減ったか」で照合する（phantom KO検出）。

    サイドは KO した側が取るので、**自分のprizeが減る＝自分が取った**。

    比較先は「**次のターン**の最初の自決定」であること（rehearsalで実証した罠:
    同一ターン内の後続決定と比べると、サイドを取る前の値を読んでしまい実現を
    全件取りこぼす。90212734席1で7件中7件を誤判定した）。

    さらに `ko_checkable` を立て、**その手が実際にライブで指された行（comp==rec）**
    だけを実現率の母数にする。指されなかった手の結末は記録に無い（§5の
    反実仮想はロールアウト不可＝基底比較のみ、という確定方針と整合）。
    """
    for i, r in enumerate(rows):
        if not r["ko_claim"]:
            continue
        r["ko_checkable"] = (r["rec"] is not None and r["comp"] == r["rec"])
        p0, t0 = r["prizes"], r["turn"]
        nxt = next((rows[j]["prizes"] for j in range(i + 1, len(rows))
                    if rows[j]["prizes"] is not None and rows[j]["turn"] > t0), None)
        # 決定が試合最後なら、終端stepの観測から拾う
        if nxt is None:
            for st in reversed(steps):
                pl = st[seat] if seat < len(st) else None
                q = my_prizes((pl or {}).get("observation") or {})
                if q is not None:
                    nxt = q
                    break
        r["ko_realized"] = (None if p0 is None or nxt is None else bool(nxt < p0))


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def aggregate(per_ep: list[dict], sub: int, eps: int) -> dict:
    tot = repro = 0
    by_kind: dict[str, Counter] = defaultdict(Counter)
    tags = Counter()
    untagged_samples = []
    eps_violations = []
    ko_claim = ko_check = ko_real = 0
    for e in per_ep:
        for r in e.get("rows", []):
            tot += 1
            kind = r["kind"] or "NONE"
            bk = by_kind[kind]
            bk["n"] += 1
            if r["rec"] is not None and r["comp"] == r["rec"]:
                repro += 1
                bk["reproduced"] += 1
            # 対v10基底（＝自分の層1）の乖離
            if r["comp"] != r["base"]:
                bk["div_vs_base"] += 1
                t = r["tag"] or "UNTAGGED"
                tags[t] += 1
                bk[f"tag_{t}"] += 1
                if t == "UNTAGGED":
                    untagged_samples.append({"episode": e["episode"], "seat": e["seat"],
                                             "step": r["step"], "kind": kind})
            # 対v8基底（旧ライブからの変化量）
            if r["v8"] is not None and r["comp"] != r["v8"]:
                bk["div_vs_v8"] += 1
            if r["ko_claim"]:
                ko_claim += 1
                bk["ko_claim"] += 1
                if r.get("ko_checkable"):
                    ko_check += 1
                    bk["ko_checkable"] += 1
                    if r.get("ko_realized"):
                        ko_real += 1
                        bk["ko_realized"] += 1
        # §2-2: tiebreakタグの ε 帯内性（|基礎スコア差| > ε の誤タグは0件でなければならない）
        for s in e.get("s1", []):
            if s.get("tag") != "tiebreak":
                continue
            gap = abs(int(s.get("base_score", 0)) - int(s.get("final_score", 0)))
            if gap > eps:
                eps_violations.append({"episode": e["episode"], "gap": gap, **s})

    div = sum(tags.values())
    untagged = tags["UNTAGGED"]
    tb = tags["tiebreak"]
    return {
        "submission": sub, "eps": eps,
        "episodes": len(per_ep), "decisions": tot,
        # --- 指紋同定 ---
        "fingerprint_match": round(repro / tot, 4) if tot else 0.0,
        "fingerprint_pass": bool(tot and repro / tot >= FINGERPRINT_MIN),
        # --- 乖離KPI（一次指標・§5） ---
        "divergence_vs_base_v10": div,
        "divergence_rate_incl_tiebreak": round(div / tot, 4) if tot else 0.0,
        "divergence_rate_excl_tiebreak": round((div - tb) / tot, 4) if tot else 0.0,
        "by_tag": dict(tags),
        "untagged": untagged,
        "untagged_samples": untagged_samples[:20],
        "eps_mistag": len(eps_violations),
        "eps_mistag_samples": eps_violations[:20],
        # --- 結果照合 ---
        # 実現率の母数は ko_checkable（実際にライブで指された宣言）だけ
        "ko_claimed": ko_claim, "ko_checkable": ko_check, "ko_realized": ko_real,
        "phantom_ko": ko_check - ko_real,
        "ko_realization_rate": round(ko_real / ko_check, 4) if ko_check else None,
        # --- 種別別 ---
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        # --- ゲート ---
        "gate_untagged_zero": untagged == 0,
        "gate_eps_mistag_zero": len(eps_violations) == 0,
        "gate_soft_3pct": bool(tot and (div - tb) / tot <= 0.03),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="§5 ライブ監査ループ 第1周")
    ap.add_argument("--sub", type=int, default=None, help="対象SID（既定=自チーム最新）")
    ap.add_argument("--rulebase-dir", default=str(DEFAULT_RB))
    ap.add_argument("--v8-package", default=str(DEFAULT_V8),
                    help="対v8基底に使う提出物（'none' で無効）")
    ap.add_argument("--collect", action="store_true", help="先に回収を回す")
    ap.add_argument("--limit", type=int, default=0, help="エピソード数の上限（0=全部）")
    ap.add_argument("--out-prefix", default="results/live_audit")
    args = ap.parse_args()

    if args.collect:
        collect()

    sub, seats = load_seat_map(args.sub)
    print(f"[2/4] 指紋同定: SID {sub} / エピソード {len(seats)} 件")

    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()

    v8_dir = None
    if args.v8_package and args.v8_package.lower() != "none":
        p = Path(args.v8_package)
        if p.exists():
            v8_dir = stage_v8(p)
        else:
            print(f"      [warn] {p} が無いので対v8基底はスキップ")

    plan_dir = REPO / f"data/plan_logs/live_{sub}"
    s1_dir = REPO / f"data/s1_div/live_{sub}"
    for d in (plan_dir, s1_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = list(seats.items())
    if args.limit:
        items = items[:args.limit]

    print(f"[3/4] 再投入乖離監査: 3系統（v12複合 / 層2OFF=対v10基底 / "
          f"{'v8提出物=対v8基底' if v8_dir else '対v8基底なし'}）")
    per_ep, missing = [], []
    rb = Path(args.rulebase_dir).resolve()
    for eid, ss in items:
        if not (RAW / f"{eid}.json").exists():
            missing.append(eid)
            continue
        for seat in ss:
            per_ep.append(run_episode(eid, seat, rb, v8_dir, plan_dir, s1_dir))

    eps = next((e["eps"] for e in per_ep if e.get("eps")), 5)
    print("[4/4] 種別別答え合わせ")
    out = aggregate(per_ep, sub, eps)
    out["missing_episodes"] = missing
    out["rulebase_dir"] = str(rb.relative_to(REPO))
    out["plan_log_dir"] = str(plan_dir.relative_to(REPO))
    out["s1_log_dir"] = str(s1_dir.relative_to(REPO))

    op = REPO / f"{args.out_prefix}_{sub}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps({**out, "per_episode": per_ep},
                             ensure_ascii=False, indent=1))

    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nレポート -> {op.relative_to(REPO)}")
    print(f"次: .venv/bin/python scripts/analyze_f1_gate.py --log-dir {plan_dir.relative_to(REPO)}")
    gates = ("gate_untagged_zero", "gate_eps_mistag_zero", "gate_soft_3pct")
    ok = all(out[g] for g in gates) and out["fingerprint_pass"]
    print("判定: " + ("PASS" if ok else "FAIL（" +
          ", ".join(g for g in gates if not out[g]) +
          ("" if out["fingerprint_pass"] else " fingerprint") + "）"))


if __name__ == "__main__":
    main()
