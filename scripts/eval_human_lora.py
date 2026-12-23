"""人間ログLoRAライン（H2）の評価器具 — G2/G3 判定と、その計器そのものの検証。

思想
----
本スクリプトは **測定はしない**。測定は凍結された `scripts/paired_eval.py` が行う。
ここがやるのは次の4つだけである。

1. `derive`          … 試合レコードにデッキ固有スカラー（キチキギスex 等）を派生させる
2. `stats`           … 事前登録の主指標を**プール比＋試合単位ブートストラップ**で判定する
3. `mde`             … 8,100ペアで検出できる最小効果量を、教師腕の実測から計算する
4. `verify-additive` … `metrics.py` への追加が既存キーを1ビットも動かしていないことを証明する

なぜプール比なのか（親裁定 REV:2 条件3）
--------------------------------------
`retreat_take_rate` のような率は、分母（にげられたターン）が0の試合で未定義になる。
試合ごとの率を平均すると、そういう試合を落とすか0とみなすかで値が変わり、
しかも「分母が小さい試合」が平均に過大な重みを持つ。
**Σ分子 / Σ分母**（プール比）なら分母0の試合は自動的に寄与ゼロになり、欠測が
構造的に発生しない。誤差は決定単位ではなく **試合単位のブートストラップ**で取る
（同一試合内の決定は強く相関するので、決定を独立標本として数えるとCIが不当に狭くなる。
2026-08-11 C3 の実測で有効nは1/5.6）。

ペアリングは (相手, シード, 先後) を鍵に保つ。ブートストラップは**鍵を再標本化**し、
その鍵集合で両腕のプール比を計算して差を取る（引き運が両腕で相殺されたまま残る）。

使い方
------
    # 計器の検証（metrics.py の追加が既存キーを動かしていないこと）
    python scripts/eval_human_lora.py verify-additive --games 24 \
        --base-metrics <baseline metrics.py> --out results/human_lora/eval_additive_check.json

    # 派生スカラーを足す（paired_eval.py の出力を食う。冪等）
    python scripts/eval_human_lora.py derive --in raw.json --out aug.json

    # 主指標の判定（全9体 と bc_mega_kangaskhan 除外8体を必ず両方出す: 裁定D3）
    python scripts/eval_human_lora.py stats --result aug.json --label-a new --label-b base \
        --prereg results/prereg/2026-08-12_pathA-human-lora.yaml --out results/human_lora/eval_stats

    # 教師腕センサスから MDE 表を作る
    python scripts/eval_human_lora.py mde --result aug.json --label base --n 8100
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

# キチキギスex。教師ルールベース rule_agent_hydrapple_patha.py の
# `Fezandipiti_ex = 140` と同じ値であること（ここを直書きするのは、
# 凍結ファイルを import して評価器具を壊す事故を避けるため）。
KIKI = "140"

# 事前登録の主指標と副指標を「プール比」として定義する。
# (分子キー, 分母キー) — どちらも1試合1行の整数。分母0の試合は寄与ゼロになる。
RATIOS: dict[str, tuple[str, str]] = {
    # --- 主指標（親裁定 REV:2 条件1）---
    "retreat_take_rate":        ("retreat_turns", "retreat_avail_turns"),
    "retreat_intact_take_rate": ("retreat_intact_turns", "retreat_intact_avail_turns"),
    "kiki_ability_turn_rate":   ("kiki_ability_turns", "main_turns"),
    # --- 副指標（報告のみ・判定に使わない）---
    "retreat_turn_rate":        ("retreat_turns", "main_turns"),
    "retreat_intact_turn_rate": ("retreat_intact_turns", "main_turns"),
    "retreat_intact_share":     ("retreat_intact", "retreats"),
    "ability_turn_rate":        ("ability_turns", "main_turns"),
    "kiki_play_turn_rate":      ("kiki_play_turns", "main_turns"),
    "kiki_ability_take_rate":   ("kiki_ability_turns", "kiki_ability_avail_turns"),
    "kiki_play_take_rate":      ("kiki_play_turns", "kiki_play_avail_turns"),
    "attack_turn_rate_pooled":  ("attack_turns", "attack_avail_turns"),
    # --- 非退行ガードのプール比版（試合単位平均と突き合わせて読む）---
    "attack_missed_rate_pooled": ("attack_missed_turns", "attack_avail_turns"),
    "pass_turn_rate_pooled":     ("pass_turns", "main_turns"),
    "prizes_per_my_turn_pooled": ("prizes_taken", "my_turns"),
}
PRIMARY = ["retreat_take_rate", "retreat_intact_take_rate", "kiki_play_take_rate"]

# 非退行ガード（片側）。値は「1試合あたりの平均」で見る。
# not_up = 上がったら落第 / not_down = 下がったら落第。
NONREG_DEFAULT = {"deckout_loss": "not_up", "benchout_loss": "not_up",
                  "pass_turn_rate": "not_up", "attack_turn_rate": "not_down",
                  # 「逃げすぎ」の帰結を塞ぐ（親裁定 REV:4）
                  "attack_missed_turns": "not_up", "prizes_per_my_turn": "not_down"}

# `_g0`（分母0の試合を0.0とみなす版）を作るキー。
# eval_compare.py は先頭1試合のレコードだけで検定対象キーを決めるため、そこで None に
# なっている指標は全件落ちる。**宣言したガードがこれに当たると「黙って実行されず、
# それが合格と見分けがつかない」**（親裁定 REV:4 条件A）。主指標だけでなく
# ガード指標にも必ず `_g0` を用意する。
G0_KEYS = (
    # 主指標
    "retreat_take_rate", "retreat_intact_take_rate", "kiki_play_take_rate",
    # 副指標（率）
    "retreat_turn_rate", "retreat_intact_turn_rate", "retreat_intact_share",
    "kiki_play_turn_rate", "kiki_ability_take_rate", "kiki_ability_turn_rate",
    "ability_turn_rate",
    # 非退行ガード（全て。値が常に数値のものも対称性のために作る）
    "attack_turn_rate", "pass_turn_rate", "deckout_loss", "benchout_loss",
    "attack_missed_turns", "prizes_per_my_turn",
)


# --------------------------------------------------------------- 派生スカラー

def derive_game(g: dict) -> dict:
    """1試合ぶんのレコードにデッキ固有スカラーを足す（冪等）。

    `metrics.py` はデッキ非依存なので cardId 別の内訳を dict で持っている。
    そこから HydrapplePathA 固有の値をスカラーとして切り出す。
    dict のままだと `eval_compare.py` の検定対象にならない（numeric だけを拾う実装）。
    """
    au = g.get("ability_use") or {}
    atu = g.get("ability_turn_use") or {}
    cu = g.get("card_use") or {}
    main_turns = g.get("main_turns")

    def rate(num, den):
        if not isinstance(den, (int, float)) or not den:
            return None
        return round(num / den, 6)

    g["kiki_ability_turns"] = int(atu.get(KIKI, 0))
    g["kiki_ability_uses"] = int(au.get(KIKI, 0))
    g["kiki_plays"] = int(cu.get(KIKI, 0))
    g["kiki_played"] = int(g["kiki_plays"] > 0)
    g["kiki_ability_turn_rate"] = rate(g["kiki_ability_turns"], main_turns)
    # 特性が「使えた」ターン。使用回数の増減を、機会の増減と判断の変化に切り分ける。
    aat = g.get("ability_avail_turn_use") or {}
    g["kiki_ability_avail_turns"] = int(aat.get(KIKI, 0))
    g["kiki_ability_take_rate"] = rate(g["kiki_ability_turns"],
                                       g["kiki_ability_avail_turns"])
    # 「手札から出せたターンのうち、実際に出したターン」。教師ルールベースは
    # 要素F でキチキギスを意図的に温存するので、ここが人間との差が出る決定である
    # （特性側は出ていれば98.8%使っており天井。親裁定 REV:3）。
    # 分子はイベント数(card_use)ではなく**ターン数**を使う。分母 play_avail_turn_use が
    # ターン単位なので、揃えないと比が1を超えうる。
    ptu = g.get("play_turn_use") or {}
    pav = g.get("play_avail_turn_use") or {}
    g["kiki_play_turns"] = int(ptu.get(KIKI, 0))
    g["kiki_play_avail_turns"] = int(pav.get(KIKI, 0))
    g["kiki_play_take_rate"] = rate(g["kiki_play_turns"], g["kiki_play_avail_turns"])
    g["kiki_play_turn_rate"] = rate(g["kiki_play_turns"], main_turns)

    # --- eval_compare.py 用の「必ず数値になる」版（接尾辞 _g0）---
    # eval_compare.py の numeric_metrics() は **先頭1試合のレコード**だけを見て
    # 検定対象キーを決める（scripts/eval_compare.py:112）。その1試合で分母0のために
    # None になっている率は、残り8,099試合に値があっても**丸ごと落ちて「測定不能」**に
    # なる。2026-08-09 の事前登録が踏んだ穴と同じ機序である。
    # 凍結ファイルは触れないので、分母0の試合を 0.0 とみなす版を別名で持たせる。
    # これは**クロスチェック専用の規約**であり、主判定のプール比とは別物
    # （プール比では分母0の試合は寄与ゼロ＝希釈されない）。事前登録に明記してある。
    for name in G0_KEYS:
        v = g.get(name)
        g[f"{name}_g0"] = float(v) if isinstance(v, (int, float)) else 0.0
    return g


def cmd_prereg_g0(args) -> None:
    """eval_compare.py 用に、事前登録の expect を `_g0` 名へ写した版を書き出す。

    主判定（プール比）は本体の事前登録で行う。こちらは**クロスチェック専用**で、
    eval_compare.py の「先頭1試合でキー発見」制約を回避するためだけに存在する。
    """
    import yaml
    d = yaml.safe_load(Path(args.prereg).read_text()) or {}
    d["expect"] = {f"{k}_g0": v for k, v in (d.get("expect") or {}).items()}
    d["_note"] = ("eval_compare.py 用の自動生成物。expect を _g0 名（分母0の試合を0とみなす"
                  "版）へ写しただけで、主判定は元の事前登録のプール比で行う。")

    # 日付・日時は**文字列へ落とす**。yaml の `date: 2026-08-12` は safe_load で
    # datetime.date になり、eval_compare.py は prereg 辞書をそのまま ctx に入れて
    # json.dumps するため `Object of type date is not JSON serializable` で
    # **レポート生成の最後に落ちる**（md は書かれた後なので気づきにくい）。
    # 凍結ファイルは触れないので、こちら側で JSON 安全な形にして渡す。
    import datetime

    def _plain(x):
        if isinstance(x, (datetime.date, datetime.datetime)):
            return x.isoformat()
        if isinstance(x, dict):
            return {k: _plain(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_plain(v) for v in x]
        return x
    d = _plain(d)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(d, open(args.out, "w"), allow_unicode=True, sort_keys=False)
    print(f"クロスチェック用事前登録: {args.out}  expect={list(d['expect'])}")


def cmd_verify_path(args) -> None:
    """判定経路が LOCK 時点版から変わっていないことを機械的に示す。

    README §3「LOCK の作法」⑤（2026-08-12 修正版）が要求するのは
    **出力全体ではなく判定内容**のバイト一致である（出力に同定情報＝ハッシュや日時を
    載せた瞬間、出力全体の一致は原理的に成立しなくなる。初出の文言は誤りだった）。
    そこで LOCK 時点の器具が生成した `views` を凍結アンカーとして持ち、
    同一入力・同一シードで再計算した `views` と突き合わせる。

    アンカーは `results/human_lora/eval_pathcheck_anchor.json`。
    本測定の報告には、このコマンドの出力（比較バイト数つき）を貼ること。
    """
    import hashlib
    import re
    import subprocess
    import tempfile

    # --- D11: アンカー自体を**親の台帳**で外部固定する ---
    # 自己検証は「比較対象を自分で作り直せる」限り必ず穴を持つ。アンカーを作り直せば
    # 不一致は消せてしまう。そこで期待値を自分のスクリプト内の定数ではなく、
    # **H2 が書き込みを禁じられている docs/human_lora/decisions.md** から読む。
    # 期待値を書き換えるには、私が触れないファイルを書き換える必要がある。
    expect = args.expect_anchor_sha256
    ledger_src = "--expect-anchor-sha256"
    if not expect:
        led = Path(args.ledger)
        if not led.exists():
            raise SystemExit(f"台帳が見つからない: {led}（--expect-anchor-sha256 で明示指定も可）")
        m = re.search(r"eval_pathcheck_anchor\.json`?\s*の\s*sha256\s*=\s*\*{0,2}`([0-9a-f]{64})`",
                      led.read_text())
        if not m:
            raise SystemExit(f"台帳 {led} に D11 のアンカー sha256 が見つからない")
        expect = m.group(1)
        ledger_src = str(led)
    got_anchor = _sha256(args.anchor)
    if got_anchor != expect:
        print("=== 判定経路の不変性検査（LOCK の作法⑤ / D11）")
        print(f"  台帳({ledger_src})の期待値 : {expect}")
        print(f"  実際のアンカー sha256      : {got_anchor}")
        raise SystemExit("**アンカーが台帳の固定点と一致しない — 経路不変はもはや証明できない**")

    anchor = json.loads(Path(args.anchor).read_text())
    fx = anchor["fixture"]
    with tempfile.TemporaryDirectory() as td:
        out = str(Path(td) / "recheck")
        cmd = [sys.executable, str(Path(__file__).resolve()), "stats",
               "--result", fx["result"], "--label-a", fx["label_a"],
               "--label-b", fx["label_b"], "--prereg", fx["prereg"],
               "--iters", str(fx["iters"]), "--seed", str(fx["seed"]), "--out", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"再計算に失敗:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        got = json.loads(Path(out + ".json").read_text())["views"]
    blob = json.dumps(got, ensure_ascii=False, sort_keys=True)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    ok = (sha == anchor["views_sha256"])
    cur = _sha256(str(Path(__file__).resolve()))
    print("=== 判定経路の不変性検査（LOCK の作法⑤ / D11）")
    print(f"  台帳の固定点         : {expect}")
    print(f"    出典               : {ledger_src}")
    print(f"  アンカーファイル     : {got_anchor} → **台帳と一致**")
    print(f"  アンカー生成時の器具 : {anchor['generated_by_instrument_sha256']}")
    print(f"  現在の器具           : {cur}")
    print(f"  比較対象             : 判定内容 views（{len(blob)} バイト）")
    print(f"  アンカー views sha256: {anchor['views_sha256']}")
    print(f"  再計算   views sha256: {sha}")
    print("  結果: " + ("**判定経路は不変（バイト単位で一致）**" if ok
                       else "**不一致 — LOCK時点の検証結果を本測定に適用してはならない**"))
    if not ok:
        raise SystemExit(1)


def cmd_derive(args) -> None:
    d = json.loads(Path(args.inp).read_text())
    for g in d["games"]:
        derive_game(g)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(d, ensure_ascii=False))
    print(f"派生スカラーを付与: {len(d['games'])}試合 -> {args.out}")


# --------------------------------------------------------------- ペア構築

def load_pairs(paths: list[str], la: str, lb: str,
               exclude_opponents: tuple[str, ...] = ()) -> tuple[list[tuple], dict, dict]:
    """複数の結果jsonから (鍵 -> 試合) を腕別に集め、共通鍵だけを返す。"""
    A: dict[tuple, dict] = {}
    B: dict[tuple, dict] = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        for g in d["games"]:
            if g["opponent"] in exclude_opponents:
                continue
            k = (g["opponent"], int(g["seed"]), int(g["side"]))
            if g["arm"] == la:
                A[k] = derive_game(g)
            elif g["arm"] == lb:
                B[k] = derive_game(g)
    keys = sorted(set(A) & set(B))
    return keys, A, B


# --------------------------------------------------------------- プール比と誤差

def pooled(games: list[dict], num: str, den: str) -> tuple[float | None, int, int]:
    n = d = 0
    for g in games:
        vn, vd = g.get(num), g.get(den)
        if isinstance(vn, (int, float)) and isinstance(vd, (int, float)):
            n += vn
            d += vd
    return ((n / d) if d else None), n, d


def boot_ratio_diff(keys: list[tuple], A: dict, B: dict, num: str, den: str,
                    iters: int, seed: int) -> dict:
    """プール比の差 (A-B) を、**鍵（試合）の再標本化**でブートストラップする。

    同一の再標本鍵集合で両腕を計算するので、ペア設計（引き運の相殺）が壊れない。
    """
    ra, na, da = pooled([A[k] for k in keys], num, den)
    rb, nb, db = pooled([B[k] for k in keys], num, den)
    out = {"ratio_a": ra, "ratio_b": rb,
           "num_a": na, "den_a": da, "num_b": nb, "den_b": db,
           "diff": (ra - rb) if (ra is not None and rb is not None) else None,
           "n_games": len(keys),
           "games_with_denominator": sum(
               1 for k in keys if (A[k].get(den) or 0) or (B[k].get(den) or 0))}
    if ra is None or rb is None:
        out["ci95"] = [None, None]
        return out

    rng = random.Random(seed)
    an = [float(A[k].get(num) or 0) for k in keys]
    ad = [float(A[k].get(den) or 0) for k in keys]
    bn = [float(B[k].get(num) or 0) for k in keys]
    bd = [float(B[k].get(den) or 0) for k in keys]
    m = len(keys)
    diffs = []
    for _ in range(iters):
        sa = sb = sc = sd = 0.0
        for _ in range(m):
            i = rng.randrange(m)
            sa += an[i]; sb += ad[i]; sc += bn[i]; sd += bd[i]
        if sb > 0 and sd > 0:
            diffs.append(sa / sb - sc / sd)
    diffs.sort()
    if not diffs:
        out["ci95"] = [None, None]
        return out
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    # ブートストラップ両側p（差0がどちら側の裾にあるか）
    frac_le = sum(1 for d_ in diffs if d_ <= 0) / len(diffs)
    out.update({
        "ci95": [lo, hi],
        "se_boot": (sum((x - out["diff"]) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
        if len(diffs) > 1 else None,
        "p_boot": max(1.0 / len(diffs), 2 * min(frac_le, 1 - frac_le)),
        "boot_iters": len(diffs),
    })
    return out


def boot_mean_diff(keys: list[tuple], A: dict, B: dict, metric: str,
                   iters: int, seed: int) -> dict:
    """試合単位の平均の差（0/1指標や per-game 値の非退行ガード用）。"""
    va, vb, used = [], [], []
    for k in keys:
        x, y = A[k].get(metric), B[k].get(metric)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            va.append(float(x)); vb.append(float(y)); used.append(k)
    n = len(used)
    if n < 2:
        return {"metric": metric, "n": n, "diff": None, "ci95": [None, None],
                "excluded_pairs": len(keys) - n}
    diff = sum(a - b for a, b in zip(va, vb)) / n
    rng = random.Random(seed)
    ds = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            s += va[i] - vb[i]
        ds.append(s / n)
    ds.sort()
    return {"metric": metric, "n": n, "mean_a": sum(va) / n, "mean_b": sum(vb) / n,
            "diff": diff,
            "ci95": [ds[int(0.025 * len(ds))], ds[min(len(ds) - 1, int(0.975 * len(ds)))]],
            "ci90": [ds[int(0.05 * len(ds))], ds[min(len(ds) - 1, int(0.95 * len(ds)))]],
            "excluded_pairs": len(keys) - n}


def verdict_ratio(r: dict, want: str) -> str:
    lo, hi = r.get("ci95", [None, None])
    if lo is None:
        return "測定不能"
    if want == "up":
        return "一致" if lo > 0 else ("不一致(逆行)" if hi < 0 else "判定不能(CIが0を跨ぐ)")
    if want == "down":
        return "一致" if hi < 0 else ("不一致(逆行)" if lo > 0 else "判定不能(CIが0を跨ぐ)")
    return "一致" if lo < 0 < hi else "不一致(動いた)"


# --------------------------------------------------------------- stats

def _resolve_arms(result_paths: list[str], prereg: dict) -> dict:
    """測定した腕の**実体**を同定して記録する（ユーザー/親裁定 D10）。

    LOCKED の事前登録には `arm_a: "res:.../<H1の勝者>.pt@..."` のように
    プレースホルダが残る。**yaml を編集して実ファイル名を埋めてはならない**
    （埋めれば LOCK が壊れ sha256 の意味が消える）。プレースホルダは実行時に解決し、
    解決結果は yaml ではなく**報告側**に記録する。事前登録が定義するのは腕の
    「定義」であって、成果物の識別は報告の責務である。
    """
    import hashlib
    meta = json.loads(Path(result_paths[0]).read_text()).get("meta", {})
    out = {"arms_measured": meta.get("arms", {}), "battery_path": meta.get("battery_path"),
           "sdk": meta.get("sdk"), "measured_at": meta.get("date"), "artifacts": {}}
    for label, spec in (meta.get("arms") or {}).items():
        ent = {"spec": spec}
        ref = spec.partition(":")[2].partition("@")[0]
        f = Path(ref)
        if f.exists() and f.is_file():
            ent["path"] = str(f)
            ent["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            ent["bytes"] = f.stat().st_size
            side = f.with_suffix(".json")          # H1 納品の best.json（構成名・val/test）
            if side.exists():
                try:
                    ent["sidecar"] = json.loads(side.read_text())
                except Exception as e:
                    ent["sidecar_error"] = f"{type(e).__name__}: {e}"
        out["artifacts"][label] = ent
    pa = str(prereg.get("arm_a", ""))
    if "<" in pa and ">" in pa:
        out["placeholder_note"] = (
            f"事前登録の arm_a はプレースホルダのまま（{pa}）。D10 により yaml は編集せず、"
            "実体は本レポートの artifacts で同定する。")
    return out


def cmd_stats(args) -> None:
    prereg = {}
    if args.prereg:
        import yaml
        prereg = yaml.safe_load(Path(args.prereg).read_text()) or {}
    expect = prereg.get("expect") or {m: "up" for m in PRIMARY}
    nonreg = ((prereg.get("guard") or {}).get("nonregression") or NONREG_DEFAULT)
    tol = ((prereg.get("guard") or {}).get("nonregression_tolerance") or {})

    views = [("full", ())]
    if args.exclude_opponent:
        views.append((f"clean(-{','.join(args.exclude_opponent)})", tuple(args.exclude_opponent)))

    report: dict = {"prereg": args.prereg, "label_a": args.label_a, "label_b": args.label_b,
                    "prereg_sha256": _sha256(args.prereg) if args.prereg else None,
                    "instrument_sha256": {
                        "eval_human_lora.py": _sha256(str(Path(__file__).resolve())),
                        "metrics.py": _sha256(str(_ROOT / "src/ptcg_rl/eval/metrics.py"))},
                    "arm_resolution": _resolve_arms(args.result, prereg),
                    "views": {}}
    for vname, excl in views:
        keys, A, B = load_pairs(args.result, args.label_a, args.label_b, excl)
        if not keys:
            raise SystemExit(f"突き合わせ可能な試合が0件（view={vname}）")
        v: dict = {"n_pairs": len(keys), "excluded_opponents": list(excl),
                   "primary": {}, "secondary": {}, "nonregression": {}, "winrate": {}}

        for name, (num, den) in RATIOS.items():
            r = boot_ratio_diff(keys, A, B, num, den, args.iters, args.seed)
            r["metric"] = name
            r["numerator"], r["denominator"] = num, den
            if name in expect:
                r["expected"] = expect[name]
                r["verdict"] = verdict_ratio(r, expect[name])
                v["primary"][name] = r
            else:
                v["secondary"][name] = r

        for m, direction in nonreg.items():
            r = boot_mean_diff(keys, A, B, m, args.iters, args.seed)
            t = float(tol.get(m, 0.0))
            lo, hi = r.get("ci90", [None, None])       # 片側95% = 両側90%CIの端
            # 実行の証明: このガードが検定に**実際に載ったか**を明示する。
            # 載らなかったガードは「合格」ではなく **測定失敗** として扱う
            # （黙って実行されないガードは、無言の縮退と同型の失敗様式である）。
            r["executed"] = bool(r.get("n", 0) >= 2 and lo is not None)
            r["coverage"] = (r.get("n", 0) / len(keys)) if keys else 0.0
            r["g0_key_available"] = f"{m}_g0" in (A[keys[0]] if keys else {})
            if lo is None:
                r["verdict"] = "測定失敗(検定に載らなかった＝合格ではない)"
            elif direction == "not_up":
                r["verdict"] = "PASS" if hi <= t else f"FAIL(片側95%上限 {hi:+.4g} > 許容 {t:+.4g})"
            else:
                r["verdict"] = "PASS" if lo >= t else f"FAIL(片側95%下限 {lo:+.4g} < 許容 {t:+.4g})"
            r["direction"], r["tolerance"] = direction, t
            v["nonregression"][m] = r

        # 勝率（非劣性ガードのみ。主判定ではない）
        sys.path.insert(0, str(_HERE))
        from paired_eval import mcnemar
        mc = mcnemar([(A[k]["win"], B[k]["win"]) for k in keys])
        margin = float(prereg.get("margin_pt", 2.0)) / 100
        mc["guard_verdict"] = ("PASS(非劣性)" if mc["ci95_paired"][0] > -margin
                               else f"FAIL(勝率が{100*margin:.1f}pt以上落ちた可能性を否定できない)")
        v["winrate"] = mc

        # 相手別の主指標（平均が上がっても特定相手で崩れることがある: プロトコル§4）
        by_opp: dict[str, list] = defaultdict(list)
        for k in keys:
            by_opp[k[0]].append(k)
        v["per_opponent"] = {}
        primary_names = [m for m in expect if m in RATIOS] or PRIMARY
        v["primary_names"] = primary_names
        for opp, ks in sorted(by_opp.items()):
            row = {"n": len(ks),
                   "win_a": sum(A[k]["win"] for k in ks) / len(ks),
                   "win_b": sum(B[k]["win"] for k in ks) / len(ks)}
            for name in primary_names:
                num, den = RATIOS[name]
                ra, _, _ = pooled([A[k] for k in ks], num, den)
                rb, _, _ = pooled([B[k] for k in ks], num, den)
                _, na, da = pooled([A[k] for k in ks], num, den)
                _, nb, db = pooled([B[k] for k in ks], num, den)
                row[name] = {"a": ra, "b": rb,
                             "diff": (ra - rb) if (ra is not None and rb is not None) else None,
                             "num_a": na, "den_a": da, "num_b": nb, "den_b": db}
            v["per_opponent"][opp] = row
        report["views"][vname] = v

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    _write_stats_md(out.with_suffix(".md"), report, expect)
    print(f"保存: {out.with_suffix('.md')} / {out.with_suffix('.json')}")
    for vname, v in report["views"].items():
        print(f"--- view={vname} n={v['n_pairs']}")
        for name in v.get("primary_names", PRIMARY):
            r = v["primary"].get(name) or v["secondary"].get(name)
            if r and r.get("diff") is not None:
                lo, hi = r["ci95"]
                print(f"  {name:26s} B={r['ratio_b']:.4f} A={r['ratio_a']:.4f} "
                      f"差{r['diff']:+.4f} [{lo:+.4f},{hi:+.4f}] {r.get('verdict','')}")
        print(f"  勝率差 {100*v['winrate']['diff_A_minus_B']:+.2f}pt {v['winrate']['guard_verdict']}")


def _write_stats_md(path: Path, report: dict, expect: dict) -> None:
    L = [f"# 主指標の判定（プール比＋試合単位ブートストラップ）",
         "",
         f"- 腕A（変更後）: {report['label_a']} / 腕B（基準）: {report['label_b']}",
         f"- 事前登録: {report['prereg']}",
         "- 率は **Σ分子 / Σ分母**（試合ごとの率の平均ではない）。分母0の試合は寄与ゼロ。",
         "- 誤差は **試合単位**のブートストラップ（鍵を再標本化し、同じ鍵集合で両腕を計算）。",
         ""]
    ar = report.get("arm_resolution") or {}
    ins = report.get("instrument_sha256") or {}
    L += ["## 測定対象と器具の同定（D10 / LOCK の作法④⑤）", "",
          "| | |", "|---|---|",
          f"| 事前登録 sha256 | `{report.get('prereg_sha256')}` |",
          f"| `eval_human_lora.py` sha256 | `{ins.get('eval_human_lora.py')}` |",
          f"| `metrics.py` sha256 | `{ins.get('metrics.py')}` |",
          f"| バッテリー | `{ar.get('battery_path')}` |",
          f"| 測定日時 | {ar.get('measured_at')} |"]
    for label, ent in (ar.get("artifacts") or {}).items():
        L.append(f"| 腕 `{label}` | `{ent.get('spec')}`"
                 + (f" / 重み sha256 `{ent.get('sha256')}`" if ent.get("sha256") else "") + " |")
    if ar.get("placeholder_note"):
        L += ["", f"> {ar['placeholder_note']}"]
    for label, ent in (ar.get("artifacts") or {}).items():
        if ent.get("sidecar"):
            L += ["", f"腕 `{label}` の納品メタ（sidecar）:", "",
                  "```json", json.dumps(ent["sidecar"], ensure_ascii=False, indent=1), "```"]
    L.append("")
    for vname, v in report["views"].items():
        L += [f"## view = {vname}（{v['n_pairs']}ペア）", ""]
        L += ["| 判定 | 指標 | 宣言 | B | A | 差(A-B) | 95%CI | p(boot) | 分母をもつ試合 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, r in list(v["primary"].items()):
            lo, hi = r["ci95"]
            L.append(f"| {r.get('verdict','')} | {name} | {r.get('expected','')} | "
                     f"{_f(r['ratio_b'])} | {_f(r['ratio_a'])} | {_f(r['diff'],'+')} | "
                     f"[{_f(lo,'+')}, {_f(hi,'+')}] | {_f(r.get('p_boot'))} | "
                     f"{r['games_with_denominator']}/{r['n_games']} |")
        L += ["", "### 副指標（報告のみ・判定に使わない）", "",
              "| 指標 | B | A | 差 | 95%CI | 分母をもつ試合 |", "|---|---|---|---|---|---|"]
        for name, r in v["secondary"].items():
            lo, hi = r["ci95"]
            L.append(f"| {name} | {_f(r['ratio_b'])} | {_f(r['ratio_a'])} | {_f(r['diff'],'+')} | "
                     f"[{_f(lo,'+')}, {_f(hi,'+')}] | {r['games_with_denominator']}/{r['n_games']} |")
        L += ["", "### 非退行ガード（片側95%）", "",
              "| 判定 | 指標 | 向き | B | A | 差 | 片側95% | 許容 | 除外ペア |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, r in v["nonregression"].items():
            ci90 = r.get("ci90") or [None, None]
            edge = ci90[1] if r["direction"] == "not_up" else ci90[0]
            L.append(f"| {r['verdict']} | {name} | {r['direction']} | {_f(r.get('mean_b'))} | "
                     f"{_f(r.get('mean_a'))} | {_f(r.get('diff'),'+')} | {_f(edge,'+')} | "
                     f"{_f(r.get('tolerance'),'+')} | {r.get('excluded_pairs')} |")
        # --- ガード実行の証明（親裁定 REV:4 条件B）---
        n_exec = sum(1 for r in v["nonregression"].values() if r.get("executed"))
        L += ["", "#### ガード実行の証明", "",
              f"宣言したガード {len(v['nonregression'])} 本のうち "
              f"**実際に検定に載ったもの {n_exec} 本**。"
              "載らなかったガードは合格ではなく**測定失敗**として扱う。", "",
              "| 実行 | ガード指標 | 検定に載ったペア | 被覆率 | B の値 | A の値 | _g0版 |",
              "|---|---|---|---|---|---|---|"]
        for name, r in v["nonregression"].items():
            L.append(f"| {'YES' if r.get('executed') else '**NO(測定失敗)**'} | {name} | "
                     f"{r.get('n', 0)}/{v['n_pairs']} | {100*r.get('coverage', 0):.1f}% | "
                     f"{_f(r.get('mean_b'))} | {_f(r.get('mean_a'))} | "
                     f"{'有' if r.get('g0_key_available') else '無'} |")
        w = v["winrate"]
        L += ["", "### 勝率（非劣性ガード・主判定ではない）", "",
              f"- A {100*w['winrate_A']:.2f}% / B {100*w['winrate_B']:.2f}% → "
              f"差 {100*w['diff_A_minus_B']:+.2f}pt "
              f"[{100*w['ci95_paired'][0]:+.2f}, {100*w['ci95_paired'][1]:+.2f}]pt "
              f"(McNemar p={w['p_value']:.4g})",
              f"- **{w['guard_verdict']}**", "",
              "### 相手別（主指標のプール比）", "",
              "| 相手 | n | B勝率 | A勝率 | " + " | ".join(v.get("primary_names", PRIMARY)) + " |",
              "|---|---|---|---|" + "---|" * len(v.get("primary_names", PRIMARY))]
        for opp, row in v["per_opponent"].items():
            cells = " | ".join(f"{_f(row[m]['b'])}→{_f(row[m]['a'])}"
                               for m in v.get("primary_names", PRIMARY))
            L.append(f"| {opp} | {row['n']} | {100*row['win_b']:.1f}% | {100*row['win_a']:.1f}% | {cells} |")
        L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def _sha256(path: str) -> str | None:
    import hashlib
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _f(x, sign: str = "") -> str:
    if x is None:
        return "—"
    return f"{x:{sign}.4f}" if isinstance(x, float) else str(x)


# --------------------------------------------------------------- MDE

def cmd_mde(args) -> None:
    """教師腕の実測から「8,100ペアで検出できる最小効果量」を出す。

    ペア設計の差の分散は Var(A) + Var(B) - 2ρ·SD(A)·SD(B) であり、
    学習腕が無い時点では ρ（両腕の相関）が分からない。そこで両腕の分布が
    同じと仮定して SE_diff = SE_1arm * sqrt(2(1-ρ)) とし、ρ を振って表にする。
    ρ=0（相関なし・最悪）と ρ=0.5 / 0.8（ペア設計が効いている場合）を併記する。
    SE_1arm はプール比のブートストラップ（試合単位）で実測する。
    """
    # 単腕センサスなので load_pairs（2腕の突き合わせ）は使わない。
    games = []
    for p in args.result:
        d = json.loads(Path(p).read_text())
        games += [derive_game(g) for g in d["games"] if g["arm"] == args.label]
    n_obs = len(games)
    if n_obs < 2:
        raise SystemExit(f"腕 {args.label!r} の試合が {n_obs} 件しかない")
    rng = random.Random(args.seed)
    rows = []
    for name, (num, den) in RATIOS.items():
        r, tn, td = pooled(games, num, den)
        if r is None:
            rows.append({"metric": name, "base": None})
            continue
        ns = [float(g.get(num) or 0) for g in games]
        ds = [float(g.get(den) or 0) for g in games]
        vals = []
        for _ in range(args.iters):
            sn = sd = 0.0
            for _ in range(n_obs):
                i = rng.randrange(n_obs)
                sn += ns[i]; sd += ds[i]
            if sd > 0:
                vals.append(sn / sd)
        mu = sum(vals) / len(vals)
        se_obs = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        se_n = se_obs * math.sqrt(n_obs / args.n)      # 目標nへスケール
        row = {"metric": name, "base": r, "numerator_total": tn, "denominator_total": td,
               "n_census": n_obs, "se_1arm_at_n": se_n,
               "games_with_denominator": sum(1 for g in games if (g.get(den) or 0) > 0)}
        for rho in (0.0, 0.5, 0.8):
            se_d = se_n * math.sqrt(2 * (1 - rho))
            row[f"mde_ci95_rho{rho}"] = 1.96 * se_d          # 95%CI半幅
            row[f"mde_power80_rho{rho}"] = 2.80 * se_d       # 検出力80%
            row[f"mde_power80_rel_rho{rho}"] = (2.80 * se_d / r) if r else None
        rows.append(row)
    out = {"result": args.result, "label": args.label, "n_target": args.n, "rows": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"=== MDE（{args.label} 腕・census {n_obs}試合 → n={args.n} 換算）")
    print(f"{'指標':28s} {'基準値':>9s} {'MDE(80%,ρ=0)':>13s} {'MDE(80%,ρ=.5)':>14s} "
          f"{'MDE(80%,ρ=.8)':>14s} {'相対(ρ=.5)':>11s}")
    for r in rows:
        if r.get("base") is None:
            print(f"{r['metric']:28s} {'—':>9s}")
            continue
        print(f"{r['metric']:28s} {r['base']:9.4f} {r['mde_power80_rho0.0']:13.4f} "
              f"{r['mde_power80_rho0.5']:14.4f} {r['mde_power80_rho0.8']:14.4f} "
              f"{100*r['mde_power80_rel_rho0.5']:10.1f}%")
    return out


# --------------------------------------------------------------- verify-additive

def _file_additive_audit(base_path: str, cur_path: str) -> dict:
    """baseline の全行が現行ファイルに順序どおり残っているかを行単位で監査する。

    `grep -c '^-[^-]'` のような**パターンでの計数は空行を数え落とす**
    （追加された空行は `+` の1文字だけなので `[^+]` に一致しない）。
    2026-08-12 に親から指摘を受けた実例: prereg への追加を「2行」と報告したが
    実際は区切りの空行を含めて3行だった。復元しようとした側が一致せず、
    手続きそのものを疑うところから始めることになる。
    ここでは difflib の opcode を使い、**空行も1行として厳密に**数える。
    """
    import difflib
    old = Path(base_path).read_text().splitlines(keepends=True)
    new = Path(cur_path).read_text().splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    removed, inserted, blank_ins = [], 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("delete", "replace"):
            removed += old[i1:i2]
        if tag in ("insert", "replace"):
            inserted += j2 - j1
            blank_ins += sum(1 for l in new[j1:j2] if not l.strip())
    return {"baseline_lines": len(old), "current_lines": len(new),
            "removed_or_replaced_lines": len(removed),
            "inserted_lines": inserted, "inserted_blank_lines": blank_ins,
            "additive_only": not removed,
            "removed_sample": [l.rstrip("\n") for l in removed[:5]]}


def cmd_verify_additive(args) -> None:
    """`metrics.py` の追加が既存キーを1ビットも動かしていないことを実測で示す。

    同一の試合ストリームに **旧実装と新実装の Recorder を同時に**食わせる。
    同じ obs・同じ決定を見せるので、既存キーの値が違えば追加が既存の計算を汚している。
    別々に試合を回して比較するより強い検査である（エンジンの非決定性が混入しない）。
    """
    import importlib.util
    import os
    os.environ["PTCG_SDK_DIR"] = str(_ROOT / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)

    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.metrics import GameMetrics as NewMetrics
    from ptcg_rl.eval.metrics import load_plugin
    from ptcg_rl.eval.opponent_pool import load_any_opponent

    # 旧実装は `ptcg_rl.eval` パッケージ配下として読む（相対 import を生かすため。
    # パッケージ外で読むと `from ..envs import sdk_adapter` が失敗して card_table が
    # 空になり、supporter 系の既存キーが別物になってしまう）。
    spec = importlib.util.spec_from_file_location(
        "ptcg_rl.eval._metrics_base", args.base_metrics)
    base_mod = importlib.util.module_from_spec(spec)
    sys.modules["ptcg_rl.eval._metrics_base"] = base_mod
    spec.loader.exec_module(base_mod)
    OldMetrics = base_mod.GameMetrics

    sys.path.insert(0, str(_HERE))
    from paired_eval import _make_arm, _seed_agent_rng, build_battery

    deck = [int(x) for x in Path(args.deck_csv).read_text().split() if x.strip()][:60]
    policy = _make_arm(args.arm, deck)
    opponents = [s.strip() for s in args.opponents.split(",") if s.strip()]
    entries = build_battery(opponents, max(1, args.games // len(opponents)), args.base_seed)
    deck_dir = str(Path(args.deck_csv).parent)

    mismatches: list[dict] = []
    checked_keys: set[str] = set()
    new_keys: set[str] = set()
    n_games = 0
    for e in entries[:args.games]:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        if hasattr(policy, "reset"):
            policy.reset()
        opp_deck, opp_policy = load_any_opponent(
            opp, pool_path=str(_ROOT / "configs/opponent_pool.yaml"))
        if hasattr(opp_policy, "reset"):
            opp_policy.reset()
        _seed_agent_rng(seed)
        game_mod.NEXT_SEED = seed
        game = PTCGGame(deck if side == 0 else opp_deck, opp_deck if side == 0 else deck)
        obs = game.reset()
        game_mod.NEXT_SEED = None
        # プラグインは両者に**別インスタンス**を渡す（状態を共有させない）
        plug_new, _ = load_plugin(deck_dir, {"learner": side, "deck": deck})
        plug_old, _ = load_plugin(deck_dir, {"learner": side, "deck": deck})
        rec_new = NewMetrics(learner_side=side, plugin=plug_new)
        rec_old = OldMetrics(learner_side=side, plugin=plug_old)
        rec_new.ingest(obs); rec_old.ingest(obs)
        steps = 0
        while not game.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = game.step([]); steps += 1
                rec_new.ingest(obs); rec_old.ingest(obs)
                continue
            if game.acting_player == side:
                act = policy(obs)
                rec_new.observe_decision(obs, act)
                rec_old.observe_decision(obs, act)
            else:
                act = opp_policy(obs)
            obs = game.step(act)
            rec_new.ingest(obs); rec_old.ingest(obs)
            steps += 1
        winner = game.winner()
        turns = int(game.current["turn"]) if game.current else 0
        game.finish()
        mn = rec_new.finalize(winner=winner, turns=turns, steps=steps)
        mo = rec_old.finalize(winner=winner, turns=turns, steps=steps)
        n_games += 1
        new_keys |= (set(mn) - set(mo))
        for k, vo in mo.items():
            checked_keys.add(k)
            vn = mn.get(k, "<欠落>")
            if repr(vn) != repr(vo):     # 型まで含めて厳密比較
                mismatches.append({"game": [opp, seed, side], "key": k,
                                   "old": repr(vo), "new": repr(vn)})
        for k in set(mo) - set(mn):
            mismatches.append({"game": [opp, seed, side], "key": k,
                               "old": repr(mo[k]), "new": "<欠落>"})

    file_audit = _file_additive_audit(args.base_metrics, str(_ROOT / "src/ptcg_rl/eval/metrics.py"))
    out = {"kind": "additive_only_check", "n_games": n_games,
           "file_audit": file_audit,
           "arm": args.arm, "opponents": opponents, "base_metrics": args.base_metrics,
           "existing_keys_checked": sorted(checked_keys),
           "n_existing_keys": len(checked_keys),
           "added_keys": sorted(new_keys), "n_added_keys": len(new_keys),
           "mismatches": mismatches, "identical": not mismatches}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    fa = file_audit
    print(f"=== 行単位の追加のみ監査（空行も数える）: baseline {fa['baseline_lines']}行 → "
          f"現行 {fa['current_lines']}行 / 削除または置換 {fa['removed_or_replaced_lines']}行 / "
          f"挿入 {fa['inserted_lines']}行（うち空行 {fa['inserted_blank_lines']}）"
          f" → 追加のみ: {'YES' if fa['additive_only'] else 'NO ' + str(fa['removed_sample'])}")
    print(f"=== 追加のみ検査: {n_games}試合 / 既存キー {len(checked_keys)}本 / "
          f"追加キー {len(new_keys)}本")
    print(f"追加キー: {sorted(new_keys)}")
    print("結果: " + ("**既存キーは全試合でビット同一**" if not mismatches
                     else f"不一致 {len(mismatches)}件 → {mismatches[:5]}"))
    return out


# --------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("derive", help="派生スカラーを試合レコードに足す")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_derive)

    p = sub.add_parser("verify-path", help="判定経路が LOCK 時点版から不変であることの証明")
    p.add_argument("--anchor", default="results/human_lora/eval_pathcheck_anchor.json")
    p.add_argument("--ledger", default="docs/human_lora/decisions.md",
                   help="アンカーの期待sha256を読む親の台帳（H2は書き込み禁止のファイル）")
    p.add_argument("--expect-anchor-sha256", default=None,
                   help="台帳を使わず期待値を明示する場合")
    p.set_defaults(func=cmd_verify_path)

    p = sub.add_parser("prereg-g0", help="eval_compare 用に expect を _g0 名へ写した事前登録を出す")
    p.add_argument("--prereg", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prereg_g0)

    p = sub.add_parser("stats", help="主指標をプール比＋試合単位ブートストラップで判定")
    p.add_argument("--result", nargs="+", required=True, help="paired_eval の出力json（複数可）")
    p.add_argument("--label-a", required=True)
    p.add_argument("--label-b", required=True)
    p.add_argument("--prereg", default=None)
    p.add_argument("--exclude-opponent", nargs="*", default=["bc_mega_kangaskhan"],
                   help="部分集計（裁定D3）。既定で bc_mega_kangaskhan を除いた版も出す")
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("mde", help="8,100ペアで検出できる最小効果量")
    p.add_argument("--result", nargs="+", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--n", type=int, default=8100)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_mde)

    p = sub.add_parser("verify-additive", help="metrics.py の追加が既存キーを動かさないことの証明")
    p.add_argument("--base-metrics", required=True, help="変更前の metrics.py のパス")
    p.add_argument("--arm", default="rb:decks/HydrapplePathA/rulebase")
    p.add_argument("--deck-csv", default="decks/HydrapplePathA/deck.csv")
    p.add_argument("--opponents", default="mega_lucario,ionos,dragapult,bc_mega_kangaskhan")
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--base-seed", type=int, default=20260807)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_verify_additive)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
