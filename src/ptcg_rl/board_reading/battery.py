"""バッテリーの組み立て: 分割 → キャッシュ → プローブ → 診断 → レポート。

分割は**試合単位**（md5(game_key) による決定的ハッシュ分割 70/15/15）。
決定単位で分割すると同一試合が train と test に跨がってリークするため、
これを破る実装はテスト（tests/test_board_reading.py）で落とす。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .encode import FrozenEncoder, agreement
from .labels import compute_labels
from .rollout import LEGACY9

LABELS = ("l1_opp_deck", "l2_boss_in_opp_hand", "l3_active_koed", "l4_win")
N_CLASSES = {"l1_opp_deck": len(LEGACY9), "l2_boss_in_opp_hand": 2,
             "l3_active_koed": 2, "l4_win": 2}


def split_of(game_key: str) -> str:
    h = int(hashlib.md5(game_key.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def game_files(data_dir: str) -> list[Path]:
    return sorted((Path(data_dir) / "games").glob("*.pkl.gz"))


def load_game(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------- キャッシュ

def build_cache(data_dir: str, encoder: FrozenEncoder, ablate_history: bool,
                cache_name: str, log=print) -> Path:
    """全試合の (h, global, value, ラベル, メタ) を1つの npz に固める。"""
    files = game_files(data_dir)
    if not files:
        raise FileNotFoundError(f"{data_dir}/games に試合がありません（先に rollout）")
    cache_dir = Path(data_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{cache_name}.npz"
    if out.exists():
        log(f"[cache] 既存を使用: {out}")
        return out

    hs, gl, vals, meta_rows = [], [], [], []
    agg = {"l2_missing": 0, "l2_sync_checks": 0, "l2_sync_mismatches": 0,
           "l3_missing": 0, "n_decisions": 0, "n_games": 0, "n_draws": 0}
    t0 = time.time()
    for i, f in enumerate(files):
        rec = load_game(f)
        labels, stats = compute_labels(rec)
        samples = encoder.build_samples(rec, ablate_history=ablate_history)
        h, v = encoder.h_and_value(samples)
        hs.append(h)
        vals.append(v)
        gl.append(np.stack([s["global_feats"] for s in samples]))
        gk = rec["meta"]["game_key"]
        sp = split_of(gk)
        for lab in labels:
            meta_rows.append((gk, sp, lab["turn"], lab["context"],
                              _i(lab["l1_opp_deck"]), _i(lab["l2_boss_in_opp_hand"]),
                              _i(lab["l3_active_koed"]), _i(lab["l4_win"])))
        for k in ("l2_missing", "l2_sync_checks", "l2_sync_mismatches",
                  "l3_missing", "n_decisions"):
            agg[k] += stats[k]
        agg["n_games"] += 1
        agg["n_draws"] += stats["l4_is_draw"]
        if (i + 1) % 100 == 0:
            log(f"[cache] {i+1}/{len(files)}  {time.time()-t0:.0f}s")

    meta = np.array(meta_rows, dtype=object)
    np.savez_compressed(
        out,
        h=np.concatenate(hs, 0).astype(np.float32),
        glob=np.concatenate(gl, 0).astype(np.float32),
        value=np.concatenate(vals, 0).astype(np.float32),
        game_key=meta[:, 0].astype(str),
        split=meta[:, 1].astype(str),
        turn=meta[:, 2].astype(np.int64),
        context=meta[:, 3].astype(np.int64),
        l1_opp_deck=meta[:, 4].astype(np.int64),
        l2_boss_in_opp_hand=meta[:, 5].astype(np.int64),
        l3_active_koed=meta[:, 6].astype(np.int64),
        l4_win=meta[:, 7].astype(np.int64),
    )
    (cache_dir / f"{cache_name}_stats.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))
    log(f"[cache] 保存: {out}  ({agg['n_decisions']}決定 / {agg['n_games']}試合 / "
        f"{time.time()-t0:.0f}s)")
    return out


def _i(x) -> int:
    return -1 if x is None else int(x)


# ---------------------------------------------------------------- プローブ一式

def run_probes_on_cache(cache_path: str, device: str = "cpu", seed: int = 0,
                        noise_sigma: float = 0.0, log=print) -> dict:
    """キャッシュに対して L1〜L4 × (h / shuffled-h / raw-global) を一括実行。"""
    from .probes import run_probe

    z = np.load(cache_path, allow_pickle=False)
    h = z["h"]
    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed + 12345)
        h = h + rng.normal(0.0, noise_sigma * h.std(0, keepdims=True), h.shape)
        h = h.astype(np.float32)
    out: dict = {"cache": str(cache_path), "noise_sigma": noise_sigma, "labels": {}}
    for name in LABELS:
        y_all = z[name]
        valid = y_all >= 0
        res_label: dict = {"n_valid": int(valid.sum()),
                           "n_dropped": int((~valid).sum())}
        arrays = {}
        for sp in ("train", "val", "test"):
            m = valid & (z["split"] == sp)
            arrays[sp] = m
        if any(arrays[sp].sum() < 50 for sp in arrays):
            res_label["skipped"] = "分割内の有効サンプルが少なすぎる"
            out["labels"][name] = res_label
            continue
        xs = {sp: {"h": h[m], "glob": z["glob"][m]} for sp, m in arrays.items()}
        ys = {sp: y_all[m] for sp, m in arrays.items()}
        gs = {sp: z["game_key"][m] for sp, m in arrays.items()}
        ts = {sp: z["turn"][m] for sp, m in arrays.items()}
        nc = N_CLASSES[name]
        curve = name in ("l4_win", "l1_opp_deck")
        for variant, key, shuf in (("h", "h", False),
                                   ("h_shuffled", "h", True),
                                   ("raw_global", "glob", False)):
            t0 = time.time()
            res_label[variant] = run_probe(
                {sp: xs[sp][key] for sp in xs}, ys, gs, ts, nc,
                seed=seed, device=device,
                with_turn_curve=(curve and variant == "h"),
                shuffle_control=shuf)
            log(f"[probe] {name}/{variant}: retained="
                f"{res_label[variant]['retained_bits']}bit "
                f"auc={res_label[variant]['auc']} ({time.time()-t0:.0f}s)")
        out["labels"][name] = res_label
    return out


def run_monotonicity_entry(recs: list[dict], encoder: FrozenEncoder, **kw) -> dict:
    from .monotonicity import run_monotonicity
    return run_monotonicity(recs, encoder, **kw)


def paired_cache_delta(cache_a: str, cache_b: str, label: str,
                       device: str = "cpu", seed: int = 0) -> dict:
    """同一データセットの2キャッシュ（例: 新h と reservoir）のペア差 Δbits CI（REV6）。

    行の同一性（同じ試合・同じ決定・同じ順序）を assert で保証してから、
    それぞれ独立にプローブを学習し、同一 test 行の確率でペア差を取る。
    """
    from .probes import (fit_logistic, paired_delta_bits_ci, predict_proba)
    za = np.load(cache_a, allow_pickle=False)
    zb = np.load(cache_b, allow_pickle=False)
    if not (za["game_key"] == zb["game_key"]).all():
        raise ValueError("キャッシュの行が一致しない（別データセット同士のペア差は無効）")
    y_all = za[label]
    if not (y_all == zb[label]).all():
        raise ValueError("ラベル列が一致しない")
    valid = y_all >= 0
    masks = {sp: valid & (za["split"] == sp) for sp in ("train", "val", "test")}
    nc = N_CLASSES[label]
    probas = []
    for z in (za, zb):
        model = fit_logistic(z["h"][masks["train"]], y_all[masks["train"]],
                             z["h"][masks["val"]], y_all[masks["val"]],
                             nc, seed=seed, device=device)
        probas.append(predict_proba(model, z["h"][masks["test"]]))
    out = paired_delta_bits_ci(probas[0], probas[1], y_all[masks["test"]],
                               za["game_key"][masks["test"]], seed=seed)
    out["cache_a"] = str(cache_a)
    out["cache_b"] = str(cache_b)
    out["label"] = label
    return out


def strip_private(obj):
    """"_" 始まりのキー（numpy配列など）を再帰的に除去して JSON 保存可能にする。"""
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def fit_l4_probe_np(cache_path: str, device: str = "cpu", seed: int = 0) -> dict:
    """T3 の2系統目: 凍結 h 上で L4（勝敗）を学習した線形プローブを numpy 係数で返す。

    2値ロジスティックの score = logit(win) − logit(loss) は単調変換なので、
    編集に対する応答の**符号**判定にはこのスカラで十分。
    """
    from .probes import fit_logistic
    z = np.load(cache_path, allow_pickle=False)
    y_all = z["l4_win"]
    valid = y_all >= 0
    m_tr = valid & (z["split"] == "train")
    m_va = valid & (z["split"] == "val")
    model = fit_logistic(z["h"][m_tr], y_all[m_tr], z["h"][m_va], y_all[m_va],
                         n_classes=2, seed=seed, device=device)
    w = model["lin"].weight.detach().cpu().numpy()
    b = model["lin"].bias.detach().cpu().numpy()
    return {"mu": model["mu"], "sd": model["sd"],
            "w": (w[1] - w[0]).astype(np.float64),
            "b": float(b[1] - b[0]),
            "l2": model["l2"], "n_train": int(m_tr.sum())}


# ---------------------------------------------------------------- T4 一致率

def run_agreement(data_dir: str, encoder: FrozenEncoder, n_target: int = 450,
                  seed: int = 0, log=print) -> dict:
    """test 分割の決定から n_target 件で、履歴あり/なしの決定と教師選択の一致率。"""
    rng = np.random.default_rng(seed)
    files = [f for f in game_files(data_dir) if split_of(f.name[:-len(".pkl.gz")]) == "test"]
    rng.shuffle(files)
    rows = {"full": {"strict": [], "equiv": []},
            "ablated": {"strict": [], "equiv": []}}
    flip = 0
    n = 0
    for f in files:
        if n >= n_target:
            break
        rec = load_game(f)
        chosen = [d["chosen"] for d in rec["decisions"]]
        s_full = encoder.build_samples(rec, ablate_history=False)
        s_abl = encoder.build_samples(rec, ablate_history=True)
        take = min(len(chosen), n_target - n)
        p_full = encoder.decide(s_full[:take])
        p_abl = encoder.decide(s_abl[:take])
        st, eq = agreement(p_full, chosen[:take], s_full[:take])
        rows["full"]["strict"] += st
        rows["full"]["equiv"] += eq
        st2, eq2 = agreement(p_abl, chosen[:take], s_abl[:take])
        rows["ablated"]["strict"] += st2
        rows["ablated"]["equiv"] += eq2
        flip += sum(int(sorted(a) != sorted(b)) for a, b in zip(p_full, p_abl))
        n += take
    out = {"n": n, "n_decision_flips_full_vs_ablated": flip,
           "flip_rate": round(flip / n, 4) if n else None}
    for k, v in rows.items():
        out[k] = {m: round(float(np.mean(v[m])), 4) if v[m] else None
                  for m in ("strict", "equiv")}
    log(f"[agree] n={n} strict full={out['full']['strict']} "
        f"ablated={out['ablated']['strict']} flips={flip}")
    return out


# ---------------------------------------------------------------- レポート

def write_markdown(result: dict, out_md: str) -> None:
    lines = ["# 盤面読みバッテリー結果", "",
             f"生成: {time.strftime('%Y-%m-%d %H:%M')}", "",
             "> **L2（ボス在否）の解釈上の注意**（orders/C1.md REV2 指示）: L2 の真値は"
             "両視点リプレイログ（全知）から復元しており、相手の初手ドローなど**どんな"
             "観測からも原理的に読めない情報を含む**。したがって L2 の保持ビットは"
             "絶対値で解釈してはならず、**相対比較（現行表現 vs 事前学習表現 vs "
             "シャッフル対照）でのみ**意味を持つ。", "",
             "> **保持ビットの読み方の正式化**（orders/C1.md REV4 指示）: 線形プローブの"
             "保持ビットは「h に情報が**存在**するか」を測り「モデルがそれを**使う**か」は"
             "測らない。乱数初期化モデルの h（**reservoir 参照線**、表の h_reservoir 行）は"
             "入力を圧縮せず保持するため大標本の線形プローブで復号でき、≈0 にはならない。"
             "読み方: **学習済み h ＜ reservoir 線 ＝ 訓練がその情報を破棄した証拠**"
             "（本測定では L1/L2。F3 の直接測定）。**学習済み h ＞ reservoir 線 ＝ 訓練が"
             "その情報を入力から合成した証拠**（本測定では L4。勝敗は保持でなく計算を要する）。"
             "バッテリー自己検定の健全性はシャッフル対照 ≈0 とノイズ注入の単調劣化で担保する。", ""]
    for section, body in result.items():
        if section == "probes" and isinstance(body, dict):
            lines.append("## プローブ（保持ビット / AUC / ECE）")
            lines.append("")
            lines.append("| ラベル | 変種 | n_test | 事前CE | プローブCE | 保持bit [95%CI] | AUC | ECE |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for lab, res in body.get("labels", {}).items():
                for variant in ("h", "h_shuffled", "raw_global", "h_reservoir"):
                    r = res.get(variant)
                    if not r:
                        continue
                    ci = r.get("retained_bits_ci95")
                    ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "—"
                    lines.append(
                        f"| {lab} | {variant} | {r['n_test']} | "
                        f"{r['prior_ce_bits']:.3f} | {r['probe_ce_bits']:.3f} | "
                        f"**{r['retained_bits']:.3f}** {ci_s} | "
                        f"{r.get('auc')} | {r.get('ece')} |")
            lines.append("")
        else:
            lines.append(f"## {section}")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(body, ensure_ascii=False, indent=1, default=str))
            lines.append("```")
            lines.append("")
    Path(out_md).write_text("\n".join(lines))


# ---------------------------------------------------------------- L2 対応表（レビュー用）

def l2_trace(rec: dict, max_rows: int = 200) -> str:
    """1試合ぶんの「イベント → 復元手札 → ラベル」対応表（関門レビュー提出物）。"""
    from .labels import (BOSS_ID, OppHandState, _ev)
    side = rec["meta"]["side"]
    opp = 1 - side
    st = OppHandState()
    syncs = sorted(rec["opp_sync"], key=lambda s: s["pos"])
    decs = sorted(range(len(rec["decisions"])),
                  key=lambda i: rec["decisions"][i]["pos"])
    lines = [f"# L2 復元トレース: {rec['meta']['game_key']} "
             f"(side={side}, winner={rec['meta']['winner']})",
             "", "pos | 種別 | 内容 | 復元手札(known cardIds)+不明枚数 | ボスラベル",
             "---|---|---|---|---"]
    si = di = 0
    tl = rec["timeline"]
    for p in range(len(tl) + 1):
        while si < len(syncs) and syncs[si]["pos"] == p:
            ids = sorted(c for _s, c in syncs[si]["hand"])
            lines.append(f"{p} | SYNC | 相手視点手札 {ids} | | ")
            st.sync(syncs[si]["hand"])
            si += 1
        while di < len(decs) and rec["decisions"][decs[di]]["pos"] == p:
            d = rec["decisions"][decs[di]]
            lab = st.boss_label()
            ids = sorted(st.known.values())
            lines.append(f"{p} | 決定 t{d['turn']} ctx{d['context']} | "
                         f"boss∈known={sum(1 for c in ids if c == BOSS_ID)} | "
                         f"{ids}+{st.tokens}枚不明{'(dirty)' if st.dirty else ''} | "
                         f"**{lab}**")
            di += 1
        if p < len(tl):
            ev = _ev(tl[p], prefer=opp)
            if ev is not None and ev.get("playerIndex") == opp and \
                    int(ev.get("type", -1)) in (4, 5, 6, 7, 10, 11, 12):
                st.apply(ev, opp)
                lines.append(f"{p} | ev{ev.get('type')} | "
                             f"{json.dumps(ev, ensure_ascii=False)} | "
                             f"{sorted(st.known.values())}+{st.tokens} | ")
            else:
                st.apply(ev, opp)
        if len(lines) > max_rows:
            lines.append(f"…（{max_rows}行で打ち切り）")
            break
    return "\n".join(lines)
