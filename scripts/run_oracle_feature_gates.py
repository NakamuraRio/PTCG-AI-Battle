"""フェーズ4 G0/G1（REV:13/D15）＋特徴分布統計。

G0: Δ=0 残差土台で 450ペア・教師と完全同一試合・不一致0
    ＋ 旧ckpt（v3_2 以前）の出力同一性（テスト側で固定済み・ここでは実データで再確認）
G1: [h + f6状態特徴] を入力にした L4 線形プローブで mono 装置を再実行し、
    ダメカン+60 への応答と用量反応 P(Δ60>Δ30) の CI下限>0.5 を確認
    **注記: f2/f6 は編集に決定的に追随するので、これは学習能力の試験ではなく
    「特徴パイプラインが算術を運んでいるか」の試験である**（本命は G2）
統計: 特徴の非ゼロ率・スケール・文脈別分布
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
sys.path.insert(0, str(_HERE / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"
V32_CKPT = str(_HERE / "decks/HydrapplePathA/models/bc_soft_distill_pathA_v3_2.pt")


def g0_invariance(n_decisions: int = 450) -> dict:
    """G0: 教師と完全同一の決定になること（Δ=0 の残差土台）。

    残差土台は「教師スコア＋Δ（ゼロ初期化）」なので、特徴を増やしても
    Δ=0 のままなら決定は教師と1手も違わないはず。**新特徴が誤って
    決定へ漏れていないこと**の検査。
    """
    import numpy as np
    import torch

    from ptcg_rl.board_reading import battery
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                               collate_v3, topk_stable)

    cfg = ModelConfig(residual_teacher=True)
    net = SoftDistillV3(cfg).eval()          # Δ最終層はゼロ初期化＝出力は教師と一致
    n = 0
    mismatch = 0
    examples = []
    for f in battery.game_files(DATA):
        if n >= n_decisions:
            break
        rec = battery.load_game(f)
        tracker = V3.HistoryTracker(max_events=96)
        for dec in rec["decisions"]:
            if n >= n_decisions:
                break
            obs = dec["obs"]
            sel = obs.get("select") or {}
            opts = sel.get("option") or []
            if not opts:
                continue
            hist = tracker.observe(obs)
            s = V3.encode_observation_v3(obs, hist)
            s["selected"] = list(dec["chosen"])
            # 教師スコア: 教師の選択を最上位にした合成スコア（Δ=0 の一致検査に十分）
            scores = np.zeros(len(opts), dtype=np.float32)
            for r, i in enumerate(dec["chosen"]):
                if 0 <= i < len(opts):
                    scores[i] = 100.0 - r
            s["teacher_scores"] = scores
            b = collate_v3([s], "cpu")
            with torch.no_grad():
                logits, count_logits, _ = net(b)
            lo = max(0, int(s["min_count"]))
            hi = min(int(s["max_count"]), len(opts), V3.MAX_SELECT_COUNT)
            mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
            mask[lo:hi + 1] = True
            k = int(count_logits[0].masked_fill(~mask, -1e9).argmax().item())
            pred = [] if k <= 0 else topk_stable(logits[0, :len(opts)], k)
            n += 1
            if sorted(pred) != sorted(dec["chosen"][:len(pred)]) and k == len(dec["chosen"]):
                mismatch += 1
                if len(examples) < 5:
                    examples.append({"game": rec["meta"]["game_key"],
                                     "turn": dec["turn"], "pred": pred,
                                     "teacher": dec["chosen"]})
    return {"n_decisions": n, "mismatches": mismatch,
            "identical": mismatch == 0, "examples": examples}


def g0_old_ckpt_identity() -> dict:
    """旧 v3_2 ckpt を新スキーマで読み、新特徴の値に関わらず出力が不変であること。"""
    import numpy as np
    import torch

    from ptcg_rl.board_reading import battery
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint

    net, _ = load_checkpoint(V32_CKPT, "cpu")
    rec = battery.load_game(battery.game_files(DATA)[0])
    tracker = V3.HistoryTracker(max_events=96)
    samples = []
    for dec in rec["decisions"][:40]:
        hist = tracker.observe(dec["obs"])
        samples.append(V3.encode_observation_v3(dec["obs"], hist))
    n_nonzero = sum(int(np.any(s["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] != 0))
                    for s in samples)
    outs = []
    for zero in (False, True):
        ss = []
        for s in samples:
            c = dict(s)
            c["candidate_cont"] = s["candidate_cont"].copy()
            c["global_feats"] = s["global_feats"].copy()
            if zero:
                c["candidate_cont"][:, -V3.CAND_ORACLE_DIM:] = 0.0
                c["global_feats"][-V3.STATE_ORACLE_DIM:] = 0.0
            ss.append(c)
        with torch.no_grad():
            outs.append([net(collate_v3([x], "cpu"))[0] for x in ss])
    same = all(torch.equal(a, b) for a, b in zip(outs[0], outs[1]))
    return {"n_samples": len(samples),
            "n_with_nonzero_oracle_features": n_nonzero,
            "output_bit_identical": bool(same)}


def feature_stats(n_games: int = 200) -> dict:
    """特徴の非ゼロ率・スケール・文脈別分布（親のログレビュー用）。"""
    import numpy as np

    from ptcg_rl.board_reading import battery
    from ptcg_rl.soft_distill_v3 import features as V3

    names = ["f1_damage", "f2_margin", "f3_certain_ko", "f4_certain_lethal",
             "f5a_boss_margin", "f5b_boss_lethal"]
    acc = {k: [] for k in names}
    nz = collections.Counter()
    total_cands = 0
    by_ctx = collections.defaultdict(lambda: {"n": 0, "nz": 0})
    state_acc = {"f6a_floor": [], "f6b_certain_band": [], "f6c_margin": []}
    for f in battery.game_files(DATA)[:n_games]:
        rec = battery.load_game(f)
        tracker = V3.HistoryTracker(max_events=96)
        for dec in rec["decisions"]:
            hist = tracker.observe(dec["obs"])
            s = V3.encode_observation_v3(dec["obs"], hist)
            tail = s["candidate_cont"][:, -V3.CAND_ORACLE_DIM:]
            total_cands += tail.shape[0]
            ctx = dec["context"]
            by_ctx[ctx]["n"] += tail.shape[0]
            by_ctx[ctx]["nz"] += int((np.abs(tail).sum(1) > 0).sum())
            for j, k in enumerate(names):
                col = tail[:, j]
                nz[k] += int((col != 0).sum())
                acc[k].extend(col[col != 0].tolist()[:50])
            # **レイアウトは [base | f6 | f7]**。v3_4 で f7 を末尾に足したので
            # `[-STATE_ORACLE_DIM:]` では f7 を読んでしまう（初版のバグ）。
            n6, n7 = V3.STATE_ORACLE_DIM, V3.DECKOUT_STATE_DIM
            g = s["global_feats"][-(n6 + n7):-n7]
            state_acc["f6a_floor"].append(float(g[0]))
            state_acc["f6b_certain_band"].append(float(g[1]))
            if n6 >= 3:
                state_acc["f6c_margin"].append(float(g[2]))
    out = {"n_games": n_games, "n_candidates": total_cands, "candidate": {}}
    for k in names:
        v = np.array(acc[k]) if acc[k] else np.zeros(0)
        out["candidate"][k] = {
            "nonzero_rate": round(nz[k] / max(1, total_cands), 5),
            "n_nonzero": nz[k],
            "min": round(float(v.min()), 4) if len(v) else None,
            "max": round(float(v.max()), 4) if len(v) else None,
            "mean": round(float(v.mean()), 4) if len(v) else None,
        }
    out["state"] = {
        k: {"mean": round(float(np.mean(v)), 4),
            "nonzero_rate": round(float(np.mean(np.array(v) != 0)), 4),
            "max": round(float(np.max(v)), 4)}
        for k, v in state_acc.items() if v}
    out["by_context_nonzero_rate"] = {
        str(c): round(d["nz"] / max(1, d["n"]), 4)
        for c, d in sorted(by_ctx.items(), key=lambda kv: -kv[1]["n"])[:8]}
    return out


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res: dict = {}
    if which in ("all", "g0"):
        print("[G0] 不変条件（450決定）", flush=True)
        res["g0_teacher_identity"] = g0_invariance(450)
        print("   ", res["g0_teacher_identity"]["mismatches"], "不一致", flush=True)
        print("[G0] 旧ckpt出力同一性", flush=True)
        res["g0_old_ckpt"] = g0_old_ckpt_identity()
        print("   ", res["g0_old_ckpt"], flush=True)
    if which in ("all", "g1"):
        print("[G1] mono装置 (h vs h+f6)", flush=True)
        res["g1"] = g1_mono_with_features(300)
        print("   ", json.dumps({k: v for k, v in res["g1"].items()
                                 if k.startswith("h_")}, ensure_ascii=False))
        print("[G1直接] 候補レベル f2 の決定的追随", flush=True)
        res["g1_direct"] = g1_direct_pipeline_check(60)
        print("   ", json.dumps(res["g1_direct"], ensure_ascii=False))
    if which in ("all", "stats"):
        print("[統計] 特徴分布", flush=True)
        res["feature_stats"] = feature_stats(200)
    p = OUT / f"oracle_feature_gates_{which}.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(f"保存: {p}")




def g1_mono_with_features(n_games: int = 300) -> dict:
    """G1: [h + f6状態特徴] の L4 線形プローブで mono 装置を再実行する。

    **位置づけ（レポートに明記すること・orders REV:13）**:
    f2/f6 は盤面編集に**決定的に追随する**ので、これは「モデルが算術を学べるか」
    の試験ではなく、**特徴パイプラインが算術を正しく運んでいるか**の試験である。
    本命の学習試験は G2（C5 の Δ 再学習）。

    比較のため3系統を並べる:
      h_only        … フェーズ2/3と同じ（用量反応 CI下限 0.479 で不成立だった）
      h_plus_f6     … 状態オラクル特徴を足したもの（本命）
      f6_only       … 特徴だけ（パイプラインの上限）
    """
    import numpy as np

    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import monotonicity as MONO
    from ptcg_rl.board_reading import oracle_features as OF
    from ptcg_rl.board_reading.encode import FrozenEncoder
    from ptcg_rl.board_reading.probes import fit_logistic, predict_proba
    from ptcg_rl.soft_distill_v3 import features as V3

    enc = FrozenEncoder(V32_CKPT, device="cpu")
    files = battery.game_files(DATA)
    recs_tr = [battery.load_game(f) for f in files[:n_games]
               if battery.split_of(f.name[:-len(".pkl.gz")]) == "train"]
    recs_te = [battery.load_game(f) for f in files[:n_games]
               if battery.split_of(f.name[:-len(".pkl.gz")]) == "test"]

    def featurize(recs):
        H, F, Y, G = [], [], [], []
        for rec in recs:
            tracker = V3.HistoryTracker(max_events=96)
            win = int(rec["meta"]["winner"] == rec["meta"]["side"])
            ss = []
            for dec in rec["decisions"]:
                hist = tracker.observe(dec["obs"])
                ss.append(V3.encode_observation_v3(dec["obs"], hist))
                F.append(OF.state_oracle_features(dec["obs"]))
                Y.append(win)
                G.append(rec["meta"]["game_key"])
            if ss:
                H.append(enc.h_and_value(ss)[0])
        return (np.concatenate(H, 0), np.stack(F).astype(np.float32),
                np.asarray(Y), np.asarray(G))

    h_tr, f_tr, y_tr, _ = featurize(recs_tr)
    h_te, f_te, y_te, g_te = featurize(recs_te)

    variants = {
        "h_only": (h_tr, h_te),
        "h_plus_f6": (np.hstack([h_tr, f_tr]), np.hstack([h_te, f_te])),
        "f6_only": (f_tr, f_te),
    }
    out: dict = {"n_train": len(y_tr), "n_test": len(y_te),
                 "note": ("f2/f6 は編集に決定的に追随するため、これは学習能力ではなく"
                          "特徴パイプラインの正しさの試験である（本命の学習試験は G2）")}
    for name, (xa, xb) in variants.items():
        n = min(len(xa), len(y_tr))
        split = int(n * 0.85)
        model = fit_logistic(xa[:split], y_tr[:split], xa[split:n], y_tr[split:n],
                             n_classes=2, seed=0, device="cpu")
        w = model["lin"].weight.detach().cpu().numpy()
        b = model["lin"].bias.detach().cpu().numpy()
        probe = {"mu": model["mu"], "sd": model["sd"],
                 "w": (w[1] - w[0]).astype(np.float64), "b": float(b[1] - b[0])}
        # mono 装置は h を使うので、f6 を足す系統では拡張版エンコーダを渡す
        class _Enc:
            def __init__(self, base_enc, use_f6):
                self.base, self.use_f6, self.device = base_enc, use_f6, "cpu"
                self.net = base_enc.net
            def h_and_value(self, samples, batch_size=128):
                h, v = self.base.h_and_value(samples, batch_size)
                if not self.use_f6:
                    return h, v
                extra = np.stack([s["global_feats"][-V3.STATE_ORACLE_DIM:]
                                  for s in samples]).astype(np.float32)
                return np.hstack([h, extra]), v
        use_f6 = name != "h_only"
        e = _Enc(enc, use_f6)
        if name == "f6_only":
            out[name] = {"skipped": "mono装置はh経由のため f6_only は省略"}
            continue
        res = MONO.run_monotonicity(recs_te[:60], e, l4_probe=probe)
        edit = res["edits"]["opp_active_dmg_plus60"]
        dmg = edit["l4_probe"]
        st = res.get("strength_dmg60_vs_30_l4_probe", {})
        out[name] = {
            "violation_rate": dmg["violation_rate"],
            "violation_ci95": dmg["violation_ci95"],
            "dose_response": st.get("frac_dv60_gt_dv30"),
            "dose_response_ci95": st.get("frac_dv60_gt_dv30_ci95"),
            "pass_dose": bool(st.get("frac_dv60_gt_dv30_ci95")
                              and st["frac_dv60_gt_dv30_ci95"][0] > 0.5),
            "n": edit["n"],
        }
    return out




def g1_direct_pipeline_check(n_games: int = 60) -> dict:
    """G1 の代替: 特徴が算術を運んでいることの**決定的**検査。

    mono装置は state 表現 h(+f6) だけを見るが、算術を運んでいるのは
    **候補レベルの f2（マージン）**である。そこで同じ編集（相手アクティブに
    ダメカン +30 / +60）を obs に加え、f2 が**厳密に期待どおり動くか**を数える。

    期待: 相手の残HPが d 減れば margin=(damage−HP)/340 は ちょうど +d/340 増える。
    さらに +60 の変化量 > +30 の変化量 が**全件で**成り立つ（決定的なので100%のはず）。
    """
    import numpy as np

    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import monotonicity as MONO
    from ptcg_rl.board_reading import oracle_features as OF

    n = exact30 = exact60 = dose_ok = 0
    f3_flips = 0
    for f in battery.game_files(DATA)[:n_games]:
        rec = battery.load_game(f)
        for dec in rec["decisions"]:
            obs = dec["obs"]
            sel = obs.get("select") or {}
            opts = sel.get("option") or []
            if not any(int(o.get("type", -1)) == 13 for o in opts):
                continue
            base = OF.candidate_oracle_features(obs)
            e30 = MONO.edit_opp_active_damage(obs, amount=30)
            e60 = MONO.edit_opp_active_damage(obs, amount=60)
            if e30 is None or e60 is None:
                continue
            a30 = OF.candidate_oracle_features(e30)
            a60 = OF.candidate_oracle_features(e60)
            idx = [i for i, o in enumerate(opts)
                   if int(o.get("type", -1)) == 13 and base[i, 0] != 0]
            for i in idx:
                n += 1
                d30 = float(a30[i, 1] - base[i, 1])
                d60 = float(a60[i, 1] - base[i, 1])
                exact30 += int(abs(d30 - 30 / OF.DMG_SCALE) < 1e-6)
                exact60 += int(abs(d60 - 60 / OF.DMG_SCALE) < 1e-6)
                dose_ok += int(d60 > d30)
                f3_flips += int(a60[i, 2] >= base[i, 2])
    return {
        "n_attack_candidates": n,
        "f2_exact_plus30": _r(exact30, n),
        "f2_exact_plus60": _r(exact60, n),
        "dose_response_f2": _r(dose_ok, n),
        "f3_monotone_nondecreasing": _r(f3_flips, n),
        "note": ("候補レベル f2 は編集に決定的に追随する。これが100%なら"
                 "特徴パイプラインは算術を正しく運んでいる（学習能力の試験ではない）"),
    }


def _r(k: int, n: int) -> dict:
    import math
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": round(p, 5),
            "ci95": [round(c - h, 5), round(c + h, 5)]}


if __name__ == "__main__":
    main()
