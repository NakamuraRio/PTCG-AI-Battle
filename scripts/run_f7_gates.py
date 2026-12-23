"""フェーズ4b（REV:15/D16）: f7 統合の5層検証のうち 1・3・4 を実データで回す。

層1: 旧重み（v3_3以前）の出力ビット同一（実データの obs で再確認）
層3: エンコーダ経由の f7 == オラクル直接計算（**全決定**）＋分布統計
層4: 境界の編集追随 — `deckout_boundary()` の掃引で f7c/f7d が単調非増加、
     かつ閾値ちょうどで 0→1 に反転すること（C6 の警告どおり deckCount 直書き換えはしない）
層2（450ペアの分岐0）は run_g0_paired_games.py を再利用するので別実行。
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DATA = str(_HERE / "results/board_reading/battery_dataset")
OUT = _HERE / "results/board_reading"
V32_CKPT = str(_HERE / "decks/HydrapplePathA/models/bc_soft_distill_pathA_v3_2.pt")


def main() -> None:
    import numpy as np
    import torch

    from ptcg_rl.board_reading import battery
    from ptcg_rl.board_reading import deckout_oracle as DO
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3, load_checkpoint

    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    files = battery.game_files(DATA)[:n_games]

    # ---- 層3: 全決定の突き合わせ＋分布 ----
    n = mismatch = 0
    cols = {k: [] for k in ("f7a", "f7b", "f7c", "f7d")}
    by_deck = collections.defaultdict(lambda: {"n": 0, "c": 0, "d": 0})
    for gi, f in enumerate(files):
        rec = battery.load_game(f)
        tracker = V3.HistoryTracker(max_events=96)
        for dec in rec["decisions"]:
            hist = tracker.observe(dec["obs"])
            enc = V3.encode_observation_v3(dec["obs"], hist)
            got = enc["global_feats"][-V3.DECKOUT_STATE_DIM:]
            want = DO.deckout_state_features(dec["obs"])
            n += 1
            if not np.allclose(got, want, atol=0, rtol=0):
                mismatch += 1
            for j, k in enumerate(cols):
                cols[k].append(float(want[j]))
            cur = dec["obs"].get("current") or {}
            if cur.get("players"):
                dc = cur["players"][int(cur["yourIndex"])].get("deckCount")
                if dc is not None:
                    band = ("0-5" if dc <= 5 else "6-10" if dc <= 10
                            else "11-20" if dc <= 20 else "21+")
                    by_deck[band]["n"] += 1
                    by_deck[band]["c"] += int(want[2] > 0)
                    by_deck[band]["d"] += int(want[3] > 0)
        if (gi + 1) % 300 == 0:
            print(f"  層3: {gi+1}/{len(files)} 試合  不一致 {mismatch}/{n}", flush=True)

    stats = {}
    for k, v in cols.items():
        a = np.array(v, dtype=np.float64)
        stats[k] = {"n": len(a), "nonzero_rate": round(float((a != 0).mean()), 5),
                    "mean": round(float(a.mean()), 5),
                    "min": round(float(a.min()), 5), "max": round(float(a.max()), 5)}

    # ---- 層4: 境界の編集追随 ----
    b_checked = b_mono = b_thresh = 0
    b_examples = []
    for f in files[:120]:
        rec = battery.load_game(f)
        for dec in rec["decisions"]:
            cur = dec["obs"].get("current") or {}
            if not cur.get("players"):
                continue
            b = DO.deckout_boundary(dec["obs"])
            b_checked += 1
            ok_mono = bool(b["monotone_nonsafe"]) and bool(b["monotone_critical"])
            ok_th = all(bool(r["nonsafe"]) == (r["deck"] <= b["threshold_nonsafe"])
                        and bool(r["critical"]) == (r["deck"] <= b["threshold_critical"])
                        for r in b["curve"])
            b_mono += int(ok_mono)
            b_thresh += int(ok_th)
            if len(b_examples) < 5 and b["threshold_nonsafe"] >= 0:
                b_examples.append({
                    "game": rec["meta"]["game_key"], "turn": dec["turn"],
                    "deck_now": b["deck_now"],
                    "threshold_nonsafe": b["threshold_nonsafe"],
                    "threshold_critical": b["threshold_critical"]})

    # ---- 層1: 旧重みの出力ビット同一（実データ obs） ----
    net, _ = load_checkpoint(V32_CKPT, "cpu")
    rec = battery.load_game(files[0])
    tracker = V3.HistoryTracker(max_events=96)
    samples = []
    for dec in rec["decisions"][:40]:
        samples.append(V3.encode_observation_v3(dec["obs"], tracker.observe(dec["obs"])))
    n_nz = sum(int(np.any(s["global_feats"][-V3.DECKOUT_STATE_DIM:] != 0))
               for s in samples)
    outs = []
    for zero in (False, True):
        ss = []
        for s in samples:
            c = dict(s)
            c["global_feats"] = s["global_feats"].copy()
            if zero:
                c["global_feats"][-V3.DECKOUT_STATE_DIM:] = 0.0
            ss.append(c)
        with torch.no_grad():
            outs.append([net(collate_v3([x], "cpu"))[0] for x in ss])
    bit_same = all(torch.equal(a, b) for a, b in zip(outs[0], outs[1]))

    report = {
        "n_games": len(files),
        "layer1_old_ckpt": {"n_samples": len(samples),
                            "n_with_nonzero_f7": n_nz,
                            "output_bit_identical": bool(bit_same)},
        "layer3_identity": {"n_decisions": n, "mismatches": mismatch,
                            "identical": mismatch == 0},
        "layer3_stats": stats,
        "layer3_by_deck_band": {
            k: {"n": v["n"],
                "f7c_rate": round(v["c"] / max(1, v["n"]), 4),
                "f7d_rate": round(v["d"] / max(1, v["n"]), 4)}
            for k, v in sorted(by_deck.items())},
        "layer4_boundary": {"n_checked": b_checked,
                            "monotone_ok": b_mono,
                            "threshold_ok": b_thresh,
                            "all_pass": b_mono == b_checked == b_thresh,
                            "examples": b_examples},
    }
    p = OUT / "f7_integration_gates.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n層1 出力ビット同一: {bit_same}（f7非ゼロ {n_nz}/{len(samples)}）")
    print(f"層3 同一性: 不一致 {mismatch}/{n}")
    print(f"層4 境界: 単調 {b_mono}/{b_checked} 閾値 {b_thresh}/{b_checked}")
    print(f"保存: {p}")


if __name__ == "__main__":
    main()
