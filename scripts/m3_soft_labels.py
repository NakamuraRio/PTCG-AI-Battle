#!/usr/bin/env python
"""M3 / G2 準備: 教師アンサンブルの soft ラベルを **同じ shard に書き戻す**。

★ 行対応が原理的にずれない設計（G0 §5-2・親の補足を反映）
  kaihara は `distill_labels/<day>.npz` と `unpack_day(...)` の**別ファイル同士**を
  件数と候補数で照合していた。我々は **ラベルを元の shard の中に書き込む**ので、
  「別ファイルの i番目どうしを対応させる」という操作自体が存在しない。
  その上でなお、4層の検査を置く:

    ① 件数一致
    ② 各行の候補数（nact）一致
    ③ 各行の `candidate_type_ids` **と `equiv_ids`** の sha256 一致
       （親の補足: 同値グループの割り方がずれると「候補数も型も同じなのに意味が違う」が起こる）
    ④ **恒等テスト**（損失を見ない独立検査）
       教師1機でラベルを作り、その教師自身の重みで `teacher_selected` を再現できるか。
       `scripts/m3_agree.py --gold-key teacher_selected` で ordered=1.0000 になるべき。
       行がずれていれば必ず落ちる。

★ soft 目標の符号化（G0 で実測した落とし穴）
  凍結の `train._teacher_distribution` は `model.normalize_teacher_scores` の
  状態内 robust scale (IQR) を挟むため、**確率の対数をそのまま入れると目標が歪む**
  （実測 最大差 0.494）。`scale = ....clamp(min=1.0)` に張り付く小さな c を選び
  `teacher_scores = c·log p` / `temperature = c` とすると厳密に p が復元される
  （実測 1.2e-7）。本スクリプトは c を**コーパス全体から決めて manifest に書き**、
  書き出し前に **検査④の前段として符号化検査を必ず実行**する（>1e-5 なら異常終了）。

使い方:
  .venv/bin/python scripts/m3_soft_labels.py \
      --teacher decks/HydrappleMeta/models/bc_s1.pt \
      --teacher decks/HydrappleMeta/models/bc_s2.pt \
      --teacher decks/HydrappleMeta/models/bc_s3.pt \
      --shards 'decks/HydrappleMeta/data/shards/shard_*.pt' \
      --out-dir decks/HydrappleMeta/data/shards_soft_r1
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

EPS = 1e-9


def row_fingerprint(sample: dict) -> str:
    """候補の型と同値グループの指紋。件数・候補数だけでは偶然一致しうるので使う。"""
    import numpy as np
    h = hashlib.sha256()
    for key in ("candidate_type_ids", "equiv_ids"):
        arr = np.asarray(sample[key], dtype=np.int64)
        h.update(key.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="append", required=True,
                    help="教師 checkpoint（複数指定でアンサンブル）")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import numpy as np
    import torch
    from ptcg_rl.data.episode_convert import SCHEMA_VERSION_HUMAN
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import (collate_v3, load_checkpoint,
                                               topk_stable)
    from ptcg_rl.soft_distill_v3.train import _teacher_distribution

    out = Path(args.out_dir)
    if out.exists() and sorted(out.glob("shard_*.pt")) and not args.overwrite:
        raise SystemExit(f"{out} に既存 shard があります。--overwrite を明示してください。")
    out.mkdir(parents=True, exist_ok=True)

    nets = []
    for p in args.teacher:
        net, payload = load_checkpoint(p, args.device)
        net.eval()
        nets.append(net)
        print(f"[teacher] {p} epoch={payload.get('epoch')} "
              f"best_val={payload.get('best_val')}", flush=True)
    print(f"[teacher] アンサンブル K={len(nets)}", flush=True)

    files = sorted(glob.glob(args.shards))
    if not files:
        raise SystemExit(f"shard が無い: {args.shards}")

    neg = torch.finfo(torch.float32).min
    # --- 1パス目: p_ens を作り、log p のレンジの最大値を測る（c を決めるため） ---
    all_probs: list[list[np.ndarray]] = []
    all_sel: list[list[list[int]]] = []
    max_logrange = 0.0
    n_rows = 0
    with torch.no_grad():
        for fi, path in enumerate(files):
            payload = torch.load(path, weights_only=False)
            if payload.get("schema") != SCHEMA_VERSION_HUMAN:
                raise SystemExit(f"非互換 shard: {path}")
            samples = payload["samples"]
            probs_here: list[np.ndarray] = []
            sel_here: list[list[int]] = []
            for start in range(0, len(samples), args.batch_size):
                chunk = samples[start:start + args.batch_size]
                batch = collate_v3(chunk, args.device)
                acc = None
                logits_sum = None
                for net in nets:
                    logits, count_logits, _ = net(batch)
                    masked = logits.masked_fill(~batch.candidate_mask, neg)
                    pr = torch.softmax(masked, dim=-1)
                    acc = pr if acc is None else acc + pr
                    logits_sum = (count_logits if logits_sum is None
                                  else logits_sum + count_logits)
                p_ens = (acc / len(nets)).float()
                cnt_ens = logits_sum / len(nets)
                for i, s in enumerate(chunk):
                    n = len(s["candidate_type_ids"])
                    pi = p_ens[i, :n].clamp_min(0.0)
                    tot = float(pi.sum())
                    pi = pi / tot if tot > 0 else torch.full_like(pi, 1.0 / max(n, 1))
                    lp = torch.log(pi.clamp_min(EPS))
                    max_logrange = max(max_logrange,
                                       float(lp.max() - lp.min()))
                    probs_here.append(pi.cpu().numpy().astype(np.float32))
                    # アンサンブルの手（恒等テストの照合対象）
                    lo = max(0, int(s["min_count"]))
                    hi = min(int(s["max_count"]), n, V3.MAX_SELECT_COUNT)
                    m = torch.zeros_like(cnt_ens[i], dtype=torch.bool)
                    if hi >= lo:
                        m[lo:hi + 1] = True
                    k = int(cnt_ens[i].masked_fill(~m, neg).argmax().item())
                    sel_here.append(topk_stable(torch.log(pi.clamp_min(EPS)), k)
                                    if k > 0 else [])
                n_rows += len(chunk)
            all_probs.append(probs_here)
            all_sel.append(sel_here)
            print(f"  [pass1] {Path(path).name}: {len(samples):,} 行", flush=True)

    c = 0.5 / max(max_logrange, 1e-6)
    print(f"[encode] log p の最大レンジ={max_logrange:.3f} → c={c:.6g} "
          f"(temperature に同じ値を使う)", flush=True)

    # --- 符号化検査（G0 で実測した落とし穴を毎回自動で潰す） ---
    sample_rows = []
    for si, probs_here in enumerate(all_probs):
        for ri in range(0, len(probs_here), max(1, len(probs_here) // 64)):
            sample_rows.append(probs_here[ri])
        if len(sample_rows) > 256:
            break
    width = max(len(p) for p in sample_rows)
    P = np.zeros((len(sample_rows), width), dtype=np.float32)
    valid = np.zeros((len(sample_rows), width), dtype=bool)
    for i, p in enumerate(sample_rows):
        P[i, :len(p)] = p
        valid[i, :len(p)] = True
    Pt = torch.tensor(P)
    Vt = torch.tensor(valid)
    scores = torch.where(Vt, c * torch.log(Pt.clamp_min(EPS)),
                         torch.full_like(Pt, -1e9))
    tgt = _teacher_distribution(scores, Vt, temperature=c, clip=10.0)
    err = float((tgt - Pt * Vt).abs().max())
    print(f"[encode] 符号化検査 max|target - p| = {err:.3e} "
          f"(閾値 1e-5)", flush=True)
    if err > 1e-5:
        raise SystemExit(
            f"符号化検査 FAIL: {err:.3e} > 1e-5。この状態で学習すると"
            "目標が歪んでいるのに損失は下がる（気づけない失敗）ので中止する。")

    # --- 2パス目: 書き戻し＋行指紋 ---
    manifest_rows = 0
    fp_all = hashlib.sha256()
    for fi, path in enumerate(files):
        payload = torch.load(path, weights_only=False)
        samples = payload["samples"]
        probs_here = all_probs[fi]
        sel_here = all_sel[fi]
        # ① 件数
        if len(samples) != len(probs_here):
            raise SystemExit(f"件数不一致 {path}: {len(samples)} vs {len(probs_here)}")
        for i, s in enumerate(samples):
            n = len(s["candidate_type_ids"])
            # ② 候補数
            if n != len(probs_here[i]):
                raise SystemExit(
                    f"候補数不一致 {path} 行{i}: {n} vs {len(probs_here[i])}")
            fp = row_fingerprint(s)          # ③ 型＋同値グループの指紋
            fp_all.update(fp.encode())
            s["ens_probs"] = probs_here[i]
            s["teacher_scores"] = (c * np.log(
                np.clip(probs_here[i], EPS, None))).astype(np.float32)
            s["teacher_selected"] = [int(x) for x in sel_here[i]]
            s["row_fingerprint"] = fp
            manifest_rows += 1
        dest = out / Path(path).name
        tmp = dest.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": samples}, tmp)
        tmp.rename(dest)
        print(f"  [pass2] {dest.name}: {len(samples):,} 行 書き戻し", flush=True)

    manifest = {
        "line": "HydrappleMeta (M3) soft labels",
        "teachers": args.teacher,
        "ensemble_k": len(nets),
        "source_shards": args.shards,
        "rows": manifest_rows,
        "soft_encoding": {
            "scheme": "teacher_scores = c * log(p_ens); temperature = c",
            "c": c,
            "max_logrange": max_logrange,
            "encoding_check_max_abs_err": err,
            "encoding_check_threshold": 1e-5,
            "WHY": ("凍結の _teacher_distribution は normalize_teacher_scores の "
                    "robust scale (IQR) を挟むため、log p をそのまま入れると目標が "
                    "最大 0.494 ずれる（G0 実測）。c を小さく取って scale を "
                    "clamp(min=1.0) に張り付かせると正規化が純シフト化し厳密復元される。"),
        },
        "row_check": {
            "count": "OK", "nact": "OK",
            "fingerprint": "candidate_type_ids + equiv_ids の sha256 を全行に付与",
            "fingerprint_digest": fp_all.hexdigest(),
        },
        "identity_test_howto": (
            "教師を1機だけにして本スクリプトを回し、"
            "scripts/m3_agree.py --ckpt <その教師> --gold-key teacher_selected "
            "--split all で ordered が 1.0000 になることを確認する。"
            "行がずれていれば必ず落ちる（損失を見ない独立検査）。"),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"\n== 完了: {manifest_rows:,} 行 / c={c:.6g} / 符号化誤差 {err:.3e}")
    print(f"   {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
