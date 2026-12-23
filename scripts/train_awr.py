#!/usr/bin/env python
"""R2 / 関門 G1 — A(s) で重み付けた人間模倣（AWR / CRR）。

第1ラウンドの BC は**全決定を等重みで写した**。ここでは
`scripts/advantage_labels.py` が作った A(s) を重みにして、
**実際に得だった決定だけ**を強く学ぶ。

**再実装しない。** 凍結側の `soft_distill_v3/train.py` が既に AWR/CRR を
持っている（`crr_mode` ∈ {none, binary, exp} / `crr_beta` / `marwil_wclip`）。
重みは `batch.turn_adv`（＝各サンプルの `turn_adv` キー）から取られる。
本スクリプトの仕事は次の3つだけである:

  1. ラベル（Â と SE）を人間サンプルへ join し、`turn_adv` に入れる
  2. 試合単位で分割し（seed 42・第1ラウンドと同じ）、β をスイープして学習する
  3. **推論忠実条件**で評価する（D7: `collate_v3` の count バイアスは
     `len(selected)` から作られ、学習時は人間ラベルなので正解が入力に混ざる。
     評価では count を**教師の枚数**にした条件に統一し、`count_acc` は成果にしない）

重みの形（`--weight-mode`）
--------------------------
- `shrunk_exp`（既定）: 経験ベイズで縮小した Â を指数に入れる。
  **Â をそのまま使わない理由**は G0 の実測にある。1決定あたりの推定誤差 SE は
  真の A の散らばり τ と同程度かそれ以上で、`Â>0` で切るのも `exp(Â/β)` を
  そのまま使うのも、**大きな Â＝大きなノイズ**を選ぶ（勝者の呪い）。
  縮小係数 b_i = τ²/(τ²+SE_i²) を掛けると、誤差の大きい決定ほど重みが 1 に寄る。
- `raw_exp`: 縮小なしの exp(Â/β)。比較用（縮小の効果を測るため）。
- `binary`: Â>0 のハードなフィルタ。**G0 の誤差測定から不利と分かっている**が、
  「選ばなかった方をどう却下したか」を数字で示すために必ず1本回す。
- `none`: 重み一様＝第1ラウンドの BC の再現（対照）。

退化検定
--------
`--degenerate` で `crr_mode=none` かつ **学習を1ステップも回さない**土台を
そのまま評価する。土台 `g2/base_delta0.pt` は Δ=0 で教師と厳密一致なので、
ここで教師との不一致が 0 でなければ以降の測定は全て無意味になる。

使い方
------
  PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/train_awr.py \
      --labels data/human_v2/r2_labels/games \
      --base decks/HydrapplePathA/models/g2/base_delta0.pt \
      --out-dir decks/HydrapplePathA/models/human_v2 --preset focus
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

HUMAN_SHARDS = str(_REPO / "data/human_replay/pathA_user112/shard_*.pt")


# --------------------------------------------------------------- ラベルの join

def load_labels(label_dir: Path) -> dict[tuple[int, int], dict]:
    """`advantage_labels.py label` の出力を (game_id, decision_index) 索きにする。

    根の不変条件が崩れた決定（`root_*_mismatch`）は**捨てる**。強制した手の
    意味が保証できないので、重みに使ってはならない。
    """
    import numpy as np
    out: dict[tuple[int, int], dict] = {}
    dropped = 0
    for p in sorted(label_dir.glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("root_select_mismatch") or r.get("root_teacher_mismatch"):
                    dropped += 1
                    continue
                ot, oh = r["out_teacher"], r["out_human"]
                idx = [j for j in range(len(ot))
                       if ot[j] is not None and oh[j] is not None]
                if len(idx) < 2:
                    dropped += 1
                    continue
                d = np.array([(oh[j] - ot[j]) / 2.0 for j in idx], dtype=float)
                out[(int(r["game_id"]), int(r["decision_index"]))] = {
                    "A": float(d.mean()),
                    "se": float(d.std(ddof=1) / math.sqrt(len(d))),
                    "n_pair": len(idx),
                    "human_retreat": bool(r["human_retreat"]),
                }
    print(f"[awr] ラベル {len(out)}件（根の不変条件が崩れて捨てた分 {dropped}件）")
    return out


def shuffle_labels(labels: dict, seed: int) -> dict:
    """**対照**: Â を試合内でシャッフルする（値の分布は保ち、対応だけ壊す）。

    本物のラベルと結果が変わらなければ「A で選別できていない」＝
    重みがノイズで決まっている、と分かる。第1ラウンドの shuffle-control と同じ発想。
    """
    rng = random.Random(seed)
    by_game: dict[int, list] = {}
    for (g, d) in labels:
        by_game.setdefault(g, []).append((g, d))
    out = {}
    for g, keys in by_game.items():
        vals = [labels[k] for k in keys]
        rng.shuffle(vals)
        for k, v in zip(keys, vals):
            out[k] = v
    return out


def attach_turn_adv(samples: list[dict], labels: dict, weight_mode: str,
                    drop_unlabeled: bool) -> tuple[list[dict], dict]:
    """各サンプルへ `turn_adv` を付ける。

    - 教師と同じ手を選んだ決定 → **A=0 が定義から自明**。ラベル不要でそのまま 0
    - ラベルの無い不一致（サイド取り / 相手方策が無い試合 / 根が崩れた決定）
      → `drop_unlabeled` なら学習から外す。残すなら A=0（＝重み中立）にする
      **どちらを採ったかを必ず報告に書くこと**（母集団が変わる）
    """
    import numpy as np
    tau2 = _tau2(labels)
    kept, stat = [], {"labeled": 0, "agree_A0": 0, "unlabeled_dropped": 0,
                      "unlabeled_kept_as_0": 0,
                      "tau": round(math.sqrt(tau2), 5)}
    for s in samples:
        key = (int(s["game_id"]), int(s["decision_index"]))
        lab = labels.get(key)
        agree = ([int(x) for x in s["selected"]]
                 == [int(x) for x in s.get("teacher_selected", [])])
        if lab is not None:
            a, se = lab["A"], lab["se"]
            if weight_mode == "shrunk_exp":
                b = tau2 / (tau2 + se * se) if se > 0 else 1.0
                a = b * a
            stat["labeled"] += 1
        elif agree:
            a = 0.0
            stat["agree_A0"] += 1
        elif drop_unlabeled:
            stat["unlabeled_dropped"] += 1
            continue
        else:
            a = 0.0
            stat["unlabeled_kept_as_0"] += 1
        t = dict(s)
        t["turn_adv"] = float(a)
        kept.append(t)
    adv = np.array([t["turn_adv"] for t in kept])
    stat.update(n=len(kept), adv_mean=round(float(adv.mean()), 5),
                adv_sd=round(float(adv.std()), 5),
                adv_gt0=int((adv > 0).sum()), adv_eq0=int((adv == 0).sum()),
                adv_lt0=int((adv < 0).sum()))
    return kept, stat


def _tau2(labels: dict) -> float:
    """真の A の分散（＝観測分散 − 平均ノイズ分散）。縮小係数に使う。"""
    import numpy as np
    a = np.array([v["A"] for v in labels.values()])
    s2 = np.array([v["se"] ** 2 for v in labels.values()])
    return max(1e-6, float(a.var(ddof=1) - s2.mean()))


# ------------------------------------------------------------------ 分割・評価

def split_games(samples: list[dict], test_frac: float, seed: int):
    """試合単位の分割（第1ラウンドと同じ規約: seed 42 / test は選択に使わない）。"""
    games = sorted({int(s["game_id"]) for s in samples})
    rng = random.Random(seed)
    rng.shuffle(games)
    n_test = max(1, int(round(len(games) * test_frac)))
    test_games = set(games[:n_test])
    tv = [i for i, s in enumerate(samples) if int(s["game_id"]) not in test_games]
    te = [i for i, s in enumerate(samples) if int(s["game_id"]) in test_games]
    return tv, te


def equiv_correct_inference_faithful(net, samples, indices, device,
                                     batch_size: int = 256):
    """**推論忠実条件**の equiv 一致率（D7 の count リークを塞いだ条件）。

    `collate_v3` は残差の count バイアスを `selected` の長さから作る。学習時の
    `selected` は人間ラベルなので、**正解の枚数が入力に混ざる**（前ライン D7）。
    配備時 `SoftDistillPolicy` は `selected` に**教師の選択**を入れるので、
    評価でも count 側だけ教師の枚数へ差し替える。**正解は人間ラベルのまま。**
    """
    import torch
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.model import collate_v3

    net.eval()
    out = [0.0] * len(indices)
    neg = -1e9
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = [samples[i] for i in indices[start:start + batch_size]]
            fed = []
            for s in chunk:
                t = dict(s)
                # count バイアスだけ教師側へ。truth は s["selected"] を使う。
                t["selected"] = [int(x) for x in s.get("teacher_selected",
                                                       s["selected"])]
                fed.append(t)
            batch = collate_v3(fed, device)
            logits, count_logits, _v = net(batch)[:3]
            for j, sample in enumerate(chunk):
                truth = list(sample["selected"])
                n = len(sample["candidate_type_ids"])
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, V3.MAX_SELECT_COUNT)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                k = int(count_logits[j].masked_fill(~mask, neg).argmax().item())
                pred = ([] if k <= 0 else
                        logits[j, :n].topk(k=k, largest=True,
                                           sorted=True).indices.tolist())
                equiv = sample["equiv_ids"]
                out[start + j] = float(
                    tuple(sorted(int(equiv[i]) for i in pred))
                    == tuple(sorted(int(equiv[i]) for i in truth)))
    net.train()
    return out


def weighted_equiv(samples, indices, corr, labels, only_positive: bool):
    """A>0 の決定に限った一致率（「良い手を再現できたか」の直接指標）。

    全決定の一致率は第1ラウンドで**上がったのに弱くなった**（F9/D14）。
    R2 の目的は一致率ではないので、これは成果ではなく**診断**として出す。
    """
    hit = tot = 0
    for k, i in enumerate(indices):
        s = samples[i]
        lab = labels.get((int(s["game_id"]), int(s["decision_index"])))
        if lab is None:
            continue
        if only_positive and lab["A"] <= 0:
            continue
        if not only_positive and lab["A"] >= 0:
            continue
        tot += 1
        hit += int(corr[k] > 0.5)
    return (hit / tot if tot else float("nan")), tot


def bootstrap_ci(samples, indices, values, seed=0, n_boot=2000):
    """試合単位クラスタブートストラップ（決定単位のCIは狭く出る・README §6）。"""
    import numpy as np
    by_game: dict[int, list[float]] = {}
    for k, i in enumerate(indices):
        by_game.setdefault(int(samples[i]["game_id"]), []).append(float(values[k]))
    games = list(by_game)
    arrs = [np.array(by_game[g]) for g in games]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(games), len(games))
        boots[b] = np.concatenate([arrs[i] for i in pick]).mean()
    allv = np.concatenate(arrs)
    return (float(allv.mean()), float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


# ------------------------------------------------------------------ 退化検定

def degenerate_check(args) -> None:
    """重み係数を0にする＝何も学ばない → 教師と決定単位で厳密一致するか。

    土台 `g2/base_delta0.pt` は Δ=0 で教師と一致する設計。ここが崩れていたら
    以降の測定は全て無意味なので、**学習の前に必ず通す**（README §5）。
    """
    import numpy as np
    import torch
    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import (collate_v3, load_checkpoint,
                                               topk_stable)

    device = _device(args.device)
    samples = load_human_samples(args.data)
    rng = random.Random(args.seed)
    picks = rng.sample(range(len(samples)), min(args.n, len(samples)))
    net, _ = load_checkpoint(args.base, device)
    net.eval()
    n_ts = mism = 0
    with torch.no_grad():
        for start in range(0, len(picks), 128):
            chunk = [samples[i] for i in picks[start:start + 128]]
            fed = []
            for s in chunk:
                t = dict(s)
                t["selected"] = [int(x) for x in s["teacher_selected"]]
                fed.append(t)
                n_ts += int(s.get("teacher_scores") is not None)
            batch = collate_v3(fed, device)
            # **teacher_scores がバッチに載っていることの表明**（README §5 / T1-b）。
            # residual_teacher=True かつ teacher_scores=None は例外を出さずに
            # 「教師バイアスの無い別モデル」になる。ここで必ず落とす。
            if getattr(batch, "teacher_scores", None) is None:
                raise SystemExit(
                    "FAIL: batch.teacher_scores が None。残差の教師バイアスが"
                    "外れた別モデルを黙って評価するところだった（前ライン T1-b）")
            logits, count_logits, _v = net(batch)[:3]
            for j, s in enumerate(chunk):
                n = len(s["candidate_type_ids"])
                k = len([int(x) for x in s["teacher_selected"]])
                pred = list(topk_stable(logits[j, :n], k)) if k else []
                mism += int([int(x) for x in pred]
                            != [int(x) for x in s["teacher_selected"]])
    print(f"[degenerate] n={len(picks)}決定 / teacher_scores 付き {n_ts} / "
          f"教師との不一致 **{mism}**")
    print("[degenerate] 判定:", "PASS（不一致0）" if mism == 0 else "FAIL")


def gap_eval(args) -> None:
    """**高信頼ラベルでの「開き」**を測る（評価のみ・再学習しない）。

    学習に使った A は m=32（信号割合59.3%）なので、**ラベル自体がノイズを含み
    開きは構造的に減衰する**（真に得な決定の約4割が「損」側に混ざる）。
    そこで にげる172件を m=256（信号割合90.2%）で測り直した高信頼ラベル——
    経験ベイズ事後で `P(A>0)>0.90` と `P(A<0)>0.90` の決定——でも同じ開きを測る。

    **母集団を2つに分けて出す**:
      - test 側: 選択に一度も使っていない試合。**効果の主張はこちらでしか行えない**（n は小さい）
      - train 側: **最適化の確認**。目的関数が意図どおり働いたかを見るだけで、
        **汎化の主張には使えない**
    """
    import numpy as np
    import torch                                                  # noqa: F401
    from math import erf, sqrt
    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    device = _device(args.device)
    deep = load_labels(Path(args.deep_labels))
    if not deep:
        raise SystemExit(f"FAIL: {args.deep_labels} に m=256 ラベルが無い")
    A = np.array([v["A"] for v in deep.values()])
    SE = np.array([v["se"] for v in deep.values()])
    tau2 = max(1e-9, float(A.var(ddof=1) - (SE ** 2).mean()))
    mu = float(A.mean())

    def phi(z):
        return 0.5 * (1.0 + erf(z / sqrt(2.0)))

    post = {}
    for k, v in deep.items():
        s2 = v["se"] ** 2 if v["se"] > 0 else float((SE ** 2).mean())
        b = tau2 / (tau2 + s2)
        pm = mu + b * (v["A"] - mu)
        post[k] = phi(pm / sqrt(max(1e-12, b * s2)))

    hi_pos = {k for k, p in post.items() if p > args.conf}
    hi_neg = {k for k, p in post.items() if (1 - p) > args.conf}
    print(f"[gap] m=256 高信頼ラベル (P>{args.conf}): "
          f"A>0 が {len(hi_pos)}件 / A<0 が {len(hi_neg)}件  (τ={sqrt(tau2):.4f})")

    samples = load_human_samples(args.data)
    idx_pos = [i for i, s in enumerate(samples)
               if (int(s["game_id"]), int(s["decision_index"])) in hi_pos]
    idx_neg = [i for i, s in enumerate(samples)
               if (int(s["game_id"]), int(s["decision_index"])) in hi_neg]
    # 学習と同一の分割（seed 42 / 試合単位 / test は選択に使っていない）
    _tv, te = split_games(samples, args.test_frac, args.seed)
    te_games = {int(samples[i]["game_id"]) for i in te}

    def split(idx):
        t = [i for i in idx if int(samples[i]["game_id"]) in te_games]
        r = [i for i in idx if int(samples[i]["game_id"]) not in te_games]
        return t, r

    pos_te, pos_tr = split(idx_pos)
    neg_te, neg_tr = split(idx_neg)
    print(f"[gap] test側 A>0 {len(pos_te)}件 / A<0 {len(neg_te)}件   "
          f"train側 A>0 {len(pos_tr)}件 / A<0 {len(neg_tr)}件")

    sweep = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    ckpts = [("base(Δ=0土台)", args.base)] + [(r["tag"], r["checkpoint"])
                                              for r in sweep["runs"]]
    out = []
    for tag, ck in ckpts:
        try:
            net, _ = load_checkpoint(ck, device)
        except Exception as e:                                    # noqa: BLE001
            print(f"[gap] {tag}: 読み込み失敗 {e}")
            continue
        row = {"tag": tag, "checkpoint": ck}
        for name, ii in (("test_pos", pos_te), ("test_neg", neg_te),
                         ("train_pos", pos_tr), ("train_neg", neg_tr)):
            row[name] = (float(np.mean(equiv_correct_inference_faithful(
                net, samples, ii, device))) if ii else float("nan"))
            row[f"n_{name}"] = len(ii)
        row["gap_test"] = row["test_pos"] - row["test_neg"]
        row["gap_train"] = row["train_pos"] - row["train_neg"]
        out.append(row)
        print(f"  {tag:<34} test: A>0 {row['test_pos']:.4f}(n={row['n_test_pos']}) "
              f"A<0 {row['test_neg']:.4f}(n={row['n_test_neg']}) "
              f"**開き {row['gap_test']:+.4f}**  | "
              f"train: 開き {row['gap_train']:+.4f}"
              f"(n={row['n_train_pos']}/{row['n_train_neg']})")
    Path(args.gap_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.gap_out).write_text(json.dumps(
        {"conf": args.conf, "n_hi_pos": len(hi_pos), "n_hi_neg": len(hi_neg),
         "note": ("test側だけが効果の主張に使える。train側は最適化の確認であり"
                  "汎化の主張には使えない。"),
         "rows": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {args.gap_out}")


def _device(d: str) -> str:
    if d != "auto":
        return d
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ 学習

PRESETS: dict[str, list[dict]] = {
    # β は「Â をどれだけ強く効かせるか」。G0 実測の真の A の sd は 0.05 前後なので、
    # exp(β·A) が意味のある差を作るには β を大きく取る必要がある。
    "smoke": [
        {"mode": "shrunk_exp", "beta": 20.0, "r": 8, "lr": 1e-3},
    ],
    "focus": [
        {"mode": "none", "beta": 0.0, "r": 8, "lr": 1e-3},        # 対照=第1R相当
        {"mode": "binary", "beta": 0.0, "r": 8, "lr": 1e-3},      # 却下候補・必ず回す
        {"mode": "raw_exp", "beta": 10.0, "r": 8, "lr": 1e-3},
        {"mode": "shrunk_exp", "beta": 10.0, "r": 8, "lr": 1e-3},
        {"mode": "shrunk_exp", "beta": 20.0, "r": 8, "lr": 1e-3},
        {"mode": "shrunk_exp", "beta": 40.0, "r": 8, "lr": 1e-3},
        {"mode": "shrunk_exp", "beta": 20.0, "r": 16, "lr": 3e-3},
        {"mode": "shrunk_exp", "beta": 20.0, "r": 4, "lr": 1e-3},
        # 対照: ラベルを試合内でシャッフル。本物と差が出なければ「学習していない」
        {"mode": "shrunk_exp", "beta": 20.0, "r": 8, "lr": 1e-3, "shuffle": True},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=HUMAN_SHARDS)
    ap.add_argument("--labels", default=str(_REPO / "data/human_v2/r2_labels/games"))
    ap.add_argument("--base", default=str(_REPO / "decks/HydrapplePathA/models/g2/base_delta0.pt"))
    ap.add_argument("--out-dir", default=str(_REPO / "decks/HydrapplePathA/models/human_v2"))
    ap.add_argument("--preset", default="focus", choices=sorted(PRESETS))
    ap.add_argument("--weight-mode", default=None,
                    help="プリセットを使わず1本だけ回す")
    ap.add_argument("--beta", type=float, default=20.0)
    ap.add_argument("--wclip", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--val-split", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--keep-unlabeled", action="store_true",
                    help="ラベルの無い不一致を A=0 として残す（既定は学習から外す）")
    ap.add_argument("--time-budget-min", type=float, default=None)
    ap.add_argument("--degenerate", action="store_true",
                    help="退化検定だけ実行する（学習しない）")
    ap.add_argument("-n", type=int, default=400, help="退化検定の決定数")
    ap.add_argument("--gap-eval", action="store_true",
                    help="m=256 の高信頼ラベルで「開き」を測る（評価のみ）")
    ap.add_argument("--deep-labels",
                    default=str(_REPO / "data/human_v2/r2_labels/retreat_m256"))
    ap.add_argument("--conf", type=float, default=0.90)
    ap.add_argument("--sweep",
                    default=str(_REPO / "decks/HydrapplePathA/models/human_v2/awr_sweep.json"))
    ap.add_argument("--gap-out",
                    default=str(_REPO / "results/human_v2/r2_gap_highconf.json"))
    args = ap.parse_args()

    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))
    if args.degenerate:
        degenerate_check(args)
        return
    if args.gap_eval:
        gap_eval(args)
        return

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.lora import WIDE_TARGETS  # noqa: F401
    from ptcg_rl.soft_distill_v3.model import ModelConfig, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, train

    device = _device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(Path(args.labels))
    raw = load_human_samples(args.data)
    configs = ([{"mode": args.weight_mode, "beta": args.beta, "r": 8, "lr": 1e-3}]
               if args.weight_mode else list(PRESETS[args.preset]))

    base_net, _ = load_checkpoint(args.base, device)
    results: list[dict] = []
    started = time.time()

    for i, cfg in enumerate(configs):
        if (args.time_budget_min is not None
                and (time.time() - started) / 60.0 > args.time_budget_min):
            print(f"[awr] 時間予算超過。残り {len(configs)-i} 件を打ち切り "
                  f"（**打ち切ったことを報告に書く**）")
            break
        mode = cfg["mode"]
        beta = float(cfg["beta"])
        lab = (shuffle_labels(labels, args.seed) if cfg.get("shuffle") else labels)
        samples, stat = attach_turn_adv(raw, lab, mode,
                                        drop_unlabeled=not args.keep_unlabeled)
        stat["shuffle_control"] = bool(cfg.get("shuffle"))
        tv, te = split_games(samples, args.test_frac, args.seed)
        tag = (f"{mode}_b{beta:g}_r{cfg['r']}_lr{cfg['lr']:g}"
               + ("_shuffle" if cfg.get("shuffle") else ""))
        print(f"\n===== [{i+1}/{len(configs)}] {tag} =====")
        print(f"[awr] 母集団: {json.dumps(stat, ensure_ascii=False)}")
        print(f"[awr] trainval={len(tv)}決定 / test={len(te)}決定"
              f"（{len({int(samples[j]['game_id']) for j in te})}試合・選択に使わない）")

        crr_mode = {"none": "none", "binary": "binary",
                    "raw_exp": "exp", "shrunk_exp": "exp"}[mode]
        train_cfg = TrainConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=float(cfg["lr"]),
            weight_decay=1e-4, val_split=args.val_split, seed=args.seed,
            mode="hard", crr_mode=crr_mode, crr_beta=beta,
            marwil_wclip=args.wclip,
            # crr のときは学習と同じ重みで測った方策損失で ckpt を選ぶ
            # （train.py の F6 コメント: strict_acc で選ぶと目的関数と母集団がずれる）
            select_metric=("weighted_pol" if crr_mode != "none" else "equiv_acc"),
            early_stop_patience=args.patience,
            lora_enabled=True, lora_r=int(cfg["r"]),
            lora_alpha=int(cfg["r"]) * 2,
        )
        save = out_dir / f"awr_{tag}.pt"
        init_net, _ = load_checkpoint(args.base, device)
        train(samples=[samples[j] for j in tv], model_cfg=ModelConfig(),
              train_cfg=train_cfg, save_path=str(save),
              tb_dir=str(out_dir / "tb" / tag), device=device, init_net=init_net)

        net, payload = load_checkpoint(str(save), device)
        corr = equiv_correct_inference_faithful(net, samples, te, device)
        base_corr = equiv_correct_inference_faithful(base_net, samples, te, device)
        mean, lo, hi = bootstrap_ci(samples, te, corr, seed=args.seed)
        import numpy as np
        d_mean, d_lo, d_hi = bootstrap_ci(
            samples, te, list(np.array(corr) - np.array(base_corr)), seed=args.seed)
        pos_acc, pos_n = weighted_equiv(samples, te, corr, labels, True)
        neg_acc, neg_n = weighted_equiv(samples, te, corr, labels, False)
        bpos, _ = weighted_equiv(samples, te, base_corr, labels, True)
        bneg, _ = weighted_equiv(samples, te, base_corr, labels, False)
        row = {"tag": tag, **cfg, "population": stat,
               "val_best": float(payload.get("best_val", float("nan"))),
               "best_epoch": int(payload.get("epoch", -1)),
               "test_equiv_inference_faithful": mean, "test_ci": [lo, hi],
               "delta_vs_base": d_mean, "delta_ci": [d_lo, d_hi],
               "equiv_on_A_gt0": pos_acc, "n_A_gt0": pos_n,
               "equiv_on_A_lt0": neg_acc, "n_A_lt0": neg_n,
               "base_equiv_on_A_gt0": bpos, "base_equiv_on_A_lt0": bneg,
               "checkpoint": str(save)}
        results.append(row)
        print(f"[awr] {tag}: test equiv(推論忠実)={mean:.4f}[{lo:.4f},{hi:.4f}] "
              f"Δ vs 土台={d_mean:+.4f}[{d_lo:+.4f},{d_hi:+.4f}]")
        print(f"[awr]   A>0 の決定での一致率 {pos_acc:.4f}(n={pos_n}・土台{bpos:.4f}) / "
              f"A<0 {neg_acc:.4f}(n={neg_n}・土台{bneg:.4f})"
              f"  ←**この2つの開きが「選別が効いたか」**")
        (out_dir / "awr_sweep.json").write_text(
            json.dumps({"base": args.base, "labels": args.labels,
                        "split": {"seed": args.seed, "test_frac": args.test_frac},
                        "runs": results}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    print(f"\n-> {out_dir / 'awr_sweep.json'}")


if __name__ == "__main__":
    main()
