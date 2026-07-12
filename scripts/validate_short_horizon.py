#!/usr/bin/env python
"""H6 step1b 検証: 短地平線ターゲットが序中盤で最終勝敗より学習可能かを測る。

REQUIREMENTS §8.8.7の帰結。V_eot(最終勝率)は序中盤AUC0.63で本質的低信号。
仮説「序盤プランは最終勝敗をほぼ動かさないが、近未来のサイド/盤面前進は動かす」を、
clean holdout(encoder未見の新規Alakazam試合)で phase別AUC 比較して検証する。

ターゲット:
  won        = 最終勝敗（既存V_eot, ベースライン）
  short_prize= H手先までにサイドlead(=相手prize残−自prize残)が増えたか（近未来の実利）
  short_pot  = H手先までに state_value(prize0.75+盤面0.20+山0.05)が増えたか（密な近未来）

各ターゲットで value_head(state) を BCE 学習し、clean holdout の phase別AUCを出す。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

RAW_DIR = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw"


def prize_series(episode: dict) -> dict[int, tuple[int, int]]:
    """global turn -> (p0_prize残, p1_prize残)。prize数は公開情報なので片側obsで足りる。"""
    out: dict[int, tuple[int, int]] = {}
    steps = episode.get("steps") or []
    for st in steps:
        for agent in (0, 1):
            obs = (st[agent].get("observation") or {}) if agent < len(st) else {}
            cur = obs.get("current") or {}
            pl = cur.get("players") or []
            if len(pl) < 2:
                continue
            t = cur.get("turn")
            if t is None:
                continue
            p0 = len(pl[0].get("prize") or [])
            p1 = len(pl[1].get("prize") or [])
            out[int(t)] = (p0, p1)
    return out


def board_strength(episode_step_players, idx):  # unused placeholder
    return 0.0


def build_targets(samples, eot_idx, horizon: int):
    """end-of-turn 各局面に short_prize / won ラベルを付ける。

    lead_for_side(t) = (相手prize残 − 自prize残)。short_prize = 1 if lead(t+H相当) > lead(t)。
    t+H は「t より大きい記録済み turn のうち t+horizon 以上で最小」、無ければ最終turn。
    """
    # game_id -> prize_series（rawから）。必要な game のみ読む。
    need_games = {samples[i]["game_id"] for i in eot_idx}
    series: dict[int, dict[int, tuple[int, int]]] = {}
    for g in need_games:
        f = RAW_DIR / f"{g}.json"
        if not f.exists():
            continue
        try:
            series[g] = prize_series(json.load(open(f, encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue

    won, short_prize, keep = [], [], []
    for i in eot_idx:
        s = samples[i]
        g = s["game_id"]; side = int(s["side"]); t = int(s["turn"])
        ser = series.get(g)
        if not ser:
            continue
        turns = sorted(ser)
        def lead(tt):
            p0, p1 = ser[tt]
            return (p1 - p0) if side == 0 else (p0 - p1)
        if t not in ser:
            continue
        lead_now = lead(t)
        future = [tt for tt in turns if tt >= t + horizon]
        tt = future[0] if future else turns[-1]
        lead_fut = lead(tt)
        won.append(float(s["value"] > 0))
        short_prize.append(1.0 if lead_fut > lead_now else 0.0)
        keep.append(i)
    return keep, np.asarray(won), np.asarray(short_prize)


def _auc(scores, labels):
    from ptcg_rl.soft_distill_v3.iql import _auc as a
    return a(np.asarray(scores), np.asarray(labels))


def train_head(net_path, samples, train_idx, test_idx, labels_map, device, epochs=6):
    """value_head(state) を label(0/1) へ BCE 学習し、test の予測確率を返す。"""
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.veot import EndOfTurnValue, _collate_indices
    net, _ = load_checkpoint(net_path, device)
    model = EndOfTurnValue(net).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    idx = list(train_idx)
    import random as _r
    for ep in range(epochs):
        _r.Random(ep).shuffle(idx)
        for k in range(0, len(idx), 512):
            ch = idx[k:k + 512]
            b = _collate_indices(samples, ch, device)
            y = torch.as_tensor([labels_map[i] for i in ch], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(model.logit(b), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    from ptcg_rl.soft_distill_v3.veot import _predict_probs
    return _predict_probs(model, samples, list(test_idx), 512, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="data/human_replay/alakazam_v2/shard_*.pt")
    ap.add_argument("--new-ids", required=True)
    ap.add_argument("--init", default="decks/Alakazam/models/human_bc_v1.pt")
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--max-train-games", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.short_horizon import build_targets as build_sh
    from ptcg_rl.soft_distill_v3.veot import build_end_of_turn_indices

    samples = load_human_samples(args.glob)
    eot = build_end_of_turn_indices(samples)
    new_ids = {int(x) for x in Path(args.new_ids).read_text().split() if x.strip().isdigit()}

    test_eot = [i for i in eot if samples[i]["game_id"] in new_ids]
    train_pool = [i for i in eot if samples[i]["game_id"] not in new_ids]
    # train を game 単位で間引き（速度）
    import random as _r
    tg = sorted({samples[i]["game_id"] for i in train_pool}, key=str)
    _r.Random(0).shuffle(tg)
    keep_g = set(tg[:args.max_train_games])
    train_eot = [i for i in train_pool if samples[i]["game_id"] in keep_g]

    # ターゲット付与（train+test両方, Φ込み）
    ki_tr, tg_tr = build_sh(samples, train_eot, args.horizon)
    ki_te, tg_te = build_sh(samples, test_eot, args.horizon)
    print(f"train局面={len(ki_tr)} test(clean)局面={len(ki_te)} horizon={args.horizon}")
    for k in ("won", "short_prize", "short_pot"):
        print(f"  基底率 {k}: train={tg_tr[k].mean():.3f} test={tg_te[k].mean():.3f}")

    turns_te = np.asarray([int(samples[i]["turn"]) for i in ki_te])

    def phase_report(name, probs, labels):
        print(f"\n[{name}] 全AUC={_auc(probs, labels):.4f}")
        for lo, hi, nm in [(0, 4, '序'), (4, 8, '中'), (8, 99, '終')]:
            m = (turns_te >= lo) & (turns_te < hi)
            if m.sum() > 20:
                print(f"   {nm} turn{lo}-{hi-1}: n={int(m.sum()):4d} "
                      f"AUC={_auc(probs[m], labels[m]):.3f} base={labels[m].mean():.2f}")

    for tgt in ("won", "short_prize", "short_pot"):
        lab_map = {i: float(v) for i, v in zip(ki_tr, tg_tr[tgt])}
        probs = train_head(args.init, samples, ki_tr, ki_te, lab_map, args.device, args.epochs)
        title = {"won": "won(最終勝敗=既存)", "short_prize": "short_prize(近未来サイド前進)",
                 "short_pot": "short_pot(近未来Φ前進=盤面込み)"}[tgt]
        phase_report(title, probs, tg_te[tgt])


if __name__ == "__main__":
    main()
