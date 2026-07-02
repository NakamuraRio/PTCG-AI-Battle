"""PointerActorCritic 用の行動クローン(Behavioral Cloning) トレーナ。

rule-base が生成した教師サンプル (FeaturizedObs, label, value) を使い、
  - 方策損失: −平均 set_logprob（順序付き複数選択をティーチャーフォース）
  - 価値損失: MSE(V(h), 終端報酬)        ← critic も同時に温める
で本番方策 [PointerActorCritic] を温め、出力を `--init`/`--bc-checkpoint` に渡せる
state_dict 形式で保存する（[[il-rl-plan]] Phase1）。

旧 [il_pretrain.behavioral_cloning] は MaskedActorCritic 用で本番ポインタ方策には
繋がらないため、こちらが実体。
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as Fnn

from ..agents.pointer_policy import (PointerActorCritic, collate,
                                     set_logprob_entropy)
from ..data.expert_gen import to_featurized
from ..utils.logging import get_logger, TBLogger

log = get_logger("bc")


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _split(n: int, val_split: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    n_val = int(n * val_split)
    return idx[n_val:], idx[:n_val]


def _batch_loss(net: PointerActorCritic, batch_samples: list[dict], device: str,
                vf_coef: float, marwil_beta: float = 0.0,
                marwil_wclip: float = 20.0) -> tuple[torch.Tensor, dict]:
    """1ミニバッチの (合計損失, 統計) を返す。

    marwil_beta>0 で MARWIL 型のアドバンテージ重み付け模倣を行う:
      w_i = clamp(exp(beta * A_i), max), A_i = R_i - V(s_i)（criticをベースライン）
    勝ちに繋がった（=Aが正の）教師決定を強く、負け筋を弱く模倣し、純BC(=教師天井)を
    わずかに超える。beta=0 なら重み一様＝従来の純BC。STOPトークン付きラベルもそのまま学習。
    """
    fos, labels, values = [], [], []
    for s in batch_samples:
        fo, label, value = to_featurized(s)
        fos.append(fo)
        labels.append(label)
        values.append(value)
    b = collate(fos, device)
    logits, value_pred = net(b)  # [B,No], [B]
    val_target = torch.as_tensor(values, dtype=torch.float32, device=device)

    # 方策損失: 各サンプルの順序付き選択集合の log-prob（teacher forcing）
    lp_list: list[torch.Tensor] = []
    adv_list: list[torch.Tensor] = []
    n_lab = 0
    correct = 0
    for i, label in enumerate(labels):
        if not label:  # ラベル皆無（maxCount==0など）はスキップ
            continue
        lp, _ = set_logprob_entropy(logits[i], b.opt_mask[i], label)
        lp_list.append(lp)
        adv_list.append(val_target[i] - value_pred[i].detach())
        n_lab += 1
        # top-1 一致（最初の選択 vs masked argmax）。STOP見送りも label[0]==stop で測る
        if int(logits[i].argmax().item()) == label[0]:
            correct += 1

    if lp_list:
        lp_stack = torch.stack(lp_list)
        if marwil_beta > 0.0:
            adv = torch.stack(adv_list)
            w = torch.clamp(torch.exp(marwil_beta * adv), max=marwil_wclip)
            w = w / (w.mean() + 1e-8)  # 平均1に正規化（LRスケール不変）
        else:
            w = torch.ones_like(lp_stack)
        pol_loss = -(w * lp_stack).mean()
    else:
        pol_loss = logits.new_zeros(())

    val_loss = Fnn.mse_loss(value_pred, val_target)

    loss = pol_loss + vf_coef * val_loss
    stats = {
        "pol": float(pol_loss.item()),
        "val": float(val_loss.item()),
        "acc": correct / max(n_lab, 1),
        "val_mae": float((value_pred.detach() - val_target).abs().mean().item()),
        "n": n_lab,
    }
    return loss, stats


@torch.no_grad()
def _evaluate(net: PointerActorCritic, samples: list[dict], idx: np.ndarray,
              device: str, batch_size: int) -> dict:
    net.eval()
    tot_correct = tot_n = 0
    mae_sum = 0.0
    mae_n = 0
    for s in range(0, len(idx), batch_size):
        bs = [samples[j] for j in idx[s:s + batch_size]]
        _, st = _batch_loss(net, bs, device, vf_coef=0.0)
        tot_correct += st["acc"] * st["n"]
        tot_n += st["n"]
        mae_sum += st["val_mae"] * len(bs)
        mae_n += len(bs)
    net.train()
    return {"acc": tot_correct / max(tot_n, 1), "val_mae": mae_sum / max(mae_n, 1)}


def train_bc(samples: list[dict], hidden: int = 256, card_emb: int = 64,
             epochs: int = 15, batch_size: int = 256, lr: float = 1e-3,
             vf_coef: float = 0.5, val_split: float = 0.1, seed: int = 42,
             device: str = "auto", save_path: Optional[str] = None,
             tb_dir: Optional[str] = None, marwil_beta: float = 0.0,
             init_state: Optional[dict] = None) -> PointerActorCritic:
    if not samples:
        raise ValueError("教師サンプルが空。先に gen_expert_data.py を実行してください。")
    device = _resolve_device(device)
    net = PointerActorCritic(hidden=hidden, card_emb=card_emb).to(device).train()
    if init_state is not None:  # DAggerイテレーションで前段の重みから継続する場合
        net.load_state_dict(init_state)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tb = TBLogger(tb_dir) if tb_dir else None

    train_idx, val_idx = _split(len(samples), val_split, seed)
    log.info("BC開始: 総%d (train=%d val=%d) hidden=%d card_emb=%d device=%s",
             len(samples), len(train_idx), len(val_idx), hidden, card_emb, device)

    step = 0
    for ep in range(epochs):
        np.random.shuffle(train_idx)
        run = {"pol": 0.0, "val": 0.0, "acc": 0.0}
        nb = 0
        for s in range(0, len(train_idx), batch_size):
            bs = [samples[j] for j in train_idx[s:s + batch_size]]
            loss, st = _batch_loss(net, bs, device, vf_coef, marwil_beta=marwil_beta)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            for k in run:
                run[k] += st[k]
            nb += 1
            if tb:
                tb.log_scalar("bc/policy_loss", st["pol"], step)
                tb.log_scalar("bc/value_loss", st["val"], step)
                tb.log_scalar("bc/train_top1", st["acc"], step)
            step += 1
        ev = _evaluate(net, samples, val_idx, device, batch_size) if len(val_idx) else {}
        log.info("epoch %d/%d  pol=%.4f val=%.4f train_top1=%.3f | val_top1=%.3f val_mae=%.3f",
                 ep + 1, epochs, run["pol"] / max(nb, 1), run["val"] / max(nb, 1),
                 run["acc"] / max(nb, 1), ev.get("acc", float("nan")),
                 ev.get("val_mae", float("nan")))
        if tb and ev:
            tb.log_scalar("bc/val_top1", ev["acc"], step)
            tb.log_scalar("bc/val_mae", ev["val_mae"], step)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), save_path)
        log.info("BC重み保存 -> %s", save_path)
    if tb:
        tb.close()
    return net
