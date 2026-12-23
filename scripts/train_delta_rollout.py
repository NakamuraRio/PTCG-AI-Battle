#!/usr/bin/env python
"""層3: ロールアウト実測ラベルで残差Δだけを学習する（C5・T4）。

設計の骨子（関門2で確定する部分は `## 設計` に明記）
----------------------------------------------------
残差方策は `logits = alpha * normalize(teacher_score) + Δθ(board)` で、Δ=0 のとき
教師と厳密一致する。ここで学習するのは **Δ の最終ヘッド (`net.score`) だけ**で、
胴体（card_emb / entity encoder / candidate attention / history GRU / state_fuse）と
`teacher_alpha` / `teacher_beta` / `count_head` はすべて凍結する。

- 胴体凍結は指令書の要求。加えて `count_head` も凍結する理由: ラベルは k'=1 の決定
  しか覆っていないので、選択枚数を動かす根拠になるデータが無い。教師の枚数を
  そのまま使えば、ラベルの無い決定で枚数が変わる事故が構造的に起きない
- `teacher_alpha` を凍結する理由: これは「教師の自信の全体スケール」で、動かすと
  ラベルの無い全決定の挙動が一斉に変わる

損失（方策改善 + 教師へのKLアンカー）
------------------------------------
候補集合の上で、次の目的を最大化するのが狙い:

    max_π  E_π[Δ̃] − β · KL(π ‖ π_teacher)

閉形式の最適解は π* ∝ π_teacher · exp(Δ̃/β)。よって標的分布を

    p*_c ∝ softmax( alpha·t_norm_c + Δ̃_c / β )

とし、モデルの候補上 softmax との交差エントロピーを取る。**Δ̃=0 のとき p* は
教師そのものなので、最適解は Δ=0**。これが指令書の「有意差なし→Δ=0を教える」を
連続量として厳密に実現している部分である。

候補以外の選択肢には標的が無いので、Δ の L2 を薄く掛けて教師の順位から
勝手に離れないようにする（ラベルの無いところでは教師のまま、が既定であるべき）。

不変条件
--------
学習前の土台は必ず「Δ=0 ⇒ 教師と厳密一致」を通す（`--verify-only` で単体実行可）。
ここが崩れていたら、その上の学習・評価・提出は全部その上に積まれる。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

TRUNK_DEFAULT = "decks/HydrapplePathA/models/reading_pretrain/reading_pretrain_best.pt"


def build_residual_base(trunk_path: str, device: str = "cpu",
                        residual_gate: str = ""):
    """胴体チェックポイント → 残差土台（Δ最終層ゼロ・方策は教師と厳密一致）。

    移植の**後**にゼロ化する。順序を逆にすると移植で上書きされて Δ≠0 になる
    （`scripts/build_residual_base.py` と同じ規律）。
    """
    import torch
    import torch.nn as nn

    from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                                _pad_candidate_cont)

    payload = torch.load(trunk_path, map_location="cpu", weights_only=False)
    cfg = dict(payload["model_config"])
    cfg["residual_teacher"] = True
    cfg["teacher_dropout"] = 0.0
    cfg["residual_gate"] = residual_gate
    known = {f for f in ModelConfig.__dataclass_fields__}
    net = SoftDistillV3(ModelConfig(**{k: v for k, v in cfg.items() if k in known}))
    # 旧スキーマの胴体（v3.2）を新スキーマ（v3.5）のモデルへ読む。
    # 増えた入力列（候補オラクル・状態オラクル・デッキアウト）は**ゼロ埋め**され、
    # ゼロ列は寄与0なので**胴体の出力は1ビットも変わらない**。
    # `load_checkpoint` は内部でこれを通すが、こちらは自前で組んでいるので明示的に呼ぶ
    # （呼ばないと size mismatch で落ちる＝v3.5 で実際に踏んだ）。
    state = _pad_candidate_cont(payload["model"], net)
    missing, unexpected = net.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("teacher_")]
    if bad_missing or list(unexpected):
        raise SystemExit(f"胴体の構造が一致しません missing={bad_missing} "
                         f"unexpected={list(unexpected)}")
    for head in (net.score, net.count_head):
        last = [m for m in head if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return net.to(device).eval(), payload


def unfreeze_oracle_input_columns(net) -> list:
    """`candidate_proj` の**オラクル入力列だけ**を学習可能にする（G2b）。

    なぜ要るか: 旧胴体(v3.2)を v3.5 のモデルへ読むと、増えた入力列は
    `_pad_candidate_cont` に**ゼロ埋め**される。胴体を凍結したままだと
    **そのゼロは永久にゼロ**で、オラクル特徴 f1〜f5b は Δ ヘッドへ
    1ビットも届かない（実測: 末尾6列の絶対値合計 = 0.0・学習対象外）。
    「オラクル特徴を入れた」実験のはずが、配線が繋がっていない状態になる。

    ここでは**末尾のオラクル列だけ**に勾配を通し、既存の学習済み列は
    勾配マスクで完全に固定する（胴体の既存挙動は1ビットも変えない）。
    `candidate_proj` は候補枝→`fused`→`score` にしか効かず、`state` を通らないので、
    **`count_head` の出力は変わらない**（＝選択枚数は教師のまま）。
    `global_proj`（f6/山札）は `state` 経由で `count_head` に効くため**触らない**。
    """
    import torch
    from ptcg_rl.soft_distill_v3 import features as V3

    W = net.candidate_proj[0].weight
    nc = int(V3.CAND_ORACLE_DIM)
    mask = torch.zeros_like(W)
    mask[:, -nc:] = 1.0
    W.requires_grad_(True)
    W.register_hook(lambda g, m=mask: g * m)
    return [W]


def freeze_all_but_delta(net, scope: str = "head") -> list:
    """Δ 側以外を凍結し、学習対象パラメータを返す。

    scope="head" … `net.score` の MLP 全体（197,633パラメータ）
    scope="last" … `net.score` の**最終 Linear のみ**（257パラメータ）。
                   容量を落として「記憶しているだけ」なのかを切り分ける対照。
                   257パラメータでは7,600決定を覚えられない。
    """
    import torch.nn as nn
    for p in net.parameters():
        p.requires_grad_(False)
    if scope == "last":
        mods = [m for m in net.score if isinstance(m, nn.Linear)]
        target = mods[-1]
    else:
        target = net.score
    train = []
    for p in target.parameters():
        p.requires_grad_(True)
        train.append(p)
    return train


def split_by_opponent(recs: list[dict], holdout: list[str]):
    hs = set(holdout)
    tr = [r for r in recs if r["opponent"] not in hs]
    va = [r for r in recs if r["opponent"] in hs]
    return tr, va


def split_by_game(recs: list[dict], frac: float = 0.2, seed: int = 12345):
    """**試合単位**で分ける（相手はまたがない）。

    相手単位ホールドアウトが落ちたとき、「そもそも汎化しない」のか
    「相手をまたぐ汎化だけができない」のかを切り分けるための対照。
    決定単位で割ると同じ試合の決定が両側に漏れて楽観バイアスが出るので、
    必ず (相手, シード, 先後) の**試合**を単位にする。
    """
    import hashlib
    def is_holdout(r):
        key = f"{r['opponent']}_{r['seed']}_{r['side']}".encode()
        h = int(hashlib.sha1(key + str(seed).encode()).hexdigest()[:8], 16)
        return (h % 1000) < int(frac * 1000)
    tr = [r for r in recs if not is_holdout(r)]
    va = [r for r in recs if is_holdout(r)]
    return tr, va


# ---------------------------------------------------------------- 評価

def _split_adv(rec: dict):
    """候補ごとの対教師差を、プレイアウト番号の偶数側／奇数側で別々に返す。

    「伸び代が大きい決定」を選ぶのに使う推定と、そこでの利得を評価する推定を
    **別の標本から**取るための分割。同じ標本で選んで同じ標本で評価すると、
    ノイズで上振れした決定ばかりを集めることになり、利得が必ず大きく見える。
    """
    import statistics
    base = next((c for c in rec["candidates"] if c["rank"] == 0), None)
    if base is None:
        return None

    def halves(c):
        ev = [(o + 1) / 2 for j, o in enumerate(c["outcomes"])
              if o is not None and j % 2 == 0]
        od = [(o + 1) / 2 for j, o in enumerate(c["outcomes"])
              if o is not None and j % 2 == 1]
        return ev, od

    b_ev, b_od = halves(base)
    if not b_ev or not b_od:
        return None
    bm_ev, bm_od = statistics.fmean(b_ev), statistics.fmean(b_od)
    ev_adv: dict = {}
    od_adv: dict = {}
    for c in rec["candidates"]:
        ev, od = halves(c)
        if not ev or not od:
            continue
        ev_adv[int(c["rank"])] = statistics.fmean(ev) - bm_ev
        od_adv[int(c["rank"])] = statistics.fmean(od) - bm_od
    return (ev_adv, od_adv) if od_adv else None


def top_decile_recovery(picks, frac: float = 0.10) -> dict:
    """**伸び代が大きい決定だけ**での、Δの利得とオラクルの利得（＝回収率）。

    関門2の観点(b)。「正の利得の78%が上位1割の決定に集中している」ので、
    Δ がその小さな的を当てられるかが実利を決める。

    選定は偶数側の推定で行い、評価は奇数側で行う（選択と評価の独立性）。
    同じ標本で選んで評価すると必ず得に見えるので、この分離が要る。
    """
    import math
    import statistics
    rows = []
    for rec, pick_rank in picks:
        sp = _split_adv(rec)
        if sp is None:
            continue
        ev_adv, od_adv = sp
        if not ev_adv:
            continue
        sel_score = max(ev_adv.values())
        oracle_rank = max(ev_adv, key=lambda k: ev_adv[k])
        rows.append((sel_score, od_adv.get(pick_rank, 0.0),
                     od_adv.get(oracle_rank, 0.0)))
    if len(rows) < 20:
        return {"n": len(rows)}
    rows.sort(key=lambda x: -x[0])
    k = max(10, int(len(rows) * frac))
    top = rows[:k]

    def mci(xs):
        m = statistics.fmean(xs)
        se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
        return {"mean": m, "se": se, "ci95": [m - 1.96 * se, m + 1.96 * se]}

    model = mci([r[1] for r in top])
    oracle = mci([r[2] for r in top])
    return {"n_all": len(rows), "n_top": k, "frac": frac,
            "model_gain": model, "oracle_gain": oracle,
            "recovery_ratio": (model["mean"] / oracle["mean"]
                               if oracle["mean"] > 0 else None)}


def greedy_gain(net, recs: list[dict], tau2: dict, device: str,
                batch: int = 64, gate: str = "") -> dict:
    """**この Δ を使ったら実測で何pt得したか**を、ホールドアウト決定の上で測る。

    モデルが候補の中から選んだ手の実測勝率 − 教師の実選択の実測勝率。
    モデルは（ホールドアウトなので）この決定のアウトカムを一度も見ていないから、
    全プレイアウトを使って評価してよい（勝者の呪いは入らない）。

    これが 0 と区別できないなら、学習した Δ は実利を生んでいない。
    """
    import statistics

    from ptcg_rl.board_reading.layer3.dataset import encode_record
    from ptcg_rl.board_reading.layer3.targets import mean_se, paired_diff
    from ptcg_rl.soft_distill_v3.model import collate_v3

    import torch
    gains: list[float] = []
    devs: list[bool] = []
    picks: list = []
    dev_rate = 0
    off_cand = 0
    for i in range(0, len(recs), batch):
        chunk = recs[i:i + batch]
        samples = [encode_record(r, gate) for r in chunk]
        b = collate_v3(samples, device)
        with torch.no_grad():
            logits, _, _ = net(b)
        for j, r in enumerate(chunk):
            cand = [c for c in r["candidates"]]
            idx = [int(c["action"][0]) for c in cand]
            # 実際の推論は**全選択肢**の topk_stable なので、候補外へ出る率も測る。
            # そこへ出た手にはロールアウトの実測が無い＝利得を保証できない。
            n_opt = len(r["obs"]["select"]["option"])
            full = int(torch.argmax(logits[j, :n_opt]).item())
            if full not in idx:
                off_cand += 1
            z = logits[j, idx]
            pick = int(torch.argmax(z).item())
            base = next(c for c in cand if c["rank"] == 0)
            chosen = cand[pick]
            devs.append(chosen["rank"] != 0)
            picks.append((r, int(chosen["rank"])))
            if chosen["rank"] != 0:
                dev_rate += 1
                d = paired_diff(chosen, base)
                gains.append(mean_se(d)[0] if len(d) >= 3 else 0.0)
            else:
                gains.append(0.0)
    if len(gains) < 3:
        return {"n": len(gains)}
    import math
    mean = statistics.fmean(gains)
    se = statistics.stdev(gains) / math.sqrt(len(gains))
    out = {"n": len(gains), "mean_gain": mean, "se": se,
           "ci95": [mean - 1.96 * se, mean + 1.96 * se],
           "deviation_rate": dev_rate / len(gains),
           "off_candidate_rate": off_cand / len(gains)}
    # クラス別。tie_other は τ²=0 で Δ̃≡0 になる想定なので、ここでの逸脱率が
    # 高ければ「教えていない所へΔが漏れている」ことの警報になる。
    by_cls: dict[str, list[float]] = {}
    dev_cls: dict[str, int] = {}
    for r, g, d in zip(recs, gains, devs):
        by_cls.setdefault(r["cls"], []).append(g)
        dev_cls[r["cls"]] = dev_cls.get(r["cls"], 0) + int(d)
    # 関門2の観点(b): 伸び代上位1割の決定での回収率
    out["top_decile"] = top_decile_recovery(picks)
    out["by_class"] = {
        c: {"n": len(v), "mean_gain": statistics.fmean(v),
            "deviation_rate": dev_cls.get(c, 0) / len(v)}
        for c, v in sorted(by_cls.items())}
    return out


# ---------------------------------------------------------------- 学習

def run(args) -> None:
    import torch
    import torch.nn.functional as F

    from ptcg_rl.board_reading.layer3.dataset import (check_teacher_identity,
                                                      encode_record,
                                                      load_records)
    from ptcg_rl.board_reading.layer3.targets import estimate_tau2, targets_for
    from ptcg_rl.soft_distill_v3.model import collate_v3, normalize_teacher_scores

    device = args.device
    net, payload = build_residual_base(args.trunk, device, args.residual_gate)
    recs = load_records(args.data.split(","))
    print(f"[data] {len(recs)}レコード / trunk={args.trunk}")

    # --- 不変条件: Δ=0 の土台は教師と厳密一致するか ---
    ident = check_teacher_identity(net, recs, device, limit=args.verify_n,
                                   gate=args.residual_gate)
    print(f"[不変条件] Δ=0 の一致検査: {ident['n']}件中 不一致 {ident['mismatch']}")
    if ident["mismatch"]:
        print(json.dumps(ident["examples"], ensure_ascii=False, indent=1))
        raise SystemExit("Δ=0 で教師と一致していません。学習前に原因を潰すこと")
    if args.verify_only:
        return

    def _subsample_games(recs, frac, seed=777):
        """**試合単位**で train を間引く（学習曲線用）。決定単位で切ると
        同じ試合の決定が残って実質的なデータ量が落ちない。"""
        if frac >= 1.0:
            return recs
        import hashlib
        keep = set()
        for r in recs:
            keep.add((r["opponent"], r["seed"], r["side"]))
        sel = {k for k in keep
               if int(hashlib.sha1(f"{k}{seed}".encode()).hexdigest()[:8], 16) % 1000
               < int(frac * 1000)}
        return [r for r in recs
                if (r["opponent"], r["seed"], r["side"]) in sel]

    if args.holdout_mode == "game":
        tr, va = split_by_game(recs, args.holdout_frac, args.seed)
        holdout = [f"game-split {args.holdout_frac:.0%}"]
    else:
        holdout = [s for s in args.holdout.split(",") if s]
        tr, va = split_by_opponent(recs, holdout)
    if args.train_frac < 1.0:
        before = len(tr)
        tr = _subsample_games(tr, args.train_frac)
        print(f"[train-frac] {args.train_frac:.0%}: {before} -> {len(tr)} 決定")
    tau2 = estimate_tau2(tr)
    print(f"[split] train={len(tr)} / holdout={len(va)} ({holdout})")
    print(f"[tau2] {json.dumps({k: round(v, 5) for k, v in tau2.items()})}")

    train_params = freeze_all_but_delta(net, args.delta_scope)
    orc_params: list = []
    if args.train_oracle_cols:
        orc_params = unfreeze_oracle_input_columns(net)
        from ptcg_rl.soft_distill_v3 import features as _V3
        _eff = orc_params[0].shape[0] * int(_V3.CAND_ORACLE_DIM)
        print(f"[oracle] candidate_proj のオラクル入力列を解凍: "
              f"**実効 {_eff:,}パラメータ**（テンソル全体は "
              f"{orc_params[0].numel():,} だが勾配マスクで既存列は完全固定）")
    n_train = sum(p.numel() for p in train_params)
    n_total = sum(p.numel() for p in net.parameters())
    print(f"[freeze] 学習対象 {n_train:,} / 全 {n_total:,} パラメータ "
          f"({100*n_train/n_total:.2f}%)")

    groups = [{"params": train_params, "weight_decay": args.weight_decay}]
    if orc_params:
        # weight_decay=0: AdamW の減衰は勾配に関係なく効くので、マスクで勾配を
        # 止めた既存列まで削れてしまう。別グループにして減衰を切る。
        groups.append({"params": orc_params, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    alpha = float(net.teacher_alpha.detach())

    # G2b③: 証明済みリーサル場面の one-hot 標的。数式で決まる場面に測定ノイズ由来の
    # 縮小を掛ける理由が無いので、縮小連続アドバンテージではなく硬い標的を置く。
    lethal_map: dict[int, set] = {}
    if args.lethal_onehot_weight > 0:
        from ptcg_rl.board_reading.layer3.dataset import lethal_option_indices
        for i, r in enumerate(recs):
            li = lethal_option_indices(r)
            if li:
                lethal_map[id(r)] = li
        print(f"[lethal] 証明済みリーサルを含む決定: {len(lethal_map)} / {len(recs)}")

    def make_batch(chunk):
        samples = [encode_record(r, args.residual_gate) for r in chunk]
        b = collate_v3(samples, device)
        tg = [targets_for(r, tau2) for r in chunk]
        return b, tg

    net.train()
    step = 0
    hist = []
    for epoch in range(args.epochs):
        import random
        rng = random.Random(args.seed + epoch)
        order = list(range(len(tr)))
        rng.shuffle(order)
        ep_loss = ep_ce = ep_l2 = 0.0
        nb = 0
        for i in range(0, len(order), args.batch_size):
            chunk = [tr[j] for j in order[i:i + args.batch_size]]
            b, tg = make_batch(chunk)
            logits, _, _ = net(b)
            t_norm = normalize_teacher_scores(b.teacher_scores, b.candidate_mask,
                                              tie_eps=1e-6)
            base_logits = alpha * t_norm
            delta = logits - base_logits
            ce = logits.new_zeros(())
            n_used = 0
            for j, targets in enumerate(tg):
                if len(targets) < 2:
                    continue
                idx = torch.tensor([t.option_index for t in targets], device=device)
                adv = torch.tensor([t.adv_shrunk for t in targets], device=device,
                                   dtype=logits.dtype)
                # 標的の「教師事前分布」は本来 π_teacher であり、実際の π_teacher は
                # **安定ソートのタイブレーク付き決定的 argmax** である。
                # 完全同点で softmax(a_C) を使うと一様分布になり、教師の実選択が
                # 標的に入らない（＝Δがどちらを選んでも損失が同じ）。順位に沿った
                # 微小な段差を入れて、教師のタイブレークを標的へ写す。
                tb = -args.tie_break_eps * torch.tensor(
                    [float(t.rank) for t in targets], device=device,
                    dtype=logits.dtype)
                w = 1.0
                li = lethal_map.get(id(chunk[j]))
                hit = ([t for t in targets if t.option_index in li] if li else [])
                if hit:
                    # 証明済みリーサル: 縮小なしの one-hot（複数あれば等分）。重みも増やす
                    tgt = torch.zeros(len(targets), device=device, dtype=logits.dtype)
                    for t in hit:
                        tgt[targets.index(t)] = 1.0 / len(hit)
                    w = float(args.lethal_onehot_weight)
                else:
                    tgt = F.softmax(base_logits[j, idx] + tb + adv / args.beta, dim=-1)
                pred = F.log_softmax(logits[j, idx], dim=-1)
                ce = ce - w * (tgt * pred).sum()
                n_used += w
            ce = ce / max(1, n_used)
            l2 = (delta.pow(2) * b.candidate_mask.to(delta.dtype)).sum() \
                / b.candidate_mask.sum().clamp(min=1)
            loss = ce + args.l2_weight * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, args.grad_clip)
            opt.step()
            ep_loss += float(loss.detach())
            ep_ce += float(ce.detach())
            ep_l2 += float(l2.detach())
            nb += 1
            step += 1
        net.eval()
        gv = (greedy_gain(net, va, tau2, device, gate=args.residual_gate)
              if va else {"n": 0})
        gt = greedy_gain(net, tr[:args.gain_train_n], tau2, device,
                         gate=args.residual_gate)
        net.train()
        row = {"epoch": epoch, "loss": ep_loss / max(1, nb),
               "ce": ep_ce / max(1, nb), "l2": ep_l2 / max(1, nb),
               "holdout": gv, "train_sample": gt}
        hist.append(row)
        print(f"[ep{epoch}] loss={row['loss']:.4f} ce={row['ce']:.4f} "
              f"l2={row['l2']:.4f} | holdout gain="
              f"{gv.get('mean_gain', float('nan')):+.4f} "
              f"[{gv.get('ci95', [float('nan')]*2)[0]:+.4f},"
              f"{gv.get('ci95', [float('nan')]*2)[1]:+.4f}] "
              f"逸脱率={gv.get('deviation_rate', float('nan')):.1%} "
              f"候補外={gv.get('off_candidate_rate', float('nan')):.1%}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    net.eval()
    torch.save(net.checkpoint(
        source_trunk=args.trunk, layer3_config=vars(args),
        tau2=tau2, history=hist,
        note="layer3 residual delta trained on rollout-measured advantages",
    ), out)
    (out.parent / "train_report.json").write_text(json.dumps(
        {"config": vars(args), "tau2": tau2, "history": hist,
         "identity_check": ident, "n_train": len(tr), "n_holdout": len(va)},
        ensure_ascii=False, indent=1, default=str))
    print(f"保存: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/board_reading/rollout_labels/v1")
    ap.add_argument("--trunk", default=TRUNK_DEFAULT,
                    help="胴体の移植元。既定はフェーズ2の学習済み胴体")
    ap.add_argument("--holdout", default="mega_lucario,bc_rockets_mewtwo",
                    help="ホールドアウトに回す相手（相手単位で分割）")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="train を試合単位で間引く比率（学習曲線用）")
    ap.add_argument("--tie-break-eps", type=float, default=0.0,
                    help="標的の教師事前分布へ入れる順位ごとの段差。完全同点決定で "
                         "教師のタイブレーク（安定ソート＝小さいindex優先）を標的に "
                         "反映させる。0=従来（同点は一様分布＝教師の実選択が標的に入らない）")
    ap.add_argument("--residual-gate", default="",
                    help="Δを通す決定を限る述語名（例 labeled_contexts）。"
                         "指定するとゲート外は Δ×0＝教師と厳密一致になる")
    ap.add_argument("--train-oracle-cols", action="store_true",
                    help="candidate_proj のオラクル入力列だけを解凍する。"
                         "旧胴体を v3.5 で読むとこの列はゼロ埋め＆凍結で、"
                         "**オラクル特徴がΔヘッドへ一切届かない**ため")
    ap.add_argument("--lethal-onehot-weight", type=float, default=0.0,
                    help="証明済みリーサル場面(f4/f5b)に one-hot 標的を置く重み。0で無効")
    ap.add_argument("--delta-scope", choices=["head", "last"], default="head",
                    help="head=score MLP全体(197k) / last=最終Linearのみ(257)")
    ap.add_argument("--holdout-mode", choices=["opponent", "game"],
                    default="opponent",
                    help="opponent=相手単位（既定・最も厳しい汎化テスト） / "
                         "game=試合単位（相手はまたがない・対照実験用）")
    ap.add_argument("--holdout-frac", type=float, default=0.2,
                    help="--holdout-mode game のときのホールドアウト比率")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.05,
                    help="教師へのKLアンカーの強さ。小さいほどΔが教師を上書きしやすい")
    ap.add_argument("--l2-weight", type=float, default=0.01,
                    help="候補外も含めたΔのL2（ラベルの無い所では教師のまま、を保つ）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gain-train-n", type=int, default=512)
    ap.add_argument("--verify-n", type=int, default=None,
                    help="Δ=0一致検査に使う件数（既定は全件）")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--out", default="decks/HydrapplePathA/models/delta_rollout/delta_v1.pt")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
