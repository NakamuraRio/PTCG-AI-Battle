#!/usr/bin/env python
"""R3: 表現の修理ライン。まずは【関門 G0】の学習曲線（データ律速か表現律速か）。

**この関門で答える問い**

第1ラウンドの勝者レシピ（`r16_lr0.003_wide` / LoRA / 土台 `g2/base_delta0.pt`）を
**訓練試合だけを削って**再学習し、test での

  * にげるの**再現率**（人間が逃げた決定でモデルも逃げた割合）
  * にげるの**偽陽性率**（人間が逃げなかった決定でモデルが逃げた割合）
  * equiv acc

を訓練量の関数として並べる。偽陽性が**下がり続ける**なら**データ律速**（人間試合の
追加収集が効く）、**横ばい**なら**表現律速**（入力に無い情報を条件にできていない）。

**設計上、絶対に守ること**

1. **test 22試合は不変**（seed 42・第1ラウンドと同一）。**val 18試合も不変**。
   削るのは train 72試合だけ。val を一緒に削ると「データ量」と「選択ノイズ」が
   混ざり、曲線の解釈ができなくなる。
2. `train()` は `split_by_game(samples, val_split, seed)` で内部分割するので、
   渡すサンプル列を減らすと val まで変わってしまう。よって
   **サンプル列は常に trainval 6,400決定そのまま**にし、`split_by_game` を
   実行中だけ差し替えて **index 列だけ**を絞る（`_fixed_split`）。
   凍結ファイル（`src/ptcg_rl/soft_distill_v3/**`）は1バイトも書き換えない。
3. **1試行では何も言えない**。25%＝18試合はどの18試合を引いたかで大きくぶれる。
   よって各割合を **R 回の抽選**で繰り返す。抽選は**入れ子**（同じ抽選seedなら
   25%集合 ⊂ 50%集合 ⊂ 100%集合）にして、割合間の差から抽選運を落とす。
   100% はデータが1通りしかないので、**torch seed だけを変えた R 本**を回す。
   これが「訓練の走りごとのノイズ」＝横ばい判定の物差しになる。
4. **等更新回数の対照**を持つ。epochs を固定したまま train を1/4にすると
   1エポックあたりの更新回数も1/4になり、「データが少ない」と「最適化が足りない」が
   混ざる。25% を epochs×4 で回す条件を別に置いて切り分ける。
5. 誤差は**試合単位ブートストラップ**。決定単位のCIは同一ターン内の相関で狭く出る
   （前ライン実測で有効nは1/5.6）。割合どうしの比較は**同じtest試合で対応をとる**。

出力は per-decision の生ベクトルまで残す（`--json` の `runs[].vectors`）。
集計をやり直せない報告は再現できない。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts"))

DATA_GLOB = "data/human_replay/pathA_user112/shard_*.pt"
BASE_CKPT = "decks/HydrapplePathA/models/g2/base_delta0.pt"

#: 第1ラウンドの勝者レシピ（`best.json` の `winner_config`）。ここは動かさない。
WINNER = {"r": 16, "lr": 3e-3, "targets": "wide",
          "epochs": 40, "patience": 6, "batch_size": 128,
          "weight_decay": 1e-4}
SPLIT = {"seed": 42, "test_frac": 0.20, "val_split": 0.20}


# ---------------------------------------------------------------------------
# 分割の固定
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _fixed_split(train_idx: list[int], val_idx: list[int]):
    """`train()` 内の `split_by_game` を、指定の index 列を返す関数に差し替える。

    凍結ファイルは書き換えない（実行中だけモジュール属性を差し替えて元に戻す）。
    `train()` は返ってきた train_idx を **in-place で shuffle する**ので、
    毎回コピーを返す。
    """
    from ptcg_rl.soft_distill_v3 import train as T

    original = T.split_by_game
    T.split_by_game = lambda samples, val_split, seed: (list(train_idx),
                                                        list(val_idx))
    try:
        yield
    finally:
        T.split_by_game = original


@contextlib.contextmanager
def _wide_cont(n_extra: int):
    """候補contの幅を **自プロセス内だけ** 広げる（親承認 Q-R3-001 = A）。

    `features.py` は1バイトも書き換えない。`model.py` / `collate_v3` は
    `V3.CANDIDATE_CONT_DIM` を**呼び出し時に属性として読む**ので（実測: import 時に
    値を束縛している箇所はリポジトリ内に無い）、実行中だけ属性を差し替えれば足りる。
    他プロセス（R1/R2/R4 が使っている旧幅の shard）には一切影響しない。

    土台 `base_delta0.pt` は旧幅の `candidate_proj` を持つが、`load_checkpoint` の
    `_pad_first_linear` が**末尾をゼロで埋めて**読む。ゼロ列は寄与0なので
    **土台の出力は1ビットも変わらない**（＝Δ=0 の教師同値性は保たれる）。
    """
    from ptcg_rl.soft_distill_v3 import features as V3

    original = V3.CANDIDATE_CONT_DIM
    V3.CANDIDATE_CONT_DIM = original + n_extra
    try:
        yield
    finally:
        V3.CANDIDATE_CONT_DIM = original


def canonical_split(samples: list[dict]) -> dict:
    """第1ラウンドと同一の train / val / test（試合単位・seed 42）。"""
    from run_human_lora_sweep import shared_split
    return shared_split(samples, SPLIT["seed"], SPLIT["test_frac"],
                        SPLIT["val_split"])


def games_of(samples: list[dict], indices: list[int]) -> list[int]:
    return sorted({int(samples[i]["game_id"]) for i in indices})


def nested_subset(train_games: list[int], frac: float, draw_seed: int
                  ) -> list[int]:
    """抽選seedごとに1つの順列を作り、先頭 k 試合を取る（＝入れ子の部分集合）。"""
    order = list(train_games)
    random.Random(draw_seed).shuffle(order)
    k = max(1, int(round(len(order) * frac)))
    return sorted(order[:k])


# ---------------------------------------------------------------------------
# test 側の測定（第1ラウンドの器具をそのまま import する。新しい指標は作らない）
# ---------------------------------------------------------------------------

def measure(net, samples: list[dict], test_idx: list[int], device: str) -> dict:
    """test の per-decision ベクトルを返す（集計は後段でやり直せるようにする）。"""
    from run_human_lora_sweep import (OPT_RETREAT, action_rates, equiv_correct,
                                      predict_selection)

    eq = equiv_correct(net, samples, test_idx, device, faithful=True)
    preds = predict_selection(net, samples, test_idx, device)
    rates = action_rates(samples, test_idx, preds)

    def chose_retreat(s, sel):
        return any(int(s["candidate_type_ids"][a]) == OPT_RETREAT for a in sel)

    model_ret = np.array(
        [1.0 if chose_retreat(samples[i], preds[p]) else 0.0
         for p, i in enumerate(test_idx)])
    return {"equiv": eq.tolist(), "model_retreat": model_ret.tolist(),
            "rates": rates}


def test_fixture(samples: list[dict], test_idx: list[int]) -> dict:
    """test 側の不変量（試合ID・にげるが候補に出たか・人間が逃げたか）。"""
    from run_human_lora_sweep import OPT_RETREAT

    avail, human, gid = [], [], []
    for i in test_idx:
        s = samples[i]
        types = [int(x) for x in s["candidate_type_ids"]]
        avail.append(1.0 if OPT_RETREAT in types else 0.0)
        human.append(1.0 if any(int(s["candidate_type_ids"][a]) == OPT_RETREAT
                                for a in s["selected"]) else 0.0)
        gid.append(int(s["game_id"]))
    return {"game_id": gid, "retreat_avail": avail, "retreat_human": human}


# ---------------------------------------------------------------------------
# 【G1】「逃げた後の盤面」を にげる候補へ足す（承認済み・Q-R3-001 = A / Q-R3-002 = A）
# ---------------------------------------------------------------------------
#
# **なぜ要るか**（事実H）: 決定の順は にげる → コスト支払い → SWITCH（194/194）。
# にげるを選ぶ時点で**誰が上がるかは2手先まで決まっていない**。ところが にげるの
# 良し悪しは「上がってきた駒が攻撃できるか」でほぼ決まる（事実G: 教師は にげたターンでも
# P(攻撃) ≥0.961）。**その情報は現在の入力に存在しない。**
#
# **自作しない。** 反実仮想盤面 `obs_with_my_active`（C1所有・D28）と脅威束縛
# `threat_bound`（C7所有・D27）と `retreat_loss_features`（board_reading線・検証済みだが
# **features.py には未配線**）を import して使う。
#
# **features.py は触らない**（親承認 Q-R3-001 = A）。幅は自プロセス内でだけ差し替える。

R3_RETREAT_DIM = 8
R3_COLS = ("can_attack_after", "best_dmg_after", "certain_ko_after",
           "min_threat_after", "safe_promotion_exists", "retreat_cost_cards",
           "ko_now_before", "has_unknown")
#: 列ごとの寄与を分けて報告するための束（親の条件）。
R3_GROUP_G = (0, 1, 2)      # 事実G由来（交代後に攻撃できるか）＝本案の主眼
R3_GROUP_THREAT = (3, 4, 6)  # 脅威側。F19 が「現在盤面では支持されない」とした系統
R3_GROUP_COST = (5,)         # 交換価値
R3_GROUP_GUARD = (7,)        # has_unknown


def retreat_features(obs: dict) -> np.ndarray:
    """にげる候補に付ける8列。にげられない盤面では全ゼロ。

    `has_unknown` が真のときは「確定」を主張する列（certain_ko_after /
    safe_promotion_exists）を **0 に倒す**（board_reading線 D33/D36 の運用規律）。
    保守側に倒すのであって、圏内だと断定するのではない。
    """
    from ptcg_rl.board_reading import attack_table as AT
    from ptcg_rl.board_reading import lethal_oracle as LO
    from ptcg_rl.board_reading import oracle_features as OF
    from ptcg_rl.board_reading import tier2_lethal as T2

    out = np.zeros(R3_RETREAT_DIM, dtype=np.float32)
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    if len(players) < 2:
        return out
    me = int(cur.get("yourIndex", 0))
    ps, op = players[me], players[1 - me]
    opp_active = (op.get("active") or [None])[0]

    # 交代**前**の被KO（差分を取れるようにするための基準）と未知フラグ
    unknown = False
    try:
        b0 = AT.threat_bound(obs)
        unknown = bool(b0.get("has_unknown"))
        out[6] = 1.0 if b0.get("ko_now") else 0.0
    except Exception:                                        # noqa: BLE001
        unknown = True

    ok, _why = T2.can_retreat(obs)
    if not ok:
        out[7] = 1.0 if unknown else 0.0
        return out

    # 損失側は検証済みの既存関数をそのまま使う（f10a_cards / f10c）
    try:
        rl = OF.retreat_loss_features(obs)
        out[5] = float(rl[2])                       # にげるコストで捨てる枚数
        out[1] = float(rl[4])                       # 交代後に出せる最大打点
    except Exception:                                        # noqa: BLE001
        unknown = True

    bench = [b for b in (ps.get("bench") or []) if b]
    best_dmg, min_threat, safe = 0, None, False
    for bi in range(len(bench)):
        try:
            nxt = T2.obs_with_my_active(obs, bi)
        except Exception:                                    # noqa: BLE001
            unknown = True
            continue
        if opp_active is not None:
            try:
                best_dmg = max(best_dmg, max(
                    (LO.damage_against(a, nxt, opp_active, False)
                     for a in LO.usable_attacks(nxt)), default=0))
            except Exception:                                # noqa: BLE001
                unknown = True
        try:
            bb = AT.threat_bound(nxt)
            unknown = unknown or bool(bb.get("has_unknown"))
            mx = bb.get("max_now")
            if mx is not None:
                min_threat = mx if min_threat is None else min(min_threat, mx)
            if not bb.get("ko_now"):
                safe = True
        except Exception:                                    # noqa: BLE001
            unknown = True

    out[0] = 1.0 if best_dmg > 0 else 0.0
    if min_threat is not None:
        out[3] = OF._clip1(float(min_threat) / OF.DMG_SCALE)
    if opp_active is not None and not unknown:
        hp = int(opp_active.get("hp", 0) or 0)
        out[2] = 1.0 if (hp > 0 and best_dmg >= hp) else 0.0
        out[4] = 1.0 if safe else 0.0
    out[7] = 1.0 if unknown else 0.0
    return out


def build_augmented(args) -> None:
    """人間112試合のサンプルへ、にげる候補の8列を足した版を作る。

    元の shard は**書き換えない**（R1/R2/R4 が同じファイルを使っている）。
    """
    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from run_human_lora_sweep import OPT_RETREAT, _raw_observation_index

    samples = load_human_samples(args.data)
    index = _raw_observation_index(args.deck_csv, args.raw_dir)
    print(f"[r3-g1] 生観測の索引 {len(index)} 件 / サンプル {len(samples)} 件")

    n_aug = n_miss = 0
    started = time.time()
    cache: dict[tuple, np.ndarray] = {}
    for s in samples:
        cont = np.asarray(s["candidate_cont"], dtype=np.float32)
        extra = np.zeros((cont.shape[0], R3_RETREAT_DIM), dtype=np.float32)
        types = [int(x) for x in s["candidate_type_ids"]]
        if OPT_RETREAT in types:
            key = (int(s["game_id"]), int(s["decision_index"]))
            obs = index.get(key)
            if obs is None:
                n_miss += 1
            else:
                if key not in cache:
                    cache[key] = retreat_features(obs)
                extra[types.index(OPT_RETREAT)] = cache[key]
                n_aug += 1
        s["candidate_cont"] = np.concatenate([cont, extra], axis=1)

    out = Path(args.aug_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "human_replay_v1", "samples": samples},
               out / "shard_0000.pt")
    nz = sum(1 for k, v in cache.items() if float(np.abs(v).sum()) > 0)
    print(f"[r3-g1] にげる候補を持つ決定 {n_aug} 件へ8列を付与"
          f"（生観測が引けなかった {n_miss} 件）/ うち非ゼロ {nz} 件 "
          f"/ {time.time() - started:.1f}秒 -> {out}")
    if n_miss:
        print(f"[r3-g1] ★警告: {n_miss} 件は特徴が全ゼロのまま（索引を引けず）")
    stats = {c: float(np.mean([v[i] for v in cache.values()]))
             for i, c in enumerate(R3_COLS)}
    print("[r3-g1] 列ごとの平均（にげるが候補に出た決定のみ）:")
    for c, v in stats.items():
        print(f"    {c:<24} {v:.4f}")


# ---------------------------------------------------------------------------
# 1本の学習
# ---------------------------------------------------------------------------

def run_one(tag: str, samples: list[dict], split: dict, keep_train: list[int],
            epochs: int, torch_seed: int, device: str, out_dir: Path,
            n_extra: int = 0) -> dict:
    from ptcg_rl.soft_distill_v3.lora import WIDE_TARGETS
    from ptcg_rl.soft_distill_v3.model import ModelConfig, load_checkpoint
    from ptcg_rl.soft_distill_v3.train import TrainConfig, train

    tv = split["trainval"]
    tv_samples = [samples[i] for i in tv]          # 6,400決定・常に不変
    # split["train"]/["val"] は samples 側の index。tv_samples 側へ写す。
    pos = {g: p for p, g in enumerate(tv)}
    keep = set(keep_train)
    train_local = [pos[i] for i in split["train"]
                   if int(samples[i]["game_id"]) in keep]
    val_local = [pos[i] for i in split["val"]]

    save = out_dir / f"{tag}.pt"
    cfg = TrainConfig(
        epochs=epochs, batch_size=WINNER["batch_size"], lr=WINNER["lr"],
        weight_decay=WINNER["weight_decay"], val_split=SPLIT["val_split"],
        seed=torch_seed, mode="hard", select_metric="equiv_acc",
        early_stop_patience=WINNER["patience"], lora_enabled=True,
        lora_r=WINNER["r"], lora_alpha=WINNER["r"] * 2,
        lora_targets=WIDE_TARGETS,
    )
    ctx = _wide_cont(n_extra) if n_extra else contextlib.nullcontext()
    started = time.time()
    with ctx:
        init_net, _ = load_checkpoint(BASE_CKPT, device)
        with _fixed_split(train_local, val_local):
            train(samples=tv_samples, model_cfg=ModelConfig(), train_cfg=cfg,
                  save_path=str(save), tb_dir=None, device=device,
                  init_net=init_net)
        net, payload = load_checkpoint(str(save), device)
        out = measure(net, samples, split["test"], device)
    out.update({
        "tag": tag, "epochs": epochs, "torch_seed": torch_seed,
        "n_train_games": len(keep_train), "n_train_decisions": len(train_local),
        "val_best": float(payload.get("best_val", float("nan"))),
        "best_epoch": int(payload.get("epoch", -1)),
        "minutes": (time.time() - started) / 60.0,
        "checkpoint": str(save),
    })
    return out


# ---------------------------------------------------------------------------
# 集計（試合単位ブートストラップ・割合どうしは対応をとる）
# ---------------------------------------------------------------------------

def _rates_from(vec_model: np.ndarray, avail: np.ndarray, human: np.ndarray,
                eq: np.ndarray, pos: np.ndarray) -> dict:
    a = avail[pos] > 0
    h = (human[pos] > 0) & a
    m = vec_model[pos]
    n_pos = float(h.sum())
    n_neg = float((a & ~h).sum())
    return {
        "equiv": float(eq[pos].mean()) if len(pos) else float("nan"),
        "recall": float(m[h].sum() / n_pos) if n_pos else float("nan"),
        "fp": float(m[a & ~h].sum() / n_neg) if n_neg else float("nan"),
    }


def bootstrap(fixture: dict, per_cond: dict, n_boot: int, seed: int) -> dict:
    """条件ごとの点推定と95%CI、および条件間の**対応のある差**。"""
    gid = np.array(fixture["game_id"])
    avail = np.array(fixture["retreat_avail"])
    human = np.array(fixture["retreat_human"])
    games = sorted(set(gid.tolist()))
    by_game = {g: np.flatnonzero(gid == g) for g in games}
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([by_game[games[p]] for p in
                             rng.integers(0, len(games), len(games))])
             for _ in range(n_boot)]
    allpos = np.arange(len(gid))

    point, dist = {}, {}
    for name, (mdl, eq) in per_cond.items():
        point[name] = _rates_from(mdl, avail, human, eq, allpos)
        rows = [_rates_from(mdl, avail, human, eq, d) for d in draws]
        dist[name] = {k: np.array([r[k] for r in rows])
                      for k in ("equiv", "recall", "fp")}

    def ci(arr):
        arr = arr[np.isfinite(arr)]
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    out = {"point": point,
           "ci": {n: {k: ci(v) for k, v in d.items()} for n, d in dist.items()},
           "paired_diff": {}}
    names = list(per_cond)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = {k: dist[b][k] - dist[a][k] for k in ("equiv", "recall", "fp")}
            out["paired_diff"][f"{b} - {a}"] = {
                k: {"mean": float(point[b][k] - point[a][k]),
                    "ci": ci(v),
                    "p_ge0": float(np.mean(v[np.isfinite(v)] >= 0))}
                for k, v in d.items()}
    return out


# ---------------------------------------------------------------------------
# 補助レンズ: にげるの「順位づけ」の良さ（閾値によらない）
# ---------------------------------------------------------------------------
#
# **なぜ追加するか**（指令書の判定表に対する注記。主判定は指令どおり再現率/偽陽性率）
#
# 指令書は「偽陽性が下がり続ける＝データ律速 / 横ばい＝表現律速」としているが、
# これは**再現率が固定されている場合の読み方**である。実際には訓練量を増やすと
# 再現率も偽陽性率も**同時に上がる**（モデル全体の にげる傾向が強くなるだけでも
# そうなる）。その場合、偽陽性率の増減は「識別が良くなったか」を意味しない。
#
# そこで、閾値に依らない量として **にげるの余白**
#   margin = logit(にげる候補) − max(にげる以外の候補)
# を全540決定で取り、人間が逃げた33件を正例としたときの **AUC** を見る。
# AUC が訓練量とともに伸び続けるならデータ律速、頭打ちなら表現律速。
# **これは指令書の主判定を置き換えるものではなく、併記する第2のレンズである。**

def retreat_margin(net, samples: list[dict], indices: list[int], device: str,
                   batch_size: int = 256) -> np.ndarray:
    """各決定の「にげるの余白」。にげるが候補に無い決定は nan。

    test の540決定はすべて MAIN・min_count=max_count=1・にげる候補ちょうど1件
    （実測）。よって余白の符号が そのまま argmax の選択に一致する。
    """
    import torch

    from ptcg_rl.soft_distill_v3.model import collate_v3
    from run_human_lora_sweep import OPT_RETREAT

    out = np.full(len(indices), np.nan)
    net.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = [samples[i] for i in indices[start:start + batch_size]]
            fwd = [{**s, "selected": list(s["teacher_selected"])} for s in chunk]
            logits, _, _ = net(collate_v3(fwd, device))
            for j, s in enumerate(chunk):
                types = [int(x) for x in s["candidate_type_ids"]]
                if OPT_RETREAT not in types:
                    continue
                a = types.index(OPT_RETREAT)
                row = logits[j, :len(types)]
                other = torch.cat([row[:a], row[a + 1:]])
                out[start + j] = float(row[a] - other.max())
    return out


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUC（同順位は0.5で数える）。"""
    pos, neg = score[label > 0], score[label <= 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    s = np.concatenate([pos, neg])[order]
    ranks[order] = np.arange(1, len(order) + 1, dtype=float)
    # 同値の平均順位
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def analyze_margins(args) -> None:
    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    payload = json.loads(Path(args.json).read_text())
    if args.aug:
        samples = load_human_samples(str(Path(args.aug_dir) / "shard_*.pt"))
        stack = _wide_cont(R3_RETREAT_DIM)
    else:
        samples = load_human_samples(args.data)
        stack = contextlib.nullcontext()
    split = canonical_split(samples)
    fixture = payload["fixture"]
    avail = np.array(fixture["retreat_avail"]) > 0
    human = np.array(fixture["retreat_human"]) > 0
    gid = np.array(fixture["game_id"])

    per_run: dict[str, np.ndarray] = {}
    with stack:
        for row in payload["runs"]:
            net, _ = load_checkpoint(row["checkpoint"], args.device)
            m = retreat_margin(net, samples, split["test"], args.device)
            per_run[row["tag"]] = m
            print(f"[r3-g0] margins {row['tag']}: "
                  f"AUC={_auc(m[avail], human[avail]):.4f}")

    conds = sorted({r["cond"] for r in payload["runs"]})
    # 走りをまたいで平均するときは**順位に直してから**平均する（余白のスケールは
    # 走りごとに違うので、生値の平均は意味を持たない）
    score: dict[str, np.ndarray] = {}
    for c in conds:
        tags = [r["tag"] for r in payload["runs"] if r["cond"] == c]
        pct = []
        for t in tags:
            v = per_run[t][avail]
            r = np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort")
            pct.append(r / max(len(v) - 1, 1))
        score[c] = np.mean(pct, axis=0)

    g = gid[avail]
    games = sorted(set(g.tolist()))
    by_game = {x: np.flatnonzero(g == x) for x in games}
    rng = np.random.default_rng(SPLIT["seed"])
    draws = [np.concatenate([by_game[games[p]] for p in
                             rng.integers(0, len(games), len(games))])
             for _ in range(args.n_boot)]
    lab = human[avail]
    out: dict = {"per_run_auc": {t: _auc(v[avail], human[avail])
                                 for t, v in per_run.items()},
                 "cond": {}, "paired_diff": {}}
    dist = {}
    for c in conds:
        dist[c] = np.array([_auc(score[c][d], lab[d]) for d in draws])
        f = np.isfinite(dist[c])
        out["cond"][c] = {
            "auc": _auc(score[c], lab),
            "ci": [float(np.percentile(dist[c][f], 2.5)),
                   float(np.percentile(dist[c][f], 97.5))],
            "n_runs": sum(1 for r in payload["runs"] if r["cond"] == c)}
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            d = dist[b] - dist[a]
            f = np.isfinite(d)
            out["paired_diff"][f"{b} - {a}"] = {
                "mean": out["cond"][b]["auc"] - out["cond"][a]["auc"],
                "ci": [float(np.percentile(d[f], 2.5)),
                       float(np.percentile(d[f], 97.5))],
                "p_ge0": float(np.mean(d[f] >= 0))}
    payload["margin_auc"] = out
    payload["margins"] = {t: v.tolist() for t, v in per_run.items()}
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False))
    print("\n===== にげるAUC（540決定・正例33・試合単位ブートストラップ） =====")
    for c in conds:
        r = out["cond"][c]
        print(f"  {c:<8} n_runs={r['n_runs']} AUC={r['auc']:.4f}"
              f"[{r['ci'][0]:.4f},{r['ci'][1]:.4f}]")
    print("===== 対応のある差 =====")
    for k, v in out["paired_diff"].items():
        print(f"  {k:<20} {v['mean']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]"
              f" P(≥0)={v['p_ge0']:.3f}")


def analyze_runlevel(args) -> None:
    """**走りを単位にした**集計（これが「データが効くか」の正しい単位）。

    ★ 自分の設計の誤りをここで直している（隠さず残す）。
    最初の集計は「条件ごとに走りをまたいで順位を平均した1本のスコア」を作って
    AUC を出していた。これは **5本のアンサンブル**であって、1本のモデルではない。
    しかも**アンサンブルは弱い条件ほど得をする**（25%の5本は互いに違う18試合を
    見ているので、平均すると実質もっと多くの試合を見たのと同じになる）。
    実測でその歪みは大きかった: 25% の AUC はアンサンブルだと 0.809、
    1本あたりの平均だと **0.732**。つまり最初の集計は
    **「データを増やしても変わらない」側へ系統的に偏っていた。**

    ここでは走りを単位にして、
      * 条件ごとの平均 ± 標準誤差（走り間のばらつきから）
      * **同じ rep 番号どうしの対応のある差**（rep r は 25/50/100% で
        torch seed も抽選seedも同じ・データは入れ子）
    を出す。試合単位ブートストラップは**訓練のばらつきを含まない**ので、
    条件間の比較にはこちらを使う。
    """
    payloads = [json.loads(Path(p).read_text()) for p in args.json.split(",")]
    runs, margins, fixture = [], {}, payloads[0]["fixture"]
    for p in payloads:
        runs.extend(p["runs"])
        margins.update(p.get("margins", {}))
    avail = np.array(fixture["retreat_avail"]) > 0
    human = np.array(fixture["retreat_human"])[avail] > 0

    def metrics(row):
        r = row["rates"]["retreat"]
        m = margins.get(row["tag"])
        return {"recall": r["recall"], "fp": r["false_positive"],
                "equiv": float(np.mean(row["equiv"])),
                "precision": (r["recall_hits"] / max(r["recall_hits"]
                                                     + r["fp_hits"], 1)),
                "auc": (_auc(np.array(m)[avail], human) if m is not None
                        else float("nan"))}

    KEYS = ("auc", "recall", "fp", "precision", "equiv")
    by_cond: dict[str, dict[int, dict]] = {}
    for row in runs:
        rep = int(row["tag"].rsplit("rep", 1)[1])
        by_cond.setdefault(row["cond"], {})[rep] = metrics(row)
    conds = sorted(by_cond)

    def mean_se(vals):
        v = np.array([x for x in vals if np.isfinite(x)])
        n = len(v)
        se = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        return {"mean": float(v.mean()), "se": se, "n": n,
                "ci": [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)]}

    out = {"per_cond": {c: {k: mean_se([m[k] for m in by_cond[c].values()])
                            for k in KEYS} for c in conds},
           "paired_by_rep": {},
           "per_run": {c: {str(r): by_cond[c][r] for r in sorted(by_cond[c])}
                       for c in conds}}
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            shared = sorted(set(by_cond[a]) & set(by_cond[b]))
            if len(shared) < 2:
                continue
            row = {}
            for k in KEYS:
                d = np.array([by_cond[b][r][k] - by_cond[a][r][k]
                              for r in shared])
                d = d[np.isfinite(d)]
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                row[k] = {"mean": float(d.mean()), "se": se, "n_pairs": len(d),
                          "ci": [float(d.mean() - 1.96 * se),
                                 float(d.mean() + 1.96 * se)],
                          "t": float(d.mean() / se) if se > 0 else float("inf")}
            out["paired_by_rep"][f"{b} - {a}"] = row

    Path(args.json.split(",")[0]).write_text(json.dumps(
        {**payloads[0], "runlevel": out}, ensure_ascii=False))
    print("\n===== 走りを単位にした学習曲線（平均 ± 走り間SE） =====")
    print(f"  {'条件':<8} {'n本':>3}  {'AUC':>20} {'再現率':>20} "
          f"{'偽陽性率':>20} {'適合率':>20}")
    for c in conds:
        p = out["per_cond"][c]
        def f(k):
            return f"{p[k]['mean']:.4f}±{p[k]['se']:.4f}"
        print(f"  {c:<8} {p['auc']['n']:>3}  {f('auc'):>20} {f('recall'):>20} "
              f"{f('fp'):>20} {f('precision'):>20}")
    print("\n===== 同じ rep 番号どうしの対応のある差（走りが単位・t は df=n-1） =====")
    for name, row in out["paired_by_rep"].items():
        print(f"  {name}  (n_pairs={row['auc']['n_pairs']})")
        for k in KEYS:
            v = row[k]
            print(f"     {k:<9} {v['mean']:+.4f} ± {v['se']:.4f} "
                  f"[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] t={v['t']:+.2f}")


def compare_conditions(args) -> None:
    """2つの条件（8列あり / なし）を **同じ torch seed どうしで**比べる。

    G0 で実測したとおり、同一設定でも torch seed だけで にげる再現率は
    0.182〜0.515 に振れる。**対応を取らない比較ではその分散に効果が埋もれる。**
    rep 番号は両条件で torch seed = 42+rep に対応しているので、
    d_i =（あり_i − なし_i）を取れば シード由来の分散はほぼ相殺される。
    """
    def _load(group: str) -> dict:
        """'a.json+b.json' のように + で繋いだ複数ファイルを1条件として束ねる。"""
        parts = [json.loads(Path(x).read_text()) for x in group.split("+")]
        merged = dict(parts[0])
        merged["runs"] = [r for p_ in parts for r in p_["runs"]]
        merged["margins"] = {k: v for p_ in parts
                             for k, v in p_.get("margins", {}).items()}
        return merged

    a_path, b_path = args.json.split(",")
    A, B = _load(a_path), _load(b_path)
    fixture = A["fixture"]
    avail = np.array(fixture["retreat_avail"]) > 0
    human = np.array(fixture["retreat_human"])[avail] > 0

    def table(P):
        # ★ rep 番号は条件をまたいで重複する（f025_rep5 と f100_rep5）。
        #   cond で絞らないと最後に読んだ条件で上書きされ、比較の土台が壊れる。
        out = {}
        for row in P["runs"]:
            if row.get("cond") != args.cond:
                continue
            rep = int(row["tag"].rsplit("rep", 1)[1])
            r = row["rates"]["retreat"]
            m = P.get("margins", {}).get(row["tag"])
            out[rep] = {
                "recall": r["recall"], "fp": r["false_positive"],
                "precision": r["recall_hits"] / max(r["recall_hits"] + r["fp_hits"], 1),
                "equiv": float(np.mean(row["equiv"])),
                "auc": (_auc(np.array(m)[avail], human) if m else float("nan")),
                "val_best": row["val_best"],
            }
        return out

    ta, tb = table(A), table(B)
    shared = sorted(set(ta) & set(tb))
    KEYS = ("auc", "recall", "fp", "precision", "equiv", "val_best")
    out = {"n_pairs": len(shared), "a": args.label_a, "b": args.label_b,
           "per_seed": {}, "paired": {}, "mean": {}}
    for k in KEYS:
        va = np.array([ta[r][k] for r in shared])
        vb = np.array([tb[r][k] for r in shared])
        d = vb - va
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out["mean"][k] = {args.label_a: float(va.mean()), args.label_b: float(vb.mean())}
        out["paired"][k] = {
            "mean": float(d.mean()), "se": se, "n": len(d),
            "ci": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
            "t": float(d.mean() / se) if se > 0 else float("inf"),
            "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum())}
    out["per_seed"] = {str(r): {args.label_a: ta[r], args.label_b: tb[r]}
                       for r in shared}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n===== {args.label_b} − {args.label_a}（同じ torch seed で対応・n={len(shared)}） =====")
    print(f"  {'指標':<10} {args.label_a:>10} {args.label_b:>10}   差 ± SE            t     優劣(本)")
    for k in KEYS:
        m, p = out["mean"][k], out["paired"][k]
        print(f"  {k:<10} {m[args.label_a]:>10.4f} {m[args.label_b]:>10.4f}   "
              f"{p['mean']:+.4f} ± {p['se']:.4f}  t={p['t']:+.2f}  "
              f"{p['n_better']}勝{p['n_worse']}敗")
    print(f"-> {args.out}")


def analyze_roc(args) -> None:
    """**判別**と**閾値**を分ける。

    再現率が伸びて偽陽性率が横ばいのとき、原因は2通りある。
      (a) 順位づけが良くなった（＝判別が改善＝データが効いている）
      (b) 順位は同じまま、にげるを選ぶ閾値だけが下がった（＝較正が動いただけ）
    `偽陽性率をそろえたときの再現率`（同一FPRでのTPR）が横ばいなら (b) である。
    """
    payload = json.loads(Path(args.json).read_text())
    fixture = payload["fixture"]
    avail = np.array(fixture["retreat_avail"]) > 0
    human = np.array(fixture["retreat_human"])[avail] > 0
    gid = np.array(fixture["game_id"])[avail]
    conds = sorted({r["cond"] for r in payload["runs"]})
    margins = {t: np.array(v)[avail] for t, v in payload["margins"].items()}

    def score_of(c):
        tags = [r["tag"] for r in payload["runs"] if r["cond"] == c]
        return np.mean([np.argsort(np.argsort(margins[t], kind="mergesort"),
                                   kind="mergesort") / (len(human) - 1)
                        for t in tags], axis=0)

    def tpr_at(score, lab, fpr_target):
        """負例側の上位 fpr_target 割合を切る閾値での TPR。"""
        neg = np.sort(score[~lab])[::-1]
        k = max(1, int(round(fpr_target * len(neg))))
        thr = neg[k - 1]
        return float((score[lab] >= thr).mean())

    games = sorted(set(gid.tolist()))
    by_game = {x: np.flatnonzero(gid == x) for x in games}
    rng = np.random.default_rng(SPLIT["seed"])
    draws = [np.concatenate([by_game[games[p]] for p in
                             rng.integers(0, len(games), len(games))])
             for _ in range(args.n_boot)]

    targets = [0.02, 0.05, 0.10]
    out: dict = {"tpr_at_fpr": {}, "paired_diff": {}, "operating_point": {}}
    dist: dict = {}
    for c in conds:
        s = score_of(c)
        out["tpr_at_fpr"][c] = {}
        dist[c] = {}
        for t in targets:
            dist[c][t] = np.array([tpr_at(s[d], human[d], t) for d in draws])
            out["tpr_at_fpr"][c][str(t)] = {
                "tpr": tpr_at(s, human, t),
                "ci": [float(np.percentile(dist[c][t], 2.5)),
                       float(np.percentile(dist[c][t], 97.5))]}
        rows = [r for r in payload["runs"] if r["cond"] == c]
        rec = [r["rates"]["retreat"]["recall"] for r in rows]
        fp = [r["rates"]["retreat"]["false_positive"] for r in rows]
        out["operating_point"][c] = {
            "recall_per_run": rec, "fp_per_run": fp,
            "recall_min_max": [min(rec), max(rec)],
            "fp_min_max": [min(fp), max(fp)],
            "precision": (float(np.mean(rec)) * 33
                          / max(float(np.mean(rec)) * 33
                                + float(np.mean(fp)) * 507, 1e-9))}
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            out["paired_diff"][f"{b} - {a}"] = {
                str(t): {"mean": (out["tpr_at_fpr"][b][str(t)]["tpr"]
                                  - out["tpr_at_fpr"][a][str(t)]["tpr"]),
                         "ci": [float(np.percentile(dist[b][t] - dist[a][t], 2.5)),
                                float(np.percentile(dist[b][t] - dist[a][t], 97.5))]}
                for t in targets}
    payload["roc"] = out
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False))

    print("\n===== 偽陽性率をそろえたときの再現率（判別だけを見る） =====")
    print("  条件      FPR=0.02            FPR=0.05            FPR=0.10")
    for c in conds:
        r = out["tpr_at_fpr"][c]
        print("  " + f"{c:<8} " + "  ".join(
            f"{r[str(t)]['tpr']:.3f}[{r[str(t)]['ci'][0]:.3f},{r[str(t)]['ci'][1]:.3f}]"
            for t in targets))
    print("\n===== 対応のある差 =====")
    for k, v in out["paired_diff"].items():
        print(f"  {k:<20} " + "  ".join(
            f"{v[str(t)]['mean']:+.3f}[{v[str(t)]['ci'][0]:+.3f},{v[str(t)]['ci'][1]:+.3f}]"
            for t in targets))
    print("\n===== 各条件の動作点（走りごとのばらつき） =====")
    for c in conds:
        o = out["operating_point"][c]
        print(f"  {c:<8} 再現率 {o['recall_min_max'][0]:.3f}〜"
              f"{o['recall_min_max'][1]:.3f}  偽陽性率 "
              f"{o['fp_min_max'][0]:.4f}〜{o['fp_min_max'][1]:.4f}  "
              f"適合率 {o['precision']:.3f}")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_GLOB)
    ap.add_argument("--out-dir",
                    default="decks/HydrapplePathA/models/human_v2/r3_g0_curve")
    ap.add_argument("--json", default="results/human_v2/r3_learning_curve.json")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--fractions", default="0.25,0.50,1.00")
    ap.add_argument("--equal-updates-reps", type=int, default=3,
                    help="25%%をepochs×4で回す等更新回数の対照の本数（0で無効）")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--only", default=None, help="タグ部分一致で絞る（スモーク用）")
    ap.add_argument("--build-aug", action="store_true",
                    help="にげる候補へ8列を足した shard を作る（元shardは無改変）")
    ap.add_argument("--aug", action="store_true",
                    help="8列つきの shard で学習する（幅は自プロセス内でのみ差し替え）")
    ap.add_argument("--aug-dir",
                    default="decks/HydrapplePathA/models/human_v2/r3_aug")
    ap.add_argument("--deck-csv", default="decks/HydrapplePathA/deck.csv")
    ap.add_argument("--raw-dir", default="data/human_replay/_raw_user112")
    ap.add_argument("--zero-cols", default=None,
                    help="この列名（カンマ区切り）を0に潰す。退化検定と列別の寄与に使う")
    ap.add_argument("--hand-dist", action="store_true",
                    help="README §4-3 の手の配分表（test の MAIN 決定・決定単位）")
    ap.add_argument("--compare", action="store_true",
                    help="--json A.json,B.json を同じ torch seed どうしで比較する")
    ap.add_argument("--cond", default="f100",
                    help="比較に使う条件（rep番号は条件をまたいで重複するため必須）")
    ap.add_argument("--label-a", default="v3_5")
    ap.add_argument("--label-b", default="aug8")
    ap.add_argument("--out", default="results/human_v2/r3_g1_compare.json")
    ap.add_argument("--runlevel", action="store_true",
                    help="走りを単位に集計する（--json はカンマ区切りで複数可）")
    ap.add_argument("--rep-start", type=int, default=0,
                    help="rep 番号の開始（追加の抽選を後から足すため）")
    ap.add_argument("--roc", action="store_true",
                    help="判別（順位）と閾値（較正）を分けて集計する")
    ap.add_argument("--margins", action="store_true",
                    help="学習済みチェックポイントから にげるAUC を追加集計する")
    args = ap.parse_args()

    if args.build_aug:
        build_augmented(args)
        return
    if args.margins:
        analyze_margins(args)
        return
    if args.roc:
        analyze_roc(args)
        return
    if args.runlevel:
        analyze_runlevel(args)
        return
    if args.compare:
        compare_conditions(args)
        return
    if args.hand_dist:
        hand_distribution(args)
        return

    from ptcg_rl.data.episode_convert import load_human_samples

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)

    n_extra = 0
    if args.aug:
        samples = load_human_samples(str(Path(args.aug_dir) / "shard_*.pt"))
        n_extra = R3_RETREAT_DIM
        if args.zero_cols:
            # 退化検定と列別の寄与。指定した列だけを0に潰す
            drop = [R3_COLS.index(c) for c in args.zero_cols.split(",")]
            for s_ in samples:
                s_["candidate_cont"][:, [-R3_RETREAT_DIM + i for i in drop]] = 0.0
            print(f"[r3-g1] 0に潰した列: {args.zero_cols}")
        print(f"[r3-g1] 8列つき shard で学習する（候補cont幅 +{n_extra}）")
    else:
        samples = load_human_samples(args.data)
    split = canonical_split(samples)
    train_games = games_of(samples, split["train"])
    fixture = test_fixture(samples, split["test"])
    print(f"[r3-g0] samples={len(samples)} | train {len(split['train'])}決定/"
          f"{len(train_games)}試合 val {len(split['val'])}決定/"
          f"{len(games_of(samples, split['val']))}試合 "
          f"test {len(split['test'])}決定/"
          f"{len(games_of(samples, split['test']))}試合")
    n_h = int(sum(fixture["retreat_human"]))
    n_a = int(sum(fixture["retreat_avail"]))
    print(f"[r3-g0] test のにげる: 候補に出た決定 {n_a} / 人間が逃げた {n_h} "
          f"→ 再現率の分母は {n_h} しかない（CIは広い）")

    plan: list[dict] = []
    for frac in [float(x) for x in args.fractions.split(",")]:
        for rep in range(args.rep_start, args.rep_start + args.reps):
            if frac >= 1.0:
                # データは1通り。torch seed だけ変えて「走りごとのノイズ」を測る
                keep = list(train_games)
            else:
                keep = nested_subset(train_games, frac, 1000 + rep)
            plan.append({"tag": f"f{int(round(frac * 100)):03d}_rep{rep}",
                         "cond": f"f{int(round(frac * 100)):03d}",
                         "frac": frac, "keep": keep,
                         "epochs": WINNER["epochs"], "torch_seed": 42 + rep})
    for rep in range(args.rep_start, args.rep_start + args.equal_updates_reps):
        keep = nested_subset(train_games, 0.25, 1000 + rep)
        plan.append({"tag": f"f025eq_rep{rep}", "cond": "f025eq", "frac": 0.25,
                     "keep": keep, "epochs": WINNER["epochs"] * 4,
                     "torch_seed": 42 + rep})
    if args.only:
        plan = [p for p in plan if args.only in p["tag"]]

    runs: list[dict] = []
    for i, p in enumerate(plan):
        print(f"\n===== [{i + 1}/{len(plan)}] {p['tag']} "
              f"train={len(p['keep'])}試合 epochs={p['epochs']} "
              f"torch_seed={p['torch_seed']} =====")
        row = run_one(p["tag"], samples, split, p["keep"], p["epochs"],
                      p["torch_seed"], args.device, out_dir, n_extra)
        row["cond"] = p["cond"]
        row["frac"] = p["frac"]
        row["train_game_ids"] = p["keep"]
        runs.append(row)
        r = row["rates"]["retreat"]
        print(f"[r3-g0] {p['tag']}: equiv={np.mean(row['equiv']):.4f} "
              f"recall={r['recall']} ({r['recall_hits']}/{r['recall_n']}) "
              f"fp={r['false_positive']:.4f} ({r['fp_hits']}/{r['fp_n']}) "
              f"val_best={row['val_best']:.4f}(ep{row['best_epoch']}) "
              f"{row['minutes']:.1f}分")
        Path(args.json).write_text(json.dumps(
            {"config": {"winner": WINNER, "split": SPLIT, "data": args.data,
                        "base": BASE_CKPT, "reps": args.reps,
                        "fractions": args.fractions},
             "fixture": fixture, "runs": runs}, ensure_ascii=False))

    # --- 集計 -------------------------------------------------------------
    per_cond: dict[str, tuple] = {}
    for cond in sorted({r["cond"] for r in runs}):
        rows = [r for r in runs if r["cond"] == cond]
        # 抽選をまたいだ「期待値」。個々の走りではなく条件を比べる
        mdl = np.mean([r["model_retreat"] for r in rows], axis=0)
        eq = np.mean([r["equiv"] for r in rows], axis=0)
        per_cond[cond] = (mdl, eq)
    stats = bootstrap(fixture, per_cond, args.n_boot, SPLIT["seed"])
    stats["n_runs_per_cond"] = {c: sum(1 for r in runs if r["cond"] == c)
                                for c in per_cond}
    payload = {"config": {"winner": WINNER, "split": SPLIT, "data": args.data,
                          "base": BASE_CKPT, "reps": args.reps,
                          "fractions": args.fractions,
                          "n_boot": args.n_boot},
               "fixture": fixture, "runs": runs, "stats": stats}
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False))

    print("\n===== 学習曲線（test・条件ごとの平均。誤差は試合単位ブートストラップ） =====")
    for cond in sorted(per_cond):
        p, c = stats["point"][cond], stats["ci"][cond]
        print(f"  {cond:<8} n_runs={stats['n_runs_per_cond'][cond]} "
              f"equiv={p['equiv']:.4f}[{c['equiv'][0]:.4f},{c['equiv'][1]:.4f}] "
              f"recall={p['recall']:.4f}[{c['recall'][0]:.4f},{c['recall'][1]:.4f}] "
              f"fp={p['fp']:.4f}[{c['fp'][0]:.4f},{c['fp'][1]:.4f}]")
    print("\n===== 対応のある差（同一test試合でペアを取る） =====")
    for name, d in stats["paired_diff"].items():
        print(f"  {name}")
        for k in ("equiv", "recall", "fp"):
            v = d[k]
            print(f"     {k:<7} {v['mean']:+.4f} "
                  f"[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] P(≥0)={v['p_ge0']:.3f}")
    print(f"\n-> {args.json}")




def hand_distribution(args) -> None:
    """README §4-3「手の配分表」。**test の MAIN 決定・決定単位**で出す。

    **母集団の注記（必ず添える）**: H2 のターン単位の配分表とは母集団が違う。
    ここは test 22試合の MAIN 決定 **948件**が分母であって、ターン数ではない。

    腕は15本あるので、**15本の平均（期待回数）**で出す。1本だけを載せると、
    G0/§8 で実測したとおり走りごとに大きく振れる量を1標本で語ることになる。
    """
    import torch

    from ptcg_rl.data.episode_convert import load_human_samples
    from ptcg_rl.eval.monitor import OPTION_TYPE_NAMES
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from run_human_lora_sweep import predict_selection

    aug = load_human_samples(str(Path(args.aug_dir) / "shard_*.pt"))
    plain = load_human_samples(args.data)
    split = canonical_split(plain)
    main_idx = [i for i in split["test"]
                if plain[i]["select_context_name"] == "MAIN"]
    print(f"[r3] test の MAIN 決定 {len(main_idx)} 件 / "
          f"{len({int(plain[i]['game_id']) for i in main_idx})}試合")

    def counts_from(preds, samples, idx):
        c: dict[int, float] = {}
        for p, i in enumerate(idx):
            for a in preds[p]:
                t = int(samples[i]["candidate_type_ids"][a])
                c[t] = c.get(t, 0.0) + 1.0
        return c

    out: dict[str, dict] = {}
    out["人間"] = counts_from([list(plain[i]["selected"]) for i in main_idx],
                              plain, main_idx)
    out["教師"] = counts_from([list(plain[i]["teacher_selected"]) for i in main_idx],
                              plain, main_idx)

    groups = [("v3_5(8列なし・15本平均)", plain, 0,
               [f"decks/HydrapplePathA/models/human_v2/r3_g0_curve/f100_rep{r}.pt"
                for r in range(15)]),
              ("aug8(8列あり・15本平均)", aug, R3_RETREAT_DIM,
               [f"decks/HydrapplePathA/models/human_v2/r3_g1/f100_rep{r}.pt"
                for r in range(15)])]
    for name, samples, n_extra, paths in groups:
        acc: dict[int, float] = {}
        ctx = _wide_cont(n_extra) if n_extra else contextlib.nullcontext()
        with ctx:
            for p_ in paths:
                net, _ = load_checkpoint(p_, args.device)
                c = counts_from(predict_selection(net, samples, main_idx,
                                                  args.device), samples, main_idx)
                for k, v in c.items():
                    acc[k] = acc.get(k, 0.0) + v / len(paths)
        out[name] = acc

    # 「盤面を作る手」と「番を終える手」（README §4-3 の指定）
    BUILD = (7, 8, 9, 10)          # PLAY / ATTACH / EVOLVE / ABILITY
    ENDING = (13, 14)              # ATTACK / END
    types = sorted({t for c in out.values() for t in c})
    cols = list(out)
    print("\n=== MAIN決定における「選んだ手」の分布（test 22試合・決定単位・分母948） ===")
    print(f"  {'手':<10}" + "".join(f"{c:>26}" for c in cols))
    for t in types:
        name = OPTION_TYPE_NAMES.get(t, str(t))
        print(f"  {name:<10}" + "".join(
            f"{out[c].get(t, 0.0):>18.1f}({100*out[c].get(t,0.0)/948:>5.1f}%)"
            for c in cols))
    for label, grp in (("盤面を作る手 計", BUILD), ("番を終える手 計", ENDING)):
        print(f"  {label:<10}" + "".join(
            f"{sum(out[c].get(t,0.0) for t in grp):>18.1f}"
            f"({100*sum(out[c].get(t,0.0) for t in grp)/948:>5.1f}%)"
            for c in cols))
    Path(args.out).write_text(json.dumps(
        {"population": "test 22試合の MAIN 決定 948件・決定単位。"
                       "H2 のターン単位の配分表とは母集団が違う。",
         "n_main_decisions": len(main_idx),
         "counts": {k: {OPTION_TYPE_NAMES.get(t, str(t)): v
                        for t, v in c.items()} for k, c in out.items()}},
        ensure_ascii=False, indent=1))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
