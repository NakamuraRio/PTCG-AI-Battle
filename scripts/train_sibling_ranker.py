#!/usr/bin/env python
"""G1b: 兄弟終端盤面のランキング評価器（L2）を学習し、held-out 順位一致で判定する。

設計: docs/全体設計案_評価器中心.md §5-G1b / 夜間計画 docs/夜間自律運転_20260813.md §2-2,3

データ: scripts/gen_sibling_labels.py の出力（(根,決定化) グループ内の兄弟ペア）。
ペア (i,j): w_i > w_j（プレイアウト勝率）を正例とする Bradley-Terry。
    P(i ≻ j) = σ(f(B_i) − f(B_j))

エンコーダ3案（すべて同じ分割・同じペアで比較する）:
    hand  : 手作り盤面特徴（差分不要・両席対称に抽出）→ 小MLP
    frozen: 凍結 v3_5 の state h（相手手番視点・履歴なし）→ 線形ヘッド（h は凍結）
    value0: 学習なしのベースライン＝凍結 value_head の出力で順位づけ（参照点）

分割: **試合単位**（game_id のハッシュで train/val/test = 70/15/15）。
ヌル: **ラベルシャッフル**（グループ内で w を入れ替え）を同一設定で学習した対照。

判定（G1a/G1b 関門）: test の兄弟ペア順位一致率が、シャッフル学習の一致率を明確に超えること。
勝率単位の層別（|Δw| 別）も出す——微差ペアと大差ペアで一致率は当然違う。

使い方:
    .venv/bin/python scripts/train_sibling_ranker.py --arch hand
    .venv/bin/python scripts/train_sibling_ranker.py --arch frozen --device cuda:0
    .venv/bin/python scripts/train_sibling_ranker.py --arch hand --shuffle-labels
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

SIB_DIR = _REPO / "data/turn_eval/siblings/games"
OUT_DIR = _REPO / "results/turn_eval"


# ------------------------------------------------------------------ データ

def load_rows(limit_games: int = 0, dir_: Path | None = None) -> list[dict]:
    rows = []
    files = sorted((dir_ or SIB_DIR).glob("*.jsonl.gz"))
    if limit_games:
        files = files[:limit_games]
    for p in files:
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                rows += [json.loads(line) for line in f]
        except Exception:                               # noqa: BLE001
            # 生成中の書きかけファイルはスキップ（後で再ロードすれば入る）
            continue
    return rows


def winrate(outs) -> float | None:
    v = [o for o in outs if o is not None]
    return sum(v) / len(v) / 2 + 0.5 if v else None     # ±1 → [0,1]


def split_of(gid: int, fold: int = 0) -> str:
    """試合単位の5-fold。fold k をtest・(k+1)%5 をval・残りをtrain。"""
    h = int(hashlib.sha256(str(gid).encode()).hexdigest()[:8], 16) % 5
    if h == fold:
        return "test"
    if h == (fold + 1) % 5:
        return "val"
    return "train"


def build_pairs(rows: list[dict], shuffle_labels: bool, seed: int = 0,
                min_z: float = 2.0, fold: int = 0):
    """根レベルで有意な兄弟ペアだけを作る（G1a の実測への対処・2026-08-13）。

    G1a: 中央値|Δw|=0・縮退56%・2σ有意6.1% — det単位のペアは大半がノイズで、
    そのまま学習させると「マージン最適≠件数最適」で精度が0.5を割る事故を起こした。

    改修: 兄弟の同一性は first_action の順位 c_i（det をまたいで安定）。
    根 (game_id, root_index) ごとに D セッションの対になった差
    d_j = (out_i[j] − out_k[j])/2 を全部束ね（最大 D×m 本）、
    |d̄| > min_z·se の根レベルペアだけ採用。向きは d̄ の符号。
    学習・評価には各 det の盤面ペア（同じ det どうし＝CRN整合）を流す。

    shuffle_labels=True は根レベルで向きをコイントスに置き換えるヌル。
    """
    by_root: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("end_obs") is None:                    # ended_in_turn は盤面が無い
            continue
        by_root[(r["game_id"], r.get("_force_split", ""), r["root_index"],
                 r.get("seat", -1))][r["sibling"]].append(r)
    rng = random.Random(seed)
    pairs = {"train": [], "val": [], "test": []}
    n_root_pairs = n_sig = 0
    for (gid, forced, root, _seat), sibs in by_root.items():
        sp = forced or split_of(gid, fold)
        cs = sorted(sibs)
        for x in range(len(cs)):
            for y in range(x + 1, len(cs)):
                i, k = cs[x], cs[y]
                # det を揃えて対にする
                di = {r["det"]: r for r in sibs[i]}
                dk = {r["det"]: r for r in sibs[k]}
                common = sorted(set(di) & set(dk))
                ds: list[float] = []
                for d in common:
                    oi, ok = di[d]["outcomes"], dk[d]["outcomes"]
                    ds += [(a - b) / 2.0 for a, b in zip(oi, ok)
                           if a is not None and b is not None]
                if len(ds) < 8:
                    continue
                n_root_pairs += 1
                mean_d = sum(ds) / len(ds)
                var = sum((v - mean_d) ** 2 for v in ds) / (len(ds) - 1)
                se = math.sqrt(var / len(ds))
                if se == 0 or abs(mean_d) <= min_z * se:
                    continue
                n_sig += 1
                hi, lo = (i, k) if mean_d > 0 else (k, i)
                if shuffle_labels and rng.random() < 0.5:
                    hi, lo = lo, hi
                for d in common:
                    pairs[sp].append((di[d] if hi == i else dk[d],
                                      dk[d] if hi == i else di[d],
                                      abs(mean_d)))
    print(f"根レベルペア {n_root_pairs} → 有意(|z|>{min_z}) {n_sig}"
          f" ({n_sig/max(1,n_root_pairs)*100:.1f}%)")
    return pairs


# ------------------------------------------------------------------ エンコーダ

def _deck_ids() -> list[int]:
    import csv
    ids = sorted({int(r[0]) for r in csv.reader(
        open(_REPO / "decks/HydrapplePathA/deck.csv"))
        if r and r[0].strip().isdigit()})
    return ids


_DECK_IDS = _deck_ids()
_ID_POS = {cid: i for i, cid in enumerate(_DECK_IDS)}


def hand_features(obs: dict, me: int) -> np.ndarray:
    """手作り盤面特徴。視点 me（自分）から見た数値ベクトル。

    サイドは伏せ直す（枚数のみ・R2の漏れ教訓）。
    2026-08-13 夜間の目視検査で「兄弟の勝敗を分けるのは**誰を前に置くか**
    （献上・位置取り）」と判明したため、自分側の**カードID**を追加:
    前ポケモンの one-hot ＋ ベンチ構成の ID 別枚数（PathA の異なり札 ~20 種）。"""
    cur = obs.get("current") or {}
    ply = cur.get("players") or [{}, {}]

    def side(p: dict) -> list[float]:
        active = [c for c in (p.get("active") or []) if c]
        bench = [c for c in (p.get("bench") or []) if c]
        def hp(c):
            return float(c.get("hp", 0) or 0)
        def mx(c):
            return float(c.get("maxHp", 0) or 0)
        def en(c):
            return float(len(c.get("energies") or []))
        board = active + bench
        return [
            float(p.get("handCount", 0)), float(p.get("deckCount", 0)),
            float(len(p.get("prize") or [])),               # 残りサイド枚数のみ
            float(len(bench)),
            hp(active[0]) if active else 0.0,
            mx(active[0]) if active else 0.0,
            (hp(active[0]) / mx(active[0])) if active and mx(active[0]) else 0.0,
            en(active[0]) if active else 0.0,
            sum(hp(c) for c in board), sum(mx(c) for c in board),
            sum(en(c) for c in board),
            sum(1 for c in board if mx(c) and hp(c) / mx(c) < 0.34),
            float(len(p.get("discard") or [])),
        ]

    a, b = side(ply[me]), side(ply[1 - me])
    turn = float(cur.get("turn", 0))
    # 自分側のカードID: 前 one-hot ＋ ベンチ構成
    front = np.zeros(len(_DECK_IDS) + 1, dtype=np.float32)
    bench_mix = np.zeros(len(_DECK_IDS) + 1, dtype=np.float32)
    p_me = ply[me]
    act = [c for c in (p_me.get("active") or []) if c]
    if act:
        front[_ID_POS.get(int(act[0].get("id", 0) or 0), len(_DECK_IDS))] = 1.0
    for c in (p_me.get("bench") or []):
        if c:
            bench_mix[_ID_POS.get(int(c.get("id", 0) or 0), len(_DECK_IDS))] += 1.0
    return np.concatenate([
        np.asarray(a + b + [turn, 1.0], dtype=np.float32), front, bench_mix])


class HandRanker:
    """手作り特徴 + 小MLP の BT。"""

    def __init__(self, me_of, device: str = "cpu", hidden: int = 64):
        import torch
        import torch.nn as nn
        self.torch, self.me_of, self.device = torch, me_of, device
        dim = hand_features({"current": {"players": [{}, {}]}}, 0).shape[0]
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1),
        ).to(device)
        self.mu = np.zeros(dim, dtype=np.float32)
        self.sd = np.ones(dim, dtype=np.float32)

    def feats(self, rows):
        return np.stack([hand_features(r["end_obs"], self.me_of(r)) for r in rows])

    def fit_norm(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6

    def score(self, X):
        t = self.torch
        with t.no_grad():
            z = t.as_tensor((X - self.mu) / self.sd, device=self.device)
            return self.net(z).squeeze(-1).cpu().numpy()

    def train(self, tr_pairs, va_pairs, epochs=8, lr=1e-3, bs=256, log=print):
        t = self.torch
        Xa = self.feats([p[0] for p in tr_pairs])
        Xb = self.feats([p[1] for p in tr_pairs])
        self.fit_norm(np.concatenate([Xa, Xb], 0))
        Za = t.as_tensor((Xa - self.mu) / self.sd, device=self.device)
        Zb = t.as_tensor((Xb - self.mu) / self.sd, device=self.device)
        opt = t.optim.Adam(self.net.parameters(), lr=lr)
        n = len(tr_pairs)
        best = (0.0, None)
        for ep in range(epochs):
            perm = t.randperm(n, device=self.device)
            tot = 0.0
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                d = self.net(Za[idx]).squeeze(-1) - self.net(Zb[idx]).squeeze(-1)
                loss = t.nn.functional.softplus(-d).mean()   # -log σ(d)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            acc = self.pair_acc(va_pairs)
            log(f"  ep{ep} loss={tot/n:.4f} val_pair_acc={acc:.4f}")
            if acc > best[0]:
                best = (acc, {k: v.detach().clone()
                              for k, v in self.net.state_dict().items()})
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        return best[0]

    def pair_acc(self, pairs, by_gap=False):
        if not pairs:
            return float("nan")
        sa = self.score(self.feats([p[0] for p in pairs]))
        sb = self.score(self.feats([p[1] for p in pairs]))
        ok = (sa > sb)
        if not by_gap:
            return float(ok.mean())
        out = {}
        gaps = np.asarray([p[2] for p in pairs])
        for lo, hi, name in [(0, .13, "微差<0.13"), (.13, .26, "0.13-0.25"),
                             (.26, 1.01, "大差>=0.26")]:
            m = (gaps >= lo) & (gaps < hi)
            if m.any():
                out[name] = (float(ok[m].mean()), int(m.sum()))
        return float(ok.mean()), out


class FrozenHRanker(HandRanker):
    """凍結 v3_5 の state h（相手手番視点・履歴なし）+ 線形ヘッド。h はキャッシュする。"""

    def __init__(self, me_of, device: str = "cpu", ckpt: str | None = None,
                 head_hidden: int = 0):
        import torch
        import torch.nn as nn
        from ptcg_rl.board_reading.encode import FrozenEncoder
        self.torch, self.me_of, self.device = torch, me_of, device
        self.enc = FrozenEncoder(
            ckpt or str(_REPO / "decks/HydrapplePathA/models/g2/base_delta0.pt"),
            device=device)
        h_dim = int(self.enc.net.config.hidden_dim)
        if head_hidden:
            self.net = nn.Sequential(
                nn.Linear(h_dim, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, 1)).to(device)
        else:
            self.net = nn.Sequential(nn.Linear(h_dim, 1)).to(device)
        self.mu = np.zeros(h_dim, dtype=np.float32)
        self.sd = np.ones(h_dim, dtype=np.float32)
        self._cache: dict[int, np.ndarray] = {}
        self._val_cache: dict[int, float] = {}

    def feats(self, rows):
        from ptcg_rl.soft_distill_v3 import features as V3
        need = [r for r in rows if id(r) not in self._cache]
        if need:
            samples = []
            for r in need:
                obs = AL_mask(r["end_obs"])
                their = int(obs["current"]["yourIndex"])
                hist = V3.encode_history([], their)
                samples.append(V3.encode_observation_v3(obs, hist))
            hs, vs = self.enc.h_and_value(samples)
            for r, h, v in zip(need, hs, vs):
                self._cache[id(r)] = h
                self._val_cache[id(r)] = float(v)
        return np.stack([self._cache[id(r)] for r in rows])

    def value0(self, rows):
        self.feats(rows)
        # 相手手番視点の value なので符号を反転して「自分の価値」にする（H6の教訓）
        return np.asarray([-self._val_cache[id(r)] for r in rows])


def AL_mask(obs: dict) -> dict:
    import advantage_labels as AL
    return AL.mask_prizes(obs)


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=["hand", "frozen", "value0"], default="hand")
    ap.add_argument("--folds", type=int, default=1, help=">1 で試合単位CV")
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--limit-games", type=int, default=0)
    ap.add_argument("--band2-train", action="store_true",
                    help="帯II（band2_games/）を**訓練にのみ**追加する（G2差分検定）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = load_rows(args.limit_games)
    if args.band2_train:
        b2 = load_rows(0, SIB_DIR.parent / "band2_games")
        for r in b2:
            r["_force_split"] = "train"                # 検定は常に帯I側で行う
        print(f"帯II 追加(訓練のみ): {len(b2)} 行")
        rows = rows + b2
    if args.folds > 1:
        accs = []
        for fold in range(args.folds):
            pairs = build_pairs(rows, args.shuffle_labels, args.seed, fold=fold)
            if min(len(pairs[s]) for s in ("train", "val", "test")) == 0:
                continue
            def me_of(r):
                return 1 - int(r["end_obs"]["current"]["yourIndex"])
            if args.arch == "hand":
                rk = HandRanker(me_of, args.device)
            elif args.arch == "frozen":
                rk = FrozenHRanker(me_of, args.device, head_hidden=args.head_hidden)
            else:
                rk = FrozenHRanker(me_of, args.device)
                va0 = rk.value0([p[0] for p in pairs["test"]])
                vb0 = rk.value0([p[1] for p in pairs["test"]])
                accs.append(float((va0 > vb0).mean()))
                print(f"fold{fold} value0 acc={accs[-1]:.4f} n={len(pairs['test'])}")
                continue
            rk.train(pairs["train"], pairs["val"], epochs=args.epochs,
                     log=lambda s: None)
            acc = rk.pair_acc(pairs["test"])
            accs.append(float(acc))
            print(f"fold{fold} test acc={acc:.4f} n={len(pairs['test'])}")
        import statistics as st
        out = {"arch": args.arch, "folds": args.folds,
               "shuffle_labels": args.shuffle_labels, "seed": args.seed,
               "cv_accs": [round(a, 4) for a in accs],
               "cv_mean": round(st.mean(accs), 4),
               "cv_sd": round(st.stdev(accs), 4) if len(accs) > 1 else None}
        print(json.dumps(out, ensure_ascii=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(args.out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        return
    pairs = build_pairs(rows, args.shuffle_labels, args.seed)
    n_tr, n_va, n_te = (len(pairs[s]) for s in ("train", "val", "test"))
    print(f"rows={len(rows)} pairs train/val/test = {n_tr}/{n_va}/{n_te}"
          f" shuffle={args.shuffle_labels}")
    if min(n_tr, n_va, n_te) == 0:
        raise SystemExit("FAIL: ペアが足りない")

    # 視点: 終端観測は相手手番（yourIndex=相手）。自分= 1 - yourIndex
    def me_of(r):
        return 1 - int(r["end_obs"]["current"]["yourIndex"])

    t0 = time.time()
    if args.arch == "hand":
        rk = HandRanker(me_of, args.device)
        best_va = rk.train(pairs["train"], pairs["val"], epochs=args.epochs)
    elif args.arch == "frozen":
        rk = FrozenHRanker(me_of, args.device)
        best_va = rk.train(pairs["train"], pairs["val"], epochs=args.epochs)
    else:                                               # value0: 学習なし参照点
        rk = FrozenHRanker(me_of, args.device)
        va = rk.value0([p[0] for p in pairs["test"]])
        vb = rk.value0([p[1] for p in pairs["test"]])
        acc = float((va > vb).mean())
        print(json.dumps({"arch": "value0", "test_pair_acc": round(acc, 4),
                          "n_test": n_te}, ensure_ascii=False))
        return

    te_acc, by_gap = rk.pair_acc(pairs["test"], by_gap=True)
    out = {
        "arch": args.arch, "shuffle_labels": args.shuffle_labels,
        "seed": args.seed, "epochs": args.epochs,
        "n_pairs": {"train": n_tr, "val": n_va, "test": n_te},
        "best_val_pair_acc": round(best_va, 4),
        "test_pair_acc": round(te_acc, 4),
        "test_by_gap": {k: [round(v[0], 4), v[1]] for k, v in by_gap.items()},
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
