#!/usr/bin/env python
"""R1 ロールアウト裁定 — 人間の手を「答え」から「候補」へ降格する筋。

サブコマンド:
  g0   … 【関門 G0】人間モデルの上位1手が、教師の上位k候補に「入っていない」割合を測る。
         対戦は回さない。人間ログ8,030決定に教師スコアと人間モデルを通すだけ。

--------------------------------------------------------------------------
G0 が答える問い
--------------------------------------------------------------------------
ロールアウト裁定の候補集合は `教師の上位k ∪ 人間モデルの上位k` である。
もし人間モデルの上位1手が常に教師の上位k に入っているなら、候補集合は教師の
それと変わらず、**プレイアウトを足す意味が無い**（＝この筋は棄却できる）。

したがって測るのは 1 個の量:

    miss_rate(k) = P( 人間モデルの上位1手 ∉ 教師の上位k候補 )

**2つの条件で別々に出す**（README §6「同じ名前で条件の違う数字を並べない」）:

  index  … 教師スコア上位k個を「候補index」で取る素朴な定義
  equiv  … 教師スコア上位k個を「**相異なる同値グループ**」で取る定義（主）

equiv を主にする理由: 同名コピーが2枚並んでいるだけの候補は、プレイアウトを
2回打っても同じ局面にしかならない。裁定器が実際に区別すべき対象は同値グループ
であり、index 定義は「コピー違い」を対立として数え上げてしまう（前ライン F9 の型）。

**母集団も2つ出す**:
  all        … 全決定（n=8,030）
  contested  … 教師の相異なる同値グループが k+1 個以上ある決定だけ。
                k 個以下しか無い決定では miss は構造的に起こりえないので、
                all の分母に混ぜると k を上げるほど自動的に率が下がる

--------------------------------------------------------------------------
推論忠実条件（D7 / 前ライン H1 の作法をそのまま踏襲）
--------------------------------------------------------------------------
`collate_v3` は残差の count バイアスを `len(sample["selected"])` から作る。
シャードの `selected` は**人間の**選択なので、そのまま前向き計算に渡すと
推論時（`SoftDistillPolicy` は `selected = teacher.agent(obs)` を入れる）と
別の入力になる。よって前向き計算に渡す `selected` は `teacher_selected` へ
差し替える。差し替えるのは**入力だけ**で、突き合わせる正解は常に人間ラベル。

`teacher_scores` を必ずバッチに載せること（README §5）。載っていないと
`residual_teacher=True` の重みは**例外を出さずに**教師バイアスの無い別モデルに
なる。本スクリプトは載っていることを表明で検査する（`assert_teacher_on_batch`）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# option type（`src/ptcg_rl/eval/metrics.py` および `cg/api.py::OptionType` と同値。
# import 順・SDKの有無に依存しないよう定数で持つ）
OPT_PLAY, OPT_ATTACH, OPT_EVOLVE = 7, 8, 9
OPT_ABILITY, OPT_RETREAT, OPT_ATTACK, OPT_END = 10, 12, 13, 14
OPT_NAME = {0: "NUMBER", 1: "YES", 2: "NO", 3: "CARD", 4: "TOOL_CARD",
            5: "ENERGY_CARD", 6: "ENERGY", OPT_PLAY: "PLAY", OPT_ATTACH: "ATTACH",
            OPT_EVOLVE: "EVOLVE", OPT_ABILITY: "ABILITY", 11: "DISCARD",
            OPT_RETREAT: "RETREAT", OPT_ATTACK: "ATTACK", OPT_END: "END",
            15: "SKILL", 16: "SPECIAL_CONDITION"}

KIKI_CARD_ID = 140          # キチキギスex / Fezandipiti ex（`eval_human_lora.py:59` と同値）

DEFAULT_DATA = "data/human_replay/pathA_user112"
DEFAULT_MODEL = "decks/HydrapplePathA/models/human_lora/best.pt"
DEFAULT_BASE = "decks/HydrapplePathA/models/g2/base_delta0.pt"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_samples(data_dir: str) -> tuple[list[dict], dict]:
    import torch
    d = Path(data_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    samples: list[dict] = []
    for shard in sorted(d.glob("shard_*.pt")):
        payload = torch.load(shard, map_location="cpu", weights_only=False)
        samples.extend(payload["samples"])
    return samples, manifest


def stable_order(scores: np.ndarray) -> np.ndarray:
    """教師スコアの降順・同点は小さいindex優先（`model.topk_stable` と同規約）。"""
    return np.argsort(-scores, kind="stable")


def teacher_topk_equiv(order: np.ndarray, equiv: np.ndarray, k: int) -> set[int]:
    """教師順で上位から数えて**相異なる同値グループ** k 個を返す。"""
    out: list[int] = []
    seen: set[int] = set()
    for idx in order:
        e = int(equiv[idx])
        if e in seen:
            continue
        seen.add(e)
        out.append(e)
        if len(out) >= k:
            break
    return set(out)


def n_equiv_classes(equiv: np.ndarray) -> int:
    return len(set(int(x) for x in equiv))


def model_top1(net, samples: list[dict], device: str, batch_size: int = 256):
    """各決定について人間モデルの上位1手（候補index）を返す。

    併せて「教師スコアが実際にバッチへ載ったか」を全バッチで表明検査する。
    """
    import torch

    from ptcg_rl.soft_distill_v3.model import collate_v3, topk_stable

    top1 = np.full(len(samples), -1, dtype=np.int64)
    topk4: list[list[int]] = []
    pred_sets: list[list[int]] = []
    batches_checked = 0
    net.eval()
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            # 推論忠実条件: 前向き計算に渡す selected だけ教師の選択へ差し替える
            fwd = [{**s, "selected": list(s["teacher_selected"])} for s in chunk]
            batch = collate_v3(fwd, device)
            if batch.teacher_scores is None:
                raise RuntimeError(
                    "teacher_scores がバッチに載っていない。"
                    "residual_teacher=True の重みでは例外なく別モデルになる（README §5）")
            batches_checked += 1
            logits, count_logits, _ = net(batch)
            for j, sample in enumerate(chunk):
                n = len(sample["candidate_type_ids"])
                ranked = topk_stable(logits[j, :n], min(n, 16))
                top1[start + j] = ranked[0]
                topk4.append(ranked)
                # 参考: 枚数ヘッドを含めた通常の予測（equiv acc 再現の検算用）
                lo = max(0, int(sample["min_count"]))
                hi = min(int(sample["max_count"]), n, 4)
                mask = torch.zeros_like(count_logits[j], dtype=torch.bool)
                mask[lo:hi + 1] = True
                kk = int(count_logits[j].masked_fill(~mask, -1e9).argmax().item())
                pred_sets.append([] if kk <= 0 else topk_stable(logits[j, :n], kk))
    return top1, topk4, pred_sets, batches_checked


def game_bootstrap(game_ids: np.ndarray, flags: np.ndarray, mask: np.ndarray,
                   n_boot: int = 2000, seed: int = 0) -> dict:
    """試合単位ブートストラップで率と95%CIを返す。

    決定単位のブートストラップは同一ターン内の相関を無視して CI を過小評価する
    （README §6）。分母 `mask` も試合ごとに一緒に再標本化する。
    """
    idx_by_game: dict[int, np.ndarray] = {}
    for g in np.unique(game_ids):
        idx_by_game[int(g)] = np.where(game_ids == g)[0]
    games = list(idx_by_game)
    num = int(flags[mask].sum())
    den = int(mask.sum())
    if den == 0:
        return {"rate": None, "ci": [None, None], "num": 0, "den": 0,
                "n_games": len(games)}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    n_valid = 0
    for b in range(n_boot):
        picked = rng.integers(0, len(games), len(games))
        pos = np.concatenate([idx_by_game[games[p]] for p in picked])
        m = mask[pos]
        if m.sum() == 0:
            boots[b] = np.nan
            continue
        boots[b] = flags[pos][m].mean()
        n_valid += 1
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rate": num / den, "ci": [float(lo), float(hi)],
            "num": num, "den": den, "n_games": len(games),
            "boot_valid": n_valid}


def cmd_g0(args: argparse.Namespace) -> int:
    import torch

    from ptcg_rl.soft_distill_v3.model import load_checkpoint

    torch.set_num_threads(args.threads)

    samples, manifest = load_samples(args.data)
    print(f"[g0] samples={len(samples)} games={manifest['games']}")

    net, payload = load_checkpoint(args.model, "cpu")
    cfg = payload["model_config"]
    print(f"[g0] model={args.model} residual_teacher={cfg.get('residual_teacher')} "
          f"gate={cfg.get('residual_gate')!r}")
    if not cfg.get("residual_teacher"):
        raise RuntimeError("residual_teacher=False の重みでは G0 の前提が崩れる")

    top1, model_ranked, pred_sets, n_batches = model_top1(
        net, samples, "cpu", args.batch_size)
    print(f"[g0] forward done: {n_batches} バッチすべてで teacher_scores を確認")

    # ---- 器具の健全性チェック（G0 の本題は「意図したものを計算しているか」） ----
    # (1) 教師スコアの順位1位 == 教師が実際に選んだ手 か（単一選択の決定に限る）
    rank1_match = 0
    rank1_den = 0
    # (2) 人間モデルの equiv acc を best.json の test_faithful と突き合わせる
    test_games = set()
    bj = Path(args.model).with_suffix(".json")
    best_meta = json.loads(bj.read_text()) if bj.exists() else {}
    if best_meta:
        test_games = set(int(g) for g in best_meta["split"]["test_game_ids"])
    equiv_hits: list[float] = []
    equiv_games: list[int] = []

    n = len(samples)
    game_ids = np.empty(n, dtype=np.int64)
    miss_index = {k: np.zeros(n, dtype=bool) for k in (1, 2, 3, 4)}
    miss_equiv = {k: np.zeros(n, dtype=bool) for k in (1, 2, 3, 4)}
    contest_index = {k: np.zeros(n, dtype=bool) for k in (1, 2, 3, 4)}
    contest_equiv = {k: np.zeros(n, dtype=bool) for k in (1, 2, 3, 4)}
    union_size = {k: np.zeros(n, dtype=np.int64) for k in (1, 2, 3, 4)}
    human_label_rank = np.full(n, -1, dtype=np.int64)   # 人間の実ラベルの教師順位
    model_rank = np.full(n, -1, dtype=np.int64)         # 人間モデル上位1手の教師順位
    ctx_name: list[str] = []
    top1_opt = np.zeros(n, dtype=np.int64)
    top1_card = np.zeros(n, dtype=np.int64)
    t_top1_opt = np.zeros(n, dtype=np.int64)   # 教師の1位候補の手の種類
    all_mask = np.ones(n, dtype=bool)

    for i, s in enumerate(samples):
        game_ids[i] = int(s["game_id"])
        ts = np.asarray(s["teacher_scores"], dtype=np.float32)
        equiv = np.asarray(s["equiv_ids"], dtype=np.int64)
        types = np.asarray(s["candidate_type_ids"], dtype=np.int64)
        srcs = np.asarray(s["candidate_source_card_ids"], dtype=np.int64)
        nc = len(types)
        order = stable_order(ts)
        t_sel = list(s["teacher_selected"])
        if int(s["min_count"]) == 1 and int(s["max_count"]) == 1 and len(t_sel) == 1:
            rank1_den += 1
            rank1_match += int(int(order[0]) == int(t_sel[0]))

        m1 = int(top1[i])
        top1_opt[i] = int(types[m1])
        top1_card[i] = int(srcs[m1])
        t_top1_opt[i] = int(types[int(order[0])])
        ctx_name.append(str(s.get("select_context_name", "?")))

        # 教師順位（equiv グループ単位の順位）
        eq_order: list[int] = []
        seen: set[int] = set()
        for idx in order:
            e = int(equiv[idx])
            if e not in seen:
                seen.add(e)
                eq_order.append(e)
        rank_of_class = {e: r for r, e in enumerate(eq_order)}
        model_rank[i] = rank_of_class[int(equiv[m1])]
        h_sel = list(s["selected"])
        if h_sel:
            human_label_rank[i] = rank_of_class[int(equiv[h_sel[0]])]

        # 人間モデル側も「相異なる同値グループ」で上位k
        m_eq_order: list[int] = []
        m_seen: set[int] = set()
        for idx in model_ranked[i]:
            e = int(equiv[idx])
            if e not in m_seen:
                m_seen.add(e)
                m_eq_order.append(e)

        n_classes = len(eq_order)
        for k in (1, 2, 3, 4):
            union_size[k][i] = len(set(eq_order[:k]) | set(m_eq_order[:k]))
        for k in (1, 2, 3, 4):
            topk_idx = set(int(x) for x in order[:k])
            miss_index[k][i] = m1 not in topk_idx
            contest_index[k][i] = nc > k
            topk_eq = set(eq_order[:k])
            miss_equiv[k][i] = int(equiv[m1]) not in topk_eq
            contest_equiv[k][i] = n_classes > k

        if test_games and int(s["game_id"]) in test_games:
            pred = pred_sets[i]
            same = (tuple(sorted(int(equiv[j]) for j in pred))
                    == tuple(sorted(int(equiv[j]) for j in h_sel)))
            equiv_hits.append(float(same))
            equiv_games.append(int(s["game_id"]))

    ctx_arr = np.array(ctx_name)

    result: dict = {
        "meta": {
            "purpose": "R1 関門G0: 人間モデルの上位1手が教師の上位k候補に入っていない割合",
            "data_dir": args.data,
            "n_decisions": n,
            "n_games": int(len(np.unique(game_ids))),
            "samples_sha256_manifest": manifest.get("samples_sha256"),
            "model": args.model,
            "model_sha256": sha256(args.model),
            "condition": "推論忠実（前向き計算の selected を teacher_selected へ差し替え）",
            "teacher_scores_on_batch": True,
            "n_batches_checked": n_batches,
            "note_population": (
                "母集団は人間ログ112試合・本人席の全決定。対戦を回した値ではない。"),
        },
        "instrument_checks": {},
        "miss_rate": {},
        "rank_histogram": {},
        "by_context": {},
        "conflict_profile": {},
    }

    # ---- 器具チェック ----
    result["instrument_checks"]["teacher_score_rank1_equals_teacher_choice"] = {
        "num": rank1_match, "den": rank1_den,
        "rate": rank1_match / rank1_den if rank1_den else None,
        "note": "min_count==max_count==1 の決定のみ。1.0 でなければ教師順位の定義が疑わしい",
    }
    if equiv_hits:
        arr = np.array(equiv_hits)
        gid = np.array(equiv_games)
        chk = game_bootstrap(gid, arr.astype(bool), np.ones(len(arr), dtype=bool),
                             n_boot=2000, seed=0)
        result["instrument_checks"]["equiv_acc_test_faithful"] = {
            "acc": float(arr.mean()), "ci": chk["ci"], "n": int(len(arr)),
            "n_games": int(len(set(equiv_games))),
            "best_json_test_faithful_acc": best_meta.get("test_faithful", {}).get("acc"),
            "note": "best.json の test_faithful.acc と一致すれば、載せ方・読み方が正しい",
        }

    # ---- 主指標 ----
    for k in (1, 2, 3, 4):
        for label, miss, contest in (("equiv", miss_equiv, contest_equiv),
                                     ("index", miss_index, contest_index)):
            result["miss_rate"][f"k{k}_{label}_all"] = game_bootstrap(
                game_ids, miss[k], all_mask, seed=k)
            result["miss_rate"][f"k{k}_{label}_contested"] = game_bootstrap(
                game_ids, miss[k], contest[k], seed=100 + k)

    # ---- 教師順位のヒストグラム（k を全部一度に見せる） ----
    for name, ranks in (("model_top1", model_rank), ("human_label", human_label_rank)):
        cnt = Counter(int(r) for r in ranks if r >= 0)
        tot = sum(cnt.values())
        result["rank_histogram"][name] = {
            "n": tot,
            "counts": {str(r): cnt[r] for r in sorted(cnt)},
            "share": {str(r): cnt[r] / tot for r in sorted(cnt)},
        }

    # ---- 文脈別（k=2,3,4 の equiv 条件・contested 分母） ----
    for k in (2, 3, 4):
        rows = {}
        for c in sorted(set(ctx_name)):
            m = (ctx_arr == c) & contest_equiv[k]
            if m.sum() == 0:
                continue
            rows[c] = game_bootstrap(game_ids, miss_equiv[k], m, seed=200 + k)
        result["by_context"][f"k{k}_equiv_contested"] = rows

    # ---- 対立の中身（人間モデルが選んだ手の種類）----
    for k in (2, 3, 4):
        conflict = miss_equiv[k] & contest_equiv[k]
        by_opt = Counter(OPT_NAME.get(int(o), f"OPT{int(o)}")
                         for o in top1_opt[conflict])
        by_card = Counter(int(c) for c in top1_card[conflict])
        retreat = int(((top1_opt == OPT_RETREAT) & conflict).sum())
        kiki = int(((top1_card == KIKI_CARD_ID) & conflict).sum())
        result["conflict_profile"][f"k{k}"] = {
            "n_conflict": int(conflict.sum()),
            "by_option_type": dict(by_opt.most_common()),
            "retreat_conflicts": retreat,
            "kiki_conflicts": kiki,
            "top_source_cards": {str(c): v for c, v in by_card.most_common(12)},
            "retreat_total_in_population": int((top1_opt == OPT_RETREAT).sum()),
            "kiki_total_in_population": int((top1_card == KIKI_CARD_ID).sum()),
        }
        # 何を何に置き換えようとしているか（教師の1位 → 人間モデルの1位）
        cross = Counter(
            (OPT_NAME.get(int(a), f"OPT{int(a)}"), OPT_NAME.get(int(b), f"OPT{int(b)}"))
            for a, b in zip(t_top1_opt[conflict], top1_opt[conflict]))
        result["conflict_profile"][f"k{k}"]["teacher_top1_to_model_top1"] = {
            f"{a}->{b}": v for (a, b), v in cross.most_common(15)}

    # ---- 候補集合の大きさ（プレイアウト本数の見積りに直結する） ----
    disputed = miss_equiv[1]     # 人間モデル1位 ≠ 教師1位（同値グループ単位）
    n_games_pop = int(len(np.unique(game_ids)))
    result["candidate_set_size"] = {
        "definition": ("教師の上位k同値グループ ∪ 人間モデルの上位k同値グループ。"
                       "この個数だけプレイアウトの枝が要る"),
        "disputed_decisions": int(disputed.sum()),
        "disputed_share": float(disputed.mean()),
        "disputed_per_game": float(disputed.sum() / n_games_pop),
        "decisions_per_game": float(n / n_games_pop),
    }
    for k in (1, 2, 3, 4):
        us = union_size[k]
        result["candidate_set_size"][f"k{k}"] = {
            "mean_all": float(us.mean()),
            "mean_disputed_only": float(us[disputed].mean()),
            "hist_all": {str(v): int((us == v).sum()) for v in sorted(set(us.tolist()))},
            "branches_per_game_all": float(us.sum() / n_games_pop),
            "branches_per_game_disputed_only": float(us[disputed].sum() / n_games_pop),
        }

    # ---- にげる を人間モデルが1位に置いた決定だけを取り出した内訳 ----
    ret = top1_opt == OPT_RETREAT
    result["retreat_focus"] = {
        "n_model_top1_is_retreat": int(ret.sum()),
        "teacher_rank_of_that_retreat": {
            str(r): int(((model_rank == r) & ret).sum())
            for r in sorted(set(int(x) for x in model_rank[ret]))},
        "note": ("人間モデルが1位に置いた にげる が、教師の同値グループ順位で何位にあるか。"
                 "順位が低いほどプレイアウトでしか裁定できない対立になる"),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"[g0] wrote {out}")

    # ---- 標準出力サマリ ----
    print("\n===== 器具チェック =====")
    ic = result["instrument_checks"]
    r = ic["teacher_score_rank1_equals_teacher_choice"]
    print(f"教師スコア1位 == 教師の選択: {r['num']}/{r['den']} = {r['rate']}")
    if "equiv_acc_test_faithful" in ic:
        e = ic["equiv_acc_test_faithful"]
        print(f"equiv acc(test/推論忠実): {e['acc']:.4f} "
              f"[{e['ci'][0]:.4f},{e['ci'][1]:.4f}] n={e['n']} "
              f"/ best.json={e['best_json_test_faithful_acc']}")

    print("\n===== miss_rate: 人間モデル上位1手が教師上位kに入っていない割合 =====")
    print(f"{'条件':28s} {'率':>8s} {'95%CI':>20s} {'num/den':>14s}")
    for k in (1, 2, 3, 4):
        for label in ("equiv", "index"):
            for pop in ("all", "contested"):
                key = f"k{k}_{label}_{pop}"
                v = result["miss_rate"][key]
                if v["rate"] is None:
                    continue
                print(f"{key:28s} {v['rate']:8.4f} "
                      f"[{v['ci'][0]:.4f},{v['ci'][1]:.4f}] "
                      f"{v['num']:6d}/{v['den']:6d}")
    print("\n===== 教師順位ヒストグラム（equiv グループ単位）=====")
    for name in ("model_top1", "human_label"):
        h = result["rank_histogram"][name]
        top = {r: h["share"][r] for r in list(h["share"])[:6]}
        print(f"{name:12s} n={h['n']:5d} " +
              " ".join(f"rank{r}={s:.3f}" for r, s in top.items()))
    return 0


# =====================================================================
# 裁定器本体（関門 G1）
# =====================================================================
#
# 親裁定（2026-08-12）で確定した設計:
#   Q-R1-001 = A … 裁定するのは**対立決定のみ**（人間モデル1位 ≠ 教師1位・同値グループ単位）。
#                   非対立決定は教師の手をそのまま通す。＝プレイアウト0本で教師と厳密一致
#   Q-R1-002 = A … **単一選択の決定のみ**。複数選択（`maxCount>1`）は裁定対象外
#   Q-R1-003 = A … **k=1**。教師の1位 vs 人間モデルの1位の一騎打ち（2枝）
#   追加       … 同点は**教師側に倒す**（覆すに足る差があるときだけ人間側を採る）
#
# R2 が発見した器具の欠陥2件への対処:
#   L1 サイド漏れ … 決定化で見えた `prize` を方策へ渡す前に `None` へ戻す
#                   （`advantage_labels.mask_prizes` を流用）。さらに**サイド取り決定は
#                   裁定対象から外す**（候補が全て area=6。伏せ札はどのindexも情報的に
#                   等価で、優位が出ても実戦で再現できない）
#   L2 残余乱数 … 決定化以外の乱数が残る。よって**ヌル腕（教師の手 vs 教師の手）を
#                 裁定器そのものに通して偽陽性率を出す**（`nullarm` サブコマンド）
#
# ★ 近似であることの明示（親の指示）:
#   これは**一段先読み**である。時点 t で候補を打ち分けた後は、**両候補とも t 以降を
#   教師で打ち切る**。したがって測っているのは Q^teacher(s, a) であり、
#   「人間モデルを以降も使い続けたときの価値」ではない。
#
# ★ 特権情報の明示:
#   決定化（`search_begin`）に**相手の真のデッキリスト**を使う。実戦の提出物では
#   使えない情報である。したがって本実装が測るのは**上限性能**であって、
#   そのまま提出できるものではない（親の指示「実験と提出を分ける」）。

ARBITER_CTX_SKIP_PRIZE = 6      # AreaType.PRIZE


def _is_prize_decision(obs: dict) -> bool:
    """候補が全て相手/自分のサイド（area=6）を指す決定か。"""
    sel = obs.get("select") or {}
    opts = sel.get("option") or []
    if not opts:
        return False
    n_prize = 0
    for o in opts:
        area = o.get("area")
        if area is None:
            area = o.get("inPlayArea")
        if area is not None and int(area) == ARBITER_CTX_SKIP_PRIZE:
            n_prize += 1
    return n_prize == len(opts)


def _played_kind(obs: dict, action: list[int]) -> tuple[str, int]:
    """打った手の「種類」と「札」。手の配分表（README §4-3）の材料。"""
    sel = obs.get("select") or {}
    opts = sel.get("option") or []
    if not action or action[0] >= len(opts):
        return ("NONE", 0)
    o = opts[int(action[0])]
    typ = int(o.get("type", 0))
    # source は features._source_ref と同じ規約でたどるほど厳密でなくてよい。
    # 配分表で見たいのは「どの札を出したか」なので、手札/場のカードidを拾う
    card = 0
    for key in ("cardId", "id"):
        if o.get(key) is not None:
            card = int(o[key])
            break
    return (OPT_NAME.get(typ, f"OPT{typ}"), card)


class MoveRecorder:
    """`run_carrier` の hook として使い、**選択を変えずに**打った手を数えるだけの器具。

    教師腕にもこれを噛ませることで、両腕の手の配分を**同じ数え方**で出せる。
    hook は常に None を返すので試合の進行には一切影響しない
    （退化検定と同じ性質: 影響が無いことは `identical` フラグで実測される）。
    """

    def __init__(self) -> None:
        self.kinds: Counter = Counter()
        self.cards: Counter = Counter()
        self.main_kinds: Counter = Counter()

    def observe(self, obs: dict, action: list[int]) -> None:
        kind, card = _played_kind(obs, action)
        self.kinds[kind] += 1
        if card:
            self.cards[str(card)] += 1
        if int((obs.get("select") or {}).get("context", -1)) == 0:
            self.main_kinds[kind] += 1

    def __call__(self, view):
        self.observe(view.obs, list(view.chosen))
        return None

    def as_dict(self) -> dict:
        return {"kinds": dict(self.kinds), "main_kinds": dict(self.main_kinds),
                "cards": dict(self.cards)}


class ArbiterStats:
    def __init__(self) -> None:
        self.decisions = 0
        self.ineligible_multi = 0
        self.ineligible_nopts = 0
        self.ineligible_prize = 0
        self.agreed = 0            # 人間モデル1位 == 教師1位 → プレイアウト不要
        self.disputed = 0          # 裁定にかけた決定
        self.overrode = 0          # 人間側を採用した決定
        self.no_signal = 0         # プレイアウトが成立せず教師へ倒した
        self.adv_values: list[float] = []
        self.fork_seconds = 0.0
        self.decision_seconds: list[float] = []
        self.fork_stats = None

    def as_dict(self) -> dict:
        import statistics
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("adv_values", "decision_seconds", "fork_stats")}
        ds = self.decision_seconds
        d["n_adv"] = len(self.adv_values)
        d["adv_mean"] = (sum(self.adv_values) / len(self.adv_values)
                         if self.adv_values else None)
        d["decision_sec_max"] = max(ds) if ds else None
        d["decision_sec_median"] = statistics.median(ds) if ds else None
        d["decision_sec_total"] = sum(ds)
        if self.fork_stats is not None:
            d["fork_stats"] = dict(self.fork_stats.__dict__)
        return d


class RolloutArbiter:
    """`carrier.run_carrier` の hook として使う裁定器。

    返り値 None は「教師の手をそのまま打つ」。list を返すとその手を強制する。
    """

    def __init__(self, net, my_deck, opp_deck, rollout_teacher, opp_factory,
                 m: int = 32, threshold: float = 0.0, seed: int = 0,
                 max_decisions: int = 600, null_arm: bool = False,
                 device: str = "cpu", history_events: int = 96,
                 sigma_mult: float = 2.0):
        from ptcg_rl.soft_distill_v3 import features as V3
        self.V3 = V3
        self.net = net
        self.my_deck = list(my_deck)
        self.opp_deck = list(opp_deck)
        self.rollout_teacher = rollout_teacher
        self.opp_factory = opp_factory
        self.m = int(m)
        self.threshold = float(threshold)
        # 親の指示（R2 の SNR 実測を受けて）: 「Â>0 なら人間の手」ではなく
        # 「Â が SE の sigma_mult 倍を超えたときだけ人間の手」。同点は教師側。
        # SE は対応差 d_j の標本sdから決定ごとに推定する（m と実際の欠測を反映）。
        self.sigma_mult = float(sigma_mult)
        self.seed = int(seed)
        self.max_decisions = int(max_decisions)
        self.null_arm = bool(null_arm)
        self.device = device
        self.tracker = V3.HistoryTracker(max_events=history_events)
        self.stats = ArbiterStats()
        self.trace: list[dict] = []
        self.moves = MoveRecorder()

    def reset(self) -> None:
        self.tracker.reset()

    # -- 人間モデルの上位1手（G0 と同一経路: 推論忠実・teacher_scores 必須） --
    def _model_top1(self, view) -> tuple[int, np.ndarray]:
        import torch

        from ptcg_rl.soft_distill_v3.model import collate_v3, topk_stable

        history = self.tracker.observe(view.obs)
        sample = self.V3.encode_observation_v3(view.obs, history)
        sample["selected"] = list(view.chosen)          # 推論忠実（教師の選択）
        sample["teacher_scores"] = np.asarray(view.scores, dtype=np.float32)
        batch = collate_v3([sample], self.device)
        if batch.teacher_scores is None:
            raise RuntimeError("teacher_scores がバッチに載っていない（README §5）")
        with torch.no_grad():
            logits, _, _ = self.net(batch)
        n = view.n_options
        return int(topk_stable(logits[0, :n], 1)[0]), \
            np.asarray(sample["equiv_ids"], dtype=np.int64)

    def _stand(self, view):
        """教師の手をそのまま通す（配分表に記録してから None を返す）。"""
        self.moves.observe(view.obs, list(view.chosen))
        return None

    def __call__(self, view):
        import time
        t0 = time.perf_counter()
        st = self.stats
        st.decisions += 1

        # 履歴は**全決定で**進める（本番の SoftDistillPolicy と同じ規約）。
        # ここを対立決定だけにすると入力が本番と別物になる。
        try:
            top1, equiv = self._model_top1(view)
        except Exception:                                       # noqa: BLE001
            return self._stand(view)

        # --- 適格性（Q-R1-002 / R2 の L1） ---
        if view.n_options < 2:
            st.ineligible_nopts += 1
            return self._stand(view)
        if int(view.max_count) != 1 or int(view.min_count) != 1 or len(view.chosen) != 1:
            st.ineligible_multi += 1
            return self._stand(view)
        if _is_prize_decision(view.obs):
            st.ineligible_prize += 1
            return self._stand(view)

        t_idx = int(view.chosen[0])
        if int(equiv[top1]) == int(equiv[t_idx]):
            st.agreed += 1
            return self._stand(view)
        st.disputed += 1

        if self.m <= 0:
            # 退化条件: プレイアウト0本 ⇒ 常に教師。ここを通ると厳密一致になる
            st.no_signal += 1
            return self._stand(view)

        # --- 一騎打ちのプレイアウト（k=1・共通乱数はプレイアウト番号 j で揃う） ---
        from ptcg_rl.board_reading.layer3 import fork as FK

        human_action = [t_idx] if self.null_arm else [top1]
        cands = [(0, [t_idx], float(view.scores[t_idx])),
                 (1, list(human_action), float(view.scores[human_action[0]]))]
        tf = time.perf_counter()
        if st.fork_stats is None:
            st.fork_stats = FK.ForkStats()
        # seed は (試合シード, 決定index) から決定的に導く（再現可能にする）
        res = FK.label_decision(
            view, self.my_deck, self.opp_deck, self.rollout_teacher,
            self.opp_factory, k=2, m=self.m,
            seed=self.seed * 1_000_003 + view.index,
            max_decisions=self.max_decisions, stats=st.fork_stats,
            cands=cands)
        st.fork_seconds += time.perf_counter() - tf

        adv = None
        paired: list[float] = []
        if res is not None:
            a, b = res["candidates"][0], res["candidates"][1]
            # 対応のある差（同じ j = 同じ決定化）。片方でも欠測の j は捨てる
            paired = [((y + 1) / 2 - (x + 1) / 2)
                      for x, y in zip(a.outcomes, b.outcomes)
                      if x is not None and y is not None]
            if paired:
                adv = sum(paired) / len(paired)
        if adv is None:
            st.no_signal += 1
            st.decision_seconds.append(time.perf_counter() - t0)
            return self._stand(view)

        # SE(Â) は対応差の標本sd/√n。1本しか取れなかったときは判定しない
        se = (float(np.std(paired, ddof=1)) / (len(paired) ** 0.5)
              if len(paired) > 1 else float("inf"))
        need = max(self.threshold, self.sigma_mult * se)
        take_human = adv > need           # 同点・微差は教師側（> であって >= ではない）

        st.adv_values.append(adv)
        t_kind, t_card = _played_kind(view.obs, [t_idx])
        m_kind, m_card = _played_kind(view.obs, [int(top1)])
        self.trace.append({
            "index": int(view.index), "turn": int(view.turn),
            "ctx": int(view.context), "n_options": int(view.n_options),
            "teacher_idx": t_idx, "model_idx": int(top1),
            "teacher_kind": t_kind, "teacher_card": t_card,
            "model_kind": m_kind, "model_card": m_card,
            "adv": adv, "se": se, "need": need, "n_paired": len(paired),
            "took_human": bool(take_human),
            # ★ プレイアウト番号 j ごとの生の結果（+1/0/-1 または欠測 None）。
            # 同じ j = 同じ決定化＝共通乱数なので、**先頭 m' 本だけを使って
            # 判定し直す**ことができる（`resweep`）。これにより「安い m でも
            # 大きい |A| の決定は拾えるか」を**追加のプレイアウト0本で**測れる
            # （R2 の裾の実測を受けた親の指示・2026-08-12）。
            "outcomes_teacher": [None if o is None else int(o)
                                 for o in res["candidates"][0].outcomes],
            "outcomes_model": [None if o is None else int(o)
                               for o in res["candidates"][1].outcomes],
        })
        st.decision_seconds.append(time.perf_counter() - t0)
        if take_human:
            st.overrode += 1
            if self.null_arm:
                # ヌル腕では**発火しても手は変えない**。変えると試合が教師の軌道から
                # 外れ、以降の裁定対象の分布が教師のそれと別物になって、
                # 「差が無い決定で何%発火するか」という問いの母集団が崩れる。
                # ここで数えているのは「発火したか」だけである。
                return self._stand(view)
            self.moves.observe(view.obs, [int(top1)])
            return [int(top1)]
        return self._stand(view)


def _build_arbiter_env(opponent: str, model_path: str, m: int, threshold: float,
                       seed: int, null_arm: bool, mask: bool = True,
                       sigma_mult: float = 2.0):
    """1ワーカ内で使う裁定器一式を組む（教師は席ごとに独立インスタンス）。"""
    from ptcg_rl.board_reading.layer3 import carrier as CA
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3.model import load_checkpoint
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    sys.path.insert(0, str(_REPO / "scripts"))
    from advantage_labels import _MaskedPolicy, _MaskedTeacher

    my_deck = CA.teacher_deck()
    opp_deck, _ = load_any_opponent(opponent, pool_path=str(CA.POOL_YAML))
    net, payload = load_checkpoint(model_path, "cpu")
    if not payload["model_config"].get("residual_teacher"):
        raise RuntimeError("residual_teacher=False の重みでは裁定器の前提が崩れる")

    # 教師インスタンスは3つ要る: ①キャリア対局用 ②プレイアウト用
    # （ルールベースはモジュール全域変数で簿記を持つので共有できない）
    carrier_teacher, rollout_teacher_raw = load_teacher_instances(CA.TEACHER_REL, n=2)
    rollout_teacher = (_MaskedTeacher(rollout_teacher_raw) if mask
                       else rollout_teacher_raw)

    def opp_factory():
        _, p = load_any_opponent(opponent, pool_path=str(CA.POOL_YAML))
        return _MaskedPolicy(p) if mask else p

    arb = RolloutArbiter(net, my_deck, opp_deck, rollout_teacher, opp_factory,
                         m=m, threshold=threshold, seed=seed, null_arm=null_arm,
                         sigma_mult=sigma_mult)
    return arb, carrier_teacher, my_deck


LEGACY9 = ("mega_lucario", "ionos", "dragapult", "mega_abomasnow",
           "bc_archaludon", "bc_dudunsparce", "bc_marnies_grimmsnarl",
           "bc_mega_kangaskhan", "bc_rockets_mewtwo")


def battery(pairs_per_opp: int, base_seed: int) -> list[dict]:
    """(相手, シード, 先後) の決定的リスト。

    シードの割り当ては `paired_eval.build_battery` と同じ（相手 oi・周回 i に対し
    `base_seed + oi*pairs + i`）だが、**並びだけ相手で交互にする**。
    こうしないと先頭 N 件を切り出したときに1体へ偏る
    （実際に踏んだ: `--games 120` が全部 mega_lucario になっていた）。
    先後も `i % 2` で先攻後攻が均等に入る。
    """
    out = []
    for i in range(pairs_per_opp):
        for oi, opp in enumerate(LEGACY9):
            out.append({"opponent": opp,
                        "seed": base_seed + oi * pairs_per_opp + i,
                        "side": i % 2})
    return out


def _worker_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["PTCG_SDK_DIR"] = str(_REPO / "engine_seeded" / "sdk")
    import torch
    torch.set_num_threads(1)
    if str(_REPO / "src") not in sys.path:
        sys.path.insert(0, str(_REPO / "src"))


def _run_entries(job: dict) -> list[dict]:
    """ワーカ本体: entries を順に回し、教師腕と裁定腕を**同一実行内で**両方打つ。"""
    _worker_init()
    from ptcg_rl.board_reading.layer3 import carrier as CA
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    out: list[dict] = []
    cache: dict = {}
    for e in job["entries"]:
        opp, seed, side = e["opponent"], int(e["seed"]), int(e["side"])
        arb, carrier_teacher, my_deck = _build_arbiter_env(
            opp, job["model"], job["m"], job["threshold"], seed,
            bool(job.get("null_arm", False)), mask=bool(job.get("mask", True)),
            sigma_mult=float(job.get("sigma_mult", 2.0)))
        arb.reset()
        r_arb = CA.run_carrier(opp, seed, side, carrier_teacher, deck=my_deck,
                              hook=arb, trace=True, opponent_cache=cache)
        # 教師腕は**同一実行内**で回す（D8/F16: 実行をまたぐと約0.11%が分岐する）
        base_teacher = load_teacher_instances(CA.TEACHER_REL, n=1)[0]
        # 教師腕にも**選択を変えない記録専用フック**を噛ませ、両腕の手を
        # 同じ数え方で数える（hook は常に None を返すので進行に影響しない。
        # 影響が無いことは下の identical フラグが実測で示す）
        base_moves = MoveRecorder()
        r_base = CA.run_carrier(opp, seed, side, base_teacher, deck=my_deck,
                                hook=base_moves, trace=True, opponent_cache=cache)
        played_arb = [row["played"] for row in r_arb.trace]
        played_base = [row["played"] for row in r_base.trace]
        n_min = min(len(played_arb), len(played_base))
        first_div = next((i for i in range(n_min)
                          if played_arb[i] != played_base[i]), None)
        if first_div is None and len(played_arb) != len(played_base):
            first_div = n_min
        out.append({
            "opponent": opp, "seed": seed, "side": side,
            "arb": {"winner": r_arb.winner, "turns": r_arb.turns,
                    "n_decisions": r_arb.n_decisions, "forced": r_arb.forced},
            "base": {"winner": r_base.winner, "turns": r_base.turns,
                     "n_decisions": r_base.n_decisions},
            "identical": first_div is None and len(played_arb) == len(played_base),
            "first_divergence": first_div,
            "n_decisions_compared": n_min,
            "stats": arb.stats.as_dict(),
            "moves_arb": arb.moves.as_dict(),
            "moves_base": base_moves.as_dict(),
            "trace": arb.trace if job.get("keep_trace") else [],
        })
    return out


def _dispatch(entries: list[dict], job: dict, workers: int, chunk: int = 2):
    from concurrent.futures import ProcessPoolExecutor
    import time
    shards = [entries[i:i + chunk] for i in range(0, len(entries), chunk)]
    recs: list[dict] = []
    t0 = time.time()
    if workers <= 1:
        for s in shards:
            recs.extend(_run_entries({**job, "entries": s}))
            print(f"  {len(recs)}/{len(entries)}  {time.time()-t0:.0f}s", flush=True)
        return recs
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_entries, {**job, "entries": s}) for s in shards]
        for f in futs:
            recs.extend(f.result())
            print(f"  {len(recs)}/{len(entries)}  {time.time()-t0:.0f}s", flush=True)
    return recs


def _agg_stats(recs: list[dict]) -> dict:
    keys = ("decisions", "ineligible_multi", "ineligible_nopts", "ineligible_prize",
            "agreed", "disputed", "overrode", "no_signal")
    tot = {k: sum(r["stats"][k] for r in recs) for k in keys}
    secs = [r["stats"]["decision_sec_max"] for r in recs
            if r["stats"]["decision_sec_max"] is not None]
    tot["n_games"] = len(recs)
    tot["worst_decision_sec"] = max(secs) if secs else None
    tot["worst_game_arbiter_sec"] = max(
        (r["stats"]["decision_sec_total"] for r in recs), default=0.0)
    tot["override_rate_of_disputed"] = (tot["overrode"] / tot["disputed"]
                                        if tot["disputed"] else None)
    advs = [r["stats"]["adv_mean"] for r in recs if r["stats"]["adv_mean"] is not None]
    tot["adv_mean_of_game_means"] = sum(advs) / len(advs) if advs else None
    # フォークの健全性カウンタ（README §5「ガード実行の証明」）。
    # root_select_mismatch / root_teacher_mismatch が0でなければ Q の前提が崩れている
    fk: dict = {}
    for r in recs:
        for k, v in (r["stats"].get("fork_stats") or {}).items():
            fk[k] = fk.get(k, 0) + v
    tot["fork_stats"] = fk
    return tot


def cmd_degen(args: argparse.Namespace) -> int:
    """【G1 退化検定】プレイアウト0本の裁定器は教師と決定単位で厳密一致するか。"""
    entries = battery(args.pairs, args.base_seed)[:args.games]
    job = {"model": args.model, "m": 0, "threshold": 0.0, "mask": True}
    print(f"[degen] {len(entries)}試合・m=0（プレイアウト0本）・{args.workers}ワーカ")
    recs = _dispatch(entries, job, args.workers)
    n_ident = sum(1 for r in recs if r["identical"])
    n_dec = sum(r["n_decisions_compared"] for r in recs)
    n_forced = sum(r["arb"]["forced"] for r in recs)
    bad = [r for r in recs if not r["identical"]]
    res = {
        "meta": {"purpose": "退化検定: m=0 なら教師と厳密一致するはず",
                 "n_games": len(recs), "n_decisions_compared": n_dec,
                 "model": args.model, "model_sha256": sha256(args.model)},
        "identical_games": n_ident, "mismatched_games": len(bad),
        "forced_actions": n_forced,
        "stats": _agg_stats(recs),
        "mismatches": [{k: r[k] for k in ("opponent", "seed", "side",
                                          "first_divergence")} for r in bad],
        "records": [{k: r[k] for k in ("opponent", "seed", "side", "identical",
                                       "arb", "base")} for r in recs],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\n[degen] 一致 {n_ident}/{len(recs)} 試合 / 比較した決定 {n_dec} / "
          f"強制した手 {n_forced}")
    print(f"[degen] wrote {args.out}")
    return 0 if (len(bad) == 0 and n_forced == 0) else 1


def cmd_nullarm(args: argparse.Namespace) -> int:
    """【G1】ヌル腕: 両候補を教師の手にして「差が無いのに覆す率」＝偽陽性率を出す。"""
    entries = battery(args.pairs, args.base_seed)[:args.games]
    job = {"model": args.model, "m": args.m, "threshold": args.threshold,
           "mask": True, "null_arm": True, "keep_trace": True,
           "sigma_mult": args.sigma_mult}
    print(f"[nullarm] {len(entries)}試合・m={args.m}・閾値={args.threshold}・"
          f"{args.workers}ワーカ")
    recs = _dispatch(entries, job, args.workers)
    agg = _agg_stats(recs)
    advs = [t["adv"] for r in recs for t in r["trace"]]
    n_pos = sum(1 for a in advs if a > args.threshold)
    res = {
        "meta": {"purpose": "ヌル腕（教師の手 vs 教師の手・真のAは0）での偽陽性率",
                 "m": args.m, "threshold": args.threshold, "n_games": len(recs),
                 "model": args.model},
        "n_arbitrations": len(advs),
        # ★ 命名の訂正（2026-08-12）: 旧版はこの2つを `false_positives` /
        # `false_positive_rate` と呼んでいたが、中身は**閾値0の単純な Â>0 の件数**で
        # あって σ規則の発火ではない。実測で13倍違う（Â>0 が32.5% / σ=2 発火が2.5%）。
        # 同じ名前で条件の違う数字を流通させない（README §6）。
        "n_adv_gt_threshold0": n_pos,
        "adv_gt_threshold0_rate": (n_pos / len(advs)) if advs else None,
        "note_naming": ("`adv_gt_threshold0_*` は Â>0 の素の件数で、識別力が無い"
                        "（真の A が全部ゼロでも約1/3が正になる）。"
                        "**σ規則の発火数は stats.overrode を見ること**"),
        "n_fire_sigma_rule": agg["overrode"],
        "fire_rate_sigma_rule": (agg["overrode"] / len(advs)) if advs else None,
        "adv_mean": (sum(advs) / len(advs)) if advs else None,
        "adv_sd": (float(np.std(advs, ddof=1)) if len(advs) > 1 else None),
        "adv_abs_mean": (sum(abs(a) for a in advs) / len(advs)) if advs else None,
        "stats": agg,
        "adv_values": advs,
        # 親の指示（2026-08-12）: 二値の発火だけでは 6試合≒86決定から FP率は
        # ほとんど推定できない（2σなら期待発火数は約2件）。**z = Â/SE の分布**は
        # 全決定が情報を持ち、真の A=0 なら平均0・sd1 に従うはずなので、
        # SE の推定が甘い/厳しいかを直接検査できる。R2 との突き合わせにも使う。
        "z_values": [t["adv"] / t["se"] for r in recs for t in r["trace"]
                     if t["se"] not in (0.0, float("inf"))],
        "se_values": [t["se"] for r in recs for t in r["trace"]],
        "n_paired_values": [t["n_paired"] for r in recs for t in r["trace"]],
        "traces": {f"{r['opponent']}_{r['seed']}_{r['side']}": r["trace"]
                   for r in recs},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    zs = res["z_values"]
    if zs:
        res["z_mean"] = float(np.mean(zs))
        res["z_sd"] = float(np.std(zs, ddof=1)) if len(zs) > 1 else None
        res["z_abs_gt2"] = int(sum(1 for z in zs if abs(z) > 2))
    print(f"\n[nullarm] 裁定 {len(advs)}件 / σ規則の発火 {agg['overrode']} = "
          f"{res['fire_rate_sigma_rule']} / (参考)Â>0 は {n_pos} = "
          f"{res['adv_gt_threshold0_rate']}")
    if zs:
        print(f"[nullarm] z=Â/SE: 平均 {res['z_mean']:.3f} / sd {res['z_sd']:.3f} "
              f"/ |z|>2 が {res['z_abs_gt2']}件 (n={len(zs)})")
    print(f"[nullarm] Â の平均 {res['adv_mean']} / sd {res['adv_sd']}")
    print(f"[nullarm] 最悪1決定 {agg['worst_decision_sec']:.2f}s / "
          f"最悪1試合の裁定合計 {agg['worst_game_arbiter_sec']:.1f}s")
    print(f"[nullarm] wrote {args.out}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """裁定器で対戦する（教師腕を同一実行内でペアで回す）。"""
    entries = battery(args.pairs, args.base_seed)[:args.games or None]
    job = {"model": args.model, "m": args.m, "threshold": args.threshold,
           "mask": True, "keep_trace": True, "sigma_mult": args.sigma_mult}
    print(f"[run] {len(entries)}試合・m={args.m}・閾値={args.threshold}・"
          f"{args.workers}ワーカ")
    recs = _dispatch(entries, job, args.workers)
    agg = _agg_stats(recs)

    def wr(key: str) -> tuple[int, int]:
        w = sum(1 for r in recs if r[key]["winner"] == r["side"])
        return w, len(recs)
    wa, na = wr("arb")
    wb, nb = wr("base")
    # McNemar（同一シード・同一実行のペア）
    b = sum(1 for r in recs if r["arb"]["winner"] == r["side"]
            and r["base"]["winner"] != r["side"])     # 裁定腕のみ勝ち＝改善
    c = sum(1 for r in recs if r["arb"]["winner"] != r["side"]
            and r["base"]["winner"] == r["side"])     # 教師のみ勝ち＝悪化
    res = {
        "meta": {"m": args.m, "threshold": args.threshold, "n_games": len(recs),
                 "model": args.model, "model_sha256": sha256(args.model),
                 "axis": "@legacy9 の9体（正準バッテリーではなく本スクリプト独自の"
                         "決定的バッテリー。paired_eval と同規約だが別実行）",
                 "approximation": "一段先読み（t以降は両候補とも教師）",
                 "privileged": "決定化に相手の真デッキリストを使用＝上限性能"},
        "winrate_arbiter": {"wins": wa, "n": na, "rate": wa / na if na else None},
        "winrate_teacher": {"wins": wb, "n": nb, "rate": wb / nb if nb else None},
        "mcnemar": {"improved_arbiter_only": b, "worsened_teacher_only": c,
                    "note": "improved = 裁定腕のみ勝ち / worsened = 教師のみ勝ち"},
        "stats": agg,
        "by_opponent": {},
        "records": [{k: r[k] for k in ("opponent", "seed", "side", "arb", "base",
                                       "identical", "first_divergence")}
                    for r in recs],
        "traces": {f"{r['opponent']}_{r['seed']}_{r['side']}": r["trace"]
                   for r in recs},
    }
    # 手の配分表（README §4-3）
    def _sum_moves(key: str) -> dict:
        agg: dict[str, Counter] = {"kinds": Counter(), "main_kinds": Counter(),
                                   "cards": Counter()}
        for r in recs:
            for sec in agg:
                agg[sec].update(r[key].get(sec, {}))
        return {k: dict(v.most_common()) for k, v in agg.items()}
    res["move_mix"] = {"teacher": _sum_moves("moves_base"),
                       "arbiter": _sum_moves("moves_arb")}
    ov = [t for r in recs for t in r["trace"] if t["took_human"]]
    res["overrides"] = {
        "n": len(ov),
        "teacher_kind_to_model_kind": dict(Counter(
            f'{t["teacher_kind"]}->{t["model_kind"]}' for t in ov).most_common()),
        "model_kind": dict(Counter(t["model_kind"] for t in ov).most_common()),
        "model_card": dict(Counter(str(t["model_card"]) for t in ov).most_common(12)),
        "by_turn": dict(Counter(int(t["turn"]) for t in ov).most_common()),
    }
    res["adv_all"] = [t["adv"] for r in recs for t in r["trace"]]

    for opp in LEGACY9:
        sub_ = [r for r in recs if r["opponent"] == opp]
        if not sub_:
            continue
        res["by_opponent"][opp] = {
            "n": len(sub_),
            "arb_wins": sum(1 for r in sub_ if r["arb"]["winner"] == r["side"]),
            "base_wins": sum(1 for r in sub_ if r["base"]["winner"] == r["side"]),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\n[run] 裁定腕 {wa}/{na} = {wa/na:.4f} / 教師 {wb}/{nb} = {wb/nb:.4f}")
    print(f"[run] McNemar 改善(裁定腕のみ勝ち)={b} 悪化(教師のみ勝ち)={c}")
    print(f"[run] 対立 {agg['disputed']} / 覆した {agg['overrode']} "
          f"({agg['override_rate_of_disputed']})")
    print(f"[run] 最悪1決定 {agg['worst_decision_sec']:.2f}s / "
          f"最悪1試合の裁定合計 {agg['worst_game_arbiter_sec']:.1f}s")
    print(f"[run] wrote {args.out}")
    return 0


class ForcedReplay:
    """記録した介入だけを再適用する hook（プレイアウトは1本も打たない）。

    `run_carrier` は (相手, シード, 先後) と強制した手が同じなら同じ試合になる。
    したがって本測定のトレースにある「決定index → 人間モデルの手」を再適用すれば、
    **プレイアウト0本で本測定と同一の試合を再現できる**。再現できたことは
    勝敗・ターン数・決定数の一致で自己検査する。
    """

    def __init__(self, overrides: dict[int, list[int]]) -> None:
        self.overrides = {int(k): list(v) for k, v in overrides.items()}
        self.applied = 0

    def __call__(self, view):
        act = self.overrides.get(int(view.index))
        if act is None:
            return None
        self.applied += 1
        return list(act)


def _visualize_game(opponent: str, seed: int, side: int, hook) -> tuple:
    """1試合を回して (visualize, rewards, winner, turns, n_decisions) を返す。

    `carrier.run_carrier` は `game.finish()` を呼んでしまい visualize を取れないので、
    ここだけ `scripts/make_oracle_cabt_replay.py::replay_one` と同じ手順を写す
    （教師の呼び方・シードの入れ方・履歴の進め方は run_carrier と同一規約）。
    """
    import random

    import numpy as np
    import torch

    from ptcg_rl.board_reading.layer3 import carrier as CA
    from ptcg_rl.envs import sdk_adapter
    _, game_mod = sdk_adapter.load_sdk()
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.eval.opponent_pool import load_any_opponent
    from ptcg_rl.soft_distill_v3 import features as V3
    from ptcg_rl.soft_distill_v3.residual_teacher import load_teacher_instances

    teacher = load_teacher_instances(CA.TEACHER_REL, n=1)[0]
    deck = CA.teacher_deck()
    opp_deck, opp_policy = load_any_opponent(opponent, pool_path=str(CA.POOL_YAML))
    if hasattr(opp_policy, "reset"):
        opp_policy.reset()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    game_mod.NEXT_SEED = seed
    game = PTCGGame(deck if side == 0 else opp_deck,
                    opp_deck if side == 0 else deck)
    obs = game.reset()
    game_mod.NEXT_SEED = None
    tracker = V3.HistoryTracker(max_events=96)
    steps = n_dec = 0
    while not game.is_terminal() and steps < 20000:
        if obs.get("select") is None:
            obs = game.step([])
            steps += 1
            continue
        if game.acting_player == side:
            tracker.observe(obs)
            chosen = [int(i) for i in teacher.agent(obs)]
            scores = [float(x) for x in teacher.last_option_scores]
            sel = obs["select"]
            cur = obs.get("current") or {}
            view = CA.DecisionView(
                index=n_dec, step=steps, turn=int(cur.get("turn", 0) or 0),
                context=int(sel.get("context", -1)),
                n_options=len(sel.get("option") or []),
                min_count=int(sel.get("minCount", 0)),
                max_count=int(sel.get("maxCount", 0)),
                scores=scores, chosen=chosen, obs=obs,
                digest=CA.obs_digest(obs), teacher=teacher,
                opponent=opponent, side=side, history_events=tracker.events)
            act = chosen
            if hook is not None:
                forced = hook(view)
                if forced is not None:
                    act = [int(i) for i in forced]
            n_dec += 1
        else:
            act = opp_policy(obs)
        obs = game.step(act)
        steps += 1
    winner = game.winner()
    turns = int(game.current["turn"]) if game.current else 0
    vis = json.loads(game.visualize())
    game.finish()
    rewards = ([1 if p == winner else -1 for p in (0, 1)]
               if winner in (0, 1) else [0, 0])
    return vis, rewards, int(winner), turns, n_dec


def cmd_replay(args: argparse.Namespace) -> int:
    """本測定のトレースから3観点の試合を選び、教師版と裁定版をペアで出す。"""
    sys.path.insert(0, str(_REPO / "scripts"))
    from make_oracle_cabt_replay import build_payload, load_reference_spec, _EnvShim

    from ptcg_rl.eval.cabt_replay import build_replay_html

    vis_path = _REPO / "assets/cabt_visualizer.html"
    if not vis_path.exists():
        print(f"[replay] 公式ビジュアライザが無い: {vis_path}")
        return 1
    vis_html = vis_path.read_text(encoding="utf-8")
    ref = load_reference_spec()

    data = json.loads(Path(args.run).read_text())
    recs = {f"{r['opponent']}_{r['seed']}_{r['side']}": r for r in data["records"]}
    traces = data["traces"]

    # 観点の選定（前ラインと同じ3観点）
    picks: list[tuple[str, str]] = []
    for key, r in recs.items():
        arb_win = r["arb"]["winner"] == r["side"]
        base_win = r["base"]["winner"] == r["side"]
        if base_win and not arb_win and not any(k == "teacher_win_arb_loss"
                                                for k, _ in picks):
            picks.append(("teacher_win_arb_loss", key))
        if arb_win and not base_win and not any(k == "arb_win_teacher_loss"
                                                for k, _ in picks):
            picks.append(("arb_win_teacher_loss", key))
    # 3本目: 介入が最も多かった試合
    def n_ovr(k: str) -> int:
        return sum(1 for t in traces.get(k, []) if t["took_human"])
    best = max(recs, key=n_ovr) if recs else None
    if best is not None and n_ovr(best) > 0:
        picks.append(("most_overrides", best))
    elif best is not None:
        # **介入が1件も無かった場合**。裁定腕は教師と同一の試合になるので
        # 「覆した決定」は見せられない。代わりに**最も多くの決定を裁定にかけた
        # 試合**を出し、「検討したが覆さなかった」ことが見える形にする。
        # これ自体が結果である（介入が起きなかったという事実）。
        best = max(recs, key=lambda k: len(traces.get(k, [])))
        picks.append(("most_arbitrations_no_override", best))
    if not picks:
        print("[replay] 対象試合が選べない（records が空）")
        return 1

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made, checks = [], []
    for view_name, key in picks:
        r = recs[key]
        opp, seed, side = r["opponent"], int(r["seed"]), int(r["side"])
        ovr = {int(t["index"]): [int(t["model_idx"])]
               for t in traces.get(key, []) if t["took_human"]}
        for arm, hook in (("teacher", None), ("arbiter", ForcedReplay(ovr))):
            v, rw, winner, turns, ndec = _visualize_game(opp, seed, side, hook)
            src = r["base"] if arm == "teacher" else r["arb"]
            ok = (winner == src["winner"] and turns == src["turns"]
                  and ndec == src["n_decisions"])
            checks.append({"view": view_name, "arm": arm, "key": key,
                           "reproduced": bool(ok),
                           "replay": {"winner": winner, "turns": turns,
                                      "n_decisions": ndec},
                           "measured": src,
                           "overrides_applied": (hook.applied if hook else 0)})
            names = ["裁定腕(R1)" if arm == "arbiter" else "教師(PathA)", opp]
            if side == 1:
                names = [opp, names[0]]
            payload = build_payload(v, rw, ref, f"{key}_{arm}")
            html = build_replay_html(_EnvShim(payload), vis_html,
                                     title=f"R1 {view_name} {arm} {key}",
                                     agent_names=names)
            f = outdir / f"cabt_r1_{view_name}_{opp}_{seed}_{side}_{arm}.html"
            f.write_text(html, encoding="utf-8")
            made.append(str(f))
            print(f"[replay] {f.name}  再現={ok} 介入適用={checks[-1]['overrides_applied']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"files": made, "self_checks": checks,
                               "n_reproduced": sum(1 for c in checks
                                                   if c["reproduced"]),
                               "n_total": len(checks)},
                              ensure_ascii=False, indent=1))
    print(f"[replay] {len(made)}本 / 再現 "
          f"{sum(1 for c in checks if c['reproduced'])}/{len(checks)}")
    return 0


def _judge(out_t: list, out_m: list, m_prime: int, sigma_mult: float,
           threshold: float = 0.0) -> dict:
    """先頭 m' 本の決定化だけを使って裁定し直す（追加プレイアウトは打たない）。

    同じ添字 j は同じ決定化＝共通乱数なので、**先頭を切り出しても対応は保たれる**。
    `fork.CandidateOutcome` が「詰めずに添字を保つ」設計になっているのが効いている。
    """
    d = [((y + 1) / 2 - (x + 1) / 2)
         for x, y in zip(out_t[:m_prime], out_m[:m_prime])
         if x is not None and y is not None]
    if not d:
        return {"n": 0, "adv": None, "se": None, "z": None, "fire": False,
                "degenerate": False}
    adv = sum(d) / len(d)
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    degenerate = (sd == 0.0)
    se = sd / (len(d) ** 0.5) if len(d) > 1 else float("inf")
    need = max(threshold, sigma_mult * se)
    return {"n": len(d), "adv": adv, "se": se,
            "z": (adv / se) if (se not in (0.0, float("inf"))) else None,
            "fire": bool(adv > need), "degenerate": degenerate}


def cmd_resweep(args: argparse.Namespace) -> int:
    """保存済みプレイアウトを間引いて m を振り直す（**追加計算ゼロ**）。

    答える問い3つ（親の指示・2026-08-12）:
      1. 安い m で、m=256 の介入をどれだけ再現できるか（＝提出可能性）
      2. z=Â/SE の分布（**sd>0 の決定のみ**・縮退率を必ず併記。R2 と同じ規約）
      3. 縮退率（全プレイアウトで2候補の結果が同一）の m 依存
    """
    data = json.loads(Path(args.run).read_text())
    traces = data.get("traces") or {}
    all_rows = [(key, t) for key, ts in traces.items() for t in ts]
    rows = [(k, t) for k, t in all_rows if t.get("outcomes_teacher") is not None]

    # --- σ倍率の振り分け（adv/se だけで計算できるので outcomes 不要）---
    # R2 の実測: 信号は裾にしかない（|Â|>0.10 の超過 −2.5件 / >0.25 で +74件 /
    # >0.50 は実腕29件対ヌル腕0件）。2σ（m=256 なら |Â|>約0.055）は信号の無い
    # 領域まで拾っている可能性があるので、どこから信号が始まるかを見る。
    sig_rows = [t for _, t in all_rows
                if t.get("adv") is not None and t.get("se") is not None]
    sigma_sweep = {}
    for sg in (float(x) for x in args.sigmas.split(",")):
        fires = [t for t in sig_rows
                 if t["se"] not in (0.0, float("inf")) and t["adv"] > sg * t["se"]]
        sigma_sweep[f"{sg:.1f}"] = {
            "n_fire": len(fires),
            "fire_rate": len(fires) / len(sig_rows) if sig_rows else None,
            "median_adv_of_fires": (float(np.median([t["adv"] for t in fires]))
                                    if fires else None),
        }
    adv_all = [t["adv"] for t in sig_rows]
    se_all = [t["se"] for t in sig_rows]
    n_deg_full = sum(1 for x in se_all if x == 0.0)
    z_full = [t["adv"] / t["se"] for t in sig_rows
              if t["se"] not in (0.0, float("inf"))]
    head = {
        "source": args.run, "n_arbitrations": len(sig_rows),
        "adv_mean": float(np.mean(adv_all)) if adv_all else None,
        "adv_ci95": ([float(np.mean(adv_all) - 1.96 * np.std(adv_all, ddof=1)
                            / len(adv_all) ** 0.5),
                      float(np.mean(adv_all) + 1.96 * np.std(adv_all, ddof=1)
                            / len(adv_all) ** 0.5)] if len(adv_all) > 1 else None),
        "n_adv_gt0": int(sum(1 for a in adv_all if a > 0)),
        "n_degenerate_sd0": n_deg_full,
        "degenerate_rate": n_deg_full / len(sig_rows) if sig_rows else None,
        "n_z": len(z_full),
        "z_mean": float(np.mean(z_full)) if z_full else None,
        "z_sd": float(np.std(z_full, ddof=1)) if len(z_full) > 1 else None,
        "z_abs_gt2": int(sum(1 for z in z_full if abs(z) > 2)),
        "z_abs_gt2_rate": (sum(1 for z in z_full if abs(z) > 2) / len(z_full)
                           if z_full else None),
        "sigma_sweep": sigma_sweep,
        "note": ("σ振り分け・z・縮退率は adv/se から計算するので outcomes 不要。"
                 "R2 のヌル腕（z sd 1.0524・縮退22.0%・Â平均 +0.0034）と同じ規約"),
    }
    print(f"[resweep] n={head['n_arbitrations']} / Â平均 {head['adv_mean']} "
          f"{head['adv_ci95']} / Â>0 {head['n_adv_gt0']}")
    print(f"[resweep] 縮退 {head['n_degenerate_sd0']} "
          f"({head['degenerate_rate']}) / z: n={head['n_z']} 平均 "
          f"{head['z_mean']:.4f} sd {head['z_sd']:.4f} |z|>2 "
          f"{head['z_abs_gt2_rate']:.4f}")
    for sg, v in sigma_sweep.items():
        print(f"          σ={sg}: 発火 {v['n_fire']} ({v['fire_rate']:.4f}) "
              f"中央Â {v['median_adv_of_fires']}")
    if not rows:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"meta": head, "outcomes_available": False}, ensure_ascii=False,
            indent=1))
        print(f"[resweep] outcomes 未保存のため m 振り分けは省略。wrote {args.out}")
        return 0
    ms = [int(x) for x in args.ms.split(",")]
    full = max(ms)
    n_games_pre = len({k for k, _ in rows})
    per_game_pre = len(rows) / n_games_pre if n_games_pre else 0.0
    ref = {}
    for key, t in rows:
        ref[(key, t["index"])] = _judge(t["outcomes_teacher"], t["outcomes_model"],
                                        full, args.sigma_mult)
    out: dict = {"meta": {
        **head, "n_arbitrations_with_outcomes": len(rows),
        "sigma_mult": args.sigma_mult, "reference_m": full,
        "note": ("同じ添字 j は同じ決定化＝共通乱数なので先頭を切り出しても対応が"
                 "保たれる。追加のプレイアウトは1本も打っていない"),
        "z_rule": "z は sd>0 の決定のみ。|z|>2 の分母も sd>0 の決定（R2 と同規約）",
    }, "by_m": {}}
    for m_ in ms:
        res = {(key, t["index"]): _judge(t["outcomes_teacher"], t["outcomes_model"],
                                         m_, args.sigma_mult)
               for key, t in rows}
        fires = {k for k, v in res.items() if v["fire"]}
        ref_fires = {k for k, v in ref.items() if v["fire"]}
        zs = [v["z"] for v in res.values() if v["z"] is not None]
        deg = sum(1 for v in res.values() if v["degenerate"])
        n_eff = sum(1 for v in res.values() if v["n"] > 1)
        out["by_m"][str(m_)] = {
            "n_decisions": len(res),
            "n_fire": len(fires),
            "fire_rate": len(fires) / len(res) if res else None,
            "recall_of_reference": (len(fires & ref_fires) / len(ref_fires)
                                    if ref_fires else None),
            "extra_fires_not_in_reference": len(fires - ref_fires),
            "n_degenerate_sd0": deg,
            "degenerate_rate": deg / n_eff if n_eff else None,
            "n_z": len(zs),
            "z_mean": float(np.mean(zs)) if zs else None,
            "z_sd": float(np.std(zs, ddof=1)) if len(zs) > 1 else None,
            "z_abs_gt2": int(sum(1 for z in zs if abs(z) > 2)),
            "z_abs_gt2_rate": (sum(1 for z in zs if abs(z) > 2) / len(zs)
                               if zs else None),
        }
    # --- 逐次停止したときの実コスト（本番予算に入るかの直接の答え） ---
    # 一律 m ではなく「はっきりしたら止める」裁定器の、**決定ごとに実際に必要だった
    # プレイアウト数**を保存済みの結果列から再生する。
    # ★ 留保: 逐次に見て |z|>2 で止めるのは optional stopping であり、
    #    固定 m の 2σ より**偽陽性が増える**（always-valid な境界ではない）。
    #    ここで出すのは「コストの下限の見積り」であって、この規則の妥当性ではない。
    seq_rows = []
    for key, t in rows:
        ot, om = t["outcomes_teacher"][:full], t["outcomes_model"][:full]
        d: list[float] = []
        stop_at, fired = full, False
        for j in range(full):
            x, y = ot[j], om[j]
            if x is None or y is None:
                continue
            d.append((y + 1) / 2 - (x + 1) / 2)
            if len(d) < args.seq_min:
                continue
            sd = float(np.std(d, ddof=1))
            if sd == 0.0:
                # 全部同着。差が無いことが早期に確定した決定
                if len(d) >= args.seq_min:
                    stop_at, fired = len(d), False
                    break
                continue
            se_ = sd / (len(d) ** 0.5)
            z_ = (sum(d) / len(d)) / se_
            if abs(z_) > args.sigma_mult:
                stop_at, fired = len(d), bool(z_ > 0)
                break
        else:
            stop_at = len(d) if d else 0
        seq_rows.append({"m_used": stop_at, "fire": fired})
    used = [r["m_used"] for r in seq_rows]
    out["sequential"] = {
        "rule": (f"j を1本ずつ足し、最低 {args.seq_min} 本を超えてから "
                 f"|z| > {args.sigma_mult} で停止。sd=0 が続けば早期に打ち切り"),
        "caveat": ("optional stopping なので固定 m の 2σ より偽陽性が増える。"
                   "コストの見積りにのみ使い、判定規則としては採らないこと"),
        "n_decisions": len(seq_rows),
        "mean_playouts_per_decision": float(np.mean(used)) if used else None,
        "median_playouts_per_decision": float(np.median(used)) if used else None,
        "p90_playouts_per_decision": float(np.percentile(used, 90)) if used else None,
        "n_fire": sum(1 for r in seq_rows if r["fire"]),
        "sec_per_game_est": (round(float(np.mean(used)) * 2 * 0.097 * per_game_pre, 1)
                             if used else None),
    }

    # --- 測定の天井: 添字 j の偶奇で独立な2本に割り、自己一致率を出す ---
    # 同じ j = 同じ決定化なので、偶奇は**互いに独立な2本の測定**になる。
    # 「m=24 が m=256 をどれだけ再現するか」は、この自己一致率を超えられない。
    half = full // 2
    ev, od = {}, {}
    for key, t in rows:
        ot, om = t["outcomes_teacher"][:full], t["outcomes_model"][:full]
        ev[(key, t["index"])] = _judge(ot[0::2], om[0::2], half, args.sigma_mult)
        od[(key, t["index"])] = _judge(ot[1::2], om[1::2], half, args.sigma_mult)
    f_e = {k for k, v in ev.items() if v["fire"]}
    f_o = {k for k, v in od.items() if v["fire"]}
    sign_pairs = [(ev[k]["adv"], od[k]["adv"]) for k in ev
                  if ev[k]["adv"] is not None and od[k]["adv"] is not None
                  and not ev[k]["degenerate"] and not od[k]["degenerate"]]
    sign_same = sum(1 for a, b in sign_pairs
                    if (a > 0) == (b > 0) or (a == 0 and b == 0))
    # 裾の「本物度」: 片方で |Â|>t だった決定が、独立なもう片方でも |Â|>t になるか。
    # 観測 |Â| の裾をそのまま真の |A| の裾として読むと過大になる（Â = A + 誤差で
    # 観測分布が広がり、大きい Â ほど誤差で上振れした個体を選び出す＝winner's curse）。
    # 独立な2本での再現率が、その歪みを直接測る唯一の手段。
    tail_check = {}
    for t_ in (0.10, 0.15, 0.25, 0.50):
        sel = [k for k in ev
               if ev[k]["adv"] is not None and abs(ev[k]["adv"]) > t_]
        both = [k for k in sel
                if od[k]["adv"] is not None and abs(od[k]["adv"]) > t_
                and (ev[k]["adv"] > 0) == (od[k]["adv"] > 0)]
        tail_check[f"{t_:.2f}"] = {
            "n_even_over": len(sel), "n_both_over_same_sign": len(both),
            "replication_rate": (len(both) / len(sel)) if sel else None,
        }
    out["tail_replication"] = {
        "definition": ("偶側で |Â|>t だった決定のうち、独立な奇側でも |Â|>t かつ"
                       "同符号だった割合。1に近いほど裾が本物"),
        "by_threshold": tail_check,
        "caveat": ("各半分は m=%d なので、全 m=%d の Â より誤差が大きい。"
                   "したがってこの再現率は m=%d での裾の本物度の**下界**寄りに出る"
                   % (half, full, full)),
    }
    out["split_half"] = {
        "definition": (f"添字 j の偶数番/奇数番でそれぞれ m={half} の独立な測定を作り、"
                       "同じ規則（Â > 2·SE）で裁定した結果を突き合わせる"),
        "m_per_half": half,
        "n_decisions": len(ev),
        "n_fire_even": len(f_e), "n_fire_odd": len(f_o),
        "n_fire_both": len(f_e & f_o), "n_fire_either": len(f_e | f_o),
        "recall_odd_of_even": (len(f_e & f_o) / len(f_e)) if f_e else None,
        "agreement_of_either": (len(f_e & f_o) / len(f_e | f_o)) if (f_e | f_o) else None,
        "n_sign_pairs": len(sign_pairs),
        "sign_agreement": (sign_same / len(sign_pairs)) if sign_pairs else None,
        "note": ("これが再現率の天井。m を下げた測定はこれ以上一致できない。"
                 "自己一致率そのものが低ければ、m=256 の判定も相当に揺れている"),
    }

    # |Â| の裾（R2 と対比する量）
    advs = [v["adv"] for v in ref.values() if v["adv"] is not None]
    out["adv_tail_reference_m"] = {
        "n": len(advs),
        "abs_gt_0.50": sum(1 for a in advs if abs(a) > 0.5),
        "abs_gt_0.25": sum(1 for a in advs if abs(a) > 0.25),
        "abs_gt_0.10": sum(1 for a in advs if abs(a) > 0.10),
        "sd": float(np.std(advs, ddof=1)) if len(advs) > 1 else None,
    }
    # 本番予算の見積り（実測 0.097秒/プレイアウト・2候補）
    per_game = per_game_pre
    out["time_model"] = {
        "sec_per_playout_measured": 0.097,
        "arbitrations_per_game": per_game,
        "sec_per_game": {str(m_): round(per_game * 2 * m_ * 0.097, 1) for m_ in ms},
        "bank_sec": 600,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[resweep] 裁定 {len(rows)}件 / 基準 m={full}")
    print(f"{'m':>5} {'発火':>5} {'基準の再現率':>12} {'基準に無い発火':>14} "
          f"{'縮退率':>8} {'z sd':>7} {'|z|>2率':>8} {'秒/試合':>8}")
    for m_ in ms:
        v = out["by_m"][str(m_)]
        print(f"{m_:5d} {v['n_fire']:5d} "
              f"{(v['recall_of_reference'] if v['recall_of_reference'] is not None else float('nan')):12.3f} "
              f"{v['extra_fires_not_in_reference']:14d} "
              f"{(v['degenerate_rate'] or 0):8.3f} "
              f"{(v['z_sd'] or float('nan')):7.3f} "
              f"{(v['z_abs_gt2_rate'] or 0):8.3f} "
              f"{out['time_model']['sec_per_game'][str(m_)]:8.1f}")
    sq = out["sequential"]
    print(f"[resweep] 逐次停止: 平均 {sq['mean_playouts_per_decision']:.1f}本/決定 "
          f"(中央 {sq['median_playouts_per_decision']:.0f} / p90 "
          f"{sq['p90_playouts_per_decision']:.0f}) → "
          f"約 {sq['sec_per_game_est']}秒/試合・発火 {sq['n_fire']}件"
          f"  ※optional stopping の留保あり")
    print("[resweep] 裾の再現（偶で |Â|>t → 奇でも |Â|>t かつ同符号）:")
    for t_, v in out["tail_replication"]["by_threshold"].items():
        r = v["replication_rate"]
        print(f"          t={t_}: {v['n_both_over_same_sign']}/{v['n_even_over']}"
              f" = {('%.3f' % r) if r is not None else '—'}")
    sh = out["split_half"]
    print(f"[resweep] 自己一致（偶 m={sh['m_per_half']} vs 奇 m={sh['m_per_half']}）: "
          f"発火 偶{sh['n_fire_even']}/奇{sh['n_fire_odd']}/両方{sh['n_fire_both']} "
          f"→ どちらかで発火した中の一致 {sh['agreement_of_either']} "
          f"/ Â の符号一致 {sh['sign_agreement']} (n={sh['n_sign_pairs']})")
    t = out["adv_tail_reference_m"]
    print(f"[resweep] |Â| の裾 (m={full}): >0.50 {t['abs_gt_0.50']} / "
          f">0.25 {t['abs_gt_0.25']} / >0.10 {t['abs_gt_0.10']} / n={t['n']} "
          f"/ sd={t['sd']}")
    print(f"[resweep] wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g0 = sub.add_parser("g0", help="関門G0: 候補集合の重なりを測る（対戦なし）")
    g0.add_argument("--data", default=DEFAULT_DATA)
    g0.add_argument("--model", default=DEFAULT_MODEL)
    g0.add_argument("--out", default="results/human_v2/r1_g0_candidate_overlap.json")
    g0.add_argument("--batch-size", type=int, default=256)
    g0.add_argument("--threads", type=int, default=8)
    g0.set_defaults(func=cmd_g0)

    def common(p, default_out):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--pairs", type=int, default=100,
                       help="相手1体あたりのペア数（バッテリー生成用）")
        p.add_argument("--games", type=int, default=18,
                       help="実際に回す試合数（先頭から。0=全部）")
        p.add_argument("--base-seed", type=int, default=20260812)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--out", default=default_out)

    dg = sub.add_parser("degen", help="【G1】退化検定: m=0 で教師と厳密一致するか")
    common(dg, "results/human_v2/r1_g1_degeneracy.json")
    dg.set_defaults(func=cmd_degen)

    na = sub.add_parser("nullarm", help="【G1】ヌル腕の偽陽性率")
    common(na, "results/human_v2/r1_g1_nullarm.json")
    na.add_argument("--m", type=int, default=32)
    na.add_argument("--threshold", type=float, default=0.0)
    na.add_argument("--sigma-mult", type=float, default=2.0)
    na.set_defaults(func=cmd_nullarm)

    rn = sub.add_parser("run", help="裁定器で対戦する（教師腕と同一実行内でペア）")
    common(rn, "results/human_v2/r1_run.json")
    rn.add_argument("--m", type=int, default=64)
    rn.add_argument("--threshold", type=float, default=0.0)
    rn.add_argument("--sigma-mult", type=float, default=2.0)
    rn.set_defaults(func=cmd_run)

    rp = sub.add_parser("replay", help="本測定のトレースからリプレイHTMLを作る")
    rp.add_argument("--run", default="results/human_v2/r1_run_m256.json")
    rp.add_argument("--outdir", default="decks/HydrapplePathA/replays")
    rp.add_argument("--out", default="results/human_v2/r1_replays.json")
    rp.set_defaults(func=cmd_replay)

    rs = sub.add_parser("resweep",
                        help="保存済みプレイアウトを間引いて m を振り直す（追加計算0）")
    rs.add_argument("--run", default="results/human_v2/r1_run_m256.json")
    rs.add_argument("--ms", default="8,16,24,32,64,128,256")
    rs.add_argument("--sigma-mult", type=float, default=2.0)
    rs.add_argument("--sigmas", default="1.5,2.0,2.5,3.0,4.0")
    rs.add_argument("--seq-min", type=int, default=8,
                    help="逐次停止で最低これだけは打つ")
    rs.add_argument("--out", default="results/human_v2/r1_resweep.json")
    rs.set_defaults(func=cmd_resweep)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
