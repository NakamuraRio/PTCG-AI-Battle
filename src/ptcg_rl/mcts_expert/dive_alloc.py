"""ファントムダイブのダメカン配分の列挙と、配分後の盤面（葉）の構築。

# 設計の要点

## 1決定=1個・インデックスは6個を通して固定
実測（40系列すべて）で、6個を置く途中に**選択肢リストもベンチ構成も変化しない**ことを
確認した。HPが10まで削れてもベンチから消えない。ポケモンTCGのルール上、きぜつ判定は
ワザの解決が全部終わってから行われるため。

    1個目 選択=[1] ベンチHP=[60, 110]
    ...
    6個目 選択=[0] ベンチHP=[10, 110]   ← 10でも選択肢は2つのまま

したがって配分は「option index の重複組合せ」でそのまま表現でき、実行中の
インデックス再マッピングは不要。

## 葉 = 「6個を置いた直後・きぜつ解決前」の盤面
学習時も推論時も **HPの引き算だけ** で作れるようにするための定義。
これは「真の盤面」である必要はない。モデルの入力は本質的に
`(決定時の盤面, 配分)` のペアであり、HP引き算した盤面はそのペアの**決定的なエンコード**。
勝率 w は実エンジンの続き（きぜつも解決される）から測るので、
**ラベルは正しく・入力は推論時に再現可能** という両立ができる。
"""
from __future__ import annotations

import copy
import itertools
from typing import Any, Iterable

# ファントムダイブが配るダメカンの個数
DIVE_COUNTERS = 6
# ダメカン1個あたりのダメージ
COUNTER_DAMAGE = 10


def enumerate_allocations(n_targets: int, n_counters: int = DIVE_COUNTERS
                          ) -> list[tuple[int, ...]]:
    """n_counters 個を n_targets 体へ配る全通りを (各体の個数) タプルで返す。

    重複組合せ C(n_counters + n_targets - 1, n_targets - 1) 通り。
    ベンチ5体・6個なら C(10,4) = 210。

    >>> len(enumerate_allocations(5))
    210
    >>> len(enumerate_allocations(4))
    84
    >>> enumerate_allocations(1)
    [(6,)]
    """
    if n_targets <= 0:
        return []
    if n_targets == 1:
        return [(n_counters,)]
    out: list[tuple[int, ...]] = []
    # 仕切り棒（stars and bars）で列挙
    for bars in itertools.combinations(range(n_counters + n_targets - 1),
                                       n_targets - 1):
        alloc = []
        prev = -1
        for b in bars:
            alloc.append(b - prev - 1)
            prev = b
        alloc.append(n_counters + n_targets - 1 - prev - 1)
        out.append(tuple(alloc))
    return out


def legal_targets(obs: dict, immune_fn=None) -> list[int]:
    """DAMAGE_COUNTER_ANY の select.option のうち、実際に置ける選択肢のindexを返す。

    immune_fn(card) -> bool を渡すと、その対象を除外する
    （ミストエネ・バトルコロシアム等でダメカンが乗らない相手）。
    """
    sel = obs.get("select") or {}
    opts = sel.get("option") or []
    if immune_fn is None:
        return list(range(len(opts)))
    keep = []
    for i, o in enumerate(opts):
        card = _card_at(obs, o)
        if card is None or not immune_fn(card):
            keep.append(i)
    return keep


def _card_at(obs: dict, opt: dict) -> dict | None:
    """option が指すポケモンの dict を返す（相手の active/bench）。"""
    cur = obs.get("current") or {}
    pi = opt.get("playerIndex")
    if pi is None:
        pi = 1 - int(cur.get("yourIndex", 0))
    players = cur.get("players") or []
    if pi >= len(players):
        return None
    ps = players[pi] or {}
    area = opt.get("area")
    idx = opt.get("index")
    arr = ps.get("active") if area == 4 else ps.get("bench")
    arr = arr or []
    if not isinstance(idx, int) or idx >= len(arr):
        return None
    c = arr[idx]
    return c if isinstance(c, dict) else None


def alloc_to_index_sequence(alloc: tuple[int, ...],
                            target_indices: list[int]) -> list[int]:
    """配分タプルを「6回の選択で出す option index の列」へ展開する。

    インデックスは系列を通して固定なので、単純に繰り返すだけでよい。

    >>> alloc_to_index_sequence((2, 0, 4), [0, 1, 2])
    [0, 0, 2, 2, 2, 2]
    """
    seq: list[int] = []
    for cnt, oi in zip(alloc, target_indices):
        seq.extend([oi] * cnt)
    return seq


def apply_allocation(obs: dict, alloc: tuple[int, ...],
                     target_indices: list[int]) -> dict:
    """配分を適用した後の obs（葉）を**引き算だけ**で構築する。

    きぜつ解決は行わない（定義どおり）。HPが0以下になってもベンチに残す。
    学習時・推論時の双方でこの関数を使うことで、入力の一致を保証する。
    """
    leaf = copy.deepcopy(obs)
    sel = leaf.get("select") or {}
    opts = sel.get("option") or []
    cur = leaf.get("current") or {}
    for cnt, oi in zip(alloc, target_indices):
        if cnt <= 0 or oi >= len(opts):
            continue
        o = opts[oi]
        pi = o.get("playerIndex")
        if pi is None:
            pi = 1 - int(cur.get("yourIndex", 0))
        players = cur.get("players") or []
        if pi >= len(players):
            continue
        ps = players[pi] or {}
        arr = ps.get("active") if o.get("area") == 4 else ps.get("bench")
        arr = arr or []
        idx = o.get("index")
        if not isinstance(idx, int) or idx >= len(arr):
            continue
        c = arr[idx]
        if isinstance(c, dict) and c.get("hp") is not None:
            c["hp"] = c["hp"] - cnt * COUNTER_DAMAGE
    return leaf


def candidate_leaves(obs: dict, immune_fn=None, n_counters: int = DIVE_COUNTERS
                     ) -> list[tuple[tuple[int, ...], list[int], dict]]:
    """この決定点の全候補を (配分, index列, 葉obs) のリストで返す。

    学習時のラベル生成でも、推論時の候補採点でも、**同じ関数**を使う。
    ここが食い違うと「学習した入力と推論の入力が別物」という事故になる。
    """
    tgt = legal_targets(obs, immune_fn)
    if not tgt:
        return []
    out = []
    for alloc in enumerate_allocations(len(tgt), n_counters):
        leaf = apply_allocation(obs, alloc, tgt)
        out.append((alloc, alloc_to_index_sequence(alloc, tgt), leaf))
    return out
