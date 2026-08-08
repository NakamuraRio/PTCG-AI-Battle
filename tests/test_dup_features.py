"""v3.2 候補重複特徴（dup_before / hand_same / already）の不変条件。

背景（2026-08-09 の実測）:
  複製NNは教師との勝率差 -2.30pt で、リプレイ3件のうち2件が同じ誤りだった
  ——**サーチで同名カードを2枚取る**。教師はサーチ採点ループで
  `hand_counts[card.id] += 1` を回し、同名の2枚目以降を -100000（基本草は -200）
  する。実測でオーガポンexの1枚目 +22000 / 2枚目 -78000（差ちょうど100000）。

  一方NNの候補は互いを見られない（cross-attention の相手は盤面エンティティであって
  他の候補ではない）ため、**重複を数えること自体が原理的に不可能**だった。
  そこで教師の減点述語 (手札の同名枚数 + 自分より前の同名候補数) > 0 を
  そのまま候補特徴として渡す。

固定する性質:
  1. 同じカードIDの候補には出現順に dup_before が 0,1,2… と入る
  2. hand_same は手札にある同名の枚数を反映する
  3. already は上2つの合計が1以上のときだけ1
  4. **旧スキーマのチェックポイントは出力を1ビットも変えずに読める**
     （相手プールのBC5体と残差土台を使い続けるため。ゼロ埋めで寄与0）
"""
from __future__ import annotations

import numpy as np
import torch

from ptcg_rl.soft_distill_v3 import features as V3
from ptcg_rl.soft_distill_v3.model import (ModelConfig, SoftDistillV3,
                                           collate_v3, load_checkpoint)

from test_soft_distill_v3 import _sample


def _obs(hand_ids: list[int], option_card_ids: list[int]) -> dict:
    """手札と選択肢（すべて looking エリアのカード）だけを持つ最小の観測。"""
    looking = [{"id": cid} for cid in option_card_ids]
    return {
        "current": {
            "turn": 3,
            "yourIndex": 0,
            "stadium": [],
            "looking": looking,
            "players": [
                {"hand": [{"id": c} for c in hand_ids], "deck": 40,
                 "active": [], "bench": [], "discard": [], "prize": [0] * 6},
                {"hand": [], "deck": 40,
                 "active": [], "bench": [], "discard": [], "prize": [0] * 6},
            ],
        },
        "logs": [],
        "select": {
            "context": 7,          # TO_HAND（サーチ）
            "type": 1,
            "minCount": 0,
            "maxCount": 2,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": [
                {"type": 1, "area": 12, "index": i, "playerIndex": 0}   # 12=LOOKING
                for i in range(len(option_card_ids))
            ],
        },
    }


def test_dup_before_counts_earlier_same_card():
    """同じカードIDの候補には出現順に 0,1,2… が入ること。"""
    enc = V3.encode_observation_v3(_obs([], [96, 96, 96, 150]), None)
    cont = enc["candidate_cont"]
    assert cont.shape[1] == V3.CANDIDATE_CONT_DIM
    dup = [round(float(x) * 4) for x in cont[:, -3]]
    assert dup == [0, 1, 2, 0], dup


def test_hand_same_reflects_hand_and_already_is_the_predicate():
    """hand_same は手札の同名枚数、already は教師の減点述語と一致すること。"""
    # 手札にオーガポン(96)が1枚。候補は 96, 150, 150。
    enc = V3.encode_observation_v3(_obs([96], [96, 150, 150]), None)
    cont = enc["candidate_cont"]
    hand_same = [round(float(x) * 4) for x in cont[:, -2]]
    already = [float(x) for x in cont[:, -1]]
    assert hand_same == [1, 0, 0], hand_same
    # 96: 手札に1枚あるので already=1 / 150の1枚目は0 / 2枚目は前に1枚あるので1
    assert already == [1.0, 0.0, 1.0], already


def test_features_are_zero_when_no_duplicates():
    """重複が無い局面では3特徴とも0（従来と同じ入力に見える）。"""
    enc = V3.encode_observation_v3(_obs([], [96, 150, 655]), None)
    cont = enc["candidate_cont"]
    assert np.allclose(cont[:, -3:], 0.0)


def test_old_checkpoint_loads_and_output_is_unchanged(tmp_path):
    """旧スキーマの重みはゼロ埋めで読め、**出力が1ビットも変わらない**こと。

    ここが崩れると、相手プールのBC5体と残差土台の挙動が静かに変わり、
    過去の全測定が比較不能になる。
    """
    cfg = ModelConfig(hidden_dim=32, card_emb_dim=8, history_dim=16,
                      type_emb_dim=4, n_heads=2, n_entity_layers=1)
    net_new = SoftDistillV3(cfg).eval()

    # 旧版相当: candidate_proj の入力を3列だけ削ったstate_dictを作る
    state = {k: v.clone() for k, v in net_new.state_dict().items()}
    key = "candidate_proj.0.weight"
    state[key] = state[key][:, :-3].clone()
    torch.save({"schema": "soft_distill_v3_1", "model_config": cfg.__dict__,
                "model": state}, tmp_path / "old.pt")

    net_old, _ = load_checkpoint(str(tmp_path / "old.pt"), "cpu")
    padded = net_old.state_dict()[key]
    assert torch.allclose(padded[:, -3:], torch.zeros_like(padded[:, -3:]))

    # 新特徴に非ゼロを入れても、ゼロ列なので出力は変わらない
    samples = [_sample(i) for i in range(3)]
    for s in samples:
        s["candidate_cont"][:, -3:] = 1.0      # 新特徴に非ゼロを入れる
    batch = collate_v3(samples)
    with torch.no_grad():
        logits_a, _, _ = net_old(batch)
    for s in samples:
        s["candidate_cont"][:, -3:] = 0.0
    with torch.no_grad():
        logits_b, _, _ = net_old(collate_v3(samples))
    assert torch.equal(logits_a, logits_b)
