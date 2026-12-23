"""層2マルチタスク事前学習（盤面読みライン C3・フェーズ2）。

蒸留損失（自デッキ・教師スコアsoft目標）に補助タスク(a)〜(d)を足し、
SoftDistillV3 の胴体（state_fuse 出力 h）へ相手情報を書き込む。
soft_distill_v3 は import のみ（凍結リスト README §6）。
"""
from .heads import AuxHeads, NEXT_TYPE_CLASSES, aux_losses  # noqa: F401
from .data import (  # noqa: F401
    AuxLabels,
    build_arch_vocab,
    collate_aux_labels,
)
