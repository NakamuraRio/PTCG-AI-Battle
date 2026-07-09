# External Kernels — 外部公開コードの分析置き場

Kaggle等で公開されている競合エージェントのコードを取得・分析するための専用ディレクトリ。

## 運用ルール
- 取得: `kaggle kernels pull <user>/<kernel> -p ./<kernel-name>/`
- 1カーネル = 1サブディレクトリ。元コード（ipynb等）は改変せず保存。
- 分析メモは各サブディレクトリ内に `ANALYSIS.md` として残す（手法・強み・自プロジェクトへの示唆）。

## 分析済み
| ディレクトリ | 手法 | 一言 |
|---|---|---|
| `reinforcement-learning-and-mcts-sample-code/` | Neural PUCT + Expert Iteration | Transformerのpolicy/valueをSearch API上のMCTSへ入れ、自己対戦結果で反復学習する教材実装 |
| `ptcg-ensemble-pimc-mcts/` | Ensemble-PIMC + MCTS (UCT) | 公式forward modelを使った決定化MCTSのアンサンブル。F0ヒューリスティックをrollout方策&フォールバックに利用 |

## 自プロジェクト向け統合案
- [PIMC-MCTS Expert Iteration 実装計画](PIMC_MCTS_EXPERT_ITERATION_PLAN.md)
