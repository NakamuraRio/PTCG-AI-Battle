# 分析: maximim/ptcg-ensemble-pimc-mcts-agent

## 結論
公式forward model (`search_begin`/`search_step`/`search_end`) を使い、
**「決定化(Determinization) × UCT-MCTS × アンサンブル投票」** で着手を決める探索エージェント。
隠匿情報（自分のデッキ/サイド、相手の手札/デッキ）を毎回ランダムにサンプリングして
「完全情報ゲーム」に変換 (=PIMC) し、その上でMCTSを回す。
leaf評価は静的評価ではなく **F0ヒューリスティックを両者の方策とするrollout**。
**探索する場面を厳しく絞り**（MAIN かつ maxCount==1 かつ選択肢3つ以上）、
それ以外・探索失敗・残時間不足では監査済みのF0ヒューリスティックに丸ごとフォールバックする。

実測（README記載）: F0比 ~58% 勝率 (512自己対戦, p<0.001), engine error 0 / timeout 0。
出荷設定: 10決定化 × 80 sims, 1.5s/手, rollout深さ24, banked-time安全床あり。

## アーキテクチャ（2ファイル構成）
- `heuristic.py` (F0): デッキ非依存・例外を投げない・ターン行動上限ありの堅牢ベースライン。
  カードDB(`all_card_data`/`all_attack`)を読んでオプションをスコアリングし1手選ぶ。
  → MCTS側のrollout方策・leaf評価・全フォールバックを兼ねる「土台」。
- `main.py` (F1): 上のMCTSラッパ。`heuristic`をimportして再利用。

## MCTS実装の要点（main.py）
1. **determinize()**: publicに見える自分の盤面・手札・捨て札を数え、デッキ60枚から差し引いた
   残りをシャッフルして deck/prize に割当。相手は不明なので「ミラー事前分布」（自分のプールから
   サンプル）で代用。先頭にbasicを1枚保証して非合法状態を回避。
2. **_enumerate_actions()**: select の組合せ(maxCount個まで)を辞書順に最大 `ACTION_ENUM_CAP=64` 個列挙。
3. **_Node**: 遅延展開。terminal判定は `obs.current.result`、非終端は静的 `_state_value` を初期値に持つ。
4. **選択(selection)**: UCTの変種。
   `score = Q + C_PUCT*sqrt(N_parent+1) * prior/(1+vis)`、`prior = 1/子数`（PUCT風だがpolicy netはなし）。
   **相手手番では Q を反転** (`q = -q`) → minimax的に自分視点へ統一（negamax）。
   未展開子は親の平均Qを first-play urgency として暫定利用。
5. **展開+評価**: 未展開子を `search_step` で1手進めてNode化、`USE_ROLLOUT` なら `_rollout` で
   深さ24までF0方策で両者プレイ→終局/打切り値を [-1,1] で返しbackprop。
6. **アンサンブル**: `N_DETERMINIZATIONS` 回 determinize→MCTS を回し、root子の **訪問回数を合算投票**。
   最多得票のactionを採用。→ 決定化単体の「strategy fusion」を緩和。
7. **安全機構**: sim上限 + wall-clock deadline + `remainingOverageTime` 床(90s) + 全例外捕捉でF0退避。

## なぜこの設計か（不完全情報ゲームの定石）
- forward modelがあり1手あたりの時間が短い → オフライン求解不要・anytime な
  Determinized/PIMC + MCTS が最適。
- 決定化の弱点(strategy fusion: 各決定化で隠匿情報を「見えている」前提で最適化してしまう)を
  **複数決定化のアンサンブル投票**で平滑化。
- policy/value網がない代わりに、ドメイン知識の詰まったF0をrollout方策に使い探索効率を底上げ。

## 自プロジェクト(PPO自己対戦)への示唆
- 我々のPPO学習方策を、このコードの `heuristic._decide` の位置（rollout方策 / leaf評価）に
  差し込めば AlphaZero的な「policy-as-rollout / value-as-leaf」へ拡張可能。
- 評価ベンチとして F0(=heuristic.py) は再利用価値が高い（デッキ非依存・堅牢）。
- 「探索する場面を絞り、それ以外は堅いヒューリスティックに退避」という二段構えは
  timeout/engine-error をゼロに保つ実戦的な設計。提出パイプラインに取り込む価値あり。
