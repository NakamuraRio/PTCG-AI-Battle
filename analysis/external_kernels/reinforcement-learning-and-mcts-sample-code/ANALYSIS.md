# 分析: kiyotah/reinforcement-learning-and-mcts-sample-code

## 結論

公式Search API上で、Transformerのpolicy/valueをPUCTへ組み込み、MCTSが作った
教師信号を自己対戦後にネットワークへ戻す最小Expert Iteration実装。
`maximim/ptcg-ensemble-pimc-mcts-agent`が実戦向けの決定化・rollout・安全制御を
重視するのに対し、本コードはニューラルMCTSと反復学習の接続方法を示す教材である。

そのまま本番利用する品質ではないが、現行Soft Distillation v3を
「MCTS expert → neural apprentice」へ発展させる際の学習ループとして有用。

## MCTSの構造

1. `search_begin`で観測から完全情報の探索状態を構築する。
2. 状態encoderが盤面価値`V(s)`、action decoderが各候補のpriorを出す。
3. 最大64個のactionを列挙し、`exp(policy * 10)`を正規化してpriorにする。
4. 選択は`Q + 0.4 * sqrt(N_parent) * P / (1 + N_child)`。
5. 未展開edgeを`search_step`で展開し、leafの`V(s)`をroot視点でbackupする。
6. rootで最も訪問されたactionを実行する。
7. root valueと各childの相対valueを学習sampleとして保存する。

相手手番ではselection時のQの符号を反転する。backup値そのものはroot player視点で
統一されている。

## Expert Iterationの構造

- 現行networkで100ゲーム自己対戦し、各意思決定でMCTS sampleを収集する。
- value targetは終端勝敗と探索valueを混ぜたTD(λ)風target。
- policy targetは訪問分布ではなく、各child valueとroot valueの差分。
- Huber lossでvalue encoderとaction decoderを同時更新する。
- これを5反復する。

AlphaZero型の骨格に近いが、replay buffer、Dirichlet noise、visit-count CE、
新旧modelのpromotion gateなどは省略されている。

## そのまま移植できない理由

1. `your_deck`と`your_prize`を元デッキから独立samplingしており、公開カードを
   差し引かない。カード枚数保存を満たすbelief samplingではない。
2. 相手の手札・デッキを固定カードで埋めるため、探索状態が実戦分布から大きく外れる。
3. action列挙が常に`maxCount`枚を選び、`minCount < maxCount`のpassや可変枚数を
   表現できない。
4. 先頭64個の辞書順actionしか探索せず、候補数が多いとpolicy上位actionを落とす。
5. MCTSは10 simulationだけで、教材の配線確認以上の探索強度はない。
6. policy targetがvisit分布でなくvalue差分回帰なので、探索方策の蒸留として不安定。
7. opponent/chance model、時間上限、例外fallback、探索失敗監視がない。

## 現行v3へ取り込む要素

- `SoftDistillV3`のcandidate logitsをPUCT priorとして使う。
- MCTSのaggregate visit分布をpolicy教師にする。
- root valueと終端勝敗をpublic value headの教師にする。
- MCTS生成データで方策を再学習し、更新後方策で再収集する反復構造を使う。

決定化、時間制御、rollout、fallbackは
`maximim/ptcg-ensemble-pimc-mcts-agent`側の設計を採用する。
