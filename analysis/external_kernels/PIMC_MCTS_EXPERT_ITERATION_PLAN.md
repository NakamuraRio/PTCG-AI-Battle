# Alakazam PIMC-MCTS Expert Iteration 実装計画

## 結論

2コードの長所を合成する。

- 探索・学習: `kiyotah`のneural PUCT + Expert Iteration
- 不完全情報・運用: `maximim`のensemble determinization + deadline + fallback
- prior: `soft_ppo_best.pt`のcandidate/count policy
- leaf value: 初期版は決定化された相手手札を入力する保存済み特権Criticと短いrollout
- apprentice: 現行`SoftDistillV3`をMCTS visit分布でfine-tune

外部コードを直接コピーせず、`src/ptcg_rl/mcts_expert/`として旧v3と完全分離する。

## 1. 探索対象

最初は次の条件だけMCTSを使う。

- `SelectContext.MAIN`
- `maxCount == 1`
- 合法候補3個以上
- policy entropyまたはtop-2 gapが不確実性閾値を超える

setup、強制選択、カード効果中の多枚数選択はv3方策へfallbackする。これにより
分岐数、可変枚数action、履歴分岐の複雑性を抑え、まずオンライン探索単体の増分を測る。

## 2. Belief / determinization

### 自分側

既知のAlakazam 60枚から、自分の手札・場・付与カード・進化元・トラッシュなど
公開済み/既知カードをmultisetで差し引く。残りを重複なしでdeck/prizeへ割り当てる。

### 相手側

学習・固定4相手評価では相手decklistが既知なので、その60枚から公開カードを差し引き、
hand/deck/prizeへ重複なしで割り当てる。提出時の未知相手は、公開されたcard IDから
archetype posteriorを更新し、deck候補を先にsampleしてからhidden zoneをsampleする。

mirror priorや固定カード埋めは使わない。各決定化について以下を検証する。

- zone合計とカードmultisetがdecklistと一致
- deck/prize/hand枚数が観測値と一致
- 公開カードと矛盾しない
- face-down activeにBasic Pokémonを保証

## 3. Action生成

rootのMAIN単一選択は各optionを1 actionとする。後続nodeを一般化するときは
`k ∈ [minCount, maxCount]`を必ず扱う。

全組合せ列挙ではなく、v3のcount priorとcandidate priorからbeam searchで上位action集合を
生成する。同値カードは`equiv_ids`でまとめ、semantic actionを先に探索して、実indexへ戻す。

action priorは概ね次で計算する。

`log P(a|I) = log P(k|I) + Σ log P(option_j | I, previous selections)`

これにより現行PPOの非復元samplingと整合する。

## 4. PUCT

統計はroot player視点の`N(s,a), W(s,a), Q(s,a)`で保持する。

`score = signed_Q + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))`

- root player手番: `signed_Q = Q`
- opponent手番: `signed_Q = -Q`
- 未展開edge: parent valueをFPUとして使用
- root action: 全決定化のvisitを合算し最大visitを選ぶ

大会の600秒bankを使い、初期値は16 determinizations × 256 simulations。
Criticalは8秒、Endgameは5秒、1手最大12秒、最終60秒を安全床として残す。
simulation上限よりwall-clock deadlineを優先し、p95 latency、engine error、
fallback率を計測しながら調整する。

## 5. History GRUの分岐

現行`HistoryTracker`はmutableなので探索木で共有しない。Nodeはraw public event列を
immutable snapshotとして持ち、`search_step`後の`observation.logs`を子node専用列へ追加する。
96イベントを超えたら末尾だけ保持し、network評価時に`encode_history(events, mover)`で
行動プレイヤー視点へ変換する。

以下をテストする。

- sibling間で履歴が混ざらない
- root実履歴が探索後に変化しない
- simulated SELF/OPPの相対化がacting playerと一致

## 6. Leaf評価

現行PPOではActor内`value_head`より独立`PrivilegedCritic`が実際に学習されている。
初期prototypeではcheckpointのCriticを復元し、各決定化でsampleした相手手札を入力する。
複数決定化で平均すればbelief-conditioned valueの近似になる。

ただし探索先は学習分布外になり得るため、次を併用する。

- terminal: 勝敗`-1/0/+1`
- non-terminal: calibrated Critic value
- 短いv3-guided rolloutまたはprize/board heuristic
- value disagreementが大きいleafは追加simulation対象

オンライン探索が有効と確認できた後、MCTS/自己対戦軌跡からpublic-information value headを
別途学習し、提出時のleaf evaluatorを軽量化する。

## 7. Expertデータ

`data/mcts_expert_v1/Alakazam/`へ旧データと分離して保存する。

各root sampleに以下を保持する。

- v3 encoded observationと公開履歴
- semantic action一覧
- 決定化ごとのvisit/Q
- aggregate visit distribution
- root value、最終勝敗
- policy entropy、search latency、fallback/error
- belief/archetype IDとseed

MAIN単一選択ではaggregate visitを直接candidate targetにできる。将来の複数選択では
visitをcount分布とcandidate marginalへ分解する。

## 8. Apprentice学習

初期checkpointは`soft_ppo_best.pt`、出力は
`decks/Alakazam/models/mcts_expert_v1_round_<n>.pt`とする。

損失:

- `L_policy`: MCTS visit分布とのcross entropy
- `L_count`: MCTS action枚数分布とのcross entropy
- `L_value`: root search valueと終端勝敗の混合targetへのHuber loss
- `L_anchor`: `soft_ppo_best`への小さいKLで破壊的更新を抑止

1 roundは「現行apprenticeで対戦収集 → MCTS教師生成 → apprentice更新 →
固定評価」。promotion gateを通ったcheckpointだけ次roundの収集方策へ採用する。

## 9. 評価gate

### 配線gate

- 全action合法
- search API error 0
- timeout 0
- p95 latencyが提出予算内
- determinizationのカード保存違反0
- 同seedで探索結果が再現可能

### 性能gate

まず従来の4相手×100戦でscreeningする。その後、候補checkpointだけ試合数とseedを増やす。

- 平均勝率: 73.3% baselineから+3pt以上
- Dragapult: 44%から+5pt以上
- 各他matchup: -3ptを超える回帰なし
- MCTS online policyと蒸留apprenticeを別々に評価

MCTS onlineだけ強くapprenticeが弱い場合は教師target表現の問題、両方弱い場合はbelief、
leaf value、探索深さの問題として切り分ける。

## 10. 実装ファイル案

```text
src/ptcg_rl/mcts_expert/
  belief.py          # multiset整合determinization / archetype posterior
  actions.py         # semantic action / beam / prior
  history.py         # branch-safe public history
  node.py            # PUCT統計
  search.py          # Search API、deadline、ensemble aggregation
  evaluator.py       # v3 policy + critic + rollout
  policy.py          # online PIMC-MCTS wrapper / fallback
  data.py            # expert shard schema
  train.py           # MCTS target distillation

configs/mcts_expert_v1.yaml
scripts/eval_mcts_expert.py
scripts/gen_mcts_expert.py
scripts/train_mcts_expert.py
tests/test_mcts_belief.py
tests/test_mcts_actions.py
tests/test_mcts_history.py
tests/test_mcts_search.py
```

## 推奨実装順

1. belief samplerとカード保存テスト
2. MAIN単一選択だけのonline PIMC-PUCT
3. v3 fallback、deadline、例外安全性
4. 4相手×100戦で`soft_ppo_best`との純粋A/B
5. search visitを保存するexpert collector
6. round 0 apprentice蒸留
7. promotion gate付き反復
8. opponent archetype posteriorと複数選択beamへ拡張
