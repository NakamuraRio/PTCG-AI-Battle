# PTCG AI 開発 進捗ドキュメント（Alakazam / フーディン）

> 目的: rule-base を IL(BC/DAgger) で温め → PPO 自己対戦で教師超えを狙う（[[il-rl-plan]]）。
> 本ファイルは**追記式**。冒頭の「現状サマリ／次アクション」を最新に保ち、末尾の「作業ログ」に日付順で追記する。
> 最終更新: 2026-07-09

---

## 現状サマリ（最新）

**主軸 = 人間リプレイ模倣ライン（H系列）**。Kaggle上位提出のエピソードを教師に human-BC → 人間アンカーPPO で「人間らしさ（一致率）」と「強さ（L1）」の両立を狙う。詳細方針は [REQUIREMENTS.md](REQUIREMENTS.md)。L1=固定4相手×100戦（`mega_lucario`/`ionos`/`dragapult`/`mega_abomasnow`。旧表記 luca/iono/drag/abom と同一）。一致率=人間強豪の held-out 24,483決定に対する top-1 一致（strict）。

### 現在の到達点（正式評価＝100戦/相手の固定再評価）

| モデル | L1平均 | drag | 一致率(strict) | ファイル / 状態 |
|---|---|---|---|---|
| 教師(rule-base本体) | 58% | 32 | — | 基準線 |
| BC v3（bot教師蒸留） | 51.8% | 23 | 44.7% | `bc_soft_distill_v3.pt`（旧土台） |
| v3 PPO（bot自己対戦） | **73.3%** | 44 | 49.4% | `soft_ppo_best.pt`。強いが人間離れ。**退避線** |
| H2a human-BC | 61.0% | 45 | **66.5%** | ✅Gate全通過。`human_bc_v1.pt`（人間アンカー元） |
| H3a human-PPO v1 (β_end=0.01) | 70.3%※ | 44 | 52.8% | L1 PASS / **一致率FAIL**（後半に人間から漂流） |
| H3a' v2 (β_end=0.05 + PBRS-Φv1) | **73.5%** | **56** | 未計測 | ★L1最良・drag改善。一致率未測でGate未完 |
| H3a' v3 (β_end=0.05のみ, 統制群) | 62.3% | 48 | 56.2% | PBRS除去。best checkpointが弱く要再検証 |
| H3a' v4 (short500k + 校正Φv2b) | 63.3% | 43 | 60.5%(best)/61.9%(latest) | 一致率は gate 61.5% 近傍まで回復 |

※H3a v1のL1は独立2回(68.5/72.0)の200戦統合値。他は各100戦/相手の best checkpoint 再評価。

### 未確定（次に潰す）
- **v2の一致率が未計測** — L1最良(73.5%)かつ dragapult 56% だが、H3a' の本命gate（一致率≥61.5%）が測れておらず合否未確定。
- **v3の best checkpoint 汚染疑い** — 学習中40戦評価で 0.781 を記録した点を best 採用したが、100戦再評価では 62.3%。peak-picking の典型（REQUIREMENTS §6.2 が禁止）。v2 vs v3 のPBRS純寄与比較はこの汚染込みで解釈する。

### 診断で判明した根本ボトルネック（重要・bot教師ライン時代）
1. **特徴量(観測)の情報天井** — BC top1 一致率が **86.7%** で頭打ち（DAggerを重ねても不変）。rule-base が使う永続ログ由来の履歴等を観測が持たないため。特に **ionos / dragapult は BC でも PPO でも 0.1〜0.3 で固着**。→ BC・PPO 共通の天井。
2. **PPO の報酬信号が希薄** — 終端±1のみ＋自己対戦70%（ほぼ互角スナップショット）で advantage 分散が小さく、**方策損失≈0**・+20ptに3M step。学習が遅く不安定。
3. **拡散/停滞の病理** — 学習が進むと **エントロピー上昇(0.67→0.8)・試合ターン増(14→60)**。決め切らず引き延ばす局所最適に落ちている。

### 次アクション（ROI順・2026-07-09時点）
1. **v2の人間一致率を計測**（最優先）: `soft_ppo_human_v2` best/latest を v4 と同一の held-out 24,483決定で測り、H3a' 本命gate（≥61.5%）の合否を確定。L1 73.5%・drag 56% を一致率が支えれば H3a' の最有力候補。
2. **v2 vs v3 でPBRS-Φの純寄与を確定**: 差分はPBRS-Φv1の有無のみ。ただしv3 best は peak-picking 汚染疑いがあるため、両者を同一プロトコル（同一step群・200戦）で再評価してから判断。
3. **Φの質を上げる**: 校正Φv2b（value_phi_v2_all_pretrain_calibrated）とΦv1でPBRS効果が割れている。序盤turn帯AUCを上げたΦが本当にPPOを改善するかを1変数で検証。
4. **確定後にドキュメント同期**: 合否をREADME共有ボード（Codexと共用）へ反映。
5. **RUDDERはPPO接続しない**: Phase 2全量でaction増分gate未達（保留のまま）。
6. **退避線の維持**: bot系 `soft_ppo_best.pt` 73.3% と human-BC `human_bc_v1.pt` は無傷で保持。提出のフォールバックとして常に温存。

---

## 環境・実行メモ

- 学習セッション: `screen -ls` → `ptcg-Alakazam-<RUN>`。TensorBoard: `make tb`（logdir=decks、run名でフィルタ）。稼働runは更新時刻が最新のもの。
- 学習者本体の指標(TB): `1_成績/勝率(平均_vs_ルールベース4種)`, `1_成績/TrueSkill μ`。`5_その他/PFSP勝率EMA_*` は対戦相手(snap_N含む)で学習者ではない。
- inotify watch 枯渇対策済: [.vscode/settings.json](.vscode/settings.json) で `.venv` 等を監視除外（9626→62 dir）。反映は「Developer: Reload Window」。

### 主要コマンド
```bash
# 教師データ生成（STOP対応・要再生成済み）
make gen-expert DECK=Alakazam GAMES=3000

# BC温め（DAgger+MARWIL）→ decks/Alakazam/models/bc_init.pt
make bc-dagger DECK=Alakazam ITERS=4 GAMES=400 PTEACHER=0.25 MARWIL=0.5

# BC→RL（PPO, KLアンカー減衰付き, PFSPリーグ）背景起動
make bcrl-bg DECK=Alakazam RUN=pfsp_bcrl STEPS=2000000

# 評価（勝率計算）
make eval DECK=Alakazam AGENT=policy GAMES=100 \
    CHECKPOINT=decks/Alakazam/models/policy_latest.pt OUT=results/alakazam_ppo_latest.json

# HTMLリプレイ（特定モデルで対戦生成）
make replay-all DECK=Alakazam MODEL=decks/Alakazam/models/bc_init.pt HIDDEN=256 CARD_EMB=64
```

---

## 実装済みの変更（コード）

- **STOPトークン**（min=0の見送り/可変枚数を表現・学習）: [features.py](src/ptcg_rl/features.py)(`STOP_OPTION_TYPE`, `stop_index_of`), [pointer_policy.py](src/ptcg_rl/agents/pointer_policy.py)(`sample_action` STOP対応・`env_action`), [expert_gen.py](src/ptcg_rl/data/expert_gen.py)(ラベル拡張), [bc_pointer.py](src/ptcg_rl/training/bc_pointer.py)。PPO/PBRS 側も整合（[ppo_ptcg.py](src/ptcg_rl/training/ppo_ptcg.py), [ppo_ptcg_pbrs.py](src/ptcg_rl/training/ppo_ptcg_pbrs.py)）。※旧教師データは非互換→再生成必須。
- **DAgger**: [scripts/train_bc_dagger.py](scripts/train_bc_dagger.py)、`generate(roll_in, p_teacher)`。現方策でロールイン→rule-base再ラベル→集約再学習。
- **MARWIL**: [bc_pointer.py](src/ptcg_rl/training/bc_pointer.py) `marwil_beta`（勝ち筋を強く模倣）。
- **Makefile**: `bc-dagger` ターゲット、`replay`/`replay-all` に `MODEL/HIDDEN/CARD_EMB`。
- **cabt_replay**: `--card-emb` 追加（BCは256/64）。
- 設定: [configs/bc_pretrain.yaml](configs/bc_pretrain.yaml)(marwil/dagger), [configs/ppo_bc_rl.yaml](configs/ppo_bc_rl.yaml)(KL減衰0.05→0.005/1M, ent0.001, PFSP)。
- テスト: [tests/test_stop_token.py](tests/test_stop_token.py) 他。全34件グリーン。

---

## 作業ログ（追記部・日付順）

### 2026-07-02
- **BC不振の原因分析**: 教師58%に対しBC v1が~17%。教師データが「勝ちmatchupに偏り・pass/枚数を表現不能・covariate shift」。純BCの限界と判断。
- **IL手法の実装**: STOPトークン(表現修正)＋DAgger(分布補正)＋MARWIL(勝ち筋重み)を実装。教師データをSTOP対応で全再生成(199,289サンプル)。
- **BC v2 学習・評価**: DAgger 4反復。val_top1 は 0.86 で反復間ほぼ不変。評価 **19.8%**（v1比 +3pt、dragapult/abomasnow が改善、lucaは誤差）。
- **診断**: top1 全体86.7% / STOPあり決定71% / 完全pass は 0.2%(=当初の「毎ターン強制発火」仮説は外れ)。**天井は表現(特徴量)側**と結論。
- **BC→RL(PPO) 4M step**: `pfsp_bcrl`。20%→ピーク0.42(step≈3.64M)→最終0.23。μ 418→530。**方策損失≈0・エントロピー上昇・ターン増**＝信号希薄＋拡散停滞。
- **結論の更新**: 「BC勝率が低いからPPOが学べない」は半分。PPOは20%から42%まで改善できた。真因は(1)特徴量天井(BC=PPO共通)と(2)PPOの報酬信号希薄。→ 次はPBRS報酬＋エントロピー抑制、自己対戦比率↓、特徴量拡張。
- **BC v3を別系統で実装**: `src/ptcg_rl/soft_distill_v3/`。旧BCとは非互換のSoft Rule-Score Distillation。データ=`data/expert_soft_v3/Alakazam/`、重み=`bc_soft_distill_v3.pt`、ログ=`runs/bc_soft_distill_v3/`。
- **改善1 Candidate Encoder**: source/target/context/effect/attackを分離。ATTACH/EVOLVEの対象entityを保持し、候補→盤面entity cross-attentionで評価。
- **改善2 同値行動＋Count Head**: 同一意味のカードコピーをequivalence groupで学習。可変枚数はSTOP依存ではなく0–60のcount headで予測。
- **改善3 History GRU**: 公開ログ最大96イベント（カード移動、ATTACH、EVOLVE、ATTACK、HP変化等）を試合内履歴として入力。
- **教師信号**: rule-baseの全option scoreを状態内robust scaleでsoft分布化。hard top-1だけでなく候補順位をKL/CEで蒸留。
- **検証**: 実rule-base 4ゲーム/299サンプルで、生成→1 epoch学習→4相手実ゲーム推論を完走。全37テスト成功。本番性能値は3000ゲーム再生成・本学習後に測定する。
- インフラ: inotify watch枯渇を `.vscode` 監視除外で解消。
- **v3学習最適化(GPU)**: `_teacher_distribution`をベクトル化(per-sample quantileループ→行nan-ops、旧版と等価テスト固定)、TF32有効化、batch128→512、教師soft分布エントロピーのサニティlog追加。2×A6000認識(以前の未検出は一時要因)。小型モデルゆえ単GPU飽和が最適でDataParallelは不採用。
- **★BC v3 本学習・評価**: 3000ゲーム生成→20 epoch GPU学習。teacher分布エントロピー1.206(健全、one-hot潰れ無し)。**評価 51.8%**(luca65/iono42/drag23/abom77)＝v2 19.8%から+32pt、**教師58%の89%・目標40%を大幅超過**、lucarioは教師超え。val_equiv=0.981。
- **結論**: 前回診断「ボトルネックは特徴量の情報天井」を実証。History GRU(永続ログ情報)＋候補cross-attn＋soft蒸留でv2の86%模倣天井を突破。残差最大はdragapult(23% vs 教師32%)。次は**v3をPPOへ接続**して教師超えを狙う（アーキ非互換のため要PPO側改修）。
- **★v3対応PPO 実装**: `src/ptcg_rl/soft_distill_v3/ppo.py`（旧PPOと完全分離）。行動=count head(枚数k)×candidate logits(非復元k個)、log π=logP(k)+Σlog P(opt)。履歴は encode_v3 が各決定に焼き込むためrecurrent BPTT不要（遷移=特徴dict保持→collate再forward）。value_headをcritic流用、BC v3へKLアンカー(0.1→0.01/500k減衰)、自己対戦0.4:ルールベース0.6混合、ent_coef0.005。dropoutは0化しtrain固定（GRU cudnn backward＋PPO比率整合）。CLI `scripts/train_soft_ppo.py`、config `configs/ppo_soft_v3.yaml`、`make soft-ppo(-bg)`。GPUで collect→update(KL込)→eval→v3保存/読込を実機スモーク完走、全40テスト緑。
- **v3 PPO 実行開始 & TBタグ整合**: `make soft-ppo-bg` で学習開始。TBタグを旧PPO(`pfsp_bcrl`)と同一化（`1_成績/勝率(平均_vs_ルールベース4種)`, `4_学習PPO/*`, `5_その他/*`）し同一グラフで比較可能に。重みは非依存なので**再学習不要**、`INIT=soft_ppo_latest.pt` で続きから再開すれば整合タグで記録される（Makefileに `INIT` 追加）。
- **ドキュメント整備**: README冒頭の共有ボード・TRAINING.md を v3 主軸に更新（v3ワークフロー節・クイックリファレンス追加、旧v2は参考扱い）。

### 2026-07-03
- **非対称Critic＋resume対応を確定**: 学習時だけ相手手札プールを見る独立Criticを追加。Actor trunkへの隠れ情報勾配はdetachし、推論は公開情報のみ。checkpointへCriticとstepを保存し継続学習可能にした。
- **v3 PPO固定評価**: `soft_ppo_best.pt`を4相手×100戦で評価し、**73.3%**（luca80 / iono74 / drag44 / abom95）。BC v3比+21.5pt、教師比+15pt。
- **RUDDER Phase 0実装**: `src/ptcg_rl/rudder/phase0.py`、`scripts/rudder_phase0.py`、`configs/rudder_phase0.yaml`、`make rudder-phase0`を追加。ゲーム単位stratified split、State-only/State+Action causal GRU、action zero/shuffle、label shuffle、seed安定性、進行度・相手別AUC/Brier/ECEを自動出力。
- **Phase 0全量結果**: 3,000ゲーム/208,419意思決定。State+Actionは最終AUC **0.965**、60%時点AUC **0.879**、ECE 0.045。寄与seed間Spearman **0.753**、上位10%重複率 **0.679**。一方、中盤BrierはState-only比 **-1.6%**で、事前gate(+5%)未達。
- **判断**: 勝敗に先行する系列信号と寄与再現性は確認できたが、既存データはepsilon探索時の実行行動を保存していない。寄与値をPPOへ接続せず、Phase 1専用collectorで`executed_action`・behavior log-prob・SELF/OPP/CHANCEイベントを保存して再検証する。
- **RUDDER Phase 1 collector実装**: `rudder-trajectory-v1` schemaで、実際にSDKへ渡した行動、temperature適用後のbehavior log-prob、candidate/count logits、意味的行動ID、公開イベントのSELF/OPP/CHANCE分類を保存。相手の私有観測・教師ラベル・勝敗の途中入力は禁止。
- **収集分布**: BC v3(T=1.0)、PPO best(T=1.0)、PPO latest(T=1.15) × 公式4相手 × 両サイドを決定論的に均衡化。epsilon混合は厳密なpropensity計算を崩すため不採用。
- **完全性検証**: shardをatomic保存し、checkpoint hash、game/decision ID、終端報酬、行動範囲、意味ID、保存logitsからのpropensity再計算、manifest fingerprintを検査。12ゲーム/670意思決定の実SDK E2Eを完走し、全52テスト成功。
- **Phase 1本収集開始**: 8,000ゲームをGPU背景収集。最初の100ゲーム/6,598意思決定（相手各25、side 52:48、timeout 0）を完全検証し合格。データは`data/rudder/Alakazam/phase1_v1/`、ログは`decks/Alakazam/collect_rudder_phase1.log`。
- **RUDDER Phase 2実装**: Phase 1 exact-action shard専用compact cache、SELF/OPP/CHANCE×イベント種別特徴、behavior×opponent×side×outcomeのゲーム単位split、context内勝敗1:1のval/test、State-only/State+Action causal GRU、action zero/shuffle、層内label shuffle、behavior/side別評価、propensity support/ESS診断、seed寄与安定性、gateレポートを追加。behavior名・log-probは予測入力から除外。
- **Phase 2寄与artifact**: 各testゲームについて予測差分、終端残差、`redistributed_advantage`を保存。`redistributed_advantage + opponent prior = terminal reward`を検証し、PPO接続前の分析データとした。
- **Phase 2 control修正**: behavior×matchupの基礎勝率を行動分布から推定する近道を防ぐため、val/testをbehavior×opponent×side内で勝敗1:1へ再均衡。label-shuffle controlはvalidationも独立shuffleし、early stoppingが正解ラベルを見ないようにした。
- **Phase 2スモーク**: Phase 1収集中の先頭300ゲーム/19,723意思決定、1 epoch×3 seedでE2E完走。寄与保存誤差`1.1e-16`、action shuffleで中盤Brierが3.8%悪化しaction経路を確認。Phase 1未完・1 epoch・balanced test 36ゲームのためgate値は性能判断に使用しない。
- **Phase 1収集完了**: 8,000ゲーム/512,133意思決定、80 shard。behaviorは2,668/2,668/2,664、4相手は各2,000、勝敗4,002/3,997、draw 1。Phase 2本検証を開始。
- **RUDDER Phase 3実装**: Phase 2のraw held-out自然分布artifactをPhase 1軌跡へ再結合し、3 checkpointのtarget log-probをbatch再計算。trajectory WIS、clipped WIS、RUDDER-WPDIS、stratified bootstrap CI、ESS、on-policy実測誤差、方策順位一致を出力する。
- **Phase 3安全gate**: Phase 1 complete・Phase 2全量pass・raw held-out artifactを本実行の必須条件にした。checkpoint hash、behavior propensity再計算誤差、報酬保存則、identity-policy WPDIS、推定誤差、ESS、順位、CI coverageを検査する。
- **Phase 3スモーク**: 暫定30ゲーム/2,103意思決定で3 targetのlog-prob再計算からOPEレポートまで完走。可変長WPDISで終了済みtrajectoryを分母から除外する実装誤りを検出し、吸収状態・報酬0・最終weight保持へ修正。全67テスト成功。暫定値は性能判断に使用しない。
- **Phase 2全量結果**: 7,999ゲーム（draw 1除外）/512,038意思決定。State+Actionは最終AUC 0.973、ECE 0.045、seed Spearman 0.730、top10寄与重複0.663、action shuffle劣化+17.0%を達成。一方、必須の中盤Brier改善はState-only比**-1.6%**で、要求+5%を再度満たさなかった。
- **Phase 2/3判断**: exact executed actionを使っても行動追加の汎化改善は確認できない。Phase 2はFAILとし、Phase 3本実行およびRUDDER寄与のPPO接続を禁止。Phase 3は将来の別表現・別デッキ検証に再利用できる実装として保持する。
- **Hybrid PIMC-MCTS v1実装**: `src/ptcg_rl/mcts_expert/`を旧MCTS/v3から分離して追加。
  現行4相手＋Alakazamの60枚CSVを等確率（known合計90%、Unknown 10%）で開始し、
  card ID/serialの公開証拠からvariant/archetype posteriorを更新。公開カードとzone枚数を
  保存する決定化、v3 candidate/count prior、保存済み特権Critic、相手枝刈りminimax、
  複数決定化の分散ペナルティ、600秒bank対応deadlineを実装。
- **Hybrid Router**: Opening=rule-base、Midgame=Soft PPO、Critical/Endgame=MCTS。
  Criticalはフェーズ横断overlayとし、単なるPPO entropyだけでは起動せず、KO/Boss/
  attach/retreat等の戦術的重要性またはRule/PPO不一致がある場合だけ不確実性を加点。
- **スモーク**: 全4相手で実SDKゲーム完走。1秒・4決定化×16 simsの1試合では
  1,280 simulations、search error 0。全73テスト成功。勝率本評価は未実施。

### 2026-07-04
- **Hybrid評価の耐障害化**: 各ゲーム終了直後にgame recordを一時ファイルからatomic
  replaceでstateへ保存し、`opponent × game_index`単位で再開可能にした。設定YAML・
  checkpointのSHA-256、相手、試合数、探索overrideが一致しないresumeは拒否する。
- **評価診断の拡張**: game recordと相手別summaryへ`phase × selected policy`の
  クロス集計を追加。勝敗、side、探索量、critical理由、最終beliefもゲーム単位で保持する。
- **誤上書き防止**: 既存OUT/stateへの新規実行は停止し、継続は`RESUME=1`、
  意図的な再作成だけ`OVERWRITE=1`を要求する。

### 2026-07-06
- **方針転換の議論**: 「人間離れしたプレイ（エネ付け先・グッズでの山札の掘り方・サポーターの対象とタイミング・グッズコンボ）」の根本原因を、模倣教師がbotでありパイプラインに人間が一切入っていないことと診断。人間(強豪チーム)リプレイ模倣ライン（human-BC → piKL型の人間アンカーPPO）を新方針とし、[REQUIREMENTS.md](REQUIREMENTS.md)を新設（目標=Kaggle本番条件、評価3層L1/L2/L3、v3資産固定）。MCTSハイブリッドは後段に格下げ。
- **H0 データ監査（人間リプレイ収集の成立検証）を完了**:
  - Meta Kaggle（Episodes.csv 6GB / EpisodeAgents.csv 20.6GB）をDL・本コンペ(CompetitionId=116727)で抽出。**エピソード153万件**（Public 147万+Validation 6.6万、6/12〜7/4）、提出65,905件。
  - エピソードJSONは `https://www.kaggleusercontent.com/episodes/{id}.json` から**無認証で直接取得可能**を実証。
  - 上位15提出×最新30試合=**418エピソード取得（失敗0・1.6GB）**。総決定数59,107（141決定/試合・両者計）。BC v3の20万サンプル相当は約1,500試合で到達可能＝**データ量は成立**。
  - **上位チームの主流デッキはAlakazam系（ケーシィ/ユンゲラー）**: 首位圏のTHIRD PTCG Club・カドラバが使用。自デッキと同一アーキタイプの人間エキスパートデータが直接手に入る。
  - エピソードJSONは自作SDKと同一の観測形式（select/option/logs/current）で、行動=optionインデックス列、初手actionに両者60枚デッキリスト、両者視点収録（特権Critic/belief教師にも利用可）。
- **実装**: [src/ptcg_rl/data/kaggle_episodes.py](src/ptcg_rl/data/kaggle_episodes.py)（20GB級CSVストリーム抽出、提出レーティング表、atomic保存+manifest+resume対応ダウンローダ、チーム別監査、デッキ指紋+カード名解読）、CLI [scripts/collect_episodes.py](scripts/collect_episodes.py)（filter/leaderboard/download/audit）、`make episodes-*` 4ターゲット、テスト13件（ネットワーク不使用）。全テストスイート緑。
  - 落とし穴: EpisodeAgents.csvは全フィールドがクォート付き（`"81487460"`）。split高速パスはクォート除去必須。
- 次: **H1 = episode JSON → v3学習サンプル変換器**（features.py流用、hard-label CE + MARWIL勝敗重み）→ H2 human-BC → H3 人間アンカーPPO。
- **H1 変換器を実装・完了**: [src/ptcg_rl/data/episode_convert.py](src/ptcg_rl/data/episode_convert.py)。2層構成=①生決定レコード層`iter_decisions()`（用途非依存の安定API。KPI/belief/コンボ分析もここを使う）②v3エンコード層`convert_episode()`（HistoryTracker+encode_observation_v3でsoft_distill_v3互換、schema=`human_replay_v1`）。CLI [scripts/convert_episodes.py](scripts/convert_episodes.py)（--teams/--deck-card/--winners-onlyフィルタ）、`make episodes-convert`、テスト10件（合成＋実エピソード統合）。
  - **エピソードJSONの実測仕様を確定**（変換器の正しさの根拠）: (1) `steps[t][i].action`は`steps[t-1][i].observation`への応答（151/151整合）。(2) 意思決定=status(t-1)=='ACTIVE'かつselect有。(3) 空action+minCount=0は正当なパス。(4) `obs.logs`は「そのagentの前回決定以降のデルタ」で、決定時obsのlogsだけをHistoryTracker.observeに渡せばライブと同一履歴（非手番stepは同一logsが繰り返される）。
  - **E2E**: 418試合→**59,411サンプル（失敗0）** `data/human_replay/pokemon-tcg-ai-battle/`。collate_v3→SoftDistillV3 forward疎通、既存`bc_soft_distill_v3.pt`はmissing 0でロード可＝アーキ変更不要。
  - **人間らしさKPI初計測**: BC v3の人間強豪とのtop-1一致率=**全デッキ45.8% / Alakazam系プレイヤー限定51.3%**（870決定）。体感だった「人間離れ」を定量化。これがH2a human-BCのベースライン。
- **H2a要件を確定**（REQUIREMENTS.md §8.1〜8.4に明文化）:
  - 「上位」の根拠を実証: `EpisodeAgents.UpdatedScore`=コンペ公式μ（初出中央値600、勝敗整合42,592/42,592=100%、μ×勝率r=0.757、σ184→44収束）。採用単位はSubmission（固定エージェント）。
  - 教師採用基準: μ≥1177（上位100下限）・20試合以上・State=Complete・ケーシィ含有デッキ・プローブ実測済み。
  - 収集可能量を実測: 上位100提出中**29提出がAlakazam系、計3,269試合≈23万決定**（上位54提出をプローブDLして特定、`top100_alakazam.json`）。20万サンプル規模を初回で達成可能。
  - Gate H2a: 一致率51.3%+10pt以上 / L1でBC v3 51.8%以上 / ストレッチ=教師58%超え。
- **H2a 実装・本収集・学習起動**:
  - train.pyに`mode="hard"`（`hard_batch_loss`）を追加。方策損失=選択された意味的行動(equivalenceグループ)のlog-prob、MARWIL=`w=clamp(exp(β·A),wclip), A=R−V(s)`（既存v2と同一流儀・平均1正規化）。パス(見送り)はcount=0学習で方策対象外。softモードは非改変（全105テスト緑）。checkpointは`schema=soft_distill_v3`のままでeval-soft/soft-ppo互換。
  - 変換器に**submission単位フィルタ**(`approved_agents`)を追加。「ケーシィ入り」だけだと相手側の低レート同型が混入するため、承認29提出が打った側の決定のみ採用（要件§8.1準拠）。
  - 本収集: 29提出の全エピソード**3,144試合DL（失敗0・14GB）**→ submission+デッキ限定変換で**249,049サンプル/13 shard**（290試合は承認agentがAlakazam非使用で除外）。BC v3の20万超。勝者側60.8%。`data/human_replay/pokemon-tcg-ai-battle/`。
  - 実装物: [scripts/train_human_bc.py](scripts/train_human_bc.py), [configs/human_bc_v1.yaml](configs/human_bc_v1.yaml)(marwil_beta=0.5), `make human-bc(-bg)` / `make episodes-convert SUBS_FILE=`, [scripts/convert_episodes.py](scripts/convert_episodes.py)。
  - CPU/GPUスモーク(88試合1epoch): val_strict=0.411・val_count=0.991。本学習(20epoch)を`make human-bc-bg`で起動。


#### 同日追記（H2a完了〜H3a判定）
- **H2a human-BC 完了・Gate全通過**: 承認29提出(μ≥1177)の3,144試合→249,049サンプルでhard-label BC+MARWIL(β=0.5)。`select_metric=strict_acc`でepoch31版保存。**L1=61.0%**(luca68/iono48/drag45/abom83、教師58%超え) / **人間一致率66.5%**(BC v3 44.7%比+21.8pt、同一held-out 24,483決定)。dragapult 23→45%。→ `human_bc_v1.pt`
- **Φ勝率ポテンシャル学習**: 全デッキ・両者視点494,411サンプル(3,434試合)で状態→終端±1回帰。epoch1がbest(以降過学習、select_metric=lossが正しく機能)。**held-out AUC 0.811、turn帯別で0.650(序盤)→0.894(turn11-14)と単調改善**、校正ほぼ線形。PBRSポテンシャルとして合格 → `value_phi_v1.pt`
- **H3a 人間アンカーPPO 完走・Gate部分PASS**: `ppo_soft_human_v1.yaml`(差分=アンカー先human_bc_v1のみ、β0.1→0.01/500k)。2M step完走。
  - **L1: PASS** — 独立2回評価 68.5% / 72.0% → **統合70.3%**(n=200/相手: luca75/iono72/drag46/abom88)。human-BC比+9.3pt、旧bot系PPO 73.3%に約3pt差。
  - **一致率: FAIL** — 52.8%(基準61.5%、アンカー元66.5%から-13.7pt)。β終端0.01が弱すぎ後半に人間の打ち筋から漂流（旧bot系49.4%よりは+3.4pt人間寄り）。
  - 判断: 事前宣言(§8.4)通り**KL減衰緩和を次の1変数**とする（H3a': kl_coef_end 0.01→0.05）。教訓: βの節目でスナップショット保存を入れ、強度と一致率のパレートを1 runで観測可能にする。
  - 保存先分離を導入: `--save-dir`/output.save_dirで`models/soft_ppo_human_v1/`配下に保存、旧73.3%資産は無傷。
- 評価ノイズの運用注意: 100戦/相手でも平均±5pt程度揺れる（68.5 vs 72.0）。gate判定は同一seed A/Bか200戦統合で行う。

### 2026-07-07
- **H3a' 実行（一致率FAIL 52.8% への対処、1変数）**: v1で判明した「β_end=0.01 が弱く後半に人間から漂流」への事前宣言済み対応として、KLアンカー終端を **0.01→0.05** に強化。
- **v2 = β_end=0.05 + PBRS-Φv1（`ppo_soft_human_v2.yaml`）**: v1からの変更点は2つ（KL終端強化＋PBRS-Φ追加）。PBRSは `r'=r+λ(γΦ(s')−Φ(s))`, Φ=`value_phi_v1.pt`(AUC0.811), λ=0.1→0.02/1M減衰、終端Φ=0（方策不変, Ng et al. 1999）。2M step完走。**best再評価（100戦/相手）= L1 73.5%（luca77/iono76/drag56/abom85）**。dragapult が v1の44→**56%** に改善（H系列で初めて drag が過半）。一致率は本記録時点で**未計測**。
- **v3 = β_end=0.05 のみ・PBRS除去（`ppo_soft_human_v3.yaml`, 統制群）**: v2からPBRSだけを外し、PBRS-Φの純寄与を切り分ける設計。2M step完走。**best再評価 = L1 62.3%（luca69/iono56/drag48/abom76）、一致率(strict) 56.2%**。学習中40戦評価では 0.781 を記録したが100戦では62.3%＝**peak-picking 汚染**（REQUIREMENTS §6.2 が固定再評価を要求する理由の実例）。
- **速報の読み**: v2(73.5%) − v3(62.3%) の差はPBRS-Φv1の寄与に見えるが、v3 best の汚染込みなので確定はしない。一致率は v1 52.8% → v3 56.2%（β強化で人間寄りに回復）。

### 2026-07-08
- **Φの強化（value_phi_v2 系）**: PBRSポテンシャルの質を上げるため、全デッキ・両者視点で事前学習→Alakazam転移→確率校正のΦを整備。`value_phi_v2_alakazam.pt` / `value_phi_v2_all_pretrain.pt` / `value_phi_v2_all_to_alakazam.pt` / `value_phi_v2_all_pretrain_calibrated.pt`。`scripts/eval_phi.py`・`scripts/calibrate_phi.py` を追加し、Alakazam held-out上でAUC/Brier/校正をturn帯別に計測（`results/value_phi_v2_*_metrics.{json,md}`）。目的=序盤turn帯のAUC改善が長期ドリフトなくPPOを改善するかの検証材料。
- **v4 = short PBRS + 校正Φv2b（`ppo_soft_human_v4_phi_v2b_short.yaml`）**: 強い/長いPBRSで見た後半ドリフトを避けるため、**total 500k step（短縮）**、Φ=`value_phi_v2_all_pretrain_calibrated.pt`、λ=**0.03→0**/500k、β_end=0.05。22:26完走。**best再評価 = L1 63.3%（luca71/iono62/drag43/abom77）**。**一致率(strict) = best 60.5% / latest 61.9%**（同一 held-out 24,483決定。比較: v3_no_pbrs 56.2%）。
- **読み**: 校正Φ＋短縮＋弱λでは L1 は v3 とほぼ同水準（62〜63%）で、v2(73.5%) には届かない。一方 latest の一致率 61.9% は **gate 61.5% を辛うじて満たす**。「Φの質（校正・序盤AUC）」より「PBRSの強度・学習長」がL1を動かしている可能性。Φ差し替え単独ではL1増分は確認できず。

### 2026-07-09
- **状況整理（本エントリ）**: 07-07〜08 の H3a' 4実験（v2/v3/v4）と Φv2 整備が PROGRESS 未記載だったため、冒頭サマリを H系列主軸へ更新し正式評価値（各100戦/相手＋一致率JSON）を反映。
- **確定した gate 状況**:
  - v2: L1 **73.5%**（human-BC 61%比 +12.5pt、gate +5pt を大きく満たす）・drag 56%。ただし**一致率が未計測**でH3a' 本命gate（≥61.5%）未確定 → 次アクション#1。
  - v3(統制): L1 62.3%（gate 66%未達）・一致率 56.2%（gate未達）。PBRS無しでは両gate不成立。
  - v4: L1 63.3%（gate 66%未達）・一致率 latest 61.9%（gate辛勝）。強さは伸びず人間らしさのみ回復。
- **暫定結論**: 「β強化」は一致率を 52.8→56%台へ、「PBRS追加」は L1 を 62→73.5% へ、それぞれ別軸で効いている可能性が高い。両立させるには **v2構成（β0.05+PBRS-Φv1）の一致率確認**が律速。best checkpoint の peak-picking 汚染を避けるため、以降の gate 判定は 200戦統合＋一致率をセットで行う運用を徹底する。

#### 同日追記（方針転換 D5: オフライン・アドバンテージ重み付け改善へ）
- **診断**: human-BCは強い（L1 61%/一致率66.5%）がオンラインPPOがイマイチな根本原因を「**データ体制のミスマッチ**」と結論。手元は上位ログ23万決定＝**オフラインRL設定**なのに、PPOはログを初期化+KLアンカーの事前分布としてしか使わず終端±1のみで学習し、rule-base相手に過適合して人間らしさが崩れる（v1: L1 70.3%/一致率52.8%は「rule-baseに染まった」疑い）。
- **D5決定・§8.6新設**: 改善ステップをオンラインPPO → **オフライン・アドバンテージ重み付け改善（IQL/AWAC/CRR）** へ主軸転換（[REQUIREMENTS.md](REQUIREMENTS.md) §8.6, D5）。中核=「良い手は強く真似・悪い手は弱く真似」＝重み付きBC（現MARWILの強化）。φの役割を「PBRS整形項V(s)」→「**行動アドバンテージ推定器 A=Q−V**」へ格上げ。オンラインPBRS-PPO(v4/v5)は「軽い仕上げ(P4)」へ格下げ（強さ天井v2 73.5%は比較基準として保持）。
- **なぜオフラインが優位か**: ①ログを学習主エンジンに使う ②データ分布上に留まり人間らしさを壊さない（漂流が原理的に起きない）③ログは本番相手分布で取得＝Kaggle未知相手に整合 ④自己対戦ゼロでGPU1枚高速反復。
- **現MARWILの弱点を特定**: `A=R_traj−V(s)`（[train.py](src/ptcg_rl/soft_distill_v3/train.py)）は終端±1由来で**勝った試合の全行動に同じ重み**＝試合内の名手/凡手を弁別不能。→ IQLの `A=Q(s,a)−V(s)` で行動弁別。
- **P1（IQL審判φ）実装完了**: [src/ptcg_rl/soft_distill_v3/iql.py](src/ptcg_rl/soft_distill_v3/iql.py)（遷移ビルダ／IQLCritic／expectile-V＋TD-Q＋EMAターゲット／P1 gate診断）、[scripts/train_iql_phi.py](scripts/train_iql_phi.py)、[configs/iql_phi_v1.yaml](configs/iql_phi_v1.yaml)、[tests/test_iql_phi.py](tests/test_iql_phi.py)。
  - **再収集不要の遷移復元**: 既存shardの `game_id/side/decision_index/value` から (s,a,r,s') を構成（(game,side)内をdecision_index昇順、中間r=0・最終r=value・done）。実データで decision_index が0..n連続・value∈{±1}・median 70手を確認。
  - **model非破壊拡張**: `encode_for_critic`（候補融合表現 [candidate,attended,state] を方策と共有）を追加、forwardは共有ヘルパー化（出力不変・全121テスト緑）。Q(s,a)=選択候補プール⊕state、**V=既存value_head流用でwarm-start**（新規冷ヘッドはV_AUC 0.43に沈む実測→流用で0.65へ回復）。
  - **スモーク（2 shard/2 epoch）**: V_AUC 0.43→0.65、gap epoch1 +0.042→epoch2 +0.057と単調上昇＝方向健全。
- **P1本番起動**: 全13 shard/249,049サンプル・6 epoch を `cuda:0` で背景学習（`decks/Alakazam/train_iql_phi_v1.log`, `iql_phi_v1.pt`）。**Gate P1**: held-outで A>0行動の実測勝率 − A<0の勝率 ≥ +0.10（95%CI非重複）かつ V_AUC が φv1(0.811) 比 非退行。PASSで P2（CRR重み付きBC）へ。
- **ドキュメント同期**: README共有ボード（Codex共用）にH4/D5を追記。Codexはオンラインv5(5M)を並走中のため、v4/v5は§8.6のP4仕上げ＝比較基準として位置づけ整理。
- **P1（1点評価IQL審判）本番完了**: 全13 shard/249,049決定・6 epoch。**best(ep5) gap +0.047**（A>0 67.7% vs A<0 63.0%, n=24,483）、V_AUC 0.715。ep1が−0.058（V先行・Q追随前のウォームアップ逆転）→ep2以降正方向。**方向は+7.7σで有意だが強度は宣言gate +0.10 未達**。主因=教師が上位提出のみで「良い手 vs やや良い手」の差＝エキスパート限定データの天井効果。`iql_phi_v1.pt`。

#### 同日追記（★ターン単位審判の実証: 1点評価より信号が約6倍濃い）
- **議論（人間の意思決定モデル）**: 人間はターン開始時に見えている盤面から「最高/最低のライン」を想定し、**コンボの列（グッズ→グッズ→サポート→その状態で攻撃）を1つの計画**として決める。1点ずつの評価はこの計画を分断する。→ 決定の単位を**ターン**へ上げる案。
- **設計（REQUIREMENTS §8.6.7 案B）を実装**: ターン単位IQL。`(game_id,side,turn)` でターンを束ね、同サイドの次ターン開始へ semi-MDP 接続（割引γ²）。Q_turn(s_start, plan)=開始状態⊕**ターン内全手のプール**、V_turn=value_head、A_turn=Q−V。**s_next（結果盤面＝運）はQ入力に入れない**（好手と引き運の分離）。[iql.py](src/ptcg_rl/soft_distill_v3/iql.py) に `build_turn_transitions`/`turn_q_v`/`turn_iql_losses`/`diagnose_turn`/`train_turn_iql` を追加、[train_iql_phi.py](scripts/train_iql_phi.py) に `--granularity turn`、[configs/iql_turn_phi_v1.yaml](configs/iql_turn_phi_v1.yaml)、テスト（全131緑）。
- **データ確認**: ターン=decision_index連続ブロック(100%)、各サイドのターン番号は偶数飛び＝次ターン開始が一意、決定数/ターン 中央値5・平均7・最大34。
- **★本番結果（249,049決定→35,760ターン、val 3,473ターン）**: 同一エンコーダ・同一Vで1点版と統制比較。
  | 版 | 勝率gap | A>0 / A<0 | adv_AUC | V_AUC |
  |---|---|---|---|---|
  | 1点評価(best) | +0.047 | 67.7% / 63.0% | — | 0.715 |
  | **ターン評価(best ep3)** | **+0.302** | **74.4% / 44.2%** | 0.714 | **0.808** |
  - **gate（denser: gap≥+0.08 かつ AUC非退行）を圧倒的PASS**。勝率gap **約6.4倍**、V_AUCも 0.715→0.808。gapはep3(+0.302)でピーク後 ep4-6で+0.19〜0.25へ低下（Vが校正されると多くのターンが境界近傍に寄り粗い勝率gapは縮む。adv_AUC/ V_AUC は安定高値）。best-by-gapでep3保存。`iql_turn_phi_v1.pt`。
  - **漏洩なし**: Qの入力は開始状態＋打った手のみ。終端報酬・未来・結果盤面は非入力。
- **結論**: 「コンボを1単位で功績配分すると信号が桁違いに濃い」を実証。**審判はターン単位を採用**。次は **P2＝ターン単位CRR重み付きBC**（`hard_batch_loss` の重みを、そのターンの全手へ `1[A_turn>0]`／`exp(A_turn/β)` で付与。gate: L1≥66% かつ 一致率≥63%）。

#### 同日追記（P2失敗 → H5ターン内探索へ）
- **P2（ターン単位CRR-binary）実装・学習・評価**: [train.py](src/ptcg_rl/soft_distill_v3/train.py) に CRR重み（`crr_mode` binary/exp、MARWIL優先）、`model.py` に `turn_adv` collate、[iql.py](src/ptcg_rl/soft_distill_v3/iql.py) に `load_iql_critic`/`annotate_turn_advantage`、[scripts/train_turn_crr.py](scripts/train_turn_crr.py)＋[configs/crr_turn_v1.yaml](configs/crr_turn_v1.yaml)、テスト追加。審判で各決定へ A_turn 付与（frac_pos 0.568）→ human-BCから重みのみ差し替え（1変数）で35 epoch学習。付与のGPU化バグを修正。
- **P2結果＝Gate FAIL**: best(ep29) **L1 60.0%**（luca67/iono52/drag41/abom80）・**一致率 62.9%**（human-BC best_val 0.6645と同一held-out・同一指標で −3.5pt）。gate（L1≥66% かつ 一致率≥63%）を両方未達。CRR-binaryはA<0ターン(43%)を外す＝**≒勝ち試合寄りBC**でL1フラット・一致率低下。`crr_turn_v1.pt`。
- **根本分析（重要）**: 信号は濃い(gap +0.302)のにL1が伸びない理由＝**A_turnが"局面の良し悪し"を測っており"手順の巧拙(反実仮想)"ではない**。証拠: ターン審判の **adv_AUC 0.714 < V_AUC 0.808**（V単体の方が勝敗をよく当てる＝Aは選択情報を足していない）。**ゲーム内で勝敗ラベルが全決定共有**のため、密さは"勝ち局面か"を測るだけ。offlineは打たなかった別手順(反実仮想)が無く手順優劣を同定不能。**探索だけが反実仮想を生成できる**。
- **H5決定・§8.7新設**: ターン内探索（審判Vを葉評価に）へ。審判は捨てず**葉評価器として流用**（V_AUC 0.808は優秀）。最小版＝human_bc_v1 prior・開ループK手順・PIMC(M4-8)・審判V葉・平均集約・定性確認。本実装＝ターン境界PUCT＋Expert Iteration蒸留＋本番オンライン探索（尋問で確定, REQUIREMENTS §8.7）。
- **★H5最小版 実装・検証 PASS（定性）**: [src/ptcg_rl/mcts_expert/turn_rollout.py](src/ptcg_rl/mcts_expert/turn_rollout.py)（`TurnRolloutSearcher`＋`make_judge_value_fn`）、[scripts/verify_turn_search.py](scripts/verify_turn_search.py)。既存SDKフォワードモデル・belief決定化・generate_actions・V3Evaluatorを再利用。実ゲームで 決定化→第一手固定→BCロールアウト→ターン終了V を完走（rollouts=6/6）。**異なる第一手を終局面Vで弁別**（特にtype14=END早打ち切りに V≈−0.85 vs play系 +0.65＝「コンボ未完遂は悪い」を捕捉）、探索がBCと別の第一手を選好=3/6決定。**順序の巧拙は探索(シミュレータ+V)が捉える**を実証。付随修正: `sdk_adapter` の `playerIndex=None`（探索asdictのNone直列化）防御（挙動不変・全130テスト緑）。
- **次**: 本実装（ターン境界PUCT）へ。Gate=探索ありがhuman_bc_v1にL1 A/Bで+3pt以上かつ1手deadline超過0。
- **H5本実装（ターン境界PUCT）完了**: [src/ptcg_rl/mcts_expert/turn_puct.py](src/ptcg_rl/mcts_expert/turn_puct.py)（`TurnPUCTSearcher`＝自ターン内だけ単一エージェントPUCT・葉＝ターン終了V・決定化アンサンブル・BC prior＋`TurnSearchPolicy`＝受動ホライズンpolicyラッパ・探索失敗時BC退避）、評価CLI [scripts/eval_turn_search.py](scripts/eval_turn_search.py)（eval_soft_distillと同形式）。2試合スモークで E2E 完走（searches=67・fallbacks=0・クラッシュ0）。全130テスト緑。**強さ本評価はサンプルデータで実施予定**。CPU探索は遅く、n_det/sims/time-budgetで速度⇄質を調整。次はExpert Iteration蒸留（探索の選択を教師にBC再学習）。
- **並列評価＋進捗表示＋make統合**: `eval_turn_search.py`に`--workers`（プロセス並列、単サンプル推論なのでCPU多コアが有効。各ワーカがモデル1回ロード）と`--progress-every`（勝率/ETA/searches/fallbacks表示）を追加。Makefile `eval-turn-search`/`eval-turn-search-bg`（screen背景）を追加。32コアで`WORKERS=16`実測 約8戦/分。

#### 同日追記（★本実装v1が-20pt劣化 → 相手モデリング再設計でv2）
- **本実装v1（基準線比較）を実施**: `WORKERS=16 DEVICE=cpu`、4相手×100戦、`--out results/turn_search_v1_l1.json`。**L1平均 38.2%**（luca41/iono33/drag28/abom51）。**基準線human_bc_v1(探索なし) 58.2%から-20pt劣化**。探索を足したのに弱くなるという明確な失敗信号。
- **根本原因を2点特定（ユーザー指摘により発覚）**:
  1. **審判Vの分布外(OOD)呼び出し**: `encode_observation_v3`はegocentricだが、Vの学習データは`approved_agents`フィルタで常に自分側=Alakazamの決定のみ（H2a）。v1は葉を「相手ターン開始」に置き、相手（dragapult等）が"自分"になる視点でVを呼んで符号反転していた＝Vが一度も学習していない入力分布での評価。
  2. **belief未接続**: `DeckBelief.update()`（観測証拠からの事後分布更新）が新実装のどこからも呼ばれておらず、決定化は試合を通して`meta_decks.yaml`の**事前確率のまま**（ほぼ均等+unknown10%）。相手の場出しカードを一切証拠に使わず、的外れな相手デッキ仮定を続けていた。`IncompatibleDeck`以外は無音失敗のため`fallbacks=0`でも検知できなかった。
- **ユーザーからの追加指摘（重要な訂正）**: 「相手ターンを決定化でサンプルしたアーキタイプの実botコードでロールアウトする」という当初の対処案は、**この評価環境（相手が既知の4種ルールベース）でしか通用しない特権的ショートカット**であり、Kaggle本番（相手は未知の他チーム提出物・ソースコード非公開）には転用できないと指摘を受け、設計を訂正。
- **v2設計（実装済み・全130テスト緑）**:
  - **葉の再配置**: 「相手ターン開始」→**「相手ターンが終わり自分の次ターンが始まった瞬間」**。Vは常に自分視点（学習済み分布内）でのみ呼ばれる。IQLターン学習（§8.6.7）のQのTDターゲット`v_next`（次の自ターン開始のV）と完全に整合するため**審判の再学習は不要**。
  - **相手ターンを木に統合（minimax分岐）**: 相手ノードの行動優先度・評価は**デッキ非依存の汎用指標のみ**。候補順序=`actions._static_score`（カード種別）、ノード価値=新設[heuristics.py](src/ptcg_rl/mcts_expert/heuristics.py)の`state_value()`（サイド差0.75+HP/エネルギー差0.20+山札差0.05）。**相手ノードではNN(方策/審判)を一切呼ばない**。既存`search.py`（旧hybrid, production向け）の`_state_value`をDRY抽出して共有、`_select`のminimax規約（root視点でQ符号反転）も移植。
  - **belief配線**: `TurnSearchPolicy.__call__`で実観測のたびに`belief.update(obs, our_player)`を呼ぶ（シミュレーション内の仮想相手ターンは証拠に使わない）。新規推定器は不要——既存`DeckBelief`（4アーキタイプ+unknown、カードIDのベイズ更新）を繋ぐだけ。
- **実機検証（軽量smoke, 2試合, 単スレッド）**: 相手ターン分岐込みでクラッシュ0。**belief事後分布が試合内で真の相手アーキタイプへ収束**（mega_lucario戦→`{mega_lucario:1.0}` 先手、dragapult戦→`{dragapult:1.0}` 後手）。コストは増加（相手ターン分岐が乗るため1試合の探索呼び出し時間が伸びる）。
- **次**: `make eval-turn-search`でv2を100戦×4相手評価し、v1(38.2%)・基準線(58.2%)と比較。Gate=+3pt以上（61.2%以上）。

#### 同日追記（同一ターン内の手順キャッシュ：新情報が無ければ再探索しない）
- **動機**: 1手目・2手目...を毎回ゼロから探索し直している（受動ホライズン）のは、新情報（ドロー等）が無い場合はただの計算の無駄と判断。ユーザー提案「新情報が無ければ前回の探索を使い回し、浮いた予算を探索の深さ/回数へ回す」を実装。
- **安全設計を最優先**: SDK検索セッション(`search_begin/search_end/search_release`)を決定点をまたいで保持する案（真の木の持ち越し）は、`search_release`が未使用・複数セッション同時保持の安全性が非公開Cライブラリ依存で検証不能なため**不採用**。代わりに「探索結果から抽出した手順」を、①ホワイトリスト方式の新情報なし判定（`cg.api.LogType`全24種のうち隠れ情報を明かさない決定的な型のみ許可、未知の将来型も含め非該当は全て新情報扱い）②候補選択肢の完全な指紋照合、の2条件を両方満たす場合のみ再利用する設計にした。
- **実装**: [turn_puct.py](src/ptcg_rl/mcts_expert/turn_puct.py) に `_SAFE_LOG_TYPES`/`_has_new_information`/`_option_descriptor`/`PlannedStep`。`TurnPUCTSearcher.search()`を`(best, plan)`返却に拡張、`TurnSearchPolicy`がplanをキャッシュし両条件成立時のみ即答。
- **★実装中にバグを発見・修正**: 実機検証で「危険なログは無いのに指紋照合が常に不一致」を検出。原因は安全上の欠陥ではなく表記ゆれ——探索木側の観測(`asdict()`由来)は無関係フィールドを`null`込みで持つが実ゲーム側は省略しており、意味的に同一の選択肢を別物と誤判定していた。**`_option_descriptor`に`None`キー除去の正規化を追加して解消**（安全側の過検知であり誤動作ではないことをテスト・実機両方で確認）。
- **検証**: 単体テスト13件（危険な型8種の個別検知・未知の将来型の安全側判定・None正規化前後の同値性）追加、全143テスト緑。実ゲーム(Alakazam)で**再探索スキップ率 約30〜36%**を実測。ドロー特化デッキ特性上、正当な無効化（新情報あり）も高頻度で観測——想定通り。安全機構（指紋不一致フォールバック）の実働も複数回確認。
- **次**: 100戦×4相手の本評価（v2, gate=+3pt=61.2%以上）。手順キャッシュにより浮いた予算をsims/n_det/time_budgetへ再配分してから評価するか要検討。

<!-- 追記テンプレ:
### YYYY-MM-DD
- 実施:
- 結果(数値):
- 学び/判断:
- 次:
-->

#### 同日追記（浮いた探索予算の再配分：sims_per_detではなくtime_budget_sが真の律速）
- **当初案の検証・補正**: 「キャッシュで浮いた分をsims_per_det引き上げに使う」案を実装前に実測検証。`_run_tree`ごとに sim上限到達(`ran>=sims_cap`)をターン別計測した結果、**コンボを打つ決定数の多いターン(turn3/5/7)はcap到達率17〜26%で、そもそも48回に届く前に時間切れ**（全体cap到達率43.9%）と判明。sims_per_detだけ上げても増分が欲しいターンには効かないため、真の律速要因である`time_budget_s`を主変数に補正した（1実験1変数の原則を守るため、sims_per_detは「制約から外すだけ」の役割に変更）。
- **確定設定**: `sims_per_det: 48→300`（制約から除外）／**`time_budget_s: 2.0→4.0`**（主変数）。他は不変。
- **再検証**: cap(300)到達率29.7%まで低下（もう制約になっていない）。決定数の多いターンの平均sim実行数が旧48キャップ比で**約2〜3倍**（turn3=101.6/turn5=96.3/turn11=111.4）に増加。代償として1試合の実測時間は約87秒→**162秒（1.9倍）**。
- **次**: `--time-budget 4.0 --sims 300`でv2(キャッシュ込み)を100戦×4相手評価。400試合、WORKERS=16で概算60〜70分。

#### 同日追記（v3実測は横ばい→審判キャリブレーション診断→相手ターン優先度をKO検知対応に修正）
- **v3本評価結果**: L1平均**44.5%**（luca56/iono37/drag33/abom52）。v2(43.75%)から+0.75ptのみで、dragapultは完全に横ばい・iono/abomは微減。100戦のノイズ幅(±5pt)内で実質改善なしと判断。予算2倍がほぼ効かなかったため、ボトルネックの再特定が必要と判断。
- **審判Vキャリブレーション診断ツールを新規実装**（[scripts/diagnose_judge_calibration.py](scripts/diagnose_judge_calibration.py)）：`judge_v()`の全呼び出しを記録し、試合の実際の勝敗と突き合わせてAUCを計算。leaf/interim分類、ターン帯（序盤/中盤/終盤）別集計にも対応。
- **相手別診断（60試合）**: 全体AUC=0.7905（人間ログ0.808とほぼ一致、探索局面での劣化は限定的）。ただし**AUCと「BC単体への負け幅」に相関がない（むしろ逆）**——AUCが最も高いmega_abomasnow(終盤leaf 0.962)が最も大きく負け(-18pt)、AUCが最も低いmega_lucario(終盤leaf 0.407、コイン投げ以下)が最も小さい負け幅(-12pt)。「審判Vの精度を上げれば勝率が上がる」という仮説はこのデータで否定された。
- **フェーズ別診断**: 序盤0.612→中盤0.725→終盤0.888と単調改善（value_phi_v1と同傾向）。終盤の審判精度自体は強い（3/4相手で人間ログ基準0.808を上回る）ため「序盤はBC・終盤は探索を信頼する」設計方針は審判精度の観点では裏付けられたが、AUCと勝率の無相関という上記の結果から「終盤の精度が高いだけでは勝率向上に直結しない」ことも同時に判明。
- **結論**: 審判は概ね正確、探索が審判に見せる局面（相手ターンのシミュレーション結果）自体が歪んでいると判断。審判の再学習（専用judge作成）より相手ターンモデリングの修正を優先（1実験1変数）。
- **相手ターン優先度をKO検知対応に修正**: `actions._static_score`（ATTACK=常に固定5.0、盤面を見ない）が「相手の致命的な攻撃を見落とす」原因と特定。[heuristics.py](src/ptcg_rl/mcts_expert/heuristics.py)に`opponent_action_score`を追加し、ATTACK選択肢のみ`attack_table()`のdamageと対象の現在HP(`hp`≠`maxHp`、API定義で確認済み)を比較して3段階評価（致命的50.0／効く5.0／効かない1.0、境界は`damage>=hp`ちょうど）。弱点(weakness)倍率は正確な計算式が未確認のため意図的に計算しない（安全側に倒す）。`generate_actions`に`static_score_fn`引数を追加（既定None=旧`_static_score`のまま、search.py非破壊）。単体テスト15件・全158テスト緑・実ゲームで発火確認（致命的466回等）。
- **次**: v3と同一設定(time_budget=4.0/sims=300)で100戦×4相手を再評価しv3(44.5%)と比較。

<!-- 追記テンプレ:
### YYYY-MM-DD
- 実施:
- 結果(数値):
- 学び/判断:
- 次:
-->
