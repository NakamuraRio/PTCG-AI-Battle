# PTCG AI 開発 進捗ドキュメント（Alakazam / フーディン）

> 目的: rule-base を IL(BC/DAgger) で温め → PPO 自己対戦で教師超えを狙う（[[il-rl-plan]]）。
> 本ファイルは**追記式**。冒頭の「現状サマリ／次アクション」を最新に保ち、末尾の「作業ログ」に日付順で追記する。
> 最終更新: 2026-07-02

---

## 現状サマリ（最新）

| 段階 | 平均勝率(vs ルールベース4種, 100戦/相手) | 状態 |
|---|---|---|
| 教師(rule-base 本体) | **~58%** (drag32 / iono52 / luca63 / abom86) | 基準線（BC/PPOの当面の上限目標） |
| BC v1（純BC・STOP前） | ~16.8% (luca34 / iono5 / drag3 / abom25) | 旧 |
| BC v2（STOP+DAgger+MARWIL） | **19.8%** (luca31 / iono7 / drag8 / abom33) | 現行BCシード = `decks/Alakazam/models/bc_init.pt` |
| BC v3（Soft Rule-Score Distillation） | **51.8%** (luca65 / iono42 / drag23 / abom77) | ★教師の89%・目標40%を大幅超過。`bc_soft_distill_v3.pt`。val_equiv=0.981 |
| PPO（旧v2 BC→RL, 4M step） | 20%→**ピーク0.42**(step≈3.64M)→最終0.23(谷) / μ 418→530 | 完了。不安定・遅い |

### 診断で判明した根本ボトルネック（重要）
1. **特徴量(観測)の情報天井** — BC top1 一致率が **86.7%** で頭打ち（DAggerを重ねても不変）。rule-base が使う永続ログ由来の履歴等を観測が持たないため。特に **ionos / dragapult は BC でも PPO でも 0.1〜0.3 で固着**。→ BC・PPO 共通の天井。
2. **PPO の報酬信号が希薄** — 終端±1のみ＋自己対戦70%（ほぼ互角スナップショット）で advantage 分散が小さく、**方策損失≈0**・+20ptに3M step。学習が遅く不安定。
3. **拡散/停滞の病理** — 学習が進むと **エントロピー上昇(0.67→0.8)・試合ターン増(14→60)**。決め切らず引き延ばす局所最適に落ちている。

### 次アクション（ROI順）
1. **v3 PPOを実行**（実装完了・実行待ち）: `make soft-ppo-bg DECK=Alakazam` → `tail -f decks/Alakazam/train_soft_ppo.log`。BC v3(52%)を初期値＋KLアンカーに教師超え(58%+)を狙う。評価は `make eval-soft CHECKPOINT=decks/Alakazam/models/soft_ppo_best.pt`。`[評価]`の平均勝率が52%から上向くか、ent/ターンが暴れないかを監視。
2. **dragapult強化**: v3でも23%（教師32%）が最大の残差。この相性特有の情報が観測に不足の可能性→履歴特徴の追加やDAgger的補強を検討。
3. **v3が教師へ届かなければ**: disagreement-weighted DAgger、次にPIMC-MCTS Expert Iterationを追加。
4. **旧PPO運用**: 比較用ベスト重みは`policy_step_03640087`付近。`policy_latest`は谷なので基準にしない。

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

<!-- 追記テンプレ:
### YYYY-MM-DD
- 実施:
- 結果(数値):
- 学び/判断:
- 次:
-->
