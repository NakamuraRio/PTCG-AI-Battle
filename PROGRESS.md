# PTCG AI 開発 進捗ドキュメント（Alakazam / フーディン）

> 目的: rule-base を IL(BC/DAgger) で温め → PPO 自己対戦で教師超えを狙う（[[il-rl-plan]]）。
> 本ファイルは**追記式**。冒頭の「現状サマリ／次アクション」を最新に保ち、末尾の「作業ログ」に日付順で追記する。
> 最終更新: 2026-07-10

---

## 現状サマリ（最新）

### H6現況（2026-07-10）: 序盤BC+終盤MCTS、葉V_eotの"価値"が主課題に収束
方針＝**序盤BC＋終盤MCTS**（葉＝学習V_eot勝率, 相手ターンは読まずVに吸収, §8.8.10）。枝刈りを**Progressive Widening＋root Dirichletノイズ**に刷新（§8.8.11）。経過:
1. 初回評価 平均34.3%（BC58.2%以下）→ 原因の大半は**葉の視点(符号)反転バグ**（葉=相手ターン開始で`yourIndex=相手`のためV_eotが相手勝率を返すのを反転せずbackup）。**修正済**（葉で`-judge_v`）。
2. 符号修正後の再掃引で**sim↑ほど悪化(SIMS4000<SIMS500)**。→ もはや予算/枝刈り/符号でなく**葉V_eotの価値そのものが誤り**。
3. **診断①(最有力)**: V_eotを**ターン途中ノードで呼ぶ＝学習分布外(OOD)**。V_eotは「ターン終了時のみ」学習だがPUCT木は各決定でV評価→途中盤面でVが歪みsim↑で悪化。**診断②**: 兄弟終端盤面の微差をVが順位付け不能（本質的）。
4. **次**: ①修正＝途中ノードでVを呼ばず**BC greedyでターン終了まで進め終了盤面だけV評価**（open-loopロールアウト, Vを分布内に）→再掃引。なお悪化なら②＝位置価値葉の限界で探索路線再考。詳細 [REQUIREMENTS §8.8.11](REQUIREMENTS.md)。
- 退避線 `human_bc_v1.pt`(58.2%)/`soft_ppo_best.pt`(73.3%) 温存。実測: 480sim/秒, 600秒バンクで~9,000sim/探索が上限。

---

**（以下は旧経緯）主軸 = D5「オフライン改善＋ターン境界探索」ライン（H4→H5）**。人間リプレイ模倣（H2a human-BC, L1 61%・一致率66.5%）を土台に、①オンラインPPO（H3系列）は人間らしさが崩れやすいため後段の仕上げに格下げ、②オフラインIQLでのアドバンテージ重み付け改善（H4）は方向は正しいが単独ではBCを超えられず、③現在は**探索（ターン境界PUCT, H5）でBCの1手判断を超えられるか**を検証中。詳細方針・全決定事項は [REQUIREMENTS.md](REQUIREMENTS.md) §8.6-8.7。L1=固定4相手×100戦（`mega_lucario`/`ionos`/`dragapult`/`mega_abomasnow`）。

### 現在の到達点（正式評価＝100戦/相手の固定再評価）

| モデル | L1平均 | luca/iono/drag/abom | 状態 |
|---|---|---|---|
| H2a human-BC（探索なし基準線） | **58.2%** | 68/49/46/70 | ★現時点の最強・最終フォールバック |
| v3 PPO（bot自己対戦, 旧ライン） | 73.3% | 80/74/44/95 | 強いが人間離れ（一致率49.4%）。**退避線** |
| H3a' v2（人間アンカーPPO+PBRS） | 73.5% | 77/76/56/85 | L1最良だが一致率未測、Gate未完のまま凍結 |
| H4 ターン単位IQL審判 | — | — | 審判として単体実装（勝率gap+0.302, V_AUC 0.808）。CRR(P2)でBCへ重み付けしたが**L1 60%でGate不成立** |
| **H5 v1（探索, 旧設計）** | 38.2% | 41/33/28/51 | OOD葉評価+belief未接続のバグ入り。基準線比-20pt |
| **H5 v2（相手ターンminimax+belief接続修正）** | 43.75% | 51/38/33/53 | バグ修正でv1から+5.5pt回復も基準線には届かず |
| **H5 v3（手順キャッシュ+探索予算2倍）** | 44.5% | 56/37/33/52 | 予算2倍でも+0.75ptのみ（ノイズ内・実質横ばい） |
| **H5 v5（相手ターンKO判定対応, 最新）** | 44.8% | 48/40/35/56 | 平均+0.3pt。3相手改善だがmega_lucarioが-8pt相殺 |

**探索(H5)はどのバージョンもまだhuman-BC単体(58.2%)を超えられていない。** Gate（探索が+3pt=61.2%以上）は未達のまま。

### 未確定（次に潰す）
- **審判Vの精度と探索の強さに相関がない**（§8.7.9で確認）。AUCが最良の相手(abomasnow, leaf AUC0.96)が最も負け幅が大きく(-18pt)、AUCが最悪の相手(mega_lucario, leaf AUC0.41)が最も負け幅が小さい(-12pt)。審判の再学習より探索の仕組み（相手ターンモデリング）を優先すべきという根拠。
- **mega_lucarioが3回連続で異常値**（相手別診断AUC最低・フェーズ別診断で終盤leaf AUC0.41=逆相関・KO判定導入でも唯一-8pt悪化）。相性の悪さの可能性が高く、**現時点ではあえて個別調査せず保留**（ユーザー判断）。
- **`state_value`（相手ノード評価式）は未検証** — サイド差0.75+盤面差0.20+山札差0.05という手動係数を一度もデータ検証していない。次の改善候補。

### 方針確定（2026-07-10）: H6 End-of-Turn Value Search へ再構成 — [REQUIREMENTS.md §8.8](REQUIREMENTS.md) が正典

H5が負ける原因は葉V精度ではなく**探索機構がBC priorを劣化させている**こと。4課題＝①価値スケール混在（学習V×手作りstate_value×終端を同一backupで平均）②minimaxで最悪の相手をcaricature化③予算がターン跨ぎで薄くpriorのコピー＋ノイズ化④PIMCの戦略融合・非局所性。**この4つを1つの設計変更で同時に潰す**のがH6。

- **中核**: 相手ターンを木の中で明示展開せず、学習した「ターン終了時の勝率 V_eot」に相手応手を積分吸収させる。木は**自ターンのみ**に畳む。→ 課題1(単位1本化)・2(相手caricature消滅)・3(密度激増)・4(決定化を自山札のみに縮小＋prior安全弁)を連鎖的に解決。
- **不変原則（ブレさせない）**: (1)相手の打ち筋を木で明示的に読まない (2)全評価をwin-prob単一単位に (3)探索はprior下限58.2%を割らない (4)自ターン=完全情報最適化と隠れ情報を分離 (5)まず測る。詳細§8.8.2。

### ステップ1 実測結果（2026-07-10）: V_eot は早期盤面で本質的に低信号 → Gate FAIL — [REQUIREMENTS §8.8.7](REQUIREMENTS.md)

V_eot（自ターン終了時の勝率）を実装・学習・測定。**測定の是正が肝**: 土台human_bc_v1が学習試合の勝敗を丸暗記→乱数分割は0.97+の水増し。**encoder完全未見の新規229試合（Meta Kaggle更新で取得した1,032新規epから抽出）でclean測定**した正式値：

| turn帯 | AUC |
|---|---|
| 序盤0-3 | **0.63** |
| 中盤4-7 | **0.75** |
| 終盤8+ | **0.86** |

- **Gate（AUC≥0.75 & ECE≤0.03）= FAIL**（全体0.79は通るが序中盤が弱くECE0.13）。
- **データ増強は効かない（決定的）**: 新分布データを学習に混ぜても序0.63/中0.72で不変。→ 早期盤面のwin予測は本質的低信号（§8.7.9の 序0.61/中0.73/終0.89 と一致）。
- **H6への含意**: 葉評価器は終盤(0.86)のみ有効・序中盤で頼りない＝H5を失敗させた早期弱profileと同一。**位置価値を葉にする限りH6も序中盤の改善レバーにならない**。§8.8.6撤退条件に該当。

### 方針確定・実装完了(2026-07-10): 序盤BC＋終盤MCTS(葉=学習V_eot勝率) — [REQUIREMENTS §8.8.10](REQUIREMENTS.md)

**サイド差(prize)評価は棄却**（ユーザー判断: 後半に畳むデッキがあり非汎用・単純すぎる）→短地平線ハイブリッドは不採用。代わり**序盤=BC・終盤=MCTS**。終盤MCTSの葉＝学習した勝率メーターV_eot(終盤clean AUC0.86)。実装完了:
- [turn_puct.py](src/ptcg_rl/mcts_expert/turn_puct.py) をclean EOT-VS化（自ターンのみ・相手ターン遷移=葉・相手ノード/minimax/state_value撤廃）+ `TurnSearchPolicy.early_bc_turns`(既定8: turn<8はBC)。
- [make_veot_value_fn](src/ptcg_rl/mcts_expert/turn_rollout.py)（V_eot勝率→[-1,1]葉）。展開V_eot=`decks/Alakazam/models/veot_v1.pt`（alakazam_v2学習）。
- 実SDKスモーク合格(searches発火/fb0%/cache35%/クラッシュ0)、全36テスト緑。

**枝刈り刷新済(§8.8.11)**: 初回評価は平均34.3%でBC以下→原因=ハードtop-12カット+288sim薄すぎ。**Progressive Widening**（訪問適応で子を遅延開放・ハードカット廃止）+**root Dirichletノイズ**を実装。実測480sim/秒→600秒バンクで~9,000sim/探索(約30倍)が上限。

**評価コマンド（ユーザー実行）**:
```bash
# ①健全性確認: sim掃引(PW有効, NDET1, ionos)。単調改善するか
make eval-turn-search GAMES=60 WORKERS=28 OPPONENTS=ionos EARLY_BC=8 NDET=1 TIME_BUDGET=60 SIMS=1000 OUT=results/h6_sweep_s1000.json
make eval-turn-search GAMES=60 WORKERS=28 OPPONENTS=ionos EARLY_BC=8 NDET=1 TIME_BUDGET=60 SIMS=4000 OUT=results/h6_sweep_s4000.json
# ②改善確認できたら最大能力で全相手
make eval-turn-search GAMES=100 WORKERS=28 TIME_BUDGET=20 NDET=3 SIMS=3000 CAND_CAP=48 POOL_CAP=20 EARLY_BC=8 OUT=results/h6_max.json
# 比較基準: BC単体=EARLY_BC=999 / 全ターンMCTS=EARLY_BC=0
```
Gate=BC(58.2%)+3pt=61.2%。悪化するなら葉V_eotの手順内ランキングを疑う。

### 旧: 葉を「短地平線ハイブリッド」へ(棄却) — [REQUIREMENTS §8.8.8](REQUIREMENTS.md)

位置価値葉が序中盤で機能しない根本原因＝序盤プランは最終勝敗をほぼ動かさない（比べる差がノイズ）。→ 序盤プランが実際に動かす**近未来の実利（サイド/盤面前進）**を葉にする方針をユーザー確定。**検証済**（clean holdout・[validate_short_horizon.py](scripts/validate_short_horizon.py)）:

| phase | 最終勝敗(既存) | 短地平線 |
|---|---|---|
| 序0-3 | 0.613 | **0.729** |
| 中4-7 | 0.729 | **0.745** |
| 終8+ | **0.846** | 0.837 |

序盤0.61→0.73へ実証改善。早期=短地平線・終盤=勝率の交差＝ハイブリッド成立。葉設計＝**n-stepブートストラップ**（近未来実利 ＋ γ^k×勝率メーター）。

### 次アクション（H6 step1b→比較検証・[REQUIREMENTS §8.8.9](REQUIREMENTS.md)）
1. **短地平線ターゲットを盤面ポテンシャルΦ込みに拡張**（[short_horizon.py](src/ptcg_rl/soft_distill_v3/short_horizon.py)）で早期AUCを prize-only 0.73 からさらに押し上げ。
2. **ハイブリッド葉モデル(2ヘッド win/short・ターンゲートblend)を学習** → clean holdoutでphase別gate。
3. **`turn_puct._expand`の葉をハイブリッドに差し替え**（相手ノード撤廃は§8.8.5のまま）。
4. **最終比較検証（本命・ユーザー指定）**: v3同一L1で (A)BC単体58.2% / (B)序盤BC+終盤MCTS / (C)全ターンMCTS を比較。短地平線葉で「序盤も探索(C)」が「序盤BC(B)」を上回るか。Gate=61.2%。phase別勝率・一致率・fallback率も分析。
5. **退避線の維持**: `soft_ppo_best.pt`(73.3%) / `human_bc_v1.pt`(58.2%) 無傷保持。
6. **RUDDERはPPO接続しない**（確定済み）。

**成果物**: [veot.py](src/ptcg_rl/soft_distill_v3/veot.py)/[train_veot.py](scripts/train_veot.py)/[configs/veot_v1.yaml](configs/veot_v1.yaml)/Makefile `veot`/[tests/test_veot.py](tests/test_veot.py)（8件緑）。データ `data/human_replay/alakazam_v2/`（321k, 新規229試合含む）。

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
- **Phase 1本収集開始**: 8,000ゲームをGPU背景収集。最初の100ゲーム/6,598意思決定（相手各25、side 52:48、timeout 0）を完全検証し合格。データは`data/rudder/Alakazam/phase1_v1/`、ログは`decks/Alakazam/logs/collect_rudder_phase1.log`。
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
- **P1本番起動**: 全13 shard/249,049サンプル・6 epoch を `cuda:0` で背景学習（`decks/Alakazam/logs/train_iql_phi_v1.log`, `iql_phi_v1.pt`）。**Gate P1**: held-outで A>0行動の実測勝率 − A<0の勝率 ≥ +0.10（95%CI非重複）かつ V_AUC が φv1(0.811) 比 非退行。PASSで P2（CRR重み付きBC）へ。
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

### 2026-07-11

#### 方針議論（ユーザーと確定）: 葉評価器に必要なのは「兄弟盤面の順位づけ」
- **現状整理**: 符号修正後もionos 16.7%(h6_fix_s500)/15.0%(h6_fix_s4000)でsim非感応・平均サイド取得4.16→1.8崩壊（未記載だった実測を確認）。全探索バージョンの失敗が「評価器と葉の状態分布の不一致」に帰着することを整理（自視点葉=最小版/v2は機能に近づき、相手視点葉=v1/H6は崩壊）。
- **本質の言語化**: 探索が葉評価器に要求する能力は「バラバラの試合の局面で勝敗を当てる力（AUC）」ではなく「**同一ターン開始局面から派生した兄弟盤面同士の微差の順位づけ**」。AUC0.86とこの能力は別スキル（§8.7.9のAUC-勝率無相関の説明）。人間ログには反実仮想（打たなかった手順の結末）が無いため、既存データだけではこの能力を獲得も検証もできない。
- **採点モデル構築の選択肢を比較**（(a)反実仮想なし／(b)ラベルが遠くノイズ大／(c)学習の力点、の3軸で5案）: 案1=ロールアウト・ラベリング（シミュレータで正解生成）／案2=ペア比較学習／案3=ロールアウト葉（訓練ゼロ）／案4=特権教師蒸留／案5=TD(n)。**確定: 案3で概念検証→効果があれば案1（+案2）を要件化**。相手役は「4ルールベース＋ミラー」で成立: 兄弟盤面は同じ相手と戦うため相手の個性は差分で相殺され、弱い相手の系統バイアスは混合と反復（強くなった方策でラベル再生成）で緩和。§8.7.5の棄却は**推論時**の話でオフラインのラベル生成・概念検証は別（要件に特権宣言を明記）。

#### 案3実装: オラクル・ロールアウト葉（REQUIREMENTS §8.8.12 新設）
- **要件先行**: §8.8.12に設計・特権宣言（相手側に既知bot使用＝概念検証専用・提出不可、合格時の本番経路は案1蒸留）・Gate（ionos60戦: PASS≥52%／PARTIAL 46-52%／FAIL<46%、sanity: クラッシュ0・botフォールバック率<5%・打ち切り率<10%）を事前宣言。
- **実装**: [GameRolloutLeaf](src/ptcg_rl/mcts_expert/turn_rollout.py)（展開ノードから決定化セッション内で試合終了まで実際に打ち切り→root視点±1。自分側=BC top-1／相手側=決定化アーキタイプの実bot＝ロールアウト専用の独立インスタンス・明示reset付き／bot失敗は最小合法手フォールバック＋件数記録）。[turn_puct.py](src/ptcg_rl/mcts_expert/turn_puct.py)に`leaf_rollout`配線——相手ターン遷移の葉も自ターン途中ノードも**同一のロールアウト評価**（単一ものさし原則2。V_eot/judge_vを木から完全排除＝§8.8.11診断①も同時解消。返り値は常にroot視点なので**符号反転しない**）。[rule_based_opponents.py](src/ptcg_rl/eval/rule_based_opponents.py)に`policy.reset`公開。[eval_turn_search.py](scripts/eval_turn_search.py)に`--leaf {veot,judge,rollout}`とrollout統計（truncated率/opp_fallback率）のJSON出力。Makefile `LEAF=`/`ROLLOUT_MAX=`。
- **検証**: 単体テスト9件（終端符号・方策の使い分け・bot例外/不正手のフォールバック・打ち切り・_expand統合の符号非反転）追加、**全180テスト緑**。実SDKスモーク2試合（GPU1）: クラッシュ0・906ロールアウト・**打ち切り率0%・botフォールバック率0%**・1探索≈43ロールアウト（10s予算）・平均サイド取得4.0（V_eot葉時代の1.8崩壊が解消）。
- **次**: ionos 60戦（EARLY_BC=8, NDET=1, TIME_BUDGET=20, SIMS=300, GPU1）でGate判定 → PASSなら案1（ロールアウト・ラベリング＋ペア比較蒸留）の要件化へ。

#### 同日追記（★案3結果 = Gate FAIL 31.7%。ただし壁を「バリアンス」と特定）
- **結果**（`results/h6_rollout_ionos60.json`）: ionos 60戦 **31.7%**（19/60, 95%CI[20.0,43.5]＝上限でも46%未達のcleanなFAIL）。BC単体49%比-17pt。sanity全緑（クラッシュ0・fb0・打ち切り率0.0%・botフォールバック率0.0%）＝実装は健全、数値は概念の測定値。mean_prizes 3.02（V_eot葉1.8→回復・BC4.16未満）。
- **壁の特定＝評価ノイズ≫信号（バリアンス）**: 30,001ロールアウト÷1,064探索=**28.2本/探索**（1本≈0.7s）。root N≈28にPWが11子開放→**1候補あたり±1サンプル約2.5個＝SE±0.32**。兄弟盤面の真の差±0.02〜0.05に対し**SNR≈0.1**→final(visit最多)は「たまたま勝ちを引いた候補」＝**ターン8+の各決定でBCからコイントス的に逸脱**し、終盤の逸脱はほぼ即死。
- **証拠の階段（葉の質に単調）**: V_eot葉(バイアス+ノイズ)15-17% < ロールアウト葉(不偏・高ノイズ)31.7% < BC(逸脱ゼロ)49%。探索機構は葉の質に正しく反応しており、**バイアス系の欠陥（OOD/符号/スケール混在）は今回の構成で全て除去済み**。残る壁は葉の統計品質のみ。
- **オンライン不可能性の算術**: 3pt差の分解にはSE≈0.015→1候補≈1,100サンプル×10候補×0.7s≈**2時間/決定**。オンラインロールアウトでは原理的に届かない→対策はオフライン化＝案1（夜間に大量ラベル生成→ペア比較損失で低ノイズ高速評価器へ蒸留。関数近似が類似局面でサンプルを共有）。
- **次**: FAIL条項に従い撤退 or 案1 をユーザーと議論。補助の確認実験候補=①TIME_BUDGET 20→60の1変数再測（バリアンス仮説なら勝率↑のはず）②override率（探索がBC top-1を覆した頻度）の計測実装。

#### 同日追記（案1へ進むことを決定・要件確定 §8.8.13）
- **ユーザー決定**: 案1（ロールアウト・ラベリング蒸留＝ランキング葉）へ進む。尋問方式で4点確定: ①終盤特化turn≥8 ②N=32/盤面（held-outのみN=128） ③相手役=4bot＋Alakazamミラー ④GPU1常時使用。
- **要件書**: [REQUIREMENTS §8.8.13](REQUIREMENTS.md) 新設。パイプライン=キャリア対局(BC vs 5種)→各自ターン開始(turn≥8)で真の状態fork→兄弟プランK≈6（BC greedy+温度サンプル+ランダム、終着指紋で重複除去）→各兄弟N=32ロールアウトで勝率ラベル→ペア比較(Bradley-Terry, |Δw|重み)+BCE校正で`leaf_rank_v1.pt`蒸留→`--leaf rank`で探索接続。
- **Gate段階**: **Gate-D=探索ヘッドルーム実測 E[max_i w_i − w_plan0] ≥ +3pt（生成初日に判定、FAILなら学習前に路線終了）** → Gate-M=held-out(N=128)の|Δw|≥10ptペア順位正解率≥70% → Gate-S1=ionos60戦≥52% → Gate-S2=L1≥61.2%。
- **重要な性質**: 学習サンプルの葉obs＝探索`_expand`が評価する形式そのもの（yourIndex=相手）＝学習分布と使用分布が構成上一致し、V_eotのOOD問題が原理的に再発しない。推論時botなし＝提出可能。
- **次**: 生成器`label_gen.py`実装→スモーク→GPU1背景生成→初日Gate-D判定。

#### 同日追記（案1生成器の実装完了・前提3点を実SDKで検証・本番生成開始）
- **実装前の前提検証（重要な発見2つ）**:
  1. **探索内obsからの再セッション不可**: SDKの`search_begin`は実対局obsに付く`search_begin_input`を要求し、探索が生成したobsでは`None`（API定義で確認）。→「葉から新セッションでN回独立ロールアウト」は不可能で、N=32の独立性はセッション内の確率性に依存する設計になる。
  2. **セッション内ロールアウトは確率的と実証**: 同一葉から2回のロールアウトのトレース（ターン/手番/選択肢数/デッキ・手札枚数/ログ型）を比較し、step13〜26で分岐・長さも相違（in-gameシャッフルがエンジン内RNGで毎回再乱択、SHUFFLE 6〜19回/ロールアウト）。→ **N=32方式が成立**。※初回probeの「10回全て+1.0」は勝ち確局面だった（トレースは分岐していた）。
  3. **真デッキfork整合**: 実対局obs＋両者の真60枚リストから`_sample_hidden_zones`でsearch_begin→盤面完全一致（deckCount/prize/options）を確認。
- **実装**: [label_gen.py](src/ptcg_rl/mcts_expert/label_gen.py)（`LabelGenerator`=キャリア対局→fork→K兄弟ロールイン（greedy/temp/random・終着指紋dedupe）→N=32ラベル付け。`MirrorBCPolicy`/`RolloutBCOpponent`（ミラー対応、[turn_rollout.py](src/ptcg_rl/mcts_expert/turn_rollout.py)に`wants_history`プロトコル追加）。terminalプラン（ロールイン中終局＝リーサル）はheadroom分析用にwのみ記録）。[gen_rollout_labels.py](scripts/gen_rollout_labels.py)（ブロック実行=25ゲーム毎にshard atomic保存+manifest更新、config指紋不一致のresume拒否、headroomプレビュー表示）。[analyze_rollout_labels.py](scripts/analyze_rollout_labels.py)（Gate-D判定=選択/評価split headroom＋bootstrap CI＋相手別/ターン別内訳）。Makefile `rollout-labels(-bg)`/`rollout-labels-gate`。
- **検証**: 単体テスト9件追加（指紋None正規化・draw=0.5のw計算・split独立性・config指紋・wants_history経路）で**全189テスト緑**。実SDKスモーク（5→10ゲーム, GPU1）: fork13/失敗0・plan52/失敗0・重複除去4・打ち切り率0%・botフォールバック0%。**保存葉obsのencode→collate 41/41成功**（学習経路の完全検証）。**反実仮想の実例を確認**（g000003_t08: BC greedy w=0.0 vs 代替手順 w=0.25〜0.5）。resume（block継続・統計累積）とconfig不一致拒否も実機確認。shard≈13KB/サンプル。
- **本番生成開始**: `make rollout-labels GAMES=6000 WORKERS=15 DEVICE=cuda:1`（`data/rollout_labels/Alakazam/v1/`、ログ=`decks/Alakazam/logs/gen_rollout_labels.log`）。目安~5万サンプル/日。
- **次**: ①初日データで`make rollout-labels-gate`→Gate-D判定（headroom≥+3pt、FAILなら学習前に路線終了） ②並行してペア比較学習（pairwise_value.py）の実装。

#### 同日追記（ペア比較学習コードの実装完了・E2E疎通・本番生成は順調）
- **本番生成 初回ブロック**: 25ゲームで fork95・サンプル529・**headroomプレビュー+12.0pt**（n=95、Gate-D閾値+3pt超の滑り出し）・打ち切り0%・フォールバック0%。ペース1.3ゲーム/分（6000ゲーム≈3日）。
- **学習コード実装**: [pairwise_value.py](src/ptcg_rl/soft_distill_v3/pairwise_value.py)（`LeafRankValue`=v3 state_embed→value_head流用／ターゲット=**yourIndex視点勝率 y=1−w**（探索の符号反転規約と整合）／損失=fork内全ペアBradley-Terry・|Δy|重み＋校正BCE(λ=0.3)／game_id決定的split／Gate-M評価=|Δw|閾値別ペア順位正解率）。[train_pairwise_value.py](scripts/train_pairwise_value.py)（Gate-M判定出力）、[turn_rollout.make_rank_value_fn](src/ptcg_rl/mcts_expert/turn_rollout.py)、eval_turn_search `--leaf rank`、Makefile `leaf-rank`。
- **検証**: 単体テスト9件追加（正順<逆順・同ラベル重み0・|Δ|重み単調・fork境界を跨がない・勾配方向・game分割の排他性/決定性・AUC）で**全198テスト緑**。スモークデータ(72サンプル)でE2E完走: encode→学習→best保存→`load_leaf_rank`→`make_rank_value_fn`が[-1,1]値を返却。**符号規約の実地確認**=AUC0.639>0.5（絶対方向正しい）・w=0.0盤面でyourIndex視点+0.384（root敗勢→相手視点正、整合）。
- **待ち**: 生成データ蓄積→Gate-D本判定（`make rollout-labels-gate`）→PASSなら`make leaf-rank DEVICE=cuda:1`で本学習→Gate-M→`LEAF=rank`でGate-S1。

#### 同日追記（★Gate-D 正式PASS: 探索のヘッドルーム+10.4ptの実在を確認）
- **判定（483 fork時点, `results/gate_d_early.json`）**: headroom = **+10.42pt, 95%CI[+8.2, +12.6]**（選択/評価split・winner's curse補正済み）。**CI下限でも閾値+3ptの2.7倍 → PASS**。
- **内訳**: 全5相手で正（mirror+8.9 / drag+9.6 / iono+10.3 / abom+11.4 / luca+14.2）。主戦域turn8-13で+5〜+16pt、turn14以降は減衰（終局間際は選択肢が収束）。**BC greedyが最良=70%のfork**＝残り30%のターンに「BCより良いプラン」が実在。spreadはheavy-tail（平均28.9pt vs 中央値3.1pt）＝大半のターンは僅差・一部のターンに巨大な見落とし——探索の価値は「稀だが致命的な分岐点」に集中している。
- **意味**: §8.8.12で「壁=葉のバリアンス」と特定→§8.8.13で「賞金の実在」を確認。残る問いはGate-M（モデルが兄弟順位を学べるか）とGate-S（探索が+10ptのうち+3pt以上を現金化できるか）のみ。
- **次**: ①生成継続（〜6000ゲーム） ②数万サンプル到達後に`make leaf-rank DEVICE=cuda:1`本学習→Gate-M ③held-out用にN=128・別seedの小規模生成（`--rollouts 128 --seed 43 --out-dir data/rollout_labels/Alakazam/v1_holdout`）。

#### 同日追記（Gate-M試走@8.5千問: 問題集の妥当性を確認・データ量が律速と判明）
- **経緯**: 前セッション終了時に生成プロセスが巻き添え停止（block18/450ゲームで4時間中断）→resume機構で無傷再開。ユーザー指示で「生成をGPU1で継続したまま、現時点の約1万問でGate-Mを試走」（GPU0が空いたため）。
- **試走結果（8,516サンプル/1,717fork, val=game分割222fork/846ペア, `leaf_rank_trial10k.pt`）**:
  | epoch | acc@10 | AUC |
  |---|---|---|
  | 1 | 0.600 | 0.842 |
  | **4(best)** | **0.639** | 0.903 |
  | 12 | 0.626 | 0.931 |
  - **形式判定はFAIL（0.639 < 0.70）だが、読みは前向き**: ①チャンス50%から1エポックで60%・best 63.9%＝**問題集に学べる信号が明確に存在**（データが無意味なら50%に張り付く） ②epoch4以降val頭打ち・train loss低下継続＝**教科書的な過学習→データ量が律速**（データ3倍で伸びる余地） ③val正解ラベル自体がN=32ノイズ（w1つのSE±9pt→ペア差のSE±12.5pt）のため、**「|Δw|≥10pt」ペアの相当数が実質ノイズペアで、真の正解率は見かけより高い**（完璧な採点係でも100%は不可能な評価）。正式Gate-MはN=128 held-out（SE±4.4pt）で行う設計にした理由がまさにこれ。
- **次**: 生成を全量（6000ゲーム≈3万問）まで継続→本学習→N=128 held-outで正式Gate-M。伸びない場合のレバー: freeze-encoder/正則化/エポック調整（1変数ずつ）。

#### 同日追記（③の訂正＝答案キーは高精度・学習曲線の実測）
- **答案キーの自己一致率を実測**（前半16本/後半16本の分割比較, 1,717fork）: |Δw|≥10ptペアで**93.8%**・≥25ptで97.6%。→「N=32ラベルのノイズで63.9%は過小評価」という前回の擁護③は**誇張だった（訂正）**。実質満点≈94%に対し63.9%＝**学べる信号の約1/3しか捉えていない**。兄弟spreadがheavy-tailのため、10ptフィルタを通るペアの大半は真の差が大きくノイズで反転しない。
- **学習曲線（データ量→acc@10, 同一レシピ）**: 4.5千問=61.2%(ep9) → 8.5千問=63.9%(ep4)。**傾き≈+2.7pt/データ倍化**（各点のSE±2.5ptで傾きの不確実性大）。3.4万問（あと2倍化）への外挿≈**69%前後**＝Gate-M 70%の境界線上。
- **読み**: データ増だけでは70%到達は五分五分。ただしGate-M 70%は事前見積りの代理指標であり、本丸はGate-S（headroom+10.4ptから+3pt現金化）。全量学習後に66〜69%なら「Gate-M 1変数調整（エポック増/lr/bce_weight）1回」→なお未達でも**Gate-S1の触診を提案**する（ランキング精度65%前後でも現金化できるかは実戦でしか分からない）。
- 実務メモ: 試走とGPU1生成のCPU競合でblock19が大幅遅延（生成ペース一時低下）。学習系ジョブは生成と同時に走らせる場合はWORKERSを下げるか夜間に寄せる。

#### 同日追記（★評価指標の刷新: headroom捕獲率——試走モデルは既に+4.8pt掴んでいる）
- **ユーザー指摘「正解率が本当に適切か（F1は?）」への対応**: F1は陽性クラス検出の指標で順位づけ課題には不適合。だがacc@10にも「11pt差も40pt差も同じ1問」という欠陥がある。→ **headroom捕獲率**を実装（[pairwise_value.evaluate_pairwise](src/ptcg_rl/soft_distill_v3/pairwise_value.py) `kinds`経路）: 各forkで「モデルがargmaxで選んだプランの実測勝率 − BCプランの実測勝率」＝探索のroot選択のオフライン模擬＝**Gate-Sのミニチュア**。モデルはラベルを見ないため捕獲値はラベルノイズに不偏（oracle側は上振れバイアスあり・参考値）。テスト2件追加で全200緑。
- **試走モデル(63.9%)を捕獲率で再測定（val 211fork）**: **captured=+4.8pt**（oracle=+15.0pt※上振れ込み）。→ **「63.9%は低い」に見えたモデルは、探索が実際に行う選択の形では既にGate-S2要求(+3pt)を超える賞金を掴んでいる**。ペア正解率の見かけより実力は上（間違いの大半は僅差ペア＝実害が小さい）。
- **epoch選択の運用**: 当面はacc@10のまま（試走2点との比較可能性維持）、捕獲率を併記。全量学習で選択基準の比較を1変数実験として実施予定。
- **N=128の位置づけを明確化**: 学習=N=32×大量（ペアでノイズ平均化・量が有利）／試験=N=128×少数（答案キーの精度が命）。held-out生成は本生成完了直後にGPU1で実施（500fork規模・約5-6時間・別seed43）。

#### 同日追記（運用改善: SSH安全化＋ボトルネック実測→CPU推論へ切替）
- **SSH安全化**: 生成をClaude Codeセッション随伴の背景実行→**screen**（`make rollout-labels-bg`）へ移行。セッション/SSH切断に耐える（今朝の4時間中断の再発防止）。今朝のkillで孤児化していた旧ワーカー9個も掃除。
- **生成速度のボトルネック実測**（ユーザー質問「GPUとCPUどちらが必要か」への回答）:
  1. WORKERS=15→26に増強しても**ワーカー平均CPU54%・マシン55%遊休**＝CPUは律速でない。
  2. 推論レイテンシ実測: **cuda:1(26ワーカー行列中)=49.5ms** / cuda:0(空き)=5.5ms / **cpu(1スレッド)=8.0ms**。→ 真のボトルネックは**単一GPUへの推論の直列化**（小型モデルのためGPUの計算自体は一瞬、行列待ちが支配）。
  3. **対策=DEVICE=cpu**（各ワーカーが自コアで自前推論、実効50ms→8ms）で再起動。副産物としてGPU1が完全に空き、以降の学習ジョブと生成が競合しない。
- 教訓: 「GPU使用率98%」は小さなカーネルの時分割でも出る＝飽和の証拠にならない。ワーカーCPU%とレイテンシ実測で判断する。
- **第2のボトルネック＝ブロック同期壁も撤廃**（ユーザー指摘「CPU400%しか使っていない」で発覚）: 旧設計は25ゲーム全完了を待ってから次ブロックを開始するため、ゲーム所要時間のばらつき（fork数依存）でワーカー平均CPU32%まで低下していた。[gen_rollout_labels.py](scripts/gen_rollout_labels.py)を**ストリーミング方式**（全ゲーム一括投入・完了順受領・連続ブロックが揃い次第shard書き出し）へ改修。resume互換・shard形式は不変、実ゲームスモークでshard内容とgame範囲の完全一致を検証。**結果: ワーカー平均CPU 32%→96%（26コアフル稼働）**。
- **データ監査の恒久化**: [audit_rollout_labels.py](scripts/audit_rollout_labels.py)（6検査: shard連続性/game重複欠落・ラベル値域とw=outcomes平均の一致・fork構造・葉視点の正しさ・manifest帳簿整合・世代間分布比較）。生成中に2回実行しALL PASS。

### 2026-07-12

#### ★学習データ生成 完走（129,816サンプル）・Gate-D最終PASS
- **全量完走**: 6,000ゲーム・23,888 fork・**129,816サンプル**（当初目標3万の4.3倍。fork/game≈4×兄弟5.4）。総所要861分（高速化後は約7-8ゲーム/分）。打ち切り0%・botフォールバック0%。
- **全数監査 ALL PASS**（240 shard）: 世代間分布も完全収束（平均w 0.438/0.416・terminal率0.122/0.130・兄弟数5.45/5.43）。
- **Gate-D最終（23,794 fork, `results/gate_d_final.json`）**: headroom **+10.08pt, 95%CI[9.75, 10.41]**。相手別 drag+7.2/iono+8.6/mirror+10.8/luca+11.2/abom+13.1。BC最良71%・temp26%・random3%。
- **並行起動**: ①N=128 held-out生成（seed43・200ゲーム・screen） ②全量本学習（GPU0・OMP2スレッド制限で生成と共存, `decks/Alakazam/models/leaf_rank_v1.pt`, ログ`train_leaf_rank_v1.log`）。
- **次**: 本学習完了→held-out(N=128)で正式Gate-M（acc@10≥70% & 捕獲率）→`LEAF=rank`でGate-S1（ionos60戦≥52%）。

#### 同日追記（★本学習完了→正式Gate-M PASS→Gate-S1起動）
- **本学習（129,816問, 12epoch, GPU0）**: 内部val acc@10=**72.7%**(n=6,606)・捕獲**+5.0pt**・AUC0.933。試走63.9%から+8.8pt——データ13倍の効果は学習曲線外挿(≈69%)を上回った。`leaf_rank_v1.pt`。
- **held-out生成完了**（seed43・200ゲーム・N=128・866fork/4,690サンプル・監査ALL PASS・headroom+12.6pt）。
- **★正式Gate-M（N=128独立試験, `results/gate_m_holdout.json`）: PASS** — acc@10=**72.2%**(n=2,811)・**捕獲+5.5pt**(770fork)・acc@25=76.2%・AUC0.910。内部valとほぼ同値＝過学習なしの汎化を確認。
- **Gate-S1起動**: `LEAF=rank` ionos60戦（EARLY_BC=8/NDET=1/TIME_BUDGET=20/SIMS=300, 案3と同一設定の1変数差し替え）。Gate=52%（BC49%+3pt）。歴代: V_eot葉15-17% → オラクルロールアウト葉31.7% → ランキング葉=?

#### 同日追記（Gate-S1第1試行FAIL 26.7% → §8.8.11①処方箋を実装して再試行）
- **第1試行（`results/h6_rank_ionos60.json`）: 26.7%（16/60）FAIL**。探索は正常（1,414回発火・fb0）＝モデルの木内での使い方が原因。
- **診断**: ランキング葉は「ターン終了盤面（相手視点）」のみで訓練。だが`_expand`は**自ターン途中ノード**にも同モデルを呼び、その値がbackupへ混入。集計上の校正は大きく壊れていない（途中mean0.666 vs 終了0.629）が、**+0.15値単位の楽観差が「浅い評価」に系統的に乗る**ため、未反証の浅い枝が選好される。オフラインの捕獲+5.5ptが証明したのは「**BCで完成させた終了盤面同士の比較**」であり、途中値混合ではない。
- **修正（1変数・§8.8.11①の処方箋そのまま）**: [turn_puct.py](src/ptcg_rl/mcts_expert/turn_puct.py) に `turn_end_leaf_eval`＝途中ノードでモデルを呼ばず**BC greedyでターン終了まで進めて終了盤面のみ評価**（`_bc_completion_value`, 完成中終局は実結果±1・中間状態は木に入れない）。CLI `--leaf-eval turn-end`／Makefile `LEAF_EVAL=`。テスト3件（終了盤面のみ呼ばれ符号反転・完成中終局・ガード）追加で全203緑。
- **再試行**: `LEAF=rank LEAF_EVAL=turn-end` ionos60戦（他設定不変）実行中。

#### 同日追記（★★Gate-S1 PASS 53.3% — 探索が史上初めてBCを超えた）
- **結果（`results/h6_rank_te_ionos60.json`）**: ionos 60戦 **53.3%**（32勝28敗）> Gate 52%（BC49%+3pt）。探索1,108回・fb0・mean_prizes 3.75。
- **歴代推移（同一テスト）**: H5v1 38.2% → v2-v5 43-45% → V_eot葉15-17% → オラクル葉31.7% → rank葉(途中値混合)26.7% → **rank葉+turn-end評価 53.3%**。
- **勝因の構造**: ①反実仮想ラベル（ロールアウト生成）で「兄弟盤面の順位づけ」を学習 ②ペア比較損失 ③モデルを常に学習分布（BC完成のターン終了盤面）でのみ呼ぶ turn-end評価。オフライン捕獲+5.5ptが実戦+4.3ptにほぼそのまま転写された。
- **注意**: 60戦のCI±13pt。確定は**Gate-S2**（4相手×100戦 L1≥61.2%, `LEAF_EVAL=turn-end`同設定）——実行中。

#### 同日追記（Gate-S2 FAIL: L1 51.0%。S1の53.3%はノイズ上振れと確定）
- **結果（`results/h6_rank_te_l1.json`, 400戦）**: L1平均 **51.0%**（luca58/iono45/drag37/abom64）。**全4相手でBC比マイナス**（-4〜-10pt）。ionos 45%はS1の53.3%と同設定・別100戦＝**統合48.1%でBC(49%)と同水準**、S1のPASSは60戦ノイズの上振れだった。
- **正直な位置づけ**: 歴代探索の最良値（38→44→31→26→51%）だが**依然BC(58.2%)未満**。オフライン捕獲+5.5ptは実戦に転写されなかった。
- **分析（オフラインと実戦の残る乖離）**: オフライン捕獲が検証したのは「**同一決定化のもとでK=6本のBC系完成プランをargmax**」。木内では①belief決定化（NDET=1）の**架空の相手手札**にモデルが条件付けされる ②PW+Dirichletで**数十枚の任意盤面**からargmax→候補数が増えるほど「モデルが過大評価した盤面」を掴む**モデル誤差のwinner's curse**（ペア精度72%の裏の28%を探索が能動的に踏む）。害は-4〜-10ptと穏やか＝時折の過大評価踏み抜きと整合。
- **次の選択肢**: (A)**検証済みレジームに探索を縮約**＝ターン開始でK本の完成プラン比較＋**マージンθ付きBC上書き**（オフライン手続きそのもの＋curse対策。安全弁の統計的に正当な形） (B)NDET増で手札虚構を平均化 (C)木の訪問盤面分布でラベル再生成（ExIt型反復）。推奨=(A)を1日タイムボックス、それでもBC未満なら§8.8.6撤退（提出クリティカルパスはsoft_ppo_best 73.3%側にある事実を再確認）。

### 2026-07-28（★H9 相手プール多デッキBC 完成 — 5デッキ全PASS、現行エージェントの実メタ弱点を定量化）
- **実施**: Kaggle上位帯のアーキタイプ国勢調査 → 上位5アーキの human-BC を作成 → RL相手プールに登録できる形へ。要件は [docs/相手プール多デッキBC要件.md](docs/相手プール多デッキBC要件.md)。
- **調査（新ツール `scripts/deck_archetype_census.py`）**: 提出単位でデッキを確定し **top100=100% / top200=100% / top300=100%(299/300)** 同定。遭遇シェアはフーディン26.1%（＝自前Alakazam）/ マリィのオーロンゲ20.6% / ロケット団のミュウツー11.3% / メガガルーラ9.0% / メガスターミー6.7% / ノココッチ4.9% / ブリジュラス4.5%。
  - **プレイブックのキーワードprobe方式は誤爆する**（1枚差しの`キチキギスex`にデッキ名を奪われ、Alakazam系40提出が別アーキに分離していた）。進化の終端＋採用枚数×HP で機械判定する方式に置換。主軸2体の`pair`ラベルで**同じ主軸でも別デッキ**（メガスターミーの2型は38枚違う）を分離＝BCの構築純度を担保。
- **★問題の定量**: 現行のRL相手プール（ルールベース4種）は**上位帯の遭遇シェアで3.4%しかカバーしていない**。`mega_abomasnow`はtop300に0件、`ionos`は0.1%。「多デッキに弱い」は汎化不足ではなく**相手分布のミスマッチ**。
- **収集の失敗と教訓**: 並列6ストリーム（実効約3req/s）で **HTTP 429** を踏み8,138件が連鎖失敗、充足率54〜75%で停止。10時間後も解除されず（`Retry-After: 30`を返すのにIP単位で長期規制）。**この endpoint は1ストリーム/sleep1.0を超えて叩いてはいけない**。429対応の長時間バックオフを`_fetch_http`に実装、復旧運転は `scripts/catchup_download.sh`。手持ちデータで学習を完走させる判断に切替。
- **結果（5デッキ全PASS）**: Archaludon 一致率88.0% / RocketsMewtwo 71.9% / MarniesGrimmsnarl 70.6% / Dudunsparce 69.1% / MegaKangaskhan 69.1%。**データが5〜7割しかない状態で全デッキがAlakazam実績66.5%(24.9万サンプル)を上回った**。ゲートは勝率でなく①val一致率≥60% ②ミラー戦の自己整合（決定数が教師実測の0.6〜1.6倍）＝`scripts/eval_pool_gate.py`。全デッキ err0/draw0%、決定数比0.89〜1.33。平均ターンもデッキ性格どおりに分離（Archaludon 14.3の速攻 ↔ MegaKangaskhan 27.7の長期戦）。
- **★★妥当性検証（`scripts/verify_opponent_pool.py`）**: Alakazam BC を9体プール全員と20戦ずつ。**対ルールベース4種 53.8% に対し、対実メタBC5種は 36.0%**。内訳 dudunsparce65% / archaludon55% / marnies40% / **rockets_mewtwo 20%→60戦で11.7%(7勝53敗)** / **mega_kangaskhan 0%(0/20)→60戦で6.7%(4勝56敗)**。この2アーキだけで上位帯シェアの20.3%を占める。エラー0で全戦完走＝プールは実用可能。
- **学び/判断**: 体感の「多デッキ非対応」を初めて数値で押さえた。**メガガルーラ（遭遇シェア9.0%）に6.7%**という穴は、ルールベース4種を相手にした評価では絶対に見えない。今後のRL評価は `configs/opponent_pool.yaml`（ルールベース4＋BC5）を既定にする。
- **次**: ①`train_soft_ppo.py --opponent-pool configs/opponent_pool.yaml` で相手プールを差し替えて学習 ②429解除後に取り足し、充足率の低い RocketsMewtwo(54%)/Archaludon(62%) を再学習 ③メガスターミーを6体目候補（データ充足待ち）。

<!-- 追記テンプレ:
### YYYY-MM-DD
- 実施:
- 結果(数値):
- 学び/判断:
- 次:
-->

### 2026-07-31（★Hydrapple=カミツオロチex/メガニウム ルールベース完成 — 一夜の自律作成で9体プール47.0%）

- **実施**: 新デッキHydrappleのルールベースを一夜で自律作成（要件確定→Workflow 6並列でWeb5レンズ101findings＋エンジンcensus=ミラー100試合プローブ→模範プレイブック→v4骨格移植で初版→8,100戦×計15回超の反復判定）。手順: [docs/Hydrappleルールベース要件.md](docs/Hydrappleルールベース要件.md)・[docs/カミツオロチexメガニウム模範プレイブック.md](docs/カミツオロチexメガニウム模範プレイブック.md)・[decks/Hydrapple/検証履歴.md](decks/Hydrapple/検証履歴.md)
- **結果(数値)**: 初版ベースライン40.47% → 最終**47.04%**（16,200戦・+6.57pt [+5.25,+7.88] z=9.70）。採用=B主砲昇格(+2.9pt統合)/Cエネ分散(+3.0pt)/Gボール積極化(+1.8pt)、全て単発+複製の2重確認。棄却=A壁対応/E進化元温存/S後攻(有意悪化=先攻定石確定)/Fキチキギス温存(Web定石が逆効果)/H回復優先(検出限界未満)。ルーブリック: みどりのまい97.5%・攻撃宣言99.6%・みつあめ平均551点・手札エネ残0.31枚。提出検証PASS（v2_hydrapple-rulebase-bcg.tar.gz）。相手プール10体目 `rb_hydrapple` 有効化（configs/opponent_pool.yaml）
- **学び/判断**: ①エンジン実測が最優先（カジッチュ42はドラゴン型でシムは346へ正規化・カミツオロチexはtera=False・おいしげるはenergies配列を倍化表現）②「Web知識はルーブリックに、答えは測定から」が今回も成立（キチキギス温存・後攻定石は逆効果）③単体判定不能の要素が採用要素前提で有意化する相乗あり（C: 単体+0.84→B前提+3.0）④敗因統計（終局時自エネ・不成立率）が要素設計に直結
- **次**: ①残る穴=対mega_kangaskhan 15.0%（イワパレスex完封壁+高速アグロ。要素Aは棄却済で構造的課題）②R2じゅくせい使用率65%の改善余地 ③BC/RL教師の種として expert-gen 接続 ④提出はユーザー承認待ち（H8規約）

### 2026-08-07（★標準評価軸を `@v2` へ移行 — チームメイト由来5体の取込・勝率で採否決定・LB相関の実測）

- **実施**: ①クローン `~/kaihara-ptcg-ai-battle` を最新へ更新（`559b55d`→`7898f03`）②Kaiharaが評価に使うエージェントの実体を調査して取込 ③重複アーキタイプを勝率で決着 ④名前付き評価軸を定義 ⑤提出物8体でLB相関を実測。要件と根拠: [docs/評価軸強化_Kaiharaエージェント取込_20260807.md](docs/評価軸強化_Kaiharaエージェント取込_20260807.md) / [docs/LB相関検証_評価軸_20260807.md](docs/LB相関検証_評価軸_20260807.md)。正典は [REQUIREMENTS.md §6.2.1-6.2.4（D6）](REQUIREMENTS.md)
- **★取得可能物の確定**: Kaihara側から**実行できるのはルールカーネル5本だけ**。NNアンカー7体も提出バンドル109本も `.pth` が `.gitignore` 対象で、git経由では原理的に取得不可（代替は `archives/live_episodes/` からのBCクローン）。さらに**Kaihara側の公式サンプル4種はカードID改番前のスナップショットで壊れている**（dragapultカーネルが `id==144/322/323/337` を参照＝実体は Kyurem/Lilligant/Nymble/Lugia。当方の 173/174/190/1071 が正しい）→ 公式4種は取り込まず当方版を維持
- **結果(数値) — 採否**: 15体総当たり400戦×105ペア（42,000戦・クラッシュ0）で決着。**アーケルドンex は Kaihara採用**（`rb_archaludon_meta` 平均64.22% vs 当方 `bc_archaludon` 51.05%・直接対決で当方36.8%＝**プール中2番目に難しい相手**）。**マリィのオーロンゲex は当方据置**（`bc_marnies_grimmsnarl` 61.29% vs `rb_marnie_grimmsnarl` 38.89%・直接対決77.5%）。新規採用=`rb_alakazam_dunsparce_meta` 53.54%（実メタ19.0%の空白）/ `rb_alakazam` 46.10%（相性分散が大きく識別力が高い）。不採用=`rb_cynthia_garchomp` 23.93%（全体最弱で2位と15pt差・壊れてはおらず純粋に弱い＝ほぼ無料の勝ちは信号を増やさない）
- **結果(数値) — 再アンカー**: `@legacy9` が既存台帳を0.04pt以内で再現（rb_hydrapple 48.62%→**48.58%** / mb_s501 50.77%→**50.75%**）＝軸定義とハーネスの検算。`@v2` は rb_hydrapple **45.90%**（-2.68pt）/ mb_s501 **53.29%**（+2.54pt）、`@v2_hard` は **34.30%** / **38.65%**。**`@v2` は一様に難しくはない**（新規alakazam系2体がNNに弱い）ため難度軸 `@v2_hard` を別立てにした
- **★結果(数値) — LB相関（提出tar.gz 8体 × 相手13体 × 1,000戦 = 104,000戦）**: **デッキ跨ぎは無相関**（`@v2` ρ=-0.214 / p=0.62。4軸とも同様）。**デッキ内（群内中心化・層別順列検定）は有意な正相関**（`@v2` **r=+0.766 / p=0.0278**、legacy9 +0.738 / legacy10 +0.722 / v2_hard +0.745）。LBスコアのノイズを同一ファイル再提出から実測: **59.0pt**（v8）/ **42.6pt**（v5_rulebase-v4）、`v11_f1-frame` は45分で 543.4→513.7→546.1 と±32pt変動
- **学び/判断**: ①**プール平均勝率はデッキ相性を含む**——同じ `bc_marnies_grimmsnarl` 相手にドラパルト系23〜33% / カミツオロチ系67〜75%と40pt以上ずれ、腕前の差1〜2ptを覆う。デッキ跨ぎの比較は禁止（§6.2.2 R2）②デッキ跨ぎの「無相関」は軸への反証ではない——LBの信頼性0.38からの減衰上限 |r|≤0.62 が n=8 の有意水準 |ρ|≥0.738 を下回っており**検出力が原理的に不足**していた③公開スコアの50pt以下の差は判断材料にならない（既存の「提出直後のスコアで判断しない」の定量版・§6.2.2 R3）④4軸に実質差は無く、`@v2` を標準にする根拠は相関ではなく**カバレッジと難度**⑤提出物はワークツリーでなく tar.gz を測る（v8/v9plan4 は `worktree_dirty: true`）
- **新ツール**: `scripts/eval_pool_matrix.py`（相手候補どうしの総当たり）/ `scripts/eval_bundle_pool.py`（提出tar.gzをそのまま評価）/ `scripts/analyze_lb_correlation.py`（軸別・相手別のLB相関と層別順列検定）。取込先は `opponents/kaihara/`、軸定義は `configs/opponent_pool.yaml` の `pools:` 節
- **次**: ①以後の測定は `--opponents @v2` を既定にし、結果に軸名を必ず併記②相関検証を強化するならLBスコアではなく `data/episodes/` のライブ実勝敗を相関相手にする（レーティングを経由せずノイズを1桁落とせる）③`rb_cynthia_garchomp` は登録済みなので必要時に名前で呼べる
