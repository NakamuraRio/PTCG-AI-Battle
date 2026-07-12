# 🤝 AIエージェント共有ボード（Claude ⇄ Codex）

> このセクションは **Claude と Codex が共有する現況メモ**。作業前にここを読み、状況が変わったら更新する。
> 役割指示は `CLAUDE.md`（Claude）/ `AGENTS.md`（Codex）に分離（中身は同一）。**README が唯一の共有知識ベース**。
> 最終更新: 2026-07-10
> 詳細な経緯・数値・診断は **[PROGRESS.md](PROGRESS.md)** に時系列で集約。ここは要約のみ。
> Phi v2 / PBRS PPO の最新評価は **[PHI_V2_PBRS_REPORT.md](PHI_V2_PBRS_REPORT.md)** に集約。

## 現在地（ステータス — Alakazam）
**human-BC v1（探索なし, L1 58.2%）が現時点の最強・最終フォールバック。** D5でオンラインPPOからオフラインIQL(H4)→ターン境界探索(H5)へ主軸転換したが、H5はv1〜v5いずれもまだhuman-BC単体を超えられていない（詳細はPROGRESS.md現状サマリ）。

| 段階 | 平均勝率(vs ルールベース4種, 100戦) | 状態 |
|------|------|------|
| BC v3（Soft Rule-Score Distillation, bot教師） | 51.8%(luca65/iono42/drag23/abom77) | 旧ライン土台 |
| v3 PPO（bot自己対戦） | 73.3%(luca80/iono74/drag44/abom95) | 強いが人間離れ(一致率49.4%)。**退避線** |
| **H2a human-BC v1** | **58.2%**(luca68/iono49/drag46/abom70) | ★探索なし基準線・現状最強。`human_bc_v1.pt` |
| human-PPO v4（Phi v2b, λ0.03） | 72.0% latest(luca82/iono72/drag47/abom87) | 旧数値。基準線比較はH2a再測定後に要更新 |
| human-PPO v5（Phi v2b, λ0.05, 5M目標） | **中断中**(step 3.25M/5M, screen無し) | 再開または結果確定はCodex側で判断待ち |
| H4 ターン単位IQL審判 | 審判として完成（勝率gap+0.302, V_AUC0.808） | CRR(P2)でBCへ適用したがL1 60%でGate不成立 |
| **H5 v1〜v5 ターン境界PUCT探索** | 38.2%→43.75%→44.5%→**44.8%**(最新) | 複数バグ修正・KO判定ヒューリスティック導入も基準線58.2%未達。詳細PROGRESS.md |

## 学習・評価の基盤（現状の構成）
- **本命ライン = v3 Soft Distillation**（`src/ptcg_rl/soft_distill_v3/`, 旧BC/PPOと完全分離）:
  rule-base の全option scoreを soft 蒸留＋候補cross-attention＋**History GRU**（公開ログ最大96イベント）＋count head。
  生成`make gen-soft-expert` → BC`make bc-soft-bg` → 評価`make eval-soft` → PPO`make soft-ppo-bg`。
- **旧ライン（v2, 非推奨）**: PPO自己対戦＋PFSP（`training/ppo_ptcg.py`）＋BC温め（`training/bc_pointer.py`, DAgger`train_bc_dagger.py`）。4M step で ピーク0.42→最終0.23（不安定）。
- **評価**: `make eval`（旧`PointerActorCritic`用）/ `make eval-soft`（v3用）。いずれも公式ルールベース4種と100戦、日本語テーブル表示。
- **Hybrid PIMC-MCTS v1**（`src/ptcg_rl/mcts_expert/`）: 上位5デッキCSVから
  Bayesianに相手archetype/variantを推定し、Opening=Alakazam rule-base、
  Midgame=Soft PPO、Critical/Endgame=PIMC-PUCTへルーティングするオンライン探索を実装。
  v3 policy/Critic、カード保存付き決定化、枝刈りminimax、600秒bank対応deadline、
  PPO fallbackを使用。評価はゲーム単位の原子的state保存・条件検証付きresume・
  `phase × selected policy`集計に対応。
  `make eval-hybrid GAMES=100 OUT=results/alakazam_hybrid_mcts_long.json`。
- **RUDDER Phase 0**（`src/ptcg_rl/rudder/`）: 既存3,000ゲームで終端勝敗の
  オフライン寄与分析を検証。最終AUC 0.965・seed間寄与相関0.753。ただし
  State+ActionはState-onlyの中盤Brierを改善せず、PPO報酬への接続は保留。
  `make rudder-phase0 DECK=Alakazam`。
- **RUDDER Phase 1**: 実行行動・behavior log-prob/logits・公開イベントを保存する
  専用collectorと完全性検証を実装。BC/PPO 3方策×4相手×両サイドで
  8,000ゲーム/512,133意思決定の収集を完了。
  `make rudder-collect-bg DECK=Alakazam` / `make rudder-validate DECK=Alakazam`。
- **RUDDER Phase 2**: exact actionによるState-only/State+Action Return Predictor、
  SELF/OPP/CHANCEイベント、behavior層別split、action/label shuffle対照、
  propensity support診断、寄与保存を実装。全量でも中盤Brier改善-1.6%でFAIL。
- **RUDDER Phase 3**: raw held-out軌跡上で3 target方策のexact log-probを再計算し、
  on-policy実測値に対するtrajectory WIS / RUDDER-WPDISの誤差・ESS・順位を検証。
  Phase 2 gate未通過時は本実行を禁止する。
- **Phi v2 / PBRS PPO**: `value_phi_v2_all_pretrain_calibrated.pt` を採用候補として検証中。
  `Phi v2b` は `Phi v1` より `turn1-4 AUC` とBrierを改善し、校正後ECE=0.0121。
  v4(λ0.03, 500k)はlatest 72.0%で安定改善、v5(λ0.05, 5M)を実行中。
- **H4: オフライン・アドバンテージ重み付け改善（新主軸 D5, 2026-07-09）**
  （`src/ptcg_rl/soft_distill_v3/iql.py`, `scripts/train_iql_phi.py`, `configs/iql_phi_v1.yaml`）:
  診断=手元は準エキスパート・ログ＝オフラインRL設定。オンラインPPOはログを初期化+KL事前分布としてしか使わず
  rule-base相手に過適合し人間らしさが崩れる（v1: L1 70.3%/一致率52.8%）。→ 改善ステップを
  **IQL(Q,V) で学ぶ行動アドバンテージ A=Q−V による CRR/AWAC 重み付きBC** に置換。φの役割を
  「PBRS整形項V(s)」→「行動アドバンテージ推定器」へ格上げ。既存value_headをV warm-startに流用、
  Qは方策と同じ候補融合表現を共有。遷移は既存shardから再収集なしで復元。
  **上記オンラインPBRS-PPO(v4/v5)は「軽い仕上げ(P4)」へ格下げ**（強さの天井=v2 73.5%は比較基準として保持）。
  P1 gate=held-outで A>0 行動の勝率−A<0 の勝率≥+0.10 かつ V_AUC非退行。
- **外部コード分析**: `analysis/external_kernels/` に集約（PIMC+MCTSカーネル読解済）。

## 診断で判明した根本ボトルネックと打開
1. **特徴量(観測)の情報天井**（最重要・実証済）: v2 BCは top1一致率≈86%で頭打ち、DAggerを重ねても不変。rule-baseが使う永続ログ由来の履歴を観測が持たないため。→ **v3の History GRU で履歴を観測に載せ、19.8%→51.8%に突破**。
2. **旧PPOの報酬信号希薄＋拡散停滞**: 終端±1のみ＋自己対戦70%で方策損失≈0、entropy上昇・ターン60。→ v3 PPOは自己対戦0.4:ルールベース0.6・ent_coef低め・KLアンカー減衰で対策。
3. **RUDDERの勝敗予測は成立、行動帰属は不成立**: exact action 8,000ゲームでもState+ActionはState-onlyの中盤Brierを改善しなかった。勝敗予測AUCや寄与再現性が高くても、行動固有の増分情報とは言えないためPPOへ接続しない。

## 次の一手（2026-07-10時点、Claude側H5ライン）
0. **`state_value`（相手ターンノード評価式）のAUC検証**: 審判V用に作った
   `diagnose_judge_calibration.py`を流用し、`state_value`自体が勝敗とどれだけ相関するか
   をデータで測ってから改善方針を決める（勘のヒューリスティック追加は今回のKO判定で
   効果が読みにくいと判明したため、検証を先行させる）。
1. **探索(H5)がhuman-BC単体(58.2%)を超えられるかの決着**: 見直し後、同一設定でA/Bし
   Gate(+3pt=61.2%以上)に届くか確認。届かなければ地平線拡張・専用judge学習等を再検討。
2. **mega_lucarioは保留**: 3回の独立診断で異常値が出ているが、相性問題の可能性があり
   あえて個別調査せず据え置き中。
3. Hybrid PIMC-MCTS固定評価・H3a' v2一致率計測は、H5の決着がついてから再着手を判断。
4. RUDDERはPhase 2 action増分gate未達のためPPOへ接続しない（確定済み・変更なし）。

詳細な数値・診断の全経緯は [PROGRESS.md](PROGRESS.md) 現状サマリおよび [REQUIREMENTS.md](REQUIREMENTS.md) §8.6-8.7 を参照。

## 共有ルール・注意
- **表記ズレ注意**: 下記「開発環境」本文は旧来の `decks/ver01` を例示しているが、**実デッキ名は `Alakazam` / `Crustle_Ethan'sTyphlosion`**。`ver01` は読み替えること。
- 外部コードを新規分析したら `analysis/external_kernels/README.md` の一覧に追記する。

---

# コンペティション概要：PTCG AIバトルチャレンジシミュレーション

## 【コンペティション基本情報】
* **大会名**: 株式会社ポケモン - PTCG AIバトルチャレンジシミュレーション
* **目的**: ポケモンカードゲーム（TCG）をプレイし、勝利するためのAIトレーニングエージェントの構築。

## 【タスクと特有の課題】
* **不完全情報と確率的要素**: 相手の手札が未知であることや、カードのドロー、コイントスといった確率的な要素に対応する必要がある。
* **高度な戦略性**: 様々なデッキ構成が存在し、毎試合異なる展開になる。
* **求められるAIの能力**: ルールベースのプログラミングだけでは不十分であり、先見性、リアルタイムでの適応力、最適な意思決定能力が求められる。強化学習（RL）や模倣学習（IL）などの斬新な手法の探求が推奨される。

## 【開発環境と提供データ】
* **シミュレーター（SDK）**: Kaggleコンペ環境と同じロジックのトレーニング・テスト用ツールキットが提供される。ローカルでのデバッグや強化学習に利用可能。
* **エピソードリプレイ**: リーダーボードやCLI経由で他チームのリプレイファイルを取得可能。また、学習支援のために高評価のエピソードが毎日提供される。

## 【データセットの詳細および形式】
本コンテストでは、シミュレーターで使用されるポケモンカードゲーム環境向けのカードメタデータと参考資料が提供されます。**収録されているカードの種類は全1267種類**です。これらのファイルは、参加者がカードプールを理解し、シミュレーターで使用されるカードIDを対応するカードの詳細にマッピングするのに役立ちます。カードデータは英語版と日本語版の2種類が用意されており、カード名と説明文の言語以外は内容が同一です。

### 提供ファイル一覧
* **Card_ID_List_EN.pdf**: 競技環境で使用可能なすべてのカードを一覧にした参考資料（英語版）。各項目には、カードID、カード名、拡張セット、コレクション番号、およびカードの画像が含まれます。
* **Card_ID_List_JP.pdf**: カードリファレンスドキュメントの日本語版。構成は英語版と同一ですが、カード名と説明文は日本語で記載されています。
* **EN Card Data.csv**: 各カードのメタデータを英語で含む構造化データセット。
* **JP Card Data.csv**: カードメタデータデータセットの日本語版。

### CSVファイルの構造（スキーマ）
両方のCSVファイルは全く同じスキーマを共有しており、以下の構造化されたメタデータが含まれています。

* **カードID**: シミュレーターで使用される各カードの一意の識別子。
* **カード名**: カードの名前。
* **拡張セット**: このカードが属する拡張セット。
* **コレクション番号**: 拡張パック内におけるカードのコレクション番号。
* **ステージ（ポケモン）／タイプ（エネルギーとトレーナー）**: ポケモンの進化段階（基本、ステージ1、ステージ2）、またはエネルギーカードとトレーナーカードのカードタイプを示します。
* **ルール**: 該当する場合、カードに関連付けられた特別なルールテキスト。
* **カテゴリ**: カードのカテゴリ（例：ポケモン、トレーナー、エネルギー）。
* **前の段階**: このポケモンカードに必要な前の進化段階。
* **HP**: ポケモンのヒットポイント。
* **ポケモンのタイプ**: ポケモンの属性（例：草、炎、水など）。
* **弱点**: ポケモンのタイプ相性の弱点。
* **抵抗力（タイプ）**: ポケモンのタイプに対する抵抗力。
* **逃げる**: ポケモンを交代させる（ベンチに下げる）のに必要な逃げるコスト。
* **技名**: 攻撃または技の名前。
* **コスト**: 技（移動）を使用するために必要なエネルギーコスト。
* **ダメージ**: この技によって与えられるダメージ。
* **効果の説明**: 技（移動）の効果の説明、または追加ルールのテキスト。

## 【評価とランキングシステム】
* **検証プロセス**: 提出後、エージェント自身のコピーと対戦する検証エピソードが実行され、正常動作を確認する。
* **レーティングモデル**: 各エージェントのスキル評価はガウス分布 $N(\mu, \sigma^2)$ でモデル化される（$\mu$ は推定スキル、$\sigma$ は不確実性）。
* **初期値と更新**: 新規提出エージェントは $\mu_0=600$ で初期化。評価の近いエージェント同士でマッチングされ、勝敗に応じて $\mu$ と $\sigma$ が更新される（勝利で上昇、敗北で低下、引き分けで平均化）。ゲーム内のスコア差はレーティング更新には影響しない。
---

# 開発環境（強化学習プロジェクト）

PPO自己対戦 + 模倣学習(IL)温め を中核に、シミュレータSDK未取得でも動く骨組みを `src/ptcg_rl/` に実装。

## アプローチ要旨（なぜこれか）
- **PPO自己対戦**: 不完全情報・確率的なゲームでは、探索ベースのAlphaZero型より、確率方策を直接最適化するPPOが頑健。`policy.py` は**非合法手を-∞でマスク**したカテゴリ分布で、常に合法手のみへ確率を割り当てる。
- **IL温め**: 提供高評価リプレイを行動クローン(BC)で学習し、PPOの初期重みに使うことでゼロ探索を短縮（`training/il_pretrain.py`）。
- **自己対戦リーグ**: 過去スナップショット相手と戦わせ方策崩壊を防ぐ（`training/league.py`）。
- **rating整合**: ローカル評価は TrueSkill（μ₀=600）でμ/σ推定（`eval/rating.py`）。
- **SDK疎結合**: 実シミュレータは `envs/sdk_adapter.py` に結合点を閉じ込め、`dummy`→`ptcg` を1ファイル修正で差し替え可能。

## クローン手順（他の人が最初に読む）
このリポジトリは **コードと設定のみ** を追跡し、大容量物（学習データ・Meta Kaggle CSV・モデル `*.pt`）は
`.gitignore` で除外しています。clone直後はコードが動く状態ですが、学習データとモデル重みは別途取得が必要です。

**1. 前提ソフト**
- Git ／ **Python 3.13**（venvが3.13前提）／ `virtualenv`（この環境は `ensurepip` 非搭載のため。無ければ `python3 -m pip install --user virtualenv`）
- GPU は任意。**コードを動かす・テストするだけなら CPU で可**（学習は RTX A6000級を想定）

**2. clone とセットアップ**
```bash
git clone https://github.com/NakamuraRio/PTCG-AI-Battle.git
cd PTCG-AI-Battle
make setup     # virtualenv(3.13) + requirements + editable install (pip install -e .)
make test      # pytest（dummy環境でグリーンなら導入成功）
```

**3. リポジトリに含まれないもの（別途取得・再生成）**

| 無いもの | 入手・再生成方法 |
|---|---|
| コンペ提供データ（カードCSV・SDK） | `~/.kaggle/kaggle.json` を置き `bash scripts/download_data.sh`（詳細 `data/README.md`）|
| 人間リプレイ（学習データ） | `make episodes-download` → `make episodes-convert` |
| ロールアウトラベル（案1の葉学習データ） | `make rollout-labels`（GPU推奨・時間大）|
| モデル重み `*.pt`（BC / PPO / 葉評価器） | repo非同梱。学習し直す（`make bc` / `make soft-ppo` 等）か、Releases等で別配布分を取得 |

> **注意**: 学習済み `*.pt` が無いと「探索53.3%」等の結果はそのまま再現できません。
> コードを読む・自分で学習し直す用途なら重みは不要。既存結果をすぐ再現したい場合は配布された重みを `decks/<deck>/models/` に配置してください。

## セットアップ
```bash
make setup          # python3.13 venv + 依存 + editable install
make test           # pytest（dummy環境でグリーン）
make train          # PPO自己対戦スモーク（dummy）
make arena          # ベースライン対戦 + rating
```

## ディレクトリ（デッキ中心レイアウト）
共通の強化学習コードは `src/ptcg_rl/`（デッキ非依存のユーティリティ）にまとめ、
**デッキごとの成果物は `decks/<deck>/` に集約**する。デッキは `ver01`, `ver02`, … と作っていく。

| パス | 役割 |
|------|------|
| `decks/<deck>/deck.csv` | **このデッキのカードIDリスト**（唯一コミットされる入力。例: `decks/ver01/deck.csv`） |
| `decks/<deck>/logs/` | 学習・評価・生成の実行ログ（`train_*.log` / `eval_*.log` 等）を集約 |
| `decks/<deck>/runs/` | TensorBoardログ（学習進捗）※生成物・非追跡 |
| `decks/<deck>/models/` | チェックポイント（`policy_latest.pt` 等）※生成物・非追跡 |
| `decks/<deck>/replays/` | 試合リプレイ（公式SDK HTML / JSON）※生成物・非追跡 |
| `src/ptcg_rl/envs/` | Gymnasium環境（`dummy_env` / SDKアダプタ / `ptcg_env`）＝共通 |
| `src/ptcg_rl/agents/` | ポインタ型Actor-Critic・ランダム・推論エージェント＝共通 |
| `src/ptcg_rl/training/` | PPO自己対戦・リーグ・IL(BC)＝共通 |
| `src/ptcg_rl/eval/` | 監視・arena・TrueSkill rating・cabt公式リプレイ＝共通 |
| `src/ptcg_rl/mcts_expert/` | ターン境界探索（EOT-VS / ランキング葉）＝共通 |
| `src/ptcg_rl/soft_distill_v3/` | Soft蒸留BC・V_eot・ペア比較葉評価器＝共通 |
| `scripts/` | 学習/評価/リプレイ生成/ラベル生成のCLI＝共通 |
| `configs/` | 共通の学習設定YAML（今は全デッキ共通。将来デッキ別に分岐可） |
| `tests/` | pytest（探索・葉評価・エンコード等の回帰テスト） |
| `docs/` | 設計・検証の解説ドキュメント（例: `docs/MCTS探索ライン総括.md`） |
| `data/` | 学習データ・Meta Kaggle CSV・ロールアウトラベル ※大容量・非追跡（再取得/再生成可） |
| `submission/` | Kaggle提出用の軽量推論エージェント |

> 学習方法は当面すべてのデッキで共通（`configs/ppo_selfplay.yaml`）。デッキごとに
> 変えたくなったら `decks/<deck>/` に専用設定を置き `--config` で渡せばよい。

## 実SDK導入時の次ステップ
1. `bash scripts/download_data.sh` でデータ取得（`data/README.md`）。
2. `envs/sdk_adapter.py` の `load_sdk/encode_observation/legal_action_mask` を実SDKに接続。
3. `configs/*.yaml` の `env.name` を `ptcg` に切替。学習・評価コードは変更不要。

---

# 学習の実行と監視

## 新しいデッキを始める
```bash
mkdir -p decks/ver02
$EDITOR decks/ver02/deck.csv     # カードIDを1行1枚で60行（既存 decks/ver01/deck.csv を参考に）
```

## 学習を回す
```bash
# 依存導入（初回のみ）
make setup

# decks/ver01/deck.csv でPPO自己対戦を開始（成果物は decks/ver01/ に集約）
.venv/bin/python scripts/train_selfplay.py --deck ver01 --steps 2000000
# 主要オプション: --games-per-iter 32 --eval-every 5 --eval-games 60 --init <ckpt> --resume <ckpt>
# Makefile経由: make selfplay DECK=ver01 STEPS=2000000
```
学習成果物（`decks/<deck>/runs`・`models`・`replays`）は `.gitignore` 済み（`deck.csv` のみ追跡）。

## 監視（2層）
**定量（TensorBoard, port 6006）** — 一定間隔で自動記録。`decks` を指すと全デッキを並べて比較できる:
```bash
.venv/bin/tensorboard --logdir decks --port 6006   # http://localhost:6006
# Makefile経由: make tb        （run名は ver01/runs, ver02/runs … と表示）
```
TBのグループ(カード)は番号順に並ぶ。上から見れば良い:
- `1_成績`: **最初に見る**。勝率(vs ランダム)・TrueSkill μ・サイド取得数_平均・試合ターン数_平均・未使用カード数
- `2_カード使用回数`: カード別の1ゲーム平均使用数（公式英語名）。どのグッズ/サポート/ポケモンを使えているか
- `3_行動タイプ比率`: PLAY/ATTACH/ATTACK/EVOLVE/END… の比率＝どんな打ち回しか（行動名はSDK標準=英語）
- `4_学習PPO`: policy_loss/value_loss/entropy/approx_KL（学習の健全性。ML標準=英語）
- `5_その他`: 補助情報（普段は見なくてよい）

**定性（リプレイ）** — 学習中、評価間隔ごとに代表1ゲームの可視化JSONを
`decks/<deck>/replays/step_*.json` へ保存（直近 `replay_keep` 件にローテ＝氾濫防止）。
この `*.json` は SDK の `visualize_data()` 出力そのもので、**公式フォーマット**。
リプレイ描画は公式 cabt 環境に一本化した（自作HTMLビューアは廃止）。
```bash
# A) 公式SDK(cabt)でHTML描画（最新モデル vs ランダム）
.venv/bin/python scripts/cabt_replay.py --deck ver01 --opp random
#    Makefile経由: make replay DECK=ver01 OPP=random
#    公式レンダラ assets/cabt_renderer.js があれば official 描画のHTMLを生成。
#    未配置なら official 描画は不可で、公式フォーマットの .json を保存する。

# B) 保存済みJSONを公式ビューアで再生
#    Kaggleリーダーボードの Agents → Open Visualizer に *.json を読み込ませる。

# C) CLIでテキスト要約（ターン進行・カード使用・サイド・勝敗）
.venv/bin/python scripts/show_replay.py decks/ver01/replays/step_00050000.json
#    Makefile経由: make show DECK=ver01
```
> ローカルでHTML描画したい場合は、公式レンダラ `assets/cabt_renderer.js` を配置すれば
> `scripts/cabt_replay.py` が official 描画のHTMLを出力する。

## 監視の頻度を調整（ログ量の管理）
`configs/ppo_selfplay.yaml` の `monitor`:
- `eval_every`: 評価＆リプレイ保存を行う更新間隔（大きくすると出力が減る）
- `eval_games`: 評価対戦数（戦績の安定度）
- `replay_keep`: 保持するリプレイ件数（古いものは自動削除）
