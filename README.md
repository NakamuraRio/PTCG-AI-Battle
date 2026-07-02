# 🤝 AIエージェント共有ボード（Claude ⇄ Codex）

> このセクションは **Claude と Codex が共有する現況メモ**。作業前にここを読み、状況が変わったら更新する。
> 役割指示は `CLAUDE.md`（Claude）/ `AGENTS.md`（Codex）に分離（中身は同一）。**README が唯一の共有知識ベース**。
> 最終更新: 2026-07-02
> 詳細な経緯・数値・診断は **[PROGRESS.md](PROGRESS.md)** に時系列で集約。ここは要約のみ。

## 現在地（ステータス — Alakazam）
教師(rule-base本体)=平均**58%**(drag32/iono52/luca63/abom86) を当面の上限目標に、IL→PPOで教師超えを狙う。

| 段階 | 平均勝率(vs ルールベース4種, 100戦) | 状態 |
|------|------|------|
| BC v1（純BC） | ~16.8% | 旧 |
| BC v2（STOP+DAgger+MARWIL） | 19.8% | 旧シード `bc_init.pt`。特徴量の情報天井(top1≈86%)で頭打ち |
| **BC v3（Soft Rule-Score Distillation）** | **51.8%**(luca65/iono42/drag23/abom77) | ★教師の89%。`bc_soft_distill_v3.pt`。History GRUで天井突破 |
| v3 PPO（BC v3→自己対戦RL） | 学習中 | `soft_ppo_best.pt`。教師超えを狙う。TBタグは旧PPOと整合済 |

## 学習・評価の基盤（現状の構成）
- **本命ライン = v3 Soft Distillation**（`src/ptcg_rl/soft_distill_v3/`, 旧BC/PPOと完全分離）:
  rule-base の全option scoreを soft 蒸留＋候補cross-attention＋**History GRU**（公開ログ最大96イベント）＋count head。
  生成`make gen-soft-expert` → BC`make bc-soft-bg` → 評価`make eval-soft` → PPO`make soft-ppo-bg`。
- **旧ライン（v2, 非推奨）**: PPO自己対戦＋PFSP（`training/ppo_ptcg.py`）＋BC温め（`training/bc_pointer.py`, DAgger`train_bc_dagger.py`）。4M step で ピーク0.42→最終0.23（不安定）。
- **評価**: `make eval`（旧`PointerActorCritic`用）/ `make eval-soft`（v3用）。いずれも公式ルールベース4種と100戦、日本語テーブル表示。
- **外部コード分析**: `analysis/external_kernels/` に集約（PIMC+MCTSカーネル読解済）。

## 診断で判明した根本ボトルネックと打開
1. **特徴量(観測)の情報天井**（最重要・実証済）: v2 BCは top1一致率≈86%で頭打ち、DAggerを重ねても不変。rule-baseが使う永続ログ由来の履歴を観測が持たないため。→ **v3の History GRU で履歴を観測に載せ、19.8%→51.8%に突破**。
2. **旧PPOの報酬信号希薄＋拡散停滞**: 終端±1のみ＋自己対戦70%で方策損失≈0、entropy上昇・ターン60。→ v3 PPOは自己対戦0.4:ルールベース0.6・ent_coef低め・KLアンカー減衰で対策。

## 次の一手
1. **v3 PPO を回して教師超え(58%+)を狙う**（実行中）。TBの `1_成績/勝率(平均_vs_ルールベース4種)` で旧PPOと比較。
2. **dragapult 残差**（v3で23% vs 教師32%）の詰め: 相性特有情報の特徴量追加 / disagreement-weighted DAgger。
3. 教師へ届かなければ PIMC-MCTS Expert Iteration。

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
| `decks/<deck>/runs/` | TensorBoardログ（学習進捗）※生成物・非追跡 |
| `decks/<deck>/models/` | チェックポイント（`policy_latest.pt` 等）※生成物・非追跡 |
| `decks/<deck>/replays/` | 試合リプレイ（公式SDK HTML / JSON）※生成物・非追跡 |
| `src/ptcg_rl/envs/` | Gymnasium環境（`dummy_env` / SDKアダプタ / `ptcg_env`）＝共通 |
| `src/ptcg_rl/agents/` | ポインタ型Actor-Critic・ランダム・推論エージェント＝共通 |
| `src/ptcg_rl/training/` | PPO自己対戦・リーグ・IL(BC)＝共通 |
| `src/ptcg_rl/eval/` | 監視・arena・TrueSkill rating・cabt公式リプレイ＝共通 |
| `scripts/` | 学習/評価/リプレイ生成のCLI＝共通 |
| `configs/` | 共通の学習設定YAML（今は全デッキ共通。将来デッキ別に分岐可） |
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
