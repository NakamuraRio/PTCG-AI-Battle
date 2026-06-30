# 学習操作リファレンス

学習の実行・再開・監視・分析に関するコマンドと指標の説明。

---

## クイックリファレンス

| やりたいこと | コマンド |
|---|---|
| 新規学習をバックグラウンドで開始 | `make selfplay-bg DECK=Alakazam STEPS=2000000` |
| 学習を追加で再開する | `make selfplay-resume-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000` |
| 学習セッションに再接続 | `make attach DECK=Alakazam RUN=pfsp_256` |
| セッションから抜ける（学習は継続） | `Ctrl-a → d` |
| ログをリアルタイムで見る | `tail -f decks/Alakazam/train.log` |
| 現時点の実力を評価する | `make eval-policy DECK=Alakazam` |
| ルールベース4種＋ミラーのリプレイを一括生成 | `make replay-all DECK=Alakazam` |
| 特定の相手とのリプレイを生成 | `make replay DECK=Alakazam OPP=ionos` |
| 最新リプレイをテキストで要約 | `make show DECK=Alakazam` |
| 特定 run のリプレイを確認 | `make show DECK=Alakazam RUN=pfsp_256` |
| TensorBoard をバックグラウンドで起動 | `make tb-bg` |
| TensorBoard に接続 | ブラウザで `http://localhost:6006` |
| 残りステップ数を確認 | `python3 -c "import torch; d=torch.load('decks/Alakazam/models/resume_latest.pt',map_location='cpu'); print(d['global_step'],'steps完了')"` |

---

## 現在の設定（configs/ppo_selfplay.yaml）

```yaml
policy:
  hidden_dim: 256      # ← 128から拡張（2026-06-23）
  card_emb: 64         # ← 32から拡張（2026-06-23）

ppo:
  games_per_iter: 64   # ← 32から拡張（1反復のデータ量を2倍）
  ent_coef: 0.003      # ← 0.01から削減（エントロピー過剰を抑制）
  lr: 3.0e-4

league:
  enabled: true        # PFSP有効
  self_play_ratio: 0.7 # 7割自己対戦・3割ルールベース
  alpha: 0.5           # 苦手相手への集中度（1.0は過集中）
  eps: 0.1
  opponents:
    rule_based: true
```

---

## 学習の開始・再開

### 新規学習（ゼロから）

アーキテクチャを変更した場合は必ずゼロから開始する。`RUN` は手法の識別名で、TensorBoard での比較に使う。

```bash
make selfplay-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000
```

### 追加学習（resume_latest.pt から続き）

`STEPS` は「追加で何ステップか」（絶対値ではなく増分）。

```bash
make selfplay-resume-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000
```

### 現在の step 数を確認

```bash
python3 -c "
import torch
d = torch.load('decks/Alakazam/models/resume_latest.pt', map_location='cpu')
print(f'完了 {d[\"global_step\"]:,} steps')
"
```

### 別デッキを学習する

```bash
mkdir -p decks/<デッキ名>
# decks/<デッキ名>/deck.csv を用意してから:
make selfplay-bg DECK=<デッキ名> STEPS=2000000
```

---

## バックグラウンド実行（screen）

`selfplay-bg` / `selfplay-resume-bg` は `screen` セッション内で動くため、SSH 切断後も学習が継続される。

```bash
# セッション一覧
screen -ls

# セッションに再接続（RUN を指定した場合はセッション名に RUN が含まれる）
make attach DECK=Alakazam RUN=pfsp_256
# または直接:
screen -r ptcg-Alakazam-pfsp_256

# セッションから抜ける（学習は止まらない）
Ctrl-a → d

# 学習をグレースフルに停止（現イテレーション完了後にチェックポイント保存して終了）
screen -S ptcg-Alakazam-pfsp_256 -X stuff $'\003'
```

---

## ログの確認

### テキストログ（リアルタイム）

```bash
tail -f decks/Alakazam/train.log
```

出力例：
```
[反復] step 6500000 更新1200 | ターン17.2 方策損失-0.0031 価値損失0.0472 エントロピー0.855 KL0.0105
[評価] step 6520000 | 平均勝率0.30 μ384 [mega:0.50 iono:0.20 drag:0.10 mega:0.40] | リプレイ=...
```

#### `[反復]` 行

| 項目 | 意味 | 健全な状態 |
|---|---|---|
| `step` | 累計決定数 | 単調増加 |
| `エントロピー` | 行動のばらつき | 学習が進むと低下（目標: 0.5〜0.7） |
| `価値損失` | 勝敗予測の誤差 | 学習初期は高く、徐々に低下 |
| `KL` | 更新前後の方策変化量 | 0.01〜0.05 が目安 |

#### `[評価]` 行

| 項目 | 意味 |
|---|---|
| `平均勝率` | ルールベース4種への平均勝率 |
| `μ` | TrueSkill スキル推定値（**本命指標**） |
| `mega / iono / drag` | 各ルールベースへの個別勝率（10試合サンプルのため高分散） |

---

## TrueSkill μ の読み方

**μ は評価を積み重ねるほど収束する**。初期は高くぶれやすく、100 回以上蓄積されると安定する。

| μ の目安 | 意味 |
|---|---|
| 600 | 初期値（未評価） |
| 500〜600 | ルールベースの一部と互角 |
| 400〜500 | ルールベースに平均 30〜40% 程度勝てる |
| 383〜390 | **現在の Alakazam pfsp_256**（平均 28〜30% 勝率） |
| 375 | 純粋自己対戦 2M steps の水準 |

**μ の単発スパイクはノイズ**（10 試合サンプルの分散）。複数評価にわたる持続的な上昇だけを信頼する。

---

## TensorBoard（グラフ）

```bash
make tb-bg    # バックグラウンドで起動
# → http://localhost:6006
```

`--logdir decks` で全デッキ・全 run を一括比較できる。`Filter runs` で `Alakazam/` を絞り込むと同デッキ内の run 比較ができる。

#### グループ構成

**`1_成績`** — 最優先で見る

| メトリクス | 説明 |
|---|---|
| `TrueSkill μ` | **本命指標**。右上がりの持続が成長の証拠 |
| `勝率(vs ランダム)` | 早期に飽和するので参考程度 |
| `サイド取得数_平均` | 高いほど優勢に戦えている |

**`3_行動タイプ比率`** — 打ち回しの健全性チェック

`END` が 50%+ なら有効行動を学べていないサイン。`ATTACK` が上昇していれば正常。

**`4_学習PPO`** — 異常検知

| メトリクス | 異常の目安 |
|---|---|
| `entropy` | 急激にゼロ → 探索崩壊 |
| `approx_KL` | 0.1 超え続き → lr が高すぎ |

**`5_その他/PFSP勝率EMA_*`** — PFSP の均衡確認

各ルールベースとの EMA 勝率。0.3〜0.6 に収束していれば均衡が取れている。

---

## run 名（RUN）によるバージョン管理

| RUN 省略時の自動名 | 条件 |
|---|---|
| `selfplay` | league.enabled: false |
| `pfsp` | league.enabled: true |
| `kl_reg` | bc_checkpoint 設定済み |

RUN を明示するとセッション名にも反映される（例: `ptcg-Alakazam-pfsp_256`）。TensorBoard ログとリプレイは run ごとに分離。チェックポイントは run 間で共有。

---

## チェックポイント

| ファイル | 内容 | 用途 |
|---|---|---|
| `decks/Alakazam/models/resume_latest.pt` | 重み + optimizer + step 数 | `--resume` で完全復元（再開はこれを使う） |
| `decks/Alakazam/models/policy_latest.pt` | 重みのみ | 評価・提出用 |
| `decks/Alakazam/models/policy_step_XXXXXXXX.pt` | 各評価時点のスナップショット | ロールバック・比較用 |

チェックポイントは `eval_every`（デフォルト: 5 更新）ごとに自動保存される。

**注意**: `hidden_dim` / `card_emb` を変更すると旧チェックポイントはロードできない。ゼロからやり直しになる。

---

## 対戦リプレイの生成・確認

### リプレイ一括生成（ルールベース4種 + ミラー）

```bash
make replay-all DECK=Alakazam
```

`decks/Alakazam/replays/` に各対戦相手との HTML が生成される。ブラウザで開くと公式 cabt ビジュアライザで再生できる。

### 特定の相手とのリプレイ

```bash
make replay DECK=Alakazam OPP=mega_lucario     # 最も勝率の高い相手
make replay DECK=Alakazam OPP=ionos            # 最も苦手な相手
make replay DECK=Alakazam OPP=dragapult
make replay DECK=Alakazam OPP=mega_abomasnow
make replay DECK=Alakazam OPP=self             # ミラー（自己対戦）
```

### テキスト要約（ブラウザ不要）

```bash
make show DECK=Alakazam              # 全 run から直近のリプレイ
make show DECK=Alakazam RUN=pfsp_256 # 特定 run のリプレイ
```

### Kaggle 公式ビューアで再生

`decks/Alakazam/replays/step_*.json` は公式フォーマットなので、Kaggle リーダーボードの **Agents → Open Visualizer** にそのままアップロードして再生できる。

---

## ポリシー評価

```bash
# ルールベース4種に対する勝率を計測
make eval-policy DECK=Alakazam

# 試合数を増やして精度を上げる
make eval-policy DECK=Alakazam GAMES=80

# 特定のチェックポイントを指定
make eval-policy DECK=Alakazam CHECKPOINT=decks/Alakazam/models/policy_step_06500000.pt
```

**注意**: `hidden_dim` / `card_emb` が学習時と違う場合はエラーになる（旧チェックポイントを新アーキテクチャの eval で評価しようとする場合など）。その場合は `--hidden-dim 128 --card-emb 32` のように明示する。

---

## 学習フロー（ロードマップ）

### フェーズ 0: セットアップ確認

```bash
ls decks/Alakazam/deck.csv           # デッキ CSV
ls opponents/mega_lucario/main.py    # ルールベースエージェント（PFSP必須）
```

### フェーズ 1: ゼロから PFSP 学習（現在の推奨設定）

`configs/ppo_selfplay.yaml` が最新設定（hidden=256, card_emb=64, league.enabled=true）になっていることを確認してから：

```bash
make selfplay-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000
```

### フェーズ 2: 追加学習

```bash
make selfplay-resume-bg DECK=Alakazam RUN=pfsp_256 STEPS=2000000
```

### μ の目標値と次のアクション

| 現在の μ | 状態 | 次のアクション |
|---|---|---|
| 〜390 | iono / drag に勝てない | 追加学習（2M steps） or alpha/self_play_ratio 調整 |
| 400〜500 | 一部ルールベースに互角 | 提出 + さらに継続 |
| 500〜600 | 全ルールベースと互角 | 提出。新デッキ検討 |

---

## PFSP のパラメータ調整ガイド

| 症状 | 原因 | 対処 |
|---|---|---|
| μ が全く動かない（エントロピー 0.9+） | iono/drag に負け続け勾配がゼロ | `self_play_ratio: 0.7`・`alpha: 0.5` に緩和 |
| mega系には勝てるが iono/drag に勝てない | PFSP の重みが適切でも学習困難 | 追加学習。`alpha` を 0.7 に戻して集中 |
| μ が一時スパイク後に下落 | TrueSkill の収束（正常） | 実際の勝率トレンドを見る（μではなく平均勝率） |
| エントロピーが 0.5 以下に急落 | 探索崩壊 | `ent_coef` を 0.005〜0.01 に増加 |

---

## よくあるエラーと対処

### `KeyError: 2`（学習中断）

```
wins[winner] += 1
KeyError: 2
```

ゲームがタイムアウトや想定外の状態で終了し、`g.winner()` が `{-1, 0, 1}` 以外を返した。**修正済み（2026-06-23）**。古いコードの場合は `src/ptcg_rl/training/ppo_ptcg.py` を最新版に更新する。

### `eval-policy` の結果が 3% 程度（ランダム同等）

`hidden_dim` が学習時と違うまま評価している。`configs/ppo_selfplay.yaml` の値を確認し、正しいアーキテクチャで評価されているかを起動ログで確認する：

```
アーキテクチャ  : hidden=256, card_emb=64  (from configs/ppo_selfplay.yaml)
```

この行が `hidden=128` になっていたら、config が古いまま。

### `tail -f` でログが流れない

2つの原因がある：

1. **学習が完了している**: ログ末尾に `学習完了。保存先 ->` があれば正常終了。`make selfplay-resume-bg` で再開する。
2. **Python のバッファリング**: Makefile に `-u` フラグがついているか確認（`python -u scripts/...`）。

---

## 学習履歴（Alakazam）

| run 名 | steps | hidden | μ（収束値） | mega 勝率 | iono 勝率 | drag 勝率 | 備考 |
|---|---|---|---|---|---|---|---|
| selfplay | 2M | 128 | 375 | 30〜40% | 0〜10% | 0〜20% | 純粋自己対戦。局所最適に収束 |
| pfsp | +4M | 128 | 378 | ~49% | ~13% | ~16% | PFSP 有効化。mega 系を攻略 |
| pfsp_256 | +6M | 256 | 383〜396 | ~41% | ~12% | ~16% | アーキテクチャ拡張。改善傾向あり |

**教訓**:
- `alpha=1.0` は iono/drag への過集中を招き学習が停滞する → `alpha=0.5` が安定
- `self_play_ratio=0.5` → `0.7` 変更で序盤の正の学習信号を確保
- `ent_coef=0.01` は 3M steps 後も entropy=0.9 を維持してしまう → `0.003` が適切
- `hidden=128` は 1267 種カードゲームには容量不足。`256` 以上を推奨
