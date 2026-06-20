# 学習操作リファレンス

学習の実行・再開・監視に関するコマンドと指標の説明。

---

## クイックリファレンス

| やりたいこと | コマンド |
|---|---|
| バックグラウンドで新規学習を開始 | `make selfplay-bg DECK=ver01` |
| バックグラウンドで学習を再開 | `make selfplay-resume-bg DECK=ver01 STEPS=<残りステップ>` |
| 学習セッションに再接続 | `make attach DECK=ver01` |
| セッションから抜ける（学習は継続） | `Ctrl-a → d` |
| テキストログをリアルタイムで見る | `tail -f decks/ver01/train.log` |
| TensorBoard をバックグラウンドで起動 | `make tb-bg` |
| TensorBoard に接続 | ブラウザで `http://localhost:6006` |
| 残りステップ数を確認 | `python3 -c "import torch; d=torch.load('decks/ver01/models/resume_latest.pt',map_location='cpu'); print(2000000-d['global_step'],'steps remaining')"` |
| 最新リプレイをテキストで要約 | `make show DECK=ver01` |
| 最新リプレイの HTML を生成 | `make replay DECK=ver01` |

---

## 学習の開始・再開

### 新規学習

```bash
make selfplay-bg DECK=ver01
# STEPS を省略すると 2,000,000 ステップが目標になる
make selfplay-bg DECK=ver01 STEPS=2000000
```

### 再開（中断からの続き）

`resume_latest.pt` に重み・optimizer・step 数が保存されているので、そこから完全復元して続行できる。
`STEPS` は「追加で何ステップ学習するか」（絶対値ではなく追加分）。

```bash
# 残りステップ数を計算してから渡す
python3 -c "
import torch
d = torch.load('decks/ver01/models/resume_latest.pt', map_location='cpu')
print(f'現在 {d[\"global_step\"]} step / 残り {2_000_000 - d[\"global_step\"]} steps')
"

make selfplay-resume-bg DECK=ver01 STEPS=<上記の残りステップ数>
```

### 別デッキを学習する

```bash
mkdir -p decks/ver02
# decks/ver02/deck.csv を用意してから:
make selfplay-bg DECK=ver02
```

---

## バックグラウンド実行（screen）

`selfplay-bg` / `selfplay-resume-bg` はどちらも `screen` セッション内で起動するため、
SSH を切断しても学習は継続される。

### 基本操作

```bash
# セッション一覧を確認
screen -ls

# セッションに再接続
screen -r ptcg-ver01
# または
make attach DECK=ver01

# セッションから抜ける（学習は止まらない）
Ctrl-a → d

# セッションごと停止する（Ctrl-C 相当。イテレーション完了後にチェックポイントを保存してから終了する）
screen -S ptcg-ver01 -X stuff $'\003'
```

### グレースフル停止について

`Ctrl-C` または `SIGTERM` を受け取ると、**現在のイテレーションが終わった後**に
`resume_latest.pt` を保存してから終了する（データ損失なし）。
強制終了（`SIGKILL`）は最後の評価保存タイミング分のステップを失うので使わないこと。

---

## ログの確認

### A) テキストログ（リアルタイム）

```bash
tail -f decks/ver01/train.log
```

出力例：
```
[反復] step 528658 更新255 | ターン29.4 方策損失-0.0001 価値損失0.0656 エントロピー0.991 KL0.0136
[評価] step 530000 | 勝率0.82 μ631 サイド取得4.21 平均ターン31.2 | リプレイ=decks/ver01/replays/step_00530000.json
```

#### `[反復]` 行（毎イテレーション）

| 項目 | 意味 | 健全な状態 |
|---|---|---|
| `step` | 累計決定数（環境ステップ） | 単調増加 |
| `更新` | PPO 更新の回数 | 単調増加 |
| `ターン` | 収集試合の平均ターン数 | 20〜60 程度 |
| `方策損失` | policy_loss（方策の改善量） | 0 付近で安定 |
| `価値損失` | value_loss（勝敗予測 V(s) の誤差） | 学習初期は高く、徐々に低下 |
| `エントロピー` | 行動のばらつき（探索の広さ） | 学習が進むと低下（1.5→0.5 程度） |
| `KL` | approx_KL（更新前後の方策変化量） | 0.01〜0.05 が目安。大きすぎると学習が不安定 |

#### `[評価]` 行（`eval_every` 回更新ごと）

| 項目 | 意味 | 目安 |
|---|---|---|
| `勝率` | vs ランダム エージェントの勝率 | 序盤で急上昇し、早々に 90%+ に張り付く（飽和して当然） |
| `μ` | TrueSkill スキル推定値（初期 600） | **本命の強さ指標**。上昇し続けていれば学習が進んでいる |
| `サイド取得` | 1試合で取れたサイドの平均枚数（6枚で勝ち） | 高いほど優勢に戦えている |
| `平均ターン` | 評価試合の平均ターン数 | 長すぎる（>80）と END 連発の可能性 |

---

### B) TensorBoard（グラフ）

```bash
make tb-bg    # 初回のみ（バックグラウンドで起動）
# → ブラウザで http://localhost:6006
```

#### グループ構成（上から優先度順）

**`1_成績`** — 最初に見る

| メトリクス | 説明 |
|---|---|
| `勝率(vs ランダム)` | vs ランダム勝率。早期に飽和するので参考程度 |
| `TrueSkill μ` | **本命指標**。右上がりが継続していれば良好 |
| `サイド取得数_平均` | 1試合の平均サイド取得数 |
| `試合ターン数_平均` | 評価試合の平均ターン数 |
| `未使用カード数` | デッキ内で1度も使われなかったカード数。多いと打ち回しが偏っている |

**`2_カード使用回数`** — デッキを回せているか

デッキ内の各カードの「1ゲーム平均使用数」。グッズ・サポート・ポケモンが満遍なく使われているかを確認する。0 のままのカードはデッキに入れていても機能していない。

**`3_行動タイプ比率`** — 打ち回しの健全性チェック

| 行動タイプ | 説明 |
|---|---|
| `PLAY` | ポケモン・グッズ・サポートなどをプレイ |
| `ATTACH` | エネルギーを付ける |
| `EVOLVE` | 進化する |
| `ATTACK` | 技を使う |
| `END` | ターン終了 |

`END` が異常に多い場合（>50%）は有効な行動を学べていないサイン。`ATTACK` 比率が上昇しているかを確認する。

**`4_学習PPO`** — 学習の健全性（異常検知用）

| メトリクス | 異常の目安 |
|---|---|
| `policy_loss` | 大きく発散していないか |
| `value_loss` | 全く下がらない場合は特徴量に問題がある可能性 |
| `entropy` | 急激にゼロに落ちた場合は方策が収束しすぎ（探索崩壊） |
| `approx_KL` | 0.1 を常に超えるようなら lr が高すぎる |

**`5_その他`** — 補助情報（普段は見なくてよい）

---

## チェックポイント

| ファイル | 内容 | 用途 |
|---|---|---|
| `decks/ver01/models/resume_latest.pt` | 重み + optimizer + step 数 | `--resume` で完全復元（**再開はこれを使う**） |
| `decks/ver01/models/policy_latest.pt` | 重みのみ | 推論・提出用 |
| `decks/ver01/models/policy_step_XXXXXXXX.pt` | 各評価時点のスナップショット | ロールバック・比較用 |

チェックポイントは `eval_every`（デフォルト: 5 更新）ごとに自動保存される。

---

## 対戦試合の確認（リプレイ）

学習中、評価間隔（`eval_every`）ごとに直近1試合の結果が `decks/ver01/replays/step_XXXXXXXX.json` へ自動保存される。

### A) テキスト要約（CLIで手軽に確認）

```bash
# 直近リプレイを要約表示
make show DECK=ver01

# 特定の JSON を指定する場合
make show DECK=ver01 FILE=decks/ver01/replays/step_00530000.json
```

ターン進行・使用したカード・サイド取得数・勝敗がテキストで出力される。ブラウザ不要で手軽に確認できる。

### B) HTML リプレイ（公式ビジュアライザ）

```bash
# 最新モデル vs ランダム の1試合を HTML で生成
make replay DECK=ver01

# 相手を自分自身（ミラー自己対戦）にする場合
make replay DECK=ver01 OPP=self
```

生成された HTML は `decks/ver01/replays/` に保存される。ブラウザで開くと公式の cabt ビジュアライザで試合の流れをコマ送りで再生できる。

```bash
# 最新の HTML ファイルを確認
ls -lt decks/ver01/replays/*.html | head -3
```

### C) 保存済み JSON を Kaggle 公式ビューアで再生

`decks/ver01/replays/step_*.json` は公式フォーマットそのままなので、
Kaggle リーダーボードの **Agents → Open Visualizer** に JSON をアップロードしても再生できる。

### リプレイの保持件数

デフォルトでは直近 8 件のみ保持（古いものは自動削除）。変えたい場合は `configs/ppo_selfplay.yaml` の `monitor.replay_keep` を編集する。

```yaml
monitor:
  replay_keep: 8   # ← この数値を変更
```

---

## TensorBoard の複数デッキ比較

`--logdir decks` と指定しているため、`decks/ver01/runs`・`decks/ver02/runs`・… を並べて表示できる。

```bash
make tb-bg    # 全デッキを一括比較
```

TensorBoard 左パネルの run 名が `ver01/runs`・`ver02/runs`… と表示される。
同じメトリクスで複数の run を重ねてμの伸びを比較するには、左上の「Show data download links」または「Filter runs」を使う。
