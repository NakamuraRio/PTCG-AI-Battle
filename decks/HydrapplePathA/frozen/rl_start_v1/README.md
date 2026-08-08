# RL開始点 v1（凍結・2026-08-08）

**LoRA / PPO のスタート地点をここに固定する。以後どのバージョンでもこのディレクトリを書き換えないこと。**
ここが動くと「RLが動かした分」と「土台が変わった分」が切り分け不能になり、
今まで積み上げた測定規約が全部崩れる。

git tag: `rl-start-pathA-v1`

## 中身（sha256）

| ファイル | sha256 | 意味 |
|---|---|---|
| `rule_agent_hydrapple_patha.py` | `b91cf619…` | 教師ルールベース（受領 v57 + 計測口3箇所） |
| `deck.csv` | `c7bed0d0…` | 60枚デッキ |
| `bc_residual_pathA.pt` | `e22f57cd…` | 残差蒸留の土台（方策=教師と厳密一致 / Critic=学習済み） |
| `v4_pathA-residual-base.meta.json` | — | 提出パッケージの来歴（v3は事故のため隔離） |

提出パッケージ本体: `submissions/v2_kamitsuorochi_orig/v5_pathA-residual-nn.tar.gz`
（identity_check **OFF** ＝ NN自身の判断で戦う版。複製が本番で効いているかを
実際に検証するため、教師で上書きする機構は入れていない。
sha256 `2473092097b10a7a374b1502f9b934abdb558147d04b45b5a2652018aaaf2f51`。
identity_check ON の保険版は `v4_pathA-residual-base.tar.gz`）

旧記述:

> **v3 は提出禁止**（2026-08-09 本番で189決定すべてが縮退値になった）。
> `BROKEN_v3/README.md` に事故内容。v4 は縮退の梯子を直したもので、重みは同一。
sha256 `9a3efc46d0215a49fbbfacd31909e5ff351507a18430ad2b6f381f3421d19e73` / 12.482 MiB
（head_commit `ad5c092` でビルド。validate PASS: 最悪の1手 238.9ms / RSS 824MiB）
（tar.gz は .gitignore 対象なので、失った場合は下記コマンドで**同一内容を再生成**できる）

## この開始点の性質（実測）

- **方策はルールベースと厳密一致**: 同一シード450ペア（900試合）で
  完全同一試合 **100.0%** / 勝率差 **+0.00%**（n01=0 n10=0）
- 教師の実力: @legacy9 1,800戦 **53.83%** [51.5, 56.1]
- Critic は複製NN `bc_soft_distill_pathA.pt` から移植済み（PPOをゼロから立てない）
- 提出 validate **PASS**: クラッシュ0 / 不正手0 / 最悪の1試合 0.70s（バンク600sの857倍余裕）/
  最悪の1手 249.6ms / ピークRSS 824MiB（本番8GB）
- **本番と同じ条件**（別プロセス・リポジトリのソースを sys.path から排除・agent dir は append・
  `exec(compile(...), {})`）で `scripts/verify_packaged_agent.py` を通している:
  - 通常: 623決定・教師との不一致 **0件**・縮退 **0件**
  - **torch故障注入**: 614決定・教師との不一致 **0件**（教師のみで完走）
  ＝ torchが死んでもルールベースと1手も違わない

## 戻し方

```bash
# 1) 土台の重みを戻す
cp decks/HydrapplePathA/frozen/rl_start_v1/bc_residual_pathA.pt \
   decks/HydrapplePathA/models/bc_residual_pathA.pt

# 2) 教師ルールベースを戻す（RL中に触っていなければ不要）
cp decks/HydrapplePathA/frozen/rl_start_v1/rule_agent_hydrapple_patha.py \
   decks/HydrapplePathA/rulebase/

# 3) 戻ったことを確認する（完全同一試合が100%なら成功）
PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/compare_behavior_paired.py \
    --deck HydrapplePathA \
    --arm  "res:decks/HydrapplePathA/models/bc_residual_pathA.pt@HydrapplePathA/rulebase" \
    --base rb:HydrapplePathA/rulebase \
    --opponents @legacy9 --pairs 25 --workers 9
```

## 再生成のしかた（重みを失った場合）

```bash
.venv/bin/python scripts/build_residual_base.py \
    --from decks/HydrapplePathA/models/bc_soft_distill_pathA.pt \
    --config configs/bc_soft_distill_pathA_residual.yaml \
    --out decks/HydrapplePathA/models/bc_residual_pathA.pt
```

ただし `bc_soft_distill_pathA.pt`（複製NN・教師データ6,000戦から20epoch）は
リポジトリに入れていないので、そこから作り直すには教師データ生成からやり直しになる。
**この凍結ディレクトリの .pt が唯一の実物**という位置づけ。

## 提出パッケージの再生成

```bash
.venv/bin/python scripts/build_submission.py --deck HydrapplePathA --agent residual \
    --model decks/HydrapplePathA/models/bc_residual_pathA.pt \
    --rulebase-dir decks/HydrapplePathA/rulebase \
    --version v4 --name pathA-residual-base \
    --out-dir submissions/v2_kamitsuorochi_orig --from-head
```

## 提出前に必ず通すゲート（2026-08-09 の事故以降の必須手順）

```bash
# 1) 本番と同じ import 条件で、同梱コードだけを走らせ教師と1手ずつ突き合わせる
.venv/bin/python scripts/verify_packaged_agent.py \
    --package submissions/v2_kamitsuorochi_orig/v4_pathA-residual-base.tar.gz \
    --deck HydrapplePathA --rulebase-dir rulebase --opponents @legacy9 --games 9
# 2) torch を殺しても教師の手を打てるか（縮退の梯子の検査）
.venv/bin/python scripts/verify_packaged_agent.py ... --break-torch
# 3) 時間・メモリ・不正手
.venv/bin/python scripts/validate_submission.py --package ... --games 4
```

`validate_submission.py` 単独では**不十分**。venvのeditable .pthで
`<repo>/src` が sys.path に居るため、同梱コードを実行せずにPASSしてしまう。

## RLを回すときの注意（この土台を壊さないため）

1. **このディレクトリと `submissions/v2_kamitsuorochi_orig/v3_*` は上書き禁止**。
   RLの出力は `decks/HydrapplePathA/models/soft_ppo_*.pt` など別名へ出す
2. `teacher_dropout` は 0 のまま（PPOは train モードで回るので非ゼロだと教師入力が消える）
3. 自己対戦では教師を席ごとに別インスタンスで読む（モジュール全域変数で状態を持つため）
4. RLがどれだけ動いたかは**完全同一試合率**で測る。100%＝まったく動いていない、
   0%に近い＝動きすぎ（KLアンカーを強める）
