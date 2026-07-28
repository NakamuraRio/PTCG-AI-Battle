# 相手プール多デッキ BC 要件（H9）

> **目的**: Kaggle 上位帯で実際に使われているアーキタイプを人間リプレイから模倣学習し、RL の**対戦相手プール**を実メタに一致させる。
> **確定日**: 2026-07-27
> **前提ドキュメント**: [新デッキ模倣学習プレイブック](新デッキ模倣学習プレイブック.md)（1デッキ分の手順書。本要件はその適用計画）

---

## 0. なぜやるか（問題の定量）

提出後に「多様なデッキへ対応できていない」体感があった。原因を実データで確定させた。

現行の相手プール（`opponents/` のルールベース4種）を、上位帯のアーキタイプ分布に照合した結果:

| 相手 | アーキタイプ | 上位帯の遭遇シェア |
|---|---|---|
| `mega_lucario` | メガルカリオ | 1.4% |
| `dragapult` | ドラパルト | 1.9% |
| `ionos` | ナンジャモのハラバリー | 0.1%（top100 に 0 提出） |
| `mega_abomasnow` | メガユキノオー | **top300 に 0 件** |

→ **学習中に見ている相手は上位メタの 3.4% にすぎない**。シェア上位のマリィのオーロンゲ(20.6%)・ロケット団のミュウツー(11.3%)・メガガルーラ(9.0%)・メガスターミー(6.7%) を一度も見ずに RL を回していた。汎化不足ではなく**相手分布のミスマッチ**である。

---

## 1. 調査: 上位帯アーキタイプ国勢調査

### 1.1 方法（新ツール）

```bash
# 提出単位でデッキを確定し、アーキタイプ別に集計（top300 は 100% 同定済み）
.venv/bin/python scripts/deck_archetype_census.py --mu-min 1150 --min-episodes 20

# ラベル付け・集計のやり直しだけならキャッシュ再利用（エピソード再パース無し）
.venv/bin/python scripts/deck_archetype_census.py \
    --from-cache data/episodes/pokemon-tcg-ai-battle/archetype_census.json --mu-min 1131
```

プレイブック §3 の「シグネチャカード名で probe」方式を置き換えた。理由:

1. **キーワード方式はデッキ名が乗っ取られる**。1枚差しの `キチキギスex` を主軸と誤認し、フーディン(Alakazam)デッキ 40提出が別アーキとして分離していた。
2. アーキタイプは **進化の終端＋採用枚数×HP** で機械的に決まる（`archetype_of()`）。
   - 規則1: デッキ内に進化先があるカード（ノコッチ/ケーシィ等）は候補外
   - 規則2: 2枚未満の採用は tech 枠として候補外
   - 規則3: スコア = 採用枚数 × HP（同点は進化段階→ex→枚数）
3. 主軸2体を五十音順に正規化した `pair` ラベルを併記。**同じ主軸でも別デッキ**（例: メガスターミーの「メガユキメノコ併用型」と「エースバーン+クラッシュハンマー型」は 38枚違う）を分離でき、BC の構築純度を担保できる。

同定の完全性: 未同定の上位提出に 2試合ずつ probe DL を追加（`probe_unidentified_top300.json` / `_top500.json`）し、**top100=100% / top200=100% / top300=100%（299/300）** まで詰めた。top500 は 84%。

### 1.2 結果（μ≥1150 ≈ top200 の提出が消化した試合数ベース）

| アーキタイプ | T50 | T100 | T300 | 遭遇シェア | 教師試合 | 総決定数 | 構築数 | 決定/試合 |
|---|---|---|---|---|---|---|---|---|
| フーディン（＝自前 Alakazam） | 9 | 24 | 91 | 26.1% | 9,499 | 716k | 32 | 75 |
| マリィのオーロンゲ | 6 | 8 | 13 | 20.6% | 7,484 | 739k | 5 | 99 |
| ロケット団のミュウツー | 6 | 10 | 27 | 11.3% | 4,122 | 313k | 12 | 76 |
| メガガルーラ | 1 | 3 | 14 | 9.0% | 3,263 | 160k | 5 | 49 |
| メガスターミー | 5 | 11 | 18 | 6.7% | 2,443 | 102k | 7 | 42 |
| ノココッチ（非ex） | 3 | 5 | 30 | 4.9% | 1,764 | 135k | 2 | 77 |
| ブリジュラス | 4 | 10 | 30 | 4.5% | 1,645 | 88k | 7 | 54 |
| バチンキー | 0 | 3 | 5 | 3.6% | 1,307 | 97k | 5 | 75 |
| ホップのオーロット | 3 | 7 | 19 | 3.0% | 1,097 | 66k | 6 | 61 |
| シロナのガブリアス | 1 | 1 | 4 | 2.2% | 792 | 54k | 1 | 68 |
| ドラパルト（＝自前） | 4 | 5 | 8 | 1.9% | 686 | 67k | 1 | 99 |
| イイネイヌ | 3 | 4 | 6 | 1.7% | 610 | 50k | 2 | 87 |
| メガルカリオ | 2 | 5 | 15 | 1.4% | 525 | 36k | 5 | 66 |

T50/T100/T300 = その順位帯に入っている提出数（μ順・20試合以上）。**上位100の内訳はこの表で 100/100 が説明できている**。

生データ: `data/episodes/pokemon-tcg-ai-battle/archetype_census.json`

---

## 2. 決定事項

| ID | 決定 | 根拠 |
|---|---|---|
| **D1** | 相手プール用に **5デッキ**を BC 化する（シェア×機構の折衷）。自前フーディン(26%)を含めて上位帯の **76%** をカバー | シェアだけ追うと機構が偏る。5種で盤面操作/妨害連打/高速アグロ/非exビート/耐久壁を網羅 |
| **D2** | 教師の μ 下限は**デッキ毎に可変**。「構築純度を保ったまま 20万決定に届く最高の μ」を選ぶ | Alakazam 実績 249k決定→一致率 66.5%。20万を品質の基準線とする。一律 μ にすると薄いアーキが学習不能になる |
| **D3** | 合格ゲートは **①val 人間一致率 ≥60% ②ミラー戦が正常完走（デッキが機能する）** の2段。勝率ゲート（L1 55%）は課さない | 用途が相手プールなので「強さ」より「その構築らしい打ち筋の再現」が価値。L1 の 4サンプルデッキは実メタの 3.4% しかなく、その勝率で判定する意味が薄い |
| **D4** | 自分の主戦デッキは **Alakazam 継続**。今回の5種は相手プール専用で提出物には入れない | フーディンは T100=24提出・シェア26% で上位帯の本命。既に BC 58.2% と RL 資産がある |
| **D5** | 5枠目は**メガスターミーではなくブリジュラス**を採用 | メガスターミーは構築純度を担保すると 9.8万決定しか残らない（1試合42決定の短期決着型）。ブリジュラスは 26チーム・19.5万決定で目標を満たし、耐久壁機構は現行プールに存在しない |

---

## 3. 5デッキの仕様（確定値）

生成: `.venv/bin/python scripts/prepare_pool_decks.py` （定義は同スクリプトの `SPECS` に固定）

| DECK | slug | pair（構築純度キー） | μ下限 | 提出 | チーム | 試合 | 決定数 | DL |
|---|---|---|---|---|---|---|---|---|
| **MarniesGrimmsnarl** | `marnies_grimmsnarl` | マシマシラ+マリィのオーロンゲ | 1184 (top100) | 7 | 5 | 2,775 | **274k** | 12GB |
| **RocketsMewtwo** | `rockets_mewtwo` | ロケット団のミュウツー+ロケット団のワナイダー | 1150 (top200) | 18 | 2 | 4,122 | **313k** | 18GB |
| **MegaKangaskhan** | `mega_kangaskhan` | イワパレス+メガガルーラ | 1131 (top300) | 9 | 6 | 5,581 | **275k** | 25GB |
| **Dudunsparce** | `dudunsparce` | ノココッチ+ホップのカビゴン | 1131 (top300) | 28 | 19 | 2,407 | **184k** | 11GB |
| **Archaludon** | `archaludon` | エースバーン+ブリジュラス | 1104 (top500) | 35 | 26 | 3,633 | **195k** | 16GB |

**合計 18,518試合 / 124万決定 / 81GB**（空きディスク 1.8TB）。

### 各デッキの中身と機構

| DECK | 主軸 | 機構（相手として何を学ばせるか） | シグネチャ(変換の二重チェック) |
|---|---|---|---|
| MarniesGrimmsnarl | 4xマシマシラ, 3xマリィのオーロンゲex(340HP), 2xユキメノコ | 悪・99決定/試合の**長期盤面操作**。ダメカン移動でこちらの打点計算を崩す。スパイクタウンジム4 | マリィのベロバー |
| RocketsMewtwo | 4xロケット団のワナイダー, 2xミュウツーex, ロケット団サポート14枚 | **妨害連打**。サポート密度が異常に高く、手札破壊・入れ替え強制が続く | ロケット団のタマンチュラ |
| MegaKangaskhan | 4xメガガルーラex(300HP・たね), 4xイワパレス | 49決定/試合の**高速アグロ**。進化を待たずに殴り始める。ミスト/スパイク/グロウの3種特殊エネ | イシズマイ |
| Dudunsparce | 3xノココッチ, 2xホップのカビゴン, 2xホップのオーロット | **非ex 1進化ビート**。倒してもサイド1枚＝交換レートが他と別次元。ホップのこだわりハチマキ4 | ホップのカビゴン |
| Archaludon | 4xブリジュラスex(300HP), 4xエースバーン | **耐久壁**。フルメタルラボで硬直させて殴り返す | ジュラルドン |

deck.csv は「採用教師の中で試合数最大の構築」を採用（最高μ提出の構築ではない — 最上位1提出だけが特殊構築を使っている場合に教師の大半と食い違うため）。

---

## 4. 実行手順

### Step1-2: 国勢調査 → 教師リスト＋deck.csv（完了済み）

```bash
.venv/bin/python scripts/deck_archetype_census.py --mu-min 1150 --min-episodes 20
.venv/bin/python scripts/prepare_pool_decks.py
# 出力: top100_<slug>.json ×5, decks/<DECK>/deck.csv ×5, pool_deck_specs.json
```

### Step3: 収集（screen 2並列・約3時間）

```bash
# グループA: marnies_grimmsnarl → rockets_mewtwo → dudunsparce
# グループB: mega_kangaskhan → archaludon
.venv/bin/python scripts/collect_episodes.py download \
    --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_<slug>.json \
    --per-submission 2000 --sleep 1.0
```

`--per-submission 2000`（最大提出が 1,704試合のため 500 では切れる）。resume 対応なので中断しても再実行で続く。

### Step4.5: 変換対象の切り出し（新規・必須）

```bash
.venv/bin/python scripts/make_episode_subset.py \
    --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_<slug>.json \
    --out data/episodes/pokemon-tcg-ai-battle/subsets/<slug>
```

`convert_episodes.py` は `--episodes-dir` 内の**全 JSON を開いて**フィルタする。raw/ が
26,000件（約110GB）に育った状態でデッキ5本を変換すると 500GB超の無駄読みになるため、
承認提出のエピソードだけ symlink した専用ディレクトリを渡す。

### Step5: 変換

```bash
.venv/bin/python scripts/convert_episodes.py \
    --episodes-dir data/episodes/pokemon-tcg-ai-battle/subsets/<slug> \
    --submissions-file data/episodes/pokemon-tcg-ai-battle/top100_<slug>.json \
    --deck-card "<シグネチャ>" \
    --out-dir data/human_replay/<slug>
```

`--winners-only` は使わない（負け試合も状態カバレッジとして残し、重み付けは MARWIL に任せる）。
変換後のサンプルは `deck_fp` フィールドを持つので、構築純度の事後検証・構築単位の再フィルタが可能。

> **注意**: `data/human_replay/megakangaskhan/`（2026-07-13・Windows 側で作成、92,501サンプル、shard_0001 上書き事故の復旧待ち）とは**別ディレクトリ** `mega_kangaskhan` を使う。既存物には触らない。

### Step6: BC 学習

```bash
screen -dmS ptcg-humanbc-<slug> bash -c "cd $(pwd) && CUDA_VISIBLE_DEVICES=<0|1> \
  .venv/bin/python -u scripts/train_human_bc.py --deck <DECK> \
    --expert-glob 'data/human_replay/<slug>/shard_*.pt' \
    --out decks/<DECK>/models/human_bc_v1.pt --run-name human_bc_v1 --epochs 35 \
    > decks/<DECK>/logs/train_human_bc.log 2>&1"
```

ハイパラは `configs/human_bc_v1.yaml` のまま変更しない（marwil_beta=0.5 / select_metric=strict_acc / lr 3e-4 / batch 512）。GPU は PPO ジョブと同居するため**同時2本まで**。

### Step7: ゲート判定（D3）

```bash
.venv/bin/python scripts/eval_pool_gate.py --deck <DECK> \
    --checkpoint decks/<DECK>/models/human_bc_v1.pt --games 100
# → results/pool_gate_<slug>.json に verdict: PASS/FAIL
```

| ゲート | 基準 | 実装 |
|---|---|---|
| ① 一致率 | checkpoint の `best_val`（val strict_acc）≥ **0.60** | payload から直読み |
| ② 自己整合 | ミラー戦100戦で **例外0・打ち切り0・引き分け率≤10%・1側あたり決定数が教師実測の 0.6〜1.6倍** | 同 checkpoint 同士で対戦 |

②の決定数比が効く理由: 機能していない BC は「手が進まず長期化」または「即死で異常に短い」のどちらかに振れる。
1epoch の未学習モデルで実測すると 356決定/側（教師76.6の**4.66倍**）で明確に FAIL した — 判別力が確認済み。

### Step8: 相手プールへの統合（実装済み）

- `src/ptcg_rl/eval/bc_opponents.py`: `load_opponent_pool(config)` がルールベースと BC checkpoint の混成プールを返す。契約は `rule_based_opponents` と同一（`(deck, policy)` / `policy.reset()`）。未学習の checkpoint は警告してスキップするので、5デッキ揃う前でも使える。
- `configs/opponent_pool.yaml`: プール宣言（ルールベース4種＋BC5種）。
- `scripts/train_soft_ppo.py`: `--opponent-pool configs/opponent_pool.yaml`（または PPO config の `opponent_pool:` キー）で注入。相手推論は CPU 固定で学習 GPU を食わない。

```bash
.venv/bin/python scripts/train_soft_ppo.py --deck Alakazam \
    --config configs/ppo_pool_pilot.yaml --opponent-pool configs/opponent_pool.yaml
```

### 一気通貫の実行（オーケストレータ）

```bash
screen -dmS ptcg-poolbc bash -c "scripts/run_pool_bc_pipeline.sh > logs/pool_bc_pipeline.log 2>&1"
```

DL完了を検出したデッキから順に subset→変換→学習→ゲートを流す。ワーカー2本（GPU0/GPU1）で
`.cache/pool_bc_state/<DECK>.claimed` を mkdir で原子的に取り合うので、二重処理は起きない。

---

## 5. リスクと対処

| # | リスク | 対処 |
|---|---|---|
| R1 | **教師のチーム数が少ないデッキ**（RocketsMewtwo は 2チーム、MarniesGrimmsnarl は 5チーム）で打ち筋が単一化する | 相手プール用途なら単一の打ち筋でも「そのデッキらしさ」は満たす。許容。逆に Dudunsparce(19チーム)/Archaludon(26チーム) は多様すぎて一致率が下振れする可能性があり、その場合は μ を上げて再学習 |
| R2 | deck.csv が教師の全構築と一致しない（RocketsMewtwo は最頻構築でも 23%） | 同アーキ内の構築差は数枚。一致率が 55% を割った場合のみ、最頻 fingerprint の試合だけで再変換して切り分ける |
| R3 | μ を top300/top500 まで下げたデッキ（MegaKangaskhan/Archaludon）で教師の質が落ちる | μ下限は全体中央値 600 より十分上（1104〜1131）。一致率が 60% を割ったらデータ増ではなく μ 引き上げで対処 |
| R4 | DL 81GB・18,518試合の途中中断 | atomic 保存＋resume 対応。screen 内実行。失敗IDは `failed_episode_ids.json` |
| R5 | GPU 競合（PPO 3本が稼働中） | BC は同時2本まで。GPU0 に PPO 2本、GPU1 に PPO 1本が既にいるため空きメモリを確認してから起動 |

---

## 6. 実績（2026-07-28 完了）

### 6.1 収集は 429 で中断 → 手持ちで完走

並列6ストリーム（sleep 1.0、実効約3req/s）で走らせたところ **HTTP 429 (Too Many Requests)** を踏み、8,138件が連鎖失敗。全ストリームが充足率 54〜75% で終了した。10時間後も 429 が解けず（`Retry-After: 30` を返すのに待っても解除されない＝IP単位の長期規制）、**手持ちデータで学習を完走させる判断**に切り替えた。

**教訓**: この endpoint は 1ストリーム / sleep 1.0（Alakazam 収集時の実績値）を超えて叩いてはいけない。復旧運転は [catchup_download.sh](../scripts/catchup_download.sh)（単一ストリーム・429で600秒→1200→2400秒待機）を使う。429 対応の待機は [kaggle_episodes.py](../src/ptcg_rl/data/kaggle_episodes.py) の `_fetch_http` に実装済み（従来の 1/2/4秒バックオフでは全く足りなかった）。

### 6.2 結果 — 5デッキ全て PASS

| デッキ | 収集(充足率) | サンプル数 | 勝者側 | val一致率 | ミラー戦 | 決定数比 | turns | 判定 |
|---|---|---|---|---|---|---|---|---|
| **Archaludon** | 2,194 (62%) | 127,134 | — | **88.0%** | err0/draw0% | 1.05 | 14.3 | **PASS** |
| **RocketsMewtwo** | 2,200 (54%) | 161,161 | 63.4% | **71.9%** | err0/draw0% | 1.05 | 17.0 | **PASS** |
| **MarniesGrimmsnarl** | 2,085 (75%) | 188,947 | 67.3% | **70.6%** | err0/draw0% | 0.89 | 12.1 | **PASS** |
| **Dudunsparce** | 1,582 (70%) | 129,468 | — | **69.1%** | err0/draw0% | 1.16 | 21.7 | **PASS** |
| **MegaKangaskhan** | 3,461 (63%) | 191,891 | — | **69.1%** | err0/draw0% | 1.33 | 27.7 | **PASS** |

参考: Alakazam は 249,049サンプルで一致率 66.5%。**データが 5〜7割しかない状態で全デッキがそれを上回った**。教師を μ と pair ラベル（構築純度）で絞った効果とみられる。

平均ターンがデッキ性格どおりに割れている点が重要（Archaludon 14.3の速攻 ↔ MegaKangaskhan 27.7 / Dudunsparce 21.7 の長期戦）。狙った機構の多様性が実戦挙動に出ている。

### 6.3 ★ 本ラインの妥当性検証（最重要）

`scripts/verify_opponent_pool.py` で **Alakazam BC（現行の主戦エージェント）** を9体プール全員と20戦ずつ戦わせた:

| 相手 | 種別 | Alakazam BC の勝率 | 平均ターン |
|---|---|---|---|
| mega_abomasnow | ルールベース | 70% | 10.4 |
| ionos | ルールベース | 50% | 14.8 |
| dragapult | ルールベース | 50% | 13.1 |
| mega_lucario | ルールベース | 45% | 10.4 |
| **ルールベース4種 平均** | | **53.8%** | |
| bc_dudunsparce | 実メタBC | 65% | 16.1 |
| bc_archaludon | 実メタBC | 55% | 10.2 |
| bc_marnies_grimmsnarl | 実メタBC | 40% | 10.6 |
| bc_rockets_mewtwo | 実メタBC | **20% → 60戦で 11.7%（7勝53敗）** | 31.6 |
| bc_mega_kangaskhan | 実メタBC | **0%（0/20）→ 60戦で 6.7%（4勝56敗）** | 18.4 |
| **実メタBC5種 平均** | | **36.0%**（60戦補正後 35.7%） | |

**現行エージェントは実メタ相手に 36%（対ルールベース 53.8%）しか勝てない。特にメガガルーラ（遭遇シェア9.0%）に 6.7%、ロケット団のミュウツー（同11.3%）に 11.7% と壊滅する。この2アーキだけで上位帯の 20% を占める。** 「多デッキへ対応できていない」という体感は、相手分布のミスマッチとして定量的に裏付けられた。エラー0・引き分けほぼ0で全対戦が完走しており、プールは実用可能（`all_usable=true`）。

成果物:
```
decks/<DECK>/deck.csv                  # 5デッキの60枚構築
decks/<DECK>/models/human_bc_v1.pt     # BC checkpoint ×5
data/human_replay/<slug>/shard_*.pt    # 教師データ 計79.8万サンプル
results/pool_gate_<slug>.json          # ゲート判定エビデンス ×5
results/opponent_pool_verify.json      # プール実戦検証
configs/opponent_pool.yaml             # 相手プール宣言（ルールベース4＋BC5）
```

### 6.4 次の一手

1. **RL の相手プール差し替え**: `--opponent-pool configs/opponent_pool.yaml` で学習を回す。0%/20% の穴（MegaKangaskhan / RocketsMewtwo）が最優先の学習対象。
2. **データ充足後の再学習**: 429 解除後に取り足し、充足率の低い RocketsMewtwo(54%) と Archaludon(62%) を優先して再学習する。
3. **プール拡張の候補**: メガスターミー（T100=11提出）は構築純度を保つと 9.8万決定。データが揃えば 6体目にできる。
