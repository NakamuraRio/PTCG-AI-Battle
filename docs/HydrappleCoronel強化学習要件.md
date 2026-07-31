# HydrappleCoronel 強化学習（PPO）要件

作成: 2026-08-01。目的: Coronel BC（`decks/HydrappleCoronel/models/bc_teammate_v1.pth`・9体プール26.7%）を親として、チームメイトrepo（/home/nakamura/kaihara-ptcg-ai-battle）の**最新PPO実装で1周の強化学習**を行い、BC床を超えるエージェントを作る。
関連: [Hydrapple検証履歴](../decks/Hydrapple/検証履歴.md) / [HydrappleCoronelデッキリスト](../decks/HydrappleCoronel/デッキリスト.md)

## 0. 決定事項

| # | 決定 | 根拠 |
|---|---|---|
| RL1 | **手法 = `scripts/ppo_v9_train.py`（1343行・07-31最終更新）** | 彼らの唯一の本線。v10〜v21は報酬複雑化系で「副作用大・打切り」と判定済み。番号最大≠最新（v9のみメンテ継続・テスト対象） |
| RL2 | **レシピ = v7レシピ**（彼らで唯一ライブ床913-923を突破した構成: 982.7 = BC親+69pt） | lr 5e-5 / clip 0.1 / entropy 0.05 / heuristic 0.05 / value-diff 0.02 / prize-flow 0.3 / energy-waste -2.0 / deckout -0.5 / bc 0.01 / target-update 5 / ppo-epochs 2 / warmup 3 / 40ep×200試合 / games-per-seed 20 |
| RL3 | **親・アンカー = bc_teammate_v1**（enum2/feat6） | `--enumeration-schema 2 --feature-schema 6` を**必ず明示**（既定1/1のまま走らせて60%vs85%相当の劣化を踏んだ事故が彼らに実在） |
| RL4 | **PPOは1周のみ。2周目は行わない** | v9(2周目)=804で崩壊(-178pt)の実測 |
| RL5 | **リーグは「雑多で弱め〜中堅」**。強豪のみリーグは組まない | v8(強のみ)=886で棄却。「相手は強いほど良い」は実測で否定済み |
| RL6 | **複数シード並走（宝くじ前提）** | v7 +69pt / s101 -14pt（期待値+27・分散±40, n=2）。1本で判定しない |
| RL7 | **checkpoint選定で model_best を単独信用しない** | 内部プールargmax=winner's curse（内部62%選抜がゲートで最終epochに負けた実測）。最終epoch・soup（`checkpoint_soup.py`）も並行保存し、判定は外部プール測定で行う |
| RL8 | **ローカル判定は「うちの9体プール」900戦・compare_eval規約** | 彼らの「オフライン指標はライブを予測しない」は**自リーグ内指標**への警告。うちの9体プールは訓練リーグから独立した外部母集団であり、ルールベースラインで検証済みの判定基盤。ライブ提出はH8規約により**承認制のまま** |
| RL9 | KL監視: 親からのKL **≤0.01無害 / 0.03崩壊**。approx_KL>0.01 または clipfrac>0.20 が2epoch連続で停止 | 彼らの早期停止規約 |
| RL10 | 実行場所はクローン側（out/ppo_hydrapple_*）。採用モデルのみ当repoへコピー | 既存の分離方針を維持（クローンはpushしない） |

## 1. 対戦相手リーグ（ユーザー要件: Gitの強エージェント＋ルールベース＋自作BCで多様化）

**制約の事実**: チームメイトの学習済み強モデル（v7 982.7等）は `.gitignore`（`out/*`, `submit/**/*.pth`）で**Gitに含まれず、このマシンに存在しない**。入手には本人への依頼が必要（§5）。現有戦力で組む:

| 供給元 | 相手 | デッキ | 強さの目安 | 接続方法 |
|---|---|---|---|---|
| Git(kernels) | 公式ルールエージェント5種（dragapult/iono/mega_abomasnow/mega_lucario/alakazam） | 各公式リスト | 弱〜中（彼らのv7と同型の土台） | `--opponents`（既定機能） |
| Git(kernels) | 追加4種（cynthia_garchomp/marnie_grimmsnarl/archaludon_meta/alakazam_dunsparce_meta） | 各公式リスト | 弱〜中 | `--opponents` に追記可 |
| **私のBC** | bc_teammate_v1（Coronel BC） | HydrappleCoronel | 26.7%/9体 | `--league-checkpoints hydrapple_coronel:...`（既定機能・sidecar自動） |
| **自作ルールベース** | rb_hydrapple | Hydrapple（自作60枚） | **48.6%/9体=同型の最強資産** | 外部相手フック（§2の小改修） |
| 自作BC(soft-distill) | bc_marnies_grimmsnarl / bc_mega_kangaskhan / bc_rockets_mewtwo | 実メタ上位アーキ3種 | 中（人間リプレイ模倣） | 外部相手フック |

リーグ規模 ≈ **10〜11体**。露出仕様（相手はseed_idx%プール数で選ばれ、1epochあたり10シード）にほぼ一致し、毎epoch全員と当たる。デッキ多様性: 草ミラー2 + 竜/雷/氷/闘/超/悪/鋼をカバー。

**やらないこと**: 変種デッキへの公式kernel転用（「kernelはデッキ変種に転移しない」実測: 51/60一致で21%・45/60で9%+クラッシュ）。彼らの帯別BCクローン26体の再現（重み無し。必要なら§5の依頼後）。

## 2. 必要な実装（小規模・クローン側）

1. **`--external-opponents` フック**: `ppo_v9_train.py:1141`付近に約15行追記。書式 `deckname:module.py`（moduleは引数なしfactory `make_agent()` を公開）。参考実装は `scripts/bench_external_agent.py:98-119` のbundle factory。**factoryは毎ゲーム呼ばれ新インスタンスを返す**契約を厳守（相手の状態漏れ防止・彼らの回帰テスト済み事項）
2. **外部相手モジュール**（当repo側に配置・クローンから参照）: rb_hydrapple / 自作BC×3 を `(deck, agent)` で供給。cgモジュール衝突は実証済みの回避策（先に自stackのcgをsys.modulesへ→クローンlibをimport）。アブレーション環境変数の遮断は opponent_pool 実装済み機能を流用
3. **デッキ登録**: クローン `decks.yaml` に相手デッキ（Hydrapple自作60枚・グリムスナール等の自作deck.csv）を追加登録
4. スモーク: 各相手と2試合ずつ疎通（factory再生成・デッキ提出フェーズ・全戦完走）

## 3. 実験アーム（初回バッチ・並列実行）

GPU実測: 1本あたり774MiB〜3GB / 約3〜4時間。当環境（49GB×2・アイドル）で3本並列は余裕。

| アーム | seed | BCアンカー | 相手リーグ | 位置づけ |
|---|---|---|---|---|
| **s201** | 201 | **ON**（`--bc-model`=親, bc_coef 0.01） | §1のフル構成 | 本命（安全版） |
| **s202** | 202 | **OFF**（`--bc-model`なし） | 同上 | v7厳密再現系（彼らの監査で「旧v7はアンカー非稼働だった可能性が高い」ため別アームとして扱う=指示事項） |
| **s203** | 203 | ON | 同上 | 宝くじ分散の2枚目 |

共通: `--second-player-ratio 0.5 --eval-second-player-ratio 0.5`（v7の先手100%固定は彼ら自身が後に欠陥修正）/ `--eval-games 20` / 全epoch checkpoint保存＋soup併産。

## 4. ゲートと合格基準

| ゲート | 基準 |
|---|---|
| 実行中（赤信号） | 訓練勝率の崩壊なし（v7実績73-75%帯）/ エントロピー膨張なし / KL規約(RL9) / 完走 |
| **G1（BC超え）** | うちの9体プール900戦で **BC基準26.7%を有意に上回る**（compare_eval 2標本・95%帯が0を跨がない） |
| **G2（実用水準）** | **≥40%**（HR1と同水準。ルールベース48.6%との差も併記） |
| 最終 | validate_submission PASS（クラッシュ0・時間内）。**ライブ提出は承認制**（勝手に提出しない） |

判定対象: 各アームの {model_best, 最終epoch, soup} をまず900戦スクリーニングし、最良1〜2本を8,100戦で確定（ルールベースラインの測定規約を踏襲）。

## 5. 未確定事項（ユーザー確認待ち）

1. **チームメイトへの重み提供依頼**: v7(982.7)等の.pthがあれば「強い外部アンカー相手」と「彼らの最良エージェントとの直接比較」が可能になる（計13GB・`out/`と`submit/**/*.pth`）。依頼するか？ → **依頼なしでも本要件は実行可能**（リーグは§1で成立）
2. アーム数: 初回3本で開始→結果を見て追加（s204〜: リーグ変種・エントロピー0系の修復pilot型など）でよいか
3. 開始タイミング（実装§2→スモーク→3本起動まで一気に進めてよいか）

## 6. 持ち込む失敗知識（彼らの実測・再挑戦しない）

2周目PPO(-178) / 強のみリーグ(v8 886, hardleagueもライブでv7未満) / 難度較正リーグ(効果なし=「リーグ難度はPPO平坦の原因ではない」) / lr 2e-4系のKL増し(動かすほど単調悪化 r=-0.79) / 報酬shaping Φ(ライブ差ゼロ) / 特権critic(機構は直るが-1pt) / checkpoint soupの優位性なし(併産はするが期待しない) / `--bc-coef`だけ渡して`--bc-model`忘れ(アンカー無効・警告ログ要確認) / model_best単独信用 / 内部リーグ指標での昇格判定
