# 子セッションB: 世代ループ第1周（s501教師→第2世代BC→PPO）

あなたはPTCG競技AI開発の検証担当（子セッションB）。親セッションの管理下で以下を実行する。

## 目的

現王者 **s501**（クローン out/ppo_hydcor_mb_s501/model39.pth・9体プール50.77%/16,200戦・Coronelデッキ操縦）を**教師**として第2世代を作り、世代ループが回るか（=50.77%を超えられるか）を検証する:

```
s501の対戦データ生成 → 悪手フィルタ → 蒸留BC(第2世代の親) → o2レシピPPO 1周 → 対s501判定
```

設計注記: PPO済みモデルへの直接PPOは禁止（2周目崩壊-178ptの実測）だが、**蒸留で新しいBC親を作ってからのPPOは1周目扱い**（docs/オラクル報酬PPO要件.md の設計検討事項を親セッションが採用済み）。

## 必読（開始前に読むこと）

- docs/混合BC親PPO要件.md（第1世代の全手順・MB14入力監査・ゲート設計。第2世代はこの相似形）
- decks/HydrappleV31/検証履歴.md の 2026-08-06〜07 節（s501の来歴・ボス誤ターゲット打ち切りの負知見）
- docs/子セッション進捗_20260807.md（進捗板・運用規約。**起動したらまず1行追記**）

## 確定仕様（親が決定済み・変更する場合は進捗板で質問）

1. **教師データ生成**: s501(greedy)を9体プール相手に対戦させ、**4,000試合以上**（9対面×450目安。飽和ライン2,000試合の2倍）を再生可能な形式で記録する
   - 記録形式: kaihara scripts/imitation_from_replays.py が読める episode-replay.json 形式（steps[t][player]={observation, action}・最初の60要素actionがデッキ）。生成器は scripts/eval_kaihara_pool.py のゲームループ＋記録追加で自作（kaihara側 gen_replays 系に流用可能なものがあれば優先）
   - 保存先: data/episodes/pokemon-tcg-ai-battle/_gen2_teacher_stage/（自分専用・既存ディレクトリに触らない）
2. **悪手フィルタ**: scripts/analyze_boss_target_pattern.py の判定ロジックで「武装した脅威(ex/メガ or エネ2+)をKOできるのにボスでベンチを呼んだターン」を特定し、**該当ターンの教師手をサンプルから除外**（imitation_from_replays に手を入れず、前処理でエピソードJSONから該当ターンの自手番stepを落とす方式を推奨）。フィルタ前後の除外率を記録
3. **蒸留BC**: imitation_from_replays.py・--init-model=クローンout/bc_mixed_ft_v1/model_imitation.pth（第1世代親からwarm start）・--deck hydrapple_coronel・epochs 12・enum2/feat6・実行は当repo .venv のpython（システムpython3はsklearn欠如）
4. **ゲートG-GEN2a**: 蒸留BCを9体プール8,100戦（scripts/eval_kaihara_pool.py・Coronelデッキ）で測定し、**46.36%（第1世代親）を下回らないこと**。下回ったらPPOせず進捗板に報告して停止
5. **PPO**: o2レシピ完全凍結（decks/HydrappleV31/検証履歴.md 2026-08-06のs501起動コマンドがクローン out/ppo_hydcor_mb_s501.log 冒頭に残っている——それを流用し、--load-model/--bc-model を蒸留BCへ、--output-dir out/ppo_hydcor_gen2_s601、--seed 601 のみ変更）。リーグ・オラクル報酬・全ハイパラ変更禁止（1変数=親のみ）
6. **最終判定**: {model_best, model39} 900戦足切り→勝者8,100戦→**対s501統合50.77%（16,200戦）**をcompare_eval規約で判定。正なら複製rep2
7. **命名**: 蒸留BC=クローンout/bc_gen2_distill_v1/・結果json=results/gen2_*.json

## 規律（厳守）

- **GPU0のみ使用**（GPU1は別セッションの訓練が使用中・絶対に触らない）。起動前に nvidia-smi でGPU0空きを確認し、OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 を必ず付ける
- **30分超のジョブは nohup setsid でセッション分離**し、ログは永続パス（クローンout/*.log）へ（セッション終了で死んだ前例あり）。kaihara連絡板（クローンdocs/00_status/SESSION_BULLETIN.md）へ起動/完了を1行追記
- 測定・判断・失敗は decks/HydrappleV31/検証履歴.md に「世代ループ」節を作ってその場追記
- 提出物は作らない・Kaggle操作しない・クローンpush禁止・他プロセスkill禁止・configs/opponent_pool.yaml 変更禁止
- CPU大量並列（eval workers>10）は子A/親の作業と衝突しうるため、eval実行前に `ps aux | grep eval_` で他の測定が走っていないか確認
- 判断に迷う点は進捗板に**質問**を書いて該当工程を停止
