"""盤面読み計測バッテリー（board_reading ライン C1 成果物）。

「エージェントが盤面と履歴を理解しているか」を勝率を使わずに測る:

- rollout      : 教師ルールベース vs @legacy9 のロールアウトを両視点ログ付きで記録 (T1)
- labels       : 記録から後知恵ラベル L1〜L4 を自動生成 (T1)
- encode       : 凍結チェックポイントから表現 h / value を読み出す (T2/T3 の入力)
- probes       : 線形プローブ＝保持ビット・較正・AUC (T2)
- monotonicity : 盤面編集に対する価値予測の単調性違反率 (T3)

凍結コード（soft_distill_v3 ほか README §6 のリスト）へは一切書き込まない。
読み出しのみ（`net._encode` / `encode_observation_v3` / `HistoryTracker` を呼ぶ）。
"""
