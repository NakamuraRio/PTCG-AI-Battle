# assets/

## cabt_visualizer.html（公式リプレイ描画用・**HTML出力に必須**）
公式 `cabt` 環境には Kaggle と同じ盤面再生ビジュアライザがあるが、pip 版
kaggle-environments には**ビルド済み成果物(dist)が同梱されない**（Vite/TS の
ソースだけ）。そのため公式リポジトリから単一HTMLとしてビルドして配置する。

生成（node>=20 と pnpm が必要。Apache-2.0）:
```bash
bash scripts/build_cabt_visualizer.sh   # → assets/cabt_visualizer.html
```

これがあると `scripts/cabt_replay.py` / `ptcg_rl.eval.cabt_replay.save_cabt_html`
が **official 描画HTML** を出力する:
- 生成HTMLは iframe にこのビジュアライザ(Blob)を読み込み、
- `env.toJSON()` を `postMessage({ environment: ... })` で投入する
  （公式 player.ts の受信契約に準拠）。

出力HTMLをブラウザで開くと、Kaggle 同様にステップ送りで盤面を再生できる
（出力は外部依存無しの1ファイル）。ビルド成果物のため git 管理外。

## cabt_renderer.js（旧・関数レンダラ方式・任意/後方互換）
`window.kaggle.renderer = <fn>;` に注入する旧方式の関数レンダラJS。置けば
`save_cabt_html` が legacy-js 方式で出力する（cabt_visualizer.html が優先）。

## 未配置時の挙動
どちらも無い場合は official 描画はできないため、公式フォーマットの可視化JSON
（`env.steps[0][0]["visualize"]`）を `.json` 保存する。Kaggle のリーダーボード
Agents → Open Visualizer で再生できる。
