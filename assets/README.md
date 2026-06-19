# assets/

## cabt_renderer.js（公式リプレイ描画用・任意）
公式 `cabt` 環境の `env.render(mode="html")` は、pip版 kaggle-environments には
レンダラJSが同梱されないため、そのままでは**黒画面**になる。

ここに **`cabt_renderer.js`**（公式の描画JS）を置くと、`scripts/cabt_replay.py` /
`ptcg_rl.eval.cabt_replay` が cabt 環境の `cabt.js` として設置し、**official 描画**で
HTMLを出力する。未配置の場合は自作ビューア(replay_html)へ自動フォールバック。

入手元: チームメイトの `lib/cabt_renderer.js`、または公式の visualizer バンドル
(`visualizer/default/dist/index.html`)。ライセンス上コミットを避けるため git 管理外。
