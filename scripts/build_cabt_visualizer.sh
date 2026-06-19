#!/usr/bin/env bash
# 公式 kaggle-environments の cabt ビジュアライザを単一HTMLとしてビルドし、
# assets/cabt_visualizer.html に配置する（リプレイHTML描画に必須）。
#
# pip 版 kaggle-environments には cabt のビジュアライザ(dist)が同梱されないため、
# 公式リポジトリの Vite/TS ソースから vite-plugin-singlefile で 1ファイルに固める。
# 生成物は「親から postMessage で env.toJSON() を受け取って描画する」React アプリ。
#
# 必要: node>=20, pnpm (無ければ corepack か `npm i -g pnpm`)。Apache-2.0。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${REPO_ROOT}/assets/cabt_visualizer.html"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

echo "[1/4] kaggle-environments を sparse clone: ${WORK}"
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/Kaggle/kaggle-environments.git "${WORK}/ke"
cd "${WORK}/ke"
git sparse-checkout set web kaggle_environments/envs/cabt/visualizer

if ! command -v pnpm >/dev/null 2>&1; then
  echo "[info] pnpm が無いため corepack で用意します"
  corepack enable pnpm 2>/dev/null || npm i -g pnpm@9
fi

echo "[2/4] 依存をインストール (pnpm install)"
pnpm install --ignore-scripts --config.minimumReleaseAge=0

echo "[3/4] cabt ビジュアライザをビルド (vite singlefile)"
NODE_ENV=production pnpm --filter @kaggle-environments/cabt-visualizer build

echo "[4/4] 成果物を配置: ${OUT}"
mkdir -p "${REPO_ROOT}/assets"
cp kaggle_environments/envs/cabt/visualizer/default/dist/index.html "${OUT}"
echo "完了: $(du -h "${OUT}" | cut -f1)  ${OUT}"
echo "  → python scripts/cabt_replay.py --deck ver01 --opp random で official HTML が出ます。"
