#!/usr/bin/env bash
# コンペデータ取得（Kaggle CLI 必須・~/.kaggle/kaggle.json で認証）
set -euo pipefail
COMP="pokemon-tcg-ai-battle"
DEST="data/raw"
mkdir -p "$DEST"
if ! command -v kaggle >/dev/null 2>&1; then
  echo "kaggle CLI 未インストール: pip install kaggle" >&2
  exit 1
fi
kaggle competitions download -c "$COMP" -p "$DEST"
echo "ダウンロード完了。$DEST のzipを展開してください: unzip '$DEST/*.zip' -d '$DEST'"
