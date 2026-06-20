#!/usr/bin/env python3
"""Kaggle提出パッケージビルダー。

デッキ名とバージョンを指定すると、提出用 zip を生成する。

使い方:
    python scripts/build_submission.py --deck ver01 --version v1 --name ppo-selfplay
    # → submissions/v1_ppo-selfplay.zip

    # 別モデルを使いたい場合:
    python scripts/build_submission.py --deck ver01 --version v1 --name ppo-selfplay \\
        --model decks/ver01/models/policy_step_01998898.pt

zip の中身:
    main.py                        エージェント本体
    deck.csv                       デッキ (60枚)
    models/policy_latest.pt        学習済み重み
    cg/                            公式SDK (libcg.so 等)
    ptcg_rl/                       推論用ライブラリ
        __init__.py
        features.py
        envs/__init__.py
        envs/sdk_adapter.py
        agents/__init__.py
        agents/pointer_policy.py
"""
from __future__ import annotations
import argparse
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copytree_no_cache(src: Path, dst: Path) -> None:
    """__pycache__ / *.pyc を除いてディレクトリをコピー。"""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "__pycache__" or item.suffix == ".pyc":
            continue
        target = dst / item.name
        if item.is_dir():
            _copytree_no_cache(item, target)
        else:
            shutil.copy2(item, target)


def build(deck: str, version: str, name: str,
          model: str | None, out_dir: Path) -> Path:
    deck_root  = REPO / "decks" / deck
    deck_csv   = deck_root / "deck.csv"
    model_path = Path(model) if model else deck_root / "models" / "policy_latest.pt"

    # --- 入力ファイル検証 ---
    missing = [p for p in (deck_csv, model_path) if not p.exists()]
    if missing:
        print("[ERROR] 以下のファイルが見つかりません:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)

    tag      = f"{version}_{name}"
    work_dir = REPO / "submissions" / f"_build_{tag}"
    out_zip  = out_dir / f"{tag}.zip"

    # クリーンなワークディレクトリを用意
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    # --- main.py ---
    _copy(REPO / "submission" / "main.py", work_dir / "main.py")

    # --- deck.csv ---
    _copy(deck_csv, work_dir / "deck.csv")

    # --- models/policy_latest.pt ---
    _copy(model_path, work_dir / "models" / "policy_latest.pt")

    # --- cg/ (公式SDK) ---
    sdk_src = REPO / "data" / "raw" / "sample_submission" / "cg"
    if not sdk_src.exists():
        print(f"[ERROR] SDK が見つかりません: {sdk_src}")
        sys.exit(1)
    _copytree_no_cache(sdk_src, work_dir / "cg")

    # --- ptcg_rl/ (推論に必要なファイルのみ) ---
    src = REPO / "src" / "ptcg_rl"
    _copy(src / "__init__.py",                     work_dir / "ptcg_rl" / "__init__.py")
    _copy(src / "features.py",                     work_dir / "ptcg_rl" / "features.py")
    _copy(src / "envs" / "__init__.py",            work_dir / "ptcg_rl" / "envs" / "__init__.py")
    _copy(src / "envs" / "sdk_adapter.py",         work_dir / "ptcg_rl" / "envs" / "sdk_adapter.py")
    _copy(src / "agents" / "__init__.py",          work_dir / "ptcg_rl" / "agents" / "__init__.py")
    _copy(src / "agents" / "pointer_policy.py",    work_dir / "ptcg_rl" / "agents" / "pointer_policy.py")

    # --- zip 化 ---
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(work_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(work_dir))

    # ワークディレクトリを削除
    shutil.rmtree(work_dir)

    return out_zip


def _fmt_size(path: Path) -> str:
    b = path.stat().st_size
    return f"{b / 1024 / 1024:.1f} MB" if b >= 1024 * 1024 else f"{b / 1024:.1f} KB"


def main() -> None:
    ap = argparse.ArgumentParser(description="Kaggle提出zipビルダー")
    ap.add_argument("--deck",    required=True, help="デッキ名 (例: ver01)")
    ap.add_argument("--version", required=True, help="バージョン識別子 (例: v1)")
    ap.add_argument("--name",    required=True, help="説明用の名前 (例: ppo-selfplay)")
    ap.add_argument("--model",   default=None,
                    help="使用するチェックポイント (省略時: decks/<deck>/models/policy_latest.pt)")
    ap.add_argument("--out-dir", default="submissions",
                    help="出力先ディレクトリ (デフォルト: submissions/)")
    args = ap.parse_args()

    out_dir = REPO / args.out_dir
    out_zip = build(
        deck=args.deck,
        version=args.version,
        name=args.name,
        model=args.model,
        out_dir=out_dir,
    )

    # 中身を一覧表示
    print(f"\n提出パッケージを生成しました: {out_zip}  ({_fmt_size(out_zip)})")
    print("\n内容:")
    with zipfile.ZipFile(out_zip) as zf:
        for info in zf.infolist():
            size = f"{info.file_size / 1024:.0f} KB" if info.file_size >= 1024 else f"{info.file_size} B"
            print(f"  {info.filename:<55} {size:>8}")


if __name__ == "__main__":
    main()
