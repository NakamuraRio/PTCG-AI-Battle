#!/usr/bin/env python3
"""Kaggle提出パッケージビルダー（tar.gz）。

コンペ規約（Overview「How to Submit」）:
  - **tar.gz** を提出。展開先は /kaggle_simulations/agent/
  - `main.py` を**トップレベル**に置き、`agent(obs_dict) -> list[int]` を定義する
  - `deck.csv`（60行のカードID）を同梱する
  - サイズ上限 **197.7 MiB**
  - `cg` パッケージは**実行環境側が提供**するため同梱しない
    （公式サンプル相手 opponents/<name>/ も main.py + deck.csv のみで `from cg.api import ...`
      している。data/raw/sample_submission/cg は cg.dll を含むローカル開発キットで提出物ではない）

2種類のエージェントに対応する:

  --agent rulebase … ルールベース教師をそのまま提出（torch非依存・数十KB）
      .venv/bin/python scripts/build_submission.py --deck Dragapult \\
          --agent rulebase --rulebase-dir decks/Dragapult/rulebase_v2 \\
          --version v1 --name rulebase-v2 --from-head

  --agent policy   … 学習済みポリシー（PointerActorCritic 推論・torch依存）
      .venv/bin/python scripts/build_submission.py --deck Dragapult \\
          --agent policy --model decks/Dragapult/models/userdeck_ppo5m/soft_ppo_latest.pt \\
          --version v2 --name ppo5m

生成物: submissions/<tag>.tar.gz と submissions/<tag>.meta.json（来歴・sha256・中身一覧）。
**提出そのものは行わない**（要件 Q2: Kaggleアップロードはユーザー承認・ユーザー操作）。
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIZE_LIMIT_BYTES = int(197.7 * 1024 * 1024)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True).stdout


def _is_dirty(rel: str) -> bool:
    return bool(_git("status", "--porcelain", "--", rel).strip())


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# エージェント種別ごとの中身作り
# --------------------------------------------------------------------------
def _stage_rulebase(work: Path, rulebase_dir: Path, from_head: bool,
                    allow_dirty: bool) -> dict:
    """ルールベース教師を main.py + deck.csv として配置する。

    rule_agent_*.py は `agent(obs_dict) -> list[int]` を定義し
    `__file__` 相対で deck.csv を読むため、main.py へ改名するだけで提出契約を満たす。
    """
    cands = sorted(rulebase_dir.glob("rule_agent_*.py"))
    if not cands:
        sys.exit(f"[ERROR] {rulebase_dir}/rule_agent_*.py が見つかりません。")
    src = cands[0]
    deck_csv = rulebase_dir / "deck.csv"
    if not deck_csv.exists():
        sys.exit(f"[ERROR] {deck_csv} が見つかりません。")

    rel = str(src.relative_to(REPO))
    dirty = _is_dirty(rel)
    if from_head:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                             capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(f"[ERROR] git HEAD から取得できません: {rel}")
        (work / "main.py").write_text(out.stdout)
        source = f"git HEAD:{rel}"
    else:
        if dirty and not allow_dirty:
            sys.exit(f"[ERROR] {rel} に未コミットの変更があります。\n"
                     f"        提出物の来歴を確定させるため --from-head か "
                     f"--allow-dirty を明示してください。")
        _copy(src, work / "main.py")
        source = f"worktree:{rel}" + ("（dirty）" if dirty else "")

    _copy(deck_csv, work / "deck.csv")
    return {"agent_kind": "rulebase", "agent_source": source,
            "rulebase_dir": str(rulebase_dir.relative_to(REPO)),
            "worktree_dirty": dirty}


def _stage_policy(work: Path, deck: str, model: Path | None) -> dict:
    """学習済みポリシー（torch推論）を配置する。"""
    deck_root = REPO / "decks" / deck
    deck_csv = deck_root / "deck.csv"
    model_path = model if model else deck_root / "models" / "policy_latest.pt"
    missing = [p for p in (deck_csv, model_path) if not p.exists()]
    if missing:
        sys.exit("[ERROR] 見つかりません: " + ", ".join(str(p) for p in missing))

    _copy(REPO / "submission" / "main.py", work / "main.py")
    _copy(deck_csv, work / "deck.csv")
    _copy(model_path, work / "models" / "policy_latest.pt")

    src = REPO / "src" / "ptcg_rl"
    for rel in ("__init__.py", "features.py",
                "envs/__init__.py", "envs/sdk_adapter.py",
                "agents/__init__.py", "agents/pointer_policy.py"):
        _copy(src / rel, work / "ptcg_rl" / rel)

    return {"agent_kind": "policy",
            "model": str(model_path.relative_to(REPO)),
            "model_sha256": _sha256(model_path)[:16]}


def _members(path: Path, fmt: str) -> list[tuple[str, int]]:
    if fmt == "targz":
        with tarfile.open(path) as tf:
            return [(m.name, m.size) for m in tf.getmembers() if m.isfile()]
    with zipfile.ZipFile(path) as zf:
        return [(i.filename, i.file_size) for i in zf.infolist()]


# --------------------------------------------------------------------------
def build(deck: str, version: str, name: str, agent_kind: str,
          rulebase_dir: Path | None, model: Path | None,
          fmt: str, out_dir: Path, from_head: bool,
          allow_dirty: bool) -> tuple[Path, dict]:
    tag = f"{version}_{name}"
    work = REPO / "submissions" / f"_build_{tag}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    if agent_kind == "rulebase":
        rb = rulebase_dir or (REPO / "decks" / deck / "rulebase")
        meta = _stage_rulebase(work, rb, from_head, allow_dirty)
    else:
        meta = _stage_policy(work, deck, model)

    # --- 提出契約の静的チェック ---
    main_src = (work / "main.py").read_text()
    if "def agent(" not in main_src:
        sys.exit("[ERROR] main.py に agent() が定義されていません。")
    deck_lines = [x for x in (work / "deck.csv").read_text().split() if x.strip()]
    if len(deck_lines) != 60:
        sys.exit(f"[ERROR] deck.csv が60行ではありません（{len(deck_lines)}行）。")

    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in work.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix != ".pyc")

    if fmt == "targz":
        out_path = out_dir / f"{tag}.tar.gz"
        with tarfile.open(out_path, "w:gz") as tf:
            for f in files:
                # arcname は必ずトップレベル相対（先頭に余計なディレクトリを作らない）
                tf.add(f, arcname=str(f.relative_to(work)))
    else:
        out_path = out_dir / f"{tag}.zip"
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.relative_to(work))

    shutil.rmtree(work)

    size = out_path.stat().st_size
    if size > SIZE_LIMIT_BYTES:
        sys.exit(f"[ERROR] サイズ超過 {size/1048576:.1f} MiB > 197.7 MiB 上限")

    meta.update({
        "tag": tag, "deck": deck, "format": fmt,
        "file": str(out_path.relative_to(REPO)),
        "size_bytes": size, "size_mib": round(size / 1048576, 3),
        "sha256": _sha256(out_path),
        "head_commit": _git("rev-parse", "HEAD").strip(),
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "members": [{"name": n, "size": s} for n, s in _members(out_path, fmt)],
    })
    return out_path, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Kaggle提出パッケージビルダー（既定 tar.gz）")
    ap.add_argument("--deck", required=True, help="デッキ名 (例: Dragapult)")
    ap.add_argument("--version", required=True, help="バージョン識別子 (例: v1)")
    ap.add_argument("--name", required=True, help="説明用の名前 (例: rulebase-v2)")
    ap.add_argument("--agent", choices=["rulebase", "policy"], default="policy",
                    help="rulebase=ルールベース教師をそのまま提出 / policy=学習済み方策")
    ap.add_argument("--rulebase-dir", default=None,
                    help="--agent rulebase のとき使う教師ディレクトリ")
    ap.add_argument("--model", default=None, help="--agent policy のときのチェックポイント")
    ap.add_argument("--format", choices=["targz", "zip"], default="targz",
                    help="提出は targz（コンペ規約）。zip は互換用")
    ap.add_argument("--from-head", action="store_true",
                    help="作業ツリーではなく git HEAD の内容でビルドする")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="未コミット変更があってもビルドする（来歴は meta に記録）")
    ap.add_argument("--out-dir", default="submissions")
    args = ap.parse_args()

    out_path, meta = build(
        deck=args.deck, version=args.version, name=args.name,
        agent_kind=args.agent,
        rulebase_dir=Path(args.rulebase_dir).resolve() if args.rulebase_dir else None,
        model=Path(args.model).resolve() if args.model else None,
        fmt=args.format, out_dir=REPO / args.out_dir,
        from_head=args.from_head, allow_dirty=args.allow_dirty,
    )

    meta_path = out_path.parent / f"{meta['tag']}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    print(f"\n提出パッケージを生成しました: {out_path.relative_to(REPO)} "
          f"({meta['size_mib']} MiB / 上限 197.7 MiB)")
    print(f"sha256: {meta['sha256']}")
    print(f"由来  : {meta.get('agent_source', meta.get('model'))}")
    print("\n内容（展開後 = /kaggle_simulations/agent/ 直下）:")
    for m in meta["members"]:
        s = m["size"]
        unit = f"{s/1024:.0f} KB" if s >= 1024 else f"{s} B"
        print(f"  {m['name']:<50} {unit:>9}")
    print(f"\nメタ: {meta_path.relative_to(REPO)}")
    print("次: .venv/bin/python scripts/validate_submission.py "
          f"--package {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
