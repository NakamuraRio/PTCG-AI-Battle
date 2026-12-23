#!/usr/bin/env python
"""M3 / GS: 提出パッケージに **board_reading（オラクル特徴）** を同梱し直す後処理。

★ なぜ必要か（2026-08-14 M3 が実測で特定）

`build_submission.py`（凍結）の `--agent soft` 経路は、同梱するモジュールを
ハードコードした一覧で決めており、**`ptcg_rl/board_reading/` が入っていない**:

    for rel in ("__init__.py", "features.py", "envs/sdk_adapter.py",
                "soft_distill_v3/features.py", "soft_distill_v3/model.py",
                "soft_distill_v3/decision_gate.py"):

ところが `soft_distill_v3/features.py`（schema v3_5）は、候補6列＋状態7列の
**オラクル特徴**を `..board_reading` から計算する。そしてその import は
`try/except Exception` で囲まれており、**失敗すると黙って全ゼロで続行する**:

    try:
        from ..board_reading import oracle_features as OF
        ...
    except Exception:
        _oracle = np.zeros(...)      # ← 例外を握りつぶして「旧挙動」に見せる

結果、**パッケージの中では常にオラクル特徴が全ゼロ**になる。学習時は実値で
学習しているので、**同じ重みなのに別の方策になる**。

実測（`decks/HydrappleMeta/models/bc_v1.pt`）:

| 検査 | 値 |
|---|---|
| 学習データでオラクル特徴が非ゼロの決定 | 候補レベル **32.3%** / 状態レベル **100%** |
| `verify_packaged_agent.py --expect model` の不一致 | **280/1,741 = 16.1%**（判定 FAIL） |
| ローカルでオラクル列をゼロ化したときに手が変わる割合 | **17.0%**（n=3,000） |

16.1% ≒ 17.0% で機序が一致する。**これは「無言縮退」の第3の型**であり、
`build_submission.py` 内の `decision_gate.py` についてのコメント
（「落とすと同梱コードが import 時に落ち、本番で安全ラッパへ直行する」）と同じ事故だが、
**features.py が例外を握りつぶすぶん、こちらは落ちすらしないので気づけない**。

★ 恒久対策は `build_submission.py` のモジュール一覧に `board_reading` を足すこと。
  ただし同ファイルは凍結なので **M3 は触らない**。本スクリプトは生成物側の後処理で
  同じ状態を作り、**修正が正しいことを検証で示す**ためのものである（親への提案材料）。

同梱する依存の閉包（**すべて torch 非依存**。numpy と標準ライブラリのみ）:
  board_reading/__init__.py / oracle_features.py / lethal_oracle.py /
  tier2_lethal.py / deckout_oracle.py

使い方:
  .venv/bin/python scripts/m3_patch_package.py \
      --in decks/HydrappleMeta/dist/g1_meta-bc-v1.tar.gz \
      --out decks/HydrappleMeta/dist/g1b_meta-bc-v1-oracle.tar.gz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BR = REPO / "src" / "ptcg_rl" / "board_reading"
# 入口（features.py が import する2つ）。ここから**関数内 import も含めて**閉包を取る。
ROOTS = ("oracle_features.py", "deckout_oracle.py")
# ★ 手で並べると必ず漏れる。実例: `lethal_oracle.py:170` が関数の中で
#   `from .arithmetic_labels import can_pay` を呼んでおり、これを落とすと
#   f6c（状態マージン）が 0 になる——**例外は握りつぶされるので気づけない**。
_IMP = re.compile(r"^\s*from\s+\.(\w+)\s+import|^\s*from\s+\.\s+import\s+(\w+)",
                  re.M)


def closure() -> list[str]:
    """board_reading 内の相対 import を、**関数内 import も含めて**辿る。"""
    seen: set[str] = set()
    stack = list(ROOTS)
    while stack:
        rel = stack.pop()
        if rel in seen:
            continue
        p = BR / rel
        if not p.exists():
            raise SystemExit(f"依存が見つからない: {p}")
        seen.add(rel)
        for a, b in _IMP.findall(p.read_text(encoding="utf-8")):
            name = a or b
            if name and (BR / f"{name}.py").exists():
                stack.append(f"{name}.py")
    return sorted(seen | {"__init__.py"})


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "agent"
        work.mkdir()
        with tarfile.open(src) as tf:
            tf.extractall(work)

        bd = work / "ptcg_rl" / "board_reading"
        bd.mkdir(parents=True, exist_ok=True)
        NEEDED = closure()
        added = []
        for rel in NEEDED:
            s = REPO / "src" / "ptcg_rl" / "board_reading" / rel
            if not s.exists():
                raise SystemExit(f"依存が見つからない: {s}")
            shutil.copy2(s, bd / rel)
            added.append(f"ptcg_rl/board_reading/{rel}")

        # 同梱コード内で torch を引いていないことを確認する（提出物を重くしない／
        # torch が無い環境で import 段階から死なせないため）
        for rel in NEEDED:
            txt = (bd / rel).read_text(encoding="utf-8")
            for line in txt.splitlines():
                st = line.strip()
                if st.startswith(("import torch", "from torch")):
                    raise SystemExit(f"{rel} が torch を import している: {st}")

        # ★ Q-G=案④: 同梱物の中では **自分の deck.csv** を見るように書き換える。
        #   元コードはリポジトリ構造（parents[3] = リポジトリ根）を仮定しており、
        #   提出物の中では解決できずに例外 → features.py が全ゼロで握りつぶす。
        #   学習側は m3_run_patched.py で同じデッキに差し替えているので、
        #   この書き換えによって **学習と提出物が同じ f7 を見る**ようになる。
        dop = bd / "deckout_oracle.py"
        txt = dop.read_text(encoding="utf-8")
        subs = [
            ('_DECK_CSV = "decks/HydrapplePathA/deck.csv"',
             '_DECK_CSV = "deck.csv"   # M3: 同梱物では自分の deck.csv を見る'),
            ("root = Path(__file__).resolve().parents[3]",
             "root = Path(__file__).resolve().parents[2]   # M3: <agent>/ 直下"),
        ]
        for old, new in subs:
            if old not in txt:
                raise SystemExit(
                    f"deckout_oracle.py に想定した行が無い: {old!r}\n"
                    "上流が変わった可能性がある。黙って続行しない。")
            txt = txt.replace(old, new)
        dop.write_text(txt, encoding="utf-8")
        added.append("ptcg_rl/board_reading/deckout_oracle.py (deck 参照を同梱 deck.csv へ書換)")

        # ★ NN 経路のカウンタを足す。
        #   `verify_packaged_agent.py` の合格条件は
        #       ok = (n_diff == 0 and fallback == 0 and stats["nn"] == n_dec)
        #   で、`stats` は子ランナーが同梱 main.py の名前空間から `_NN_STATS` を
        #   読んで作る。ところが build_submission.py の `--agent soft` が生成する
        #   main.py は**カウンタを一切持たない**ため、`stats` が常に空になり
        #   **soft パッケージは構造的に PASS できない**（不一致0でも FAIL）。
        #   ここで「実際に NN が答えた回数」と「安全ラッパへ落ちた回数」を数える。
        #   ※ 数え方を間違えると縮退を見逃すので、**成功したときだけ nn を増やし、
        #     例外を拾ったら call_fail を増やす**という素直な実装にする。
        mainpy = work / "main.py"
        mtxt = mainpy.read_text(encoding="utf-8")
        tail = (
            "def agent(obs_dict):\n"
            "    try:\n"
            "        return _ptcg_submission_wrapped(obs_dict)\n"
            "    except Exception:\n"
            "        return _ptcg_fallback(obs_dict)\n"
        )
        if tail not in mtxt:
            raise SystemExit(
                "main.py の安全ラッパが想定の形ではない。"
                "上流が変わった可能性があるので黙って続行しない。")
        counted = (
            "_NN_STATS = {'nn': 0, 'call_fail': 0, 'load_fail': 0, 'deck': 0}\n"
            "\n"
            "\n"
            "def agent(obs_dict):\n"
            "    # 名前空間の**最後の callable** が採用される規約なので、\n"
            "    # この定義はファイル末尾に置くこと。\n"
            "    if not hasattr(obs_dict, 'get') or obs_dict.get('select') is None:\n"
            "        _NN_STATS['deck'] += 1\n"
            "        return _read_deck()\n"
            "    try:\n"
            "        out = _ptcg_submission_wrapped(obs_dict)\n"
            "    except Exception:\n"
            "        _NN_STATS['call_fail'] += 1\n"
            "        return _ptcg_fallback(obs_dict)\n"
            "    _NN_STATS['nn'] += 1\n"
            "    return out\n"
        )
        mainpy.write_text(mtxt.replace(tail, counted), encoding="utf-8")
        added.append("main.py (_NN_STATS カウンタを追加)")

        names = sorted(
            str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())
        tmp = dst.with_suffix(".tmp")
        with tarfile.open(tmp, "w:gz") as tf:
            for n in names:
                tf.add(work / n, arcname=n)
        tmp.rename(dst)

    # meta.json を引き継ぐ（verify_packaged_agent.py が agent_kind を読む）
    for cand in (Path(str(src) + ".meta.json"),
                 Path(str(src).replace(".tar.gz", ".meta.json"))):
        if cand.exists():
            meta = json.loads(cand.read_text())
            meta["patched_by"] = "scripts/m3_patch_package.py"
            meta["patch_reason"] = (
                "build_submission.py の --agent soft は ptcg_rl/board_reading/ を"
                "同梱しない。schema v3_5 の features.py はオラクル特徴の import 失敗を"
                "try/except で握りつぶして全ゼロで続行するため、同じ重みでも"
                "パッケージ内では別の方策になる（実測 16.1% の決定が不一致）。")
            meta["patch_added_files"] = added
            meta["patched_sha256"] = sha256(dst)
            Path(str(dst) + ".meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=1))
            break

    print(f"追加: {len(added)} ファイル")
    for a in added:
        print(f"  {a}")
    print(f"出力: {dst}  ({dst.stat().st_size/2**20:.1f} MiB)")
    print(f"sha256: {sha256(dst)}")


if __name__ == "__main__":
    main()
