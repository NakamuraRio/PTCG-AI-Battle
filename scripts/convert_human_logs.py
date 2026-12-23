#!/usr/bin/env python
"""チームメイト本人の112試合ログ → soft_distill_v3 互換サンプルへの変換（H1/T1）。

**なぜ `convert_dir` をそのまま使えないか**（3点とも実測。README §1 F3/F10）:

| 問題 | 対処 |
|---|---|
| ファイル名が `episode-<時刻>-<連番>-<相手キー>-replay.json` で、`convert_dir` の | 独自のファイル走査を書く |
| 走査は `stem.isdigit()` で弾く（Kaggle公開エピソードは `81487460.json`） | |
| `info` が空 → `episode_id` が全試合 **0**。試合単位分割が壊れる | ファイル名の時刻から決定的に採番 |
| `teams=['?','?']` → 対面の層別集計ができない | ファイル名の相手キーを `TeamNames` へ入れる |

**本人席の同定**: デッキ多重集合が `decks/HydrapplePathA/deck.csv` と **60/60 完全一致**
する席。閾値方式（min_overlap）は使わない — ミラー戦で相手も 50/60 一致するため、
閾値は「たまたま通る」余地を残す。実測では厳密一致が全112試合で一意に決まり
（本人60・相手は最大50）、曖昧さがゼロである。両席一致・どちらも不一致は即 FAIL。

**凍結コードを一切改変しない方法**: `episode_convert.convert_episode` は
`episode["info"]` の `EpisodeId` / `TeamNames` を読む。変換前にこの2つを
**注入**することで、凍結側 (`src/ptcg_rl/**`) に手を入れずに game_id と opponent を
正しく通す。

**T1-b: 教師スコアの捕捉（無いと黙って別モデルになる）**
`convert_episode` は hard-label なので `teacher_scores` を持たない。ところが
`model.py::_apply_teacher_residual` は `residual_teacher=True` かつ
`teacher_scores is None` のとき、**ゲート無しの重みでは例外を出さず**
教師バイアス `alpha*t_norm` を外した純粋Δをそのまま返す。土台 `g2/base_delta0.pt`
はゲート無しなので、このまま学習すると**エラーゼロで「教師を持たない別モデル」**が
でき、推論（`SoftDistillPolicy(teacher=...)`）と学習で別の関数になる。
そこで各決定に教師ルールベースを通し、`SoftDistillPolicy.__call__` と**同じ経路**で
`last_option_scores` を記録して `teacher_scores` に入れる。

教師の呼び方の制約（守らないと教師自身の判断が壊れる）:
  - **全決定を順番に**呼ぶ（`pre_turn_log` 等の簿記が呼び出し列に依存する）
  - **試合ごとに別モジュールインスタンス**（簿記がモジュール全域変数）

出力: `data/human_replay/pathA_user112/shard_*.pt` + `manifest.json`

使い方:
  PTCG_SDK_DIR=engine_seeded/sdk .venv/bin/python scripts/convert_human_logs.py --overwrite
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

FILENAME_RE = re.compile(
    r"^episode-(?P<ts>\d{8}T\d{6})-(?P<seq>\d{4})-(?P<opp>.+)-replay\.json$"
)

# SelectContext の int → 名前（`scripts/render_replay_html.py` と同じ対応表）
CTX_NAME = {
    0: "MAIN", 1: "SETUP_ACTIVE", 2: "SETUP_BENCH", 3: "SWITCH",
    4: "TO_ACTIVE", 5: "TO_BENCH", 7: "TO_HAND", 8: "DISCARD",
    9: "TO_DECK", 13: "DAMAGE_COUNTER", 15: "DAMAGE",
    21: "ATTACH_FROM", 22: "ATTACH_TO", 30: "DISCARD_ENERGY",
    34: "SKILL_ORDER", 38: "DRAW_COUNT", 41: "IS_FIRST",
}

HUMAN_TEAM = "human"

RULEBASE_REL = "HydrapplePathA/rulebase"
_rb_counter = 0


def load_rulebase_fresh():
    """教師ルールベースを**毎回新しいモジュール実体**として読み込む。

    ルールベースは `pre_turn_log` / `use_support` 等の簿記をモジュール全域変数で
    持つ。試合をまたいで使い回すと前の試合の簿記が残り、教師の判断そのものが
    壊れる（＝記録した teacher_scores が本番の教師と別物になる）。
    `id()` は解放後に再利用されうるので、単調増加カウンタで名前を一意にする。
    """
    import importlib.util

    global _rb_counter
    rb = _REPO / "decks" / RULEBASE_REL
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise SystemExit(f"FAIL: {rb}/rule_agent_*.py が無い")
    old = os.getcwd()
    os.chdir(rb)          # rule_agent は cwd の deck.csv を読む
    try:
        _rb_counter += 1
        name = f"_rb_human_conv_{_rb_counter}"
        spec = importlib.util.spec_from_file_location(name, cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)
    return mod


def _rate(hit: int, total: int) -> float:
    return round(hit / total, 6) if total else float("nan")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deck(path: Path) -> tuple[int, ...]:
    ids = [int(x) for x in path.read_text().split()]
    if len(ids) != 60:
        raise ValueError(f"{path}: 60枚でない（{len(ids)}枚）")
    return tuple(sorted(ids))


def extract_archive(archive: Path, raw_dir: Path) -> Path:
    """アーカイブを展開し、リプレイJSONの入ったディレクトリを返す。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not any(raw_dir.rglob("*-replay.json")):
        with tarfile.open(archive, "r:xz") as tf:
            tf.extractall(raw_dir)
    dirs = {p.parent for p in raw_dir.rglob("*-replay.json")}
    if len(dirs) != 1:
        raise SystemExit(f"FAIL: リプレイの入ったディレクトリが{len(dirs)}個: {dirs}")
    return dirs.pop()


def game_id_from_name(ts: str) -> int:
    """`20260808T182057` → `20260808182057`。決定的で、時刻順に単調増加する。"""
    return int(ts.replace("T", ""))


def convert(
    episode_dir: Path,
    deck: tuple[int, ...],
    out_dir: Path,
    shard_size: int,
    archive_sha: str,
    overwrite: bool,
    teacher_scores_enabled: bool = True,
    max_games: int | None = None,
) -> dict:
    from ptcg_rl.data.episode_convert import (
        SCHEMA_VERSION_HUMAN, convert_episode, episode_meta, iter_decisions,
    )
    from ptcg_rl.soft_distill_v3 import features as V3
    import numpy as np
    import torch

    files = sorted(episode_dir.glob("*-replay.json"))
    if max_games is not None:
        files = files[:max_games]
    if not files:
        raise SystemExit(f"FAIL: {episode_dir} にリプレイが無い")

    existing = sorted(out_dir.glob("shard_*.pt")) if out_dir.exists() else []
    if existing and not overwrite:
        raise SystemExit(f"FAIL: {out_dir} に既存shard。--overwrite を明示せよ")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in existing:
        p.unlink()

    samples: list[dict] = []
    game_ids: list[int] = []
    seen_ids: dict[int, str] = {}
    opp_games: Counter[str] = Counter()
    ctx_counts: Counter[str] = Counter()
    seat_counts: Counter[int] = Counter()
    agree_total: Counter[str] = Counter()
    agree_hit: Counter[str] = Counter()
    agree_set_hit: Counter[str] = Counter()
    agree_ordered_hit: Counter[str] = Counter()
    teacher_failures: list[str] = []
    wins = losses = draws = 0

    for path in files:
        m = FILENAME_RE.match(path.name)
        if m is None:
            raise SystemExit(f"FAIL: 想定外のファイル名 {path.name}")
        gid = game_id_from_name(m["ts"])
        if gid in seen_ids:
            # 採番が衝突すると試合単位分割が静かに壊れる。黙って通さない。
            raise SystemExit(
                f"FAIL: game_id {gid} が衝突 ({seen_ids[gid]} と {path.name})"
            )
        seen_ids[gid] = path.name
        opponent = m["opp"]

        with open(path, encoding="utf-8") as f:
            episode = json.load(f)

        # --- 本人席の同定（厳密一致・一意でなければ即 FAIL） -----------------
        meta0 = episode_meta(episode)
        hits = [i for i in (0, 1) if meta0.decks[i] == deck]
        if len(hits) != 1:
            overlaps = [
                (len(list((Counter(d) & Counter(deck)).elements())) if d else None)
                for d in meta0.decks
            ]
            raise SystemExit(
                f"FAIL: {path.name} の本人席が一意に決まらない "
                f"(exact一致席={hits} / 60枚中の重なり={overlaps})"
            )
        agent = hits[0]
        seat_counts[agent] += 1

        # --- 凍結コードを触らずに game_id / opponent を通す（info注入） ------
        teams = ["", ""]
        teams[agent] = HUMAN_TEAM
        teams[1 - agent] = opponent
        episode["info"] = {"EpisodeId": gid, "TeamNames": teams}

        decisions = list(iter_decisions(episode, agent))
        ep_samples = convert_episode(episode, (agent,))
        if len(ep_samples) != len(decisions):
            raise SystemExit(
                f"FAIL: {path.name} 決定数不整合 "
                f"({len(ep_samples)} != {len(decisions)})"
            )
        # 決定文脈は select.context（候補ごとに同値）。集計と層別報告に使う。
        for s, dec in zip(ep_samples, decisions):
            ctx = int(dec.observation["select"].get("context", 0) or 0)
            s["select_context"] = ctx
            s["select_context_name"] = CTX_NAME.get(ctx, f"CTX_{ctx}")
            ctx_counts[s["select_context_name"]] += 1

        # --- T1-b: 教師スコアの捕捉（試合ごとに新インスタンス・全決定を順番に） ---
        if teacher_scores_enabled:
            teacher = load_rulebase_fresh()
            for s, dec in zip(ep_samples, decisions):
                out = teacher.agent(dec.observation)
                scores = list(teacher.last_option_scores)
                n = len(s["candidate_type_ids"])
                if len(scores) != n:
                    # 空になるのは提出用セーフティラッパが例外を握り潰した印。
                    # 黙って通すと data.py が後段で落ちるだけなので、ここで
                    # 「どの決定か」を添えて止める。
                    teacher_failures.append(
                        f"{path.name} dec{dec.decision_index} "
                        f"ctx={s['select_context_name']} "
                        f"len(scores)={len(scores)} != n_cand={n}"
                    )
                    continue
                s["teacher_scores"] = np.asarray(scores, dtype=np.float32)
                # 推論時 `SoftDistillPolicy` は selected に**教師の選択**を入れる。
                # 学習時の selected は人間ラベルなので、教師側は別キーで残す
                # （count バイアスの検証と、教師一致率の集計に使う）。
                s["teacher_selected"] = [int(x) for x in out]
                agree_total[s["select_context_name"]] += 1
                if out and s["selected"] and int(out[0]) == int(s["selected"][0]):
                    agree_hit[s["select_context_name"]] += 1
                if (sorted(int(x) for x in out)
                        == sorted(int(x) for x in s["selected"])):
                    agree_set_hit[s["select_context_name"]] += 1
                # ordered=順序込みの完全一致。**本ラインの標準定義**（親の実測
                # 46.40% を再現するのはこれ。first/set は複数選択の文脈で
                # 別の値になるため、来歴ファイルに素の名前で置いてはならない）
                if ([int(x) for x in out] == [int(x) for x in s["selected"]]):
                    agree_ordered_hit[s["select_context_name"]] += 1

        samples.extend(ep_samples)
        game_ids.append(gid)
        opp_games[opponent] += 1
        r_me, r_op = meta0.rewards[agent], meta0.rewards[1 - agent]
        if r_me > r_op:
            wins += 1
        elif r_me < r_op:
            losses += 1
        else:
            draws += 1

    if len(set(game_ids)) != len(files):
        raise SystemExit(
            f"FAIL: game_id が {len(set(game_ids))}種 / 試合 {len(files)}件"
        )

    deck_fps = {s["deck_fp"] for s in samples}
    if len(deck_fps) != 1:
        raise SystemExit(f"FAIL: deck_fp が単一でない: {deck_fps}")

    if teacher_scores_enabled:
        if teacher_failures:
            head = "\n  ".join(teacher_failures[:10])
            raise SystemExit(
                f"FAIL: 教師スコアの長さ不一致 {len(teacher_failures)}件。"
                f"教師が例外を握り潰している疑い。先頭10件:\n  {head}"
            )
        missing = [s for s in samples if "teacher_scores" not in s]
        if missing:
            raise SystemExit(f"FAIL: teacher_scores 未付与 {len(missing)}件")

    # 中身が変わっていないことを後から機械的に言えるようにする指紋。
    # manifest にキーを足しただけの再変換で、この値が動いてはならない。
    content = hashlib.sha256()
    for s in samples:
        content.update(str(s["game_id"]).encode())
        content.update(str(s["decision_index"]).encode())
        content.update(str(list(s["selected"])).encode())
        content.update(str(list(s.get("teacher_selected", []))).encode())
        content.update(np.asarray(s["candidate_type_ids"]).tobytes())
        content.update(np.asarray(s.get("teacher_scores", []),
                                  dtype=np.float32).tobytes())
    samples_sha256 = content.hexdigest()

    # --- shard 書き出し（atomic） ---------------------------------------
    n_shards = 0
    for start in range(0, len(samples), shard_size):
        chunk = samples[start:start + shard_size]
        p = out_dir / f"shard_{n_shards:04d}.pt"
        tmp = p.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_VERSION_HUMAN, "samples": chunk}, tmp)
        os.replace(tmp, p)
        print(f"[convert] {p} samples={len(chunk)}", flush=True)
        n_shards += 1

    manifest = {
        "schema": SCHEMA_VERSION_HUMAN,
        "feature_schema": V3.SCHEMA_VERSION,
        "global_dim": int(V3.GLOBAL_DIM_V3),
        "source_archive": "data/hydrapple_human_logs_20260811.tar.xz",
        "source_archive_sha256": archive_sha,
        "source_dir": str(episode_dir),
        "deck_csv": "decks/HydrapplePathA/deck.csv",
        "deck_fp": sorted(deck_fps)[0],
        "games": len(game_ids),
        "samples": len(samples),
        "shards": n_shards,
        "opponent_breakdown": dict(opp_games.most_common()),
        "context_breakdown": dict(ctx_counts.most_common()),
        "record": {"win": wins, "loss": losses, "draw": draws},
        "human_seat_distribution": {str(k): v for k, v in sorted(seat_counts.items())},
        "game_ids": sorted(game_ids),
        "game_ids_sha256": hashlib.sha256(
            json.dumps(sorted(game_ids)).encode()
        ).hexdigest(),
        "samples_sha256": samples_sha256,
        "excluded_decisions": 0,  # 同梱 README のミス申告は0件（_exclude/ 無し）
        "teacher": {
            # ★この来歴ファイルを後から読む人へ: 一致率は3定義あり、複数選択の
            # 文脈（TO_HAND / DISCARD 等）で値が食い違う。**本ラインの標準は
            # ordered（順序込みの完全一致）**で、親の独立実測 46.40% を再現する
            # のはこれ。first / set は診断用の参考値であり、これらを「この人間
            # ログの一致率」として引用してはならない。
            "AGREEMENT_DEFINITION_NOTE": (
                "本ライン標準は ordered（順序込み完全一致・全体46.40%）。"
                "first/set は参考値であり引用不可。"
            ),
            "agree_definition_standard": "ordered",
            "enabled": teacher_scores_enabled,
            "rulebase": f"decks/{RULEBASE_REL}/rule_agent_hydrapple_patha.py",
            "failures": len(teacher_failures),
            # --- 標準定義（ordered） ---
            "agree_ordered_overall": _rate(sum(agree_ordered_hit.values()),
                                           sum(agree_total.values())),
            "agree_ordered_by_context": {
                k: _rate(agree_ordered_hit[k], agree_total[k])
                for k, _ in agree_total.most_common()
            },
            # --- 参考値（引用不可） ---
            "agree_first_overall": _rate(sum(agree_hit.values()),
                                         sum(agree_total.values())),
            "agree_set_overall": _rate(sum(agree_set_hit.values()),
                                       sum(agree_total.values())),
            "agree_first_by_context": {
                k: _rate(agree_hit[k], agree_total[k])
                for k, _ in agree_total.most_common()
            },
            "agree_set_by_context": {
                k: _rate(agree_set_hit[k], agree_total[k])
                for k, _ in agree_total.most_common()
            },
            "n_by_context": dict(agree_total.most_common()),
        },
    }
    mp = out_dir / "manifest.json"
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, mp)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="data/hydrapple_human_logs_20260811.tar.xz")
    ap.add_argument("--raw-dir", default="data/human_replay/_raw_user112")
    ap.add_argument("--deck", default="decks/HydrapplePathA/deck.csv")
    ap.add_argument("--out", default="data/human_replay/pathA_user112")
    ap.add_argument("--shard-size", type=int, default=4096)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-teacher", action="store_true",
                    help="教師スコアを付けない（検証用。学習には使えない）")
    ap.add_argument("--max-games", type=int, default=None, help="スモーク用")
    args = ap.parse_args()

    # 教師ルールベースは cg.api を import する。SDK の場所を明示しておく。
    os.environ.setdefault("PTCG_SDK_DIR", str(_REPO / "engine_seeded" / "sdk"))

    archive = Path(args.archive)
    archive_sha = sha256_file(archive)
    episode_dir = extract_archive(archive, Path(args.raw_dir))
    deck = load_deck(Path(args.deck))

    manifest = convert(
        episode_dir=episode_dir,
        deck=deck,
        out_dir=Path(args.out),
        shard_size=args.shard_size,
        archive_sha=archive_sha,
        overwrite=args.overwrite,
        teacher_scores_enabled=not args.no_teacher,
        max_games=args.max_games,
    )
    print("\n===== manifest =====")
    for k in ("games", "samples", "shards", "deck_fp", "record",
              "human_seat_distribution", "game_ids_sha256"):
        print(f"  {k}: {manifest[k]}")
    print(f"  opponent: {manifest['opponent_breakdown']}")
    print(f"  context : {manifest['context_breakdown']}")
    t = manifest["teacher"]
    print("\n===== 教師スコア（T1-b） =====")
    print(f"  長さ不一致: {t['failures']} 件")
    print(f"  教師 vs 人間 一致率【標準=ordered】 {t['agree_ordered_overall']:.4f}"
          f"   （参考: first={t['agree_first_overall']:.4f} "
          f"set={t['agree_set_overall']:.4f}・引用不可）")
    for ctx, n in t["n_by_context"].items():
        print(f"    {ctx:<16} n={n:<6} "
              f"ordered={t['agree_ordered_by_context'][ctx]:.4f}  "
              f"(参考 first={t['agree_first_by_context'][ctx]:.4f} "
              f"set={t['agree_set_by_context'][ctx]:.4f})")


if __name__ == "__main__":
    main()
