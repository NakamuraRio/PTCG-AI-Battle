#!/usr/bin/env python
"""Kaggle公開エピソード（他チームリプレイ）を抽出・取得・監査するCLI。

使い方（H0データ監査の順序）:
    # 1) Meta Kaggle CSVから本コンペ分を抽出（Episodes → EpisodeAgents）
    python scripts/collect_episodes.py filter

    # 2) 提出レーティング表を作成し上位を表示
    python scripts/collect_episodes.py leaderboard --top-n 20

    # 3) 上位提出のエピソードJSONを取得（resume対応）
    python scripts/collect_episodes.py download --top-n 10 --per-submission 30

    # 4) チーム別の試合数・勝率・決定数・デッキ分布を監査
    python scripts/collect_episodes.py audit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

DEFAULT_META_DIR = _REPO / "data" / "meta_kaggle"
DEFAULT_OUT_DIR = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle"


def cmd_filter(args: argparse.Namespace) -> None:
    from ptcg_rl.data.kaggle_episodes import (
        filter_episode_agents_csv,
        filter_episodes_csv,
        load_episode_ids,
    )

    meta_dir = Path(args.meta_dir)
    out_meta = Path(args.out_dir) / "meta"
    out_meta.mkdir(parents=True, exist_ok=True)

    episodes_out = out_meta / "episodes.csv"
    n_ep = filter_episodes_csv(
        meta_dir / "Episodes.csv", episodes_out, args.competition_id
    )
    print(f"Episodes: {n_ep} 行を抽出 -> {episodes_out}")

    ids = load_episode_ids(episodes_out)
    agents_out = out_meta / "episode_agents.csv"
    n_ag = filter_episode_agents_csv(
        meta_dir / "EpisodeAgents.csv", ids, agents_out
    )
    print(f"EpisodeAgents: {n_ag} 行を抽出 -> {agents_out}")


def cmd_leaderboard(args: argparse.Namespace) -> None:
    from ptcg_rl.data.kaggle_episodes import (
        build_submission_table,
        top_submissions,
        write_submission_table,
    )

    meta = Path(args.out_dir) / "meta"
    table = build_submission_table(meta / "episode_agents.csv")
    out_csv = meta / "submissions.csv"
    write_submission_table(table, out_csv)
    print(f"提出数: {len(table)} -> {out_csv}\n")
    print(f"{'順位':>4} {'SubmissionId':>14} {'μ':>9} {'試合':>6} {'勝率':>7}")
    for rank, st in enumerate(top_submissions(table, args.top_n), start=1):
        print(
            f"{rank:>4} {st.submission_id:>14} {st.final_score:>9.1f} "
            f"{st.n_episodes:>6} {st.win_rate:>7.3f}"
        )


def cmd_download(args: argparse.Namespace) -> None:
    from ptcg_rl.data.kaggle_episodes import (
        EpisodeDownloader,
        build_submission_table,
        top_submissions,
    )

    meta = Path(args.out_dir) / "meta"
    raw_dir = Path(args.out_dir) / "raw"
    table = build_submission_table(meta / "episode_agents.csv")
    targets: list[int] = []
    seen: set[int] = set()

    if args.submissions_file:
        # 指定submission集合（例: top100_alakazam.json）の全エピソードを取得
        payload = json.loads(Path(args.submissions_file).read_text())
        rows = payload[next(iter(payload))] if isinstance(payload, dict) else payload
        sub_ids = {str(r["submission"]) for r in rows}
        for sid in sub_ids:
            st = table.get(sid)
            if st is None:
                print(f"[download] 警告: submission {sid} が表に無い", flush=True)
                continue
            eps = sorted(st.episode_ids, reverse=True)[: args.per_submission]
            for ep in eps:
                if ep not in seen:
                    seen.add(ep)
                    targets.append(ep)
        print(
            f"指定{len(sub_ids)}提出 × 最新{args.per_submission}試合 = "
            f"{len(targets)} エピソードを取得します -> {raw_dir}"
        )
    else:
        for st in top_submissions(table, args.top_n, args.min_episodes):
            # 最新エピソード優先（現行メタ・改善後の提出を反映）
            eps = sorted(st.episode_ids, reverse=True)[: args.per_submission]
            for ep in eps:
                if ep not in seen:
                    seen.add(ep)
                    targets.append(ep)
        print(
            f"上位{args.top_n}提出 × 最新{args.per_submission}試合 = "
            f"{len(targets)} エピソードを取得します -> {raw_dir}"
        )
    downloader = EpisodeDownloader(
        raw_dir, sleep_sec=args.sleep,
        rate_limit_wait=args.rate_limit_wait,
        max_retries=args.max_retries,
    )
    report = downloader.download_many(targets)
    print(
        f"完了: new={report.downloaded} skip={report.skipped} "
        f"fail={len(report.failed)}"
    )
    if report.failed:
        fail_path = Path(args.out_dir) / "failed_episode_ids.json"
        fail_path.write_text(json.dumps(report.failed))
        print(f"失敗IDを保存: {fail_path}")


def cmd_audit(args: argparse.Namespace) -> None:
    from ptcg_rl.data.kaggle_episodes import (
        audit_episode_dir,
        describe_deck,
        episode_submission_map,
        load_card_names,
    )

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    agents_csv = out_dir / "meta" / "episode_agents.csv"
    sub_map = episode_submission_map(agents_csv) if agents_csv.exists() else {}
    teams, deck_index = audit_episode_dir(raw_dir, sub_map)
    card_csv = _REPO / "data" / "raw" / "JP_Card_Data.csv"
    card_names = load_card_names(card_csv) if card_csv.exists() else {}

    ranked = sorted(
        teams.values(), key=lambda t: t.n_decisions, reverse=True
    )
    print(
        f"{'チーム':<28} {'試合':>5} {'勝率':>7} {'決定数':>8} "
        f"{'決定/試合':>9} {'デッキ種':>8}"
    )
    for ta in ranked:
        per_game = ta.n_decisions / ta.n_episodes if ta.n_episodes else 0.0
        win_rate = ta.n_wins / ta.n_episodes if ta.n_episodes else 0.0
        print(
            f"{ta.team:<28} {ta.n_episodes:>5} {win_rate:>7.3f} "
            f"{ta.n_decisions:>8} {per_game:>9.1f} {len(ta.decks):>8}"
        )

    report = {
        "teams": {
            ta.team: {
                "episodes": ta.n_episodes,
                "wins": ta.n_wins,
                "decisions": ta.n_decisions,
                "decks": dict(ta.decks),
                "submissions": sorted(ta.submissions),
            }
            for ta in ranked
        },
        "deck_index": {fp: list(deck) for fp, deck in deck_index.items()},
        "deck_descriptions": {
            fp: describe_deck(deck, card_names)
            for fp, deck in deck_index.items()
        } if card_names else {},
    }
    report_path = out_dir / "audit_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n監査レポート: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", default=str(DEFAULT_META_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    sub = parser.add_subparsers(dest="command", required=True)

    p_filter = sub.add_parser("filter", help="Meta Kaggle CSVを本コンペで抽出")
    p_filter.add_argument("--competition-id", type=int, default=116727)
    p_filter.set_defaults(func=cmd_filter)

    p_lb = sub.add_parser("leaderboard", help="提出レーティング表を作成")
    p_lb.add_argument("--top-n", type=int, default=20)
    p_lb.set_defaults(func=cmd_leaderboard)

    p_dl = sub.add_parser("download", help="上位提出のエピソードJSONを取得")
    p_dl.add_argument("--top-n", type=int, default=10)
    p_dl.add_argument("--per-submission", type=int, default=30)
    p_dl.add_argument("--min-episodes", type=int, default=5)
    p_dl.add_argument("--sleep", type=float, default=1.0)
    p_dl.add_argument(
        "--rate-limit-wait", type=float, default=30.0,
        help="HTTP 429 を踏んだ時の基準待機秒（試行毎に倍化・Retry-After優先）。"
             "並列DLで一度踏むと連鎖失敗するため、復旧運転では 300〜600 を推奨",
    )
    p_dl.add_argument("--max-retries", type=int, default=3)
    p_dl.add_argument(
        "--submissions-file", default=None,
        help="指定submission集合の全エピソードを取得（top100_alakazam.json等）",
    )
    p_dl.set_defaults(func=cmd_download)

    p_audit = sub.add_parser("audit", help="取得済みエピソードを監査集計")
    p_audit.set_defaults(func=cmd_audit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
