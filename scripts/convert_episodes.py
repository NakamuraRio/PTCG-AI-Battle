#!/usr/bin/env python
"""ダウンロード済みKaggleエピソード → v3互換学習サンプル変換CLI（H1）。

例:
    # 全チーム・全agentを変換
    python scripts/convert_episodes.py

    # Alakazam系デッキ（ケーシィ入り）をプレイしたagentのみ
    python scripts/convert_episodes.py --deck-card ケーシィ

    # 特定チームの勝ち試合のみ
    python scripts/convert_episodes.py --teams "THIRD PTCG Club" --winners-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

DEFAULT_EPISODES = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw"
DEFAULT_OUT = _REPO / "data" / "human_replay" / "pokemon-tcg-ai-battle"
CARD_CSV = _REPO / "data" / "raw" / "JP_Card_Data.csv"


def _card_ids_by_keyword(keyword: str) -> set[int]:
    from ptcg_rl.data.kaggle_episodes import load_card_names

    names = load_card_names(CARD_CSV)
    ids = {cid for cid, name in names.items() if keyword in name}
    if not ids:
        raise SystemExit(f"カード名に『{keyword}』を含むカードが見つかりません")
    print(f"デッキフィルタ: 『{keyword}』 -> card IDs {sorted(ids)}")
    return ids


def _build_approved_agents(
    submissions_file: str, agents_csv: str
) -> set[tuple[int, int]]:
    """承認submission集合が打った (episode_id, agent_index) を列挙する。"""
    import json as _json

    from ptcg_rl.data.kaggle_episodes import episode_submission_map

    payload = _json.loads(Path(submissions_file).read_text())
    rows = payload[next(iter(payload))] if isinstance(payload, dict) else payload
    approved = {str(r["submission"]) for r in rows}
    ep_sub = episode_submission_map(agents_csv)  # ep -> {idx: submission}
    return {
        (ep, idx)
        for ep, idx_map in ep_sub.items()
        for idx, sub in idx_map.items()
        if sub in approved
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-dir", default=str(DEFAULT_EPISODES))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--teams", default=None,
        help="カンマ区切り。指定チームのプレイのみ学習対象",
    )
    parser.add_argument(
        "--deck-card", default=None,
        help="この名前を含むカードをデッキに持つagentのみ（例: ケーシィ）",
    )
    parser.add_argument("--winners-only", action="store_true")
    parser.add_argument(
        "--submissions-file", default=None,
        help="このsubmission集合が打った側の決定のみ採用（top100_alakazam.json等）",
    )
    parser.add_argument(
        "--episode-agents-csv",
        default=str(_REPO / "data" / "episodes" / "pokemon-tcg-ai-battle"
                    / "meta" / "episode_agents.csv"),
        help="submissions-file使用時のepisode→submission対応表",
    )
    parser.add_argument("--shard-size", type=int, default=20000)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--history-events", type=int, default=96)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from ptcg_rl.data.episode_convert import convert_dir

    teams = (
        {t.strip() for t in args.teams.split(",") if t.strip()}
        if args.teams else None
    )
    required = (
        _card_ids_by_keyword(args.deck_card) if args.deck_card else None
    )
    approved_agents = None
    if args.submissions_file:
        approved_agents = _build_approved_agents(
            args.submissions_file, args.episode_agents_csv
        )
        print(f"承認agent数: {len(approved_agents)}（承認submission限定）")
    report = convert_dir(
        episode_dir=args.episodes_dir,
        out_dir=args.out_dir,
        teams=teams,
        required_card_ids=required,
        winners_only=args.winners_only,
        approved_agents=approved_agents,
        shard_size=args.shard_size,
        max_episodes=args.max_episodes,
        history_events=args.history_events,
        overwrite=args.overwrite,
    )
    print(
        f"完了: episodes {report.episodes_converted}変換 / "
        f"{report.episodes_skipped}フィルタ除外 / {report.episodes_failed}失敗, "
        f"samples={report.samples}, shards={report.shards} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
