#!/usr/bin/env python
"""Kaggle 上位提出のデッキアーキタイプ国勢調査。

目的:
    「上位層はどのアーキタイプを使っているか」「そのアーキで教師データが何試合
    集まるか」を提出(Submission)単位で棚卸しし、新デッキ BC 量産の go/no-go
    判断表を作る。

方法:
    1. meta/submissions.csv から提出ごとの μ(FinalScore)/試合数を読む。
    2. meta/episode_agents.csv から EpisodeId -> {Index: SubmissionId} を作る。
    3. DL 済み raw/*.json のうち「まだ標本の足りない提出」を含むものだけを
       パースして 60 枚デッキリストを取る（提出=固定エージェントなのでデッキも固定）。
    4. カードメタ(JP_Card_Data.csv)の ルール/進化段階/HP から主軸 ex を推定し、
       アーキタイプ名を機械的に決める。
    5. アーキタイプごとに「承認条件を満たす提出数」「DL 可能な総試合数」
       「決定数見積り」を集計する。

使い方:
    .venv/bin/python scripts/deck_archetype_census.py \
        --mu-min 1177 --min-episodes 20 \
        --out data/episodes/pokemon-tcg-ai-battle/archetype_census.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ptcg_rl.data.kaggle_episodes import (  # noqa: E402
    count_decisions,
    deck_fingerprint,
    extract_decklists,
)

DECK_SIZE = 60
# 主軸候補の優先度（大きいほど「そのデッキの顔」になりやすい）
RULE_PRIORITY = {"メガシンカex": 3, "ex": 2}
STAGE_PRIORITY = {"ポケモン/2進化": 2, "ポケモン/1進化": 1, "ポケモン/たね": 0}


# ---------------------------------------------------------------------------
# カードメタ
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CardMeta:
    cid: int
    name: str
    stage: str
    rule: str
    hp: int
    pre: str = ""  # 進化前のカード名（たね/非進化は ""）

    @property
    def is_pokemon(self) -> bool:
        return self.stage.startswith("ポケモン/")

    @property
    def is_ex(self) -> bool:
        return self.rule in RULE_PRIORITY


def load_card_meta(card_csv: Path) -> dict[int, CardMeta]:
    out: dict[int, CardMeta] = {}
    with open(card_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_id = row["カード ID"]
            if not raw_id.isdigit():
                continue
            try:
                hp = int(row["HP"])
            except (TypeError, ValueError):
                hp = 0
            cid = int(raw_id)
            pre = row.get("進化前") or ""
            out[cid] = CardMeta(
                cid=cid,
                name=row["カード名"],
                stage=row["ポケモンの進化の段階/エネルギー・トレーナーズの種類"],
                rule=row["ルール"],
                hp=hp,
                pre="" if pre in ("n/a", "") else pre,
            )
    return out


def _base_name(name: str) -> str:
    """「リザードンex」「メガリザードンex」→「リザードン」に寄せた素の名前。"""
    n = name
    for suffix in ("ex",):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n.strip()


def archetype_of(
    deck: tuple[int, ...], cards: dict[int, CardMeta], min_copies: int = 2
) -> tuple[str, str, list[str]]:
    """デッキの主軸ポケモンからアーキタイプ名を機械的に決める。

    人間のデッキ命名に寄せるための3規則:
      1. **終端のみ**: そのデッキ内に「自分を進化前に持つカード」がある下級
         （ノコッチ/ケーシィ等）は候補から除く。
      2. **枚数下限**: `min_copies` 未満の 1〜2枚採用は tech 枠として除く
         （1枚差しのキチキギスex でデッキ名が乗っ取られるのを防ぐ）。
      3. **スコア順**: (採用枚数, HP, 進化段階, メガ/ex) の辞書式降順。

    Returns:
        (primary=主軸1体, pair=主軸2体を正規化(五十音順)した名前, 候補の説明)
    """
    counts = Counter(deck)
    metas = {
        cid: cards[cid]
        for cid in counts
        if cid in cards and cards[cid].is_pokemon
    }
    # 進化前カラムから「進化先がデッキ内にある下級」を集める
    pres = {m.pre for m in metas.values() if m.pre}
    non_terminal = {m.name for m in metas.values() if m.name in pres}

    def score(cid: int) -> tuple[int, int, int, int]:
        """枚数 × HP を主スコアにする。

        「4枚採用の低HPサポート枠（マシマシラ等）」より「3枚採用の大型ex」を
        デッキの顔として拾うため。同点は進化段階→ex→枚数で割る。
        """
        m = metas[cid]
        return (
            counts[cid] * m.hp,
            STAGE_PRIORITY.get(m.stage, 0),
            RULE_PRIORITY.get(m.rule, 0),
            counts[cid],
        )

    cands = [
        cid
        for cid in metas
        if metas[cid].name not in non_terminal and counts[cid] >= min_copies
    ]
    if not cands:  # 全部 1枚採用のような極端な構築
        cands = [cid for cid in metas if metas[cid].name not in non_terminal]
    if not cands:
        cands = list(metas)
    if not cands:
        return "unknown", "unknown", []

    cands.sort(key=lambda cid: (score(cid), metas[cid].name), reverse=True)
    detail = [
        f"{metas[cid].name}x{counts[cid]}({metas[cid].hp}HP"
        f"{'/' + metas[cid].rule if metas[cid].rule != 'n/a' else ''})"
        for cid in cands[:6]
    ]
    primary = _base_name(metas[cands[0]].name)
    picked: list[str] = []
    for cid in cands:
        b = _base_name(metas[cid].name)
        if b not in picked:
            picked.append(b)
        if len(picked) >= 2:
            break
    pair = "+".join(sorted(picked))
    return primary, pair, detail


# ---------------------------------------------------------------------------
# メタデータ読み込み
# ---------------------------------------------------------------------------
@dataclass
class SubRow:
    sid: str
    mu: float
    episodes: int
    win_rate: float


def load_submissions(path: Path) -> dict[str, SubRow]:
    out: dict[str, SubRow] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                mu = float(row["FinalScore"])
            except ValueError:
                continue
            out[row["SubmissionId"]] = SubRow(
                sid=row["SubmissionId"],
                mu=mu,
                episodes=int(row["Episodes"]),
                win_rate=float(row["WinRate"]),
            )
    return out


def load_sub_episodes(path: Path, sids: set[str]) -> dict[str, set[int]]:
    """SubmissionId -> その提出が出場した EpisodeId 集合（sids のみ）。"""
    out: dict[str, set[int]] = {s: set() for s in sids}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        i_ep = header.index("EpisodeId")
        i_sub = header.index("SubmissionId")
        for row in reader:
            try:
                sid = row[i_sub]
            except IndexError:
                continue
            if sid in out:
                try:
                    out[sid].add(int(row[i_ep]))
                except ValueError:
                    continue
    return out


def load_ep_sub_map(
    path: Path, keep: set[int]
) -> dict[int, dict[int, str]]:
    """EpisodeId -> {Index: SubmissionId}。keep に含まれる EpisodeId のみ保持。"""
    out: dict[int, dict[int, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        i_ep = header.index("EpisodeId")
        i_idx = header.index("Index")
        i_sub = header.index("SubmissionId")
        for row in reader:
            try:
                ep = int(row[i_ep])
            except (ValueError, IndexError):
                continue
            if ep not in keep:
                continue
            out.setdefault(ep, {})[int(row[i_idx])] = row[i_sub]
    return out


# ---------------------------------------------------------------------------
# エピソードパース（並列）
# ---------------------------------------------------------------------------
def _parse_one(path_str: str):
    path = Path(path_str)
    try:
        with open(path, encoding="utf-8") as f:
            ep = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    try:
        teams = ep["info"]["TeamNames"]
        decks = extract_decklists(ep)
        decisions = count_decisions(ep)
        rewards = ep.get("rewards") or [0, 0]
    except (KeyError, TypeError, IndexError):
        return None
    return {
        "ep_id": int(path.stem) if path.stem.isdigit() else -1,
        "teams": teams,
        "decks": [list(d) if d else None for d in decks],
        "decisions": decisions,
        "rewards": [r if r is not None else 0 for r in rewards],
    }


@dataclass
class SubAudit:
    sid: str
    team: str = "?"
    fps: Counter = field(default_factory=Counter)
    n_sampled: int = 0
    decisions: list[int] = field(default_factory=list)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/episodes/pokemon-tcg-ai-battle")
    ap.add_argument("--cards", default="data/raw/JP_Card_Data.csv")
    ap.add_argument("--samples-per-sub", type=int, default=3)
    ap.add_argument("--mu-min", type=float, default=1177.0,
                    help="承認条件の μ 下限（Step1 の上位100下限）")
    ap.add_argument("--min-episodes", type=int, default=20,
                    help="承認条件の最小試合数")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--from-cache", default=None,
                    help="既存 census JSON の submissions/deck_index を再利用し"
                         "ラベル付けと集計だけやり直す（エピソード再パースなし）")
    ap.add_argument("--group-by", choices=["primary", "pair"], default="primary",
                    help="集計キー: primary=主軸1体 / pair=主軸2体")
    args = ap.parse_args()

    base = Path(args.base)
    raw = base / "raw"
    cards = load_card_meta(Path(args.cards))
    subs = load_submissions(base / "meta/submissions.csv")
    print(f"[census] cards={len(cards)} submissions={len(subs)}", flush=True)

    deck_index: dict[str, tuple[int, ...]] = {}
    if args.from_cache:
        cached = json.loads(Path(args.from_cache).read_text())
        deck_index = {fp: tuple(d) for fp, d in cached["deck_index"].items()}
        base_rows = cached["submissions"]
        print(
            f"[census] from cache: {len(base_rows)} subs / "
            f"{len(deck_index)} builds",
            flush=True,
        )
    else:
        files = {int(p.stem): p for p in raw.glob("*.json") if p.stem.isdigit()}
        print(f"[census] raw episodes={len(files)}", flush=True)

        ep_sub = load_ep_sub_map(base / "meta/episode_agents.csv", set(files))
        print(f"[census] mapped episodes={len(ep_sub)}", flush=True)

        # 標本が足りない提出を含むファイルだけ貪欲に選ぶ（28GB 全パースを避ける）
        need = Counter()
        chosen: list[Path] = []
        for ep_id in sorted(files, reverse=True):  # 新しい試合を優先
            sids = ep_sub.get(ep_id, {})
            if not sids:
                continue
            if any(need[s] < args.samples_per_sub for s in sids.values()):
                chosen.append(files[ep_id])
                for s in sids.values():
                    need[s] += 1
        print(
            f"[census] submissions in raw={len(need)} "
            f"files to parse={len(chosen)}",
            flush=True,
        )

        audits: dict[str, SubAudit] = {}
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            paths = [str(p) for p in chosen]
            for res in pool.map(_parse_one, paths, chunksize=8):
                done += 1
                if done % 500 == 0:
                    print(f"[census] parsed {done}/{len(chosen)}", flush=True)
                if res is None:
                    continue
                for i, sid in ep_sub.get(res["ep_id"], {}).items():
                    if i >= len(res["decks"]) or res["decks"][i] is None:
                        continue
                    a = audits.get(sid)
                    if a is None:
                        a = audits[sid] = SubAudit(sid=sid)
                    if i < len(res["teams"]):
                        a.team = res["teams"][i]
                    deck = tuple(res["decks"][i])
                    fp = deck_fingerprint(deck)
                    a.fps[fp] += 1
                    a.n_sampled += 1
                    deck_index[fp] = deck
                    if i < len(res["decisions"]):
                        a.decisions.append(res["decisions"][i])

        base_rows = []
        for sid, a in audits.items():
            fp, n_fp = a.fps.most_common(1)[0]
            base_rows.append({
                "submission": sid,
                "team": a.team,
                "fingerprint": fp,
                "deck_consistency": n_fp / a.n_sampled,
                "n_sampled": a.n_sampled,
                "avg_decisions": (
                    sum(a.decisions) / len(a.decisions) if a.decisions else 0.0
                ),
            })

    # 提出 -> アーキタイプ（ラベル付けはキャッシュ利用時も必ずやり直す）
    fp_arch = {fp: archetype_of(deck, cards) for fp, deck in deck_index.items()}
    rows = []
    for b in base_rows:
        s = subs.get(b["submission"])
        if s is None:
            continue
        primary, pair, detail = fp_arch[b["fingerprint"]]
        rows.append({
            "submission": b["submission"],
            "team": b["team"],
            "mu": s.mu,
            "episodes": s.episodes,
            "win_rate": s.win_rate,
            "archetype": primary if args.group_by == "primary" else pair,
            "primary": primary,
            "pair": pair,
            "fingerprint": b["fingerprint"],
            "deck_consistency": b["deck_consistency"],
            "n_sampled": b["n_sampled"],
            "avg_decisions": b["avg_decisions"],
            "key_cards": detail,
        })
    rows.sort(key=lambda r: -r["mu"])

    # μ しきい値の参考値
    ranked = sorted(
        (s for s in subs.values() if s.episodes >= args.min_episodes),
        key=lambda s: -s.mu,
    )
    thresholds = {
        f"top{n}": (ranked[n - 1].mu if len(ranked) >= n else None)
        for n in (10, 30, 50, 100, 200, 300, 500)
    }

    # μ 順位（min_episodes を満たす全提出の中での順位）を各行に付ける
    rank_of = {
        s.sid: i + 1 for i, s in enumerate(ranked)
    }
    for r in rows:
        r["rank"] = rank_of.get(r["submission"])

    # 既 DL 済み試合数（承認提出の episode_id ∩ raw/*.json）
    approved = {
        r["submission"]
        for r in rows
        if r["mu"] >= args.mu_min and r["episodes"] >= args.min_episodes
    }
    raw_ids = {int(p.stem) for p in raw.glob("*.json") if p.stem.isdigit()}
    sub_eps = load_sub_episodes(base / "meta/episode_agents.csv", approved)
    print(
        f"[census] approved={len(approved)} raw_on_disk={len(raw_ids)}",
        flush=True,
    )

    # アーキタイプ集計（承認条件を満たす提出のみ）
    agg: dict[str, dict] = defaultdict(
        lambda: {
            "n_subs": 0,
            "episodes": 0,
            "mus": [],
            "win_rates": [],
            "teams": set(),
            "fingerprints": Counter(),
            "decisions": [],
            "pairs": Counter(),
            "bands": Counter(),
            "have": 0,
        }
    )
    for r in rows:
        rk = r.get("rank")
        if rk is not None:
            for n in (50, 100, 200, 300):
                if rk <= n:
                    agg[r["archetype"]]["bands"][f"top{n}"] += 1
        if r["mu"] < args.mu_min or r["episodes"] < args.min_episodes:
            continue
        g = agg[r["archetype"]]
        g["n_subs"] += 1
        g["episodes"] += r["episodes"]
        g["mus"].append(r["mu"])
        g["win_rates"].append(r["win_rate"])
        g["teams"].add(r["team"])
        g["fingerprints"][r["fingerprint"]] += 1
        g["pairs"][r["pair"]] += 1
        g["have"] += len(sub_eps.get(r["submission"], set()) & raw_ids)
        if r["avg_decisions"]:
            g["decisions"].append(r["avg_decisions"])

    arch_rows = []
    for arch, g in agg.items():
        if not g["mus"]:
            continue
        dec = (
            sum(g["decisions"]) / len(g["decisions"]) if g["decisions"] else 75.0
        )
        arch_rows.append({
            "archetype": arch,
            "n_submissions": g["n_subs"],
            "n_teams": len(g["teams"]),
            "total_episodes": g["episodes"],
            "episodes_on_disk": g["have"],
            "episodes_to_download": g["episodes"] - g["have"],
            "est_download_gb": round((g["episodes"] - g["have"]) * 4.5 / 1024, 1),
            "est_decisions": int(g["episodes"] * dec),
            "avg_decisions_per_game": round(dec, 1),
            "mu_max": max(g["mus"]),
            "mu_mean": round(sum(g["mus"]) / len(g["mus"]), 1),
            "win_rate_mean": round(
                sum(g["win_rates"]) / len(g["win_rates"]), 3
            ),
            "n_distinct_builds": len(g["fingerprints"]),
            "top50": g["bands"]["top50"],
            "top100": g["bands"]["top100"],
            "top200": g["bands"]["top200"],
            "top300": g["bands"]["top300"],
            "pair_breakdown": g["pairs"].most_common(),
            "teams": sorted(g["teams"])[:8],
        })
    arch_rows.sort(key=lambda r: -r["total_episodes"])

    report = {
        "params": {
            "mu_min": args.mu_min,
            "min_episodes": args.min_episodes,
            "samples_per_sub": args.samples_per_sub,
        },
        "mu_thresholds": thresholds,
        "n_submissions_identified": len(rows),
        "archetypes": arch_rows,
        "submissions": rows,
        "deck_index": {fp: list(d) for fp, d in deck_index.items()},
    }
    out = Path(args.out) if args.out else base / "archetype_census.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"[census] wrote {out}", flush=True)

    print("\n=== μ thresholds (min_episodes>={}) ===".format(args.min_episodes))
    for k, v in thresholds.items():
        print(f"  {k:>6}: {v}")
    print(
        f"\n=== archetypes (μ>={args.mu_min}, episodes>={args.min_episodes}) ==="
    )
    print(
        f"{'archetype':<24}{'T50':>4}{'T100':>5}{'T200':>5}{'T300':>5}"
        f"{'subs':>6}{'teams':>6}{'games':>7}{'disk':>7}{'DLgb':>6}"
        f"{'est.dec':>9}{'μmax':>7}{'μmean':>7}{'wr':>6}{'blds':>5}"
    )
    for r in arch_rows:
        print(
            f"{r['archetype']:<24}{r['top50']:>4}{r['top100']:>5}"
            f"{r['top200']:>5}{r['top300']:>5}{r['n_submissions']:>6}"
            f"{r['n_teams']:>6}{r['total_episodes']:>7}"
            f"{r['episodes_on_disk']:>7}{r['est_download_gb']:>6.0f}"
            f"{r['est_decisions']:>9}{r['mu_max']:>7.0f}"
            f"{r['mu_mean']:>7.0f}{r['win_rate_mean']:>6.2f}"
            f"{r['n_distinct_builds']:>5}"
        )


def emit_teachers(
    census_path: Path,
    base: Path,
    spec: dict,
    cards: dict[int, CardMeta],
) -> dict:
    """census から 1デッキ分の教師提出リストと deck.csv を書き出す。

    spec: {deck, slug, primary, pair, mu_min, max_games(optional)}

    プレイブック §3 のキーワード probe 方式を置き換える。アーキタイプは
    fingerprint から決まるので、キーワード誤爆（1枚差しの ex にデッキ名を
    奪われる等）が原理的に起きない。
    """
    rep = json.loads(census_path.read_text())
    deck_index = {fp: tuple(d) for fp, d in rep["deck_index"].items()}
    rows = [
        r
        for r in rep["submissions"]
        if r["primary"] == spec["primary"]
        and r["pair"] == spec["pair"]
        and r["mu"] >= spec["mu_min"]
        and r["episodes"] >= spec.get("min_episodes", 10)
    ]
    rows.sort(key=lambda r: -r["mu"])
    # 試合数の上限キャップ（μ 降順に採用 = 質の高い教師から）
    cap = spec.get("max_games")
    picked, games = [], 0
    for r in rows:
        if cap and games >= cap:
            break
        picked.append(r)
        games += r["episodes"]

    slug = spec["slug"]
    out_json = base / f"top100_{slug}.json"
    out_json.write_text(json.dumps({
        f"top100_{slug}": [
            {
                "submission": r["submission"],
                "team": r["team"],
                "mu": r["mu"],
                "episodes": r["episodes"],
                "win_rate": r["win_rate"],
                "fingerprint": r["fingerprint"],
            }
            for r in picked
        ]
    }, ensure_ascii=False, indent=1))

    # deck.csv = 採用教師の中で試合数最大の構築（最高 μ 提出の構築ではない:
    # 最上位1提出だけが特殊構築を使っている場合に教師の大半と食い違うため）
    fp_games: Counter = Counter()
    for r in picked:
        fp_games[r["fingerprint"]] += r["episodes"]
    modal_fp, modal_games = fp_games.most_common(1)[0]
    deck = deck_index[modal_fp]
    assert len(deck) == DECK_SIZE, f"deck size={len(deck)}"
    dd = base.parents[2] / "decks" / spec["deck"]
    (dd / "models").mkdir(parents=True, exist_ok=True)
    (dd / "logs").mkdir(exist_ok=True)
    (dd / "deck.csv").write_text("\n".join(map(str, deck)) + "\n")

    counts = Counter(deck)
    pk = sorted(
        (
            (cards[c].name, n)
            for c, n in counts.items()
            if c in cards and cards[c].is_pokemon
        ),
        key=lambda t: -t[1],
    )
    return {
        "deck": spec["deck"],
        "slug": slug,
        "pair": spec["pair"],
        "mu_min": spec["mu_min"],
        "n_submissions": len(picked),
        "n_teams": len({r["team"] for r in picked}),
        "games": games,
        "est_decisions": None,
        "mu_max": max(r["mu"] for r in picked),
        "mu_min_actual": min(r["mu"] for r in picked),
        "deck_fingerprint": modal_fp,
        "deck_games": modal_games,
        "teachers_file": str(out_json),
        "deck_csv": str(dd / "deck.csv"),
        "pokemon": [f"{n}x{nm}" for nm, n in pk],
    }


if __name__ == "__main__":
    main()
