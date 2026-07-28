"""Kaggle公開エピソード（他チームリプレイ）の収集・監査。

人間(強豪チーム)リプレイ模倣ラインのデータ基盤。パイプライン:

1. Meta Kaggle の Episodes.csv / EpisodeAgents.csv を本コンペIDで抽出
2. SubmissionId ごとの最終レーティング(UpdatedScore)で上位提出を選定
3. `https://www.kaggleusercontent.com/episodes/{id}.json` から無認証で
   エピソードJSONを取得（atomic保存・manifest・resume対応）
4. 取得済みJSONから チーム名 / デッキリスト / 決定数 を監査集計

エピソードJSONの形式（実物で確認済み）:
- steps[t][agent] = {action, observation{current, logs, select, ...}, reward, status}
- 最初の行動stepの action は60枚デッキリスト(card ID列)
- 以降の action は observation.select.option への index列
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

import requests

EPISODE_URL = "https://www.kaggleusercontent.com/episodes/{episode_id}.json"
PTCG_COMPETITION_ID = 116727  # pokemon-tcg-ai-battle (Featured)
DECK_SIZE = 60


# ---------------------------------------------------------------------------
# 1. Meta Kaggle CSV の抽出（数GB級をストリーム処理）
# ---------------------------------------------------------------------------

def filter_episodes_csv(
    episodes_csv: str | Path,
    out_csv: str | Path,
    competition_id: int = PTCG_COMPETITION_ID,
) -> int:
    """Episodes.csv から対象コンペの行だけを抽出して書き出す。行数を返す。"""
    episodes_csv = Path(episodes_csv)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    target = str(competition_id)
    n = 0
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with open(episodes_csv, newline="", encoding="utf-8") as f_in, \
            open(tmp, "w", newline="", encoding="utf-8") as f_out:
        reader = csv.reader(f_in)
        writer = csv.writer(f_out)
        header = next(reader)
        comp_idx = header.index("CompetitionId")
        writer.writerow(header)
        for row in reader:
            if row[comp_idx] == target:
                writer.writerow(row)
                n += 1
    os.replace(tmp, out_csv)
    return n


def filter_episode_agents_csv(
    agents_csv: str | Path,
    episode_ids: set[str],
    out_csv: str | Path,
) -> int:
    """EpisodeAgents.csv(20GB級) から対象エピソードの行だけを抽出する。

    実ファイルは全フィールドがダブルクォート付き（例 `"81487460"`）で
    値内にカンマを含まないため、csvパースより速い `split(",")` +
    クォート除去のフィールド判定で抽出する（クォート無し形式にも対応）。
    """
    agents_csv = Path(agents_csv)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with open(agents_csv, encoding="utf-8") as f_in, \
            open(tmp, "w", newline="", encoding="utf-8") as f_out:
        header_line = f_in.readline()
        header = next(csv.reader([header_line]))
        ep_idx = header.index("EpisodeId")
        f_out.write(header_line)
        for line in f_in:
            parts = line.split(",")
            if len(parts) <= ep_idx:
                continue
            field = parts[ep_idx].strip().strip('"')
            if field in episode_ids:
                f_out.write(line)
                n += 1
    os.replace(tmp, out_csv)
    return n


def load_episode_ids(filtered_episodes_csv: str | Path) -> set[str]:
    """抽出済みEpisodes.csvからエピソードID集合を得る。"""
    with open(filtered_episodes_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["Id"] for row in reader}


# ---------------------------------------------------------------------------
# 2. 提出(Submission)単位のレーティング表
# ---------------------------------------------------------------------------

@dataclass
class SubmissionStats:
    submission_id: str
    n_episodes: int = 0
    n_wins: int = 0
    n_losses: int = 0
    n_draws: int = 0
    latest_episode_id: int = -1
    final_score: float = float("nan")  # 最新エピソード後の UpdatedScore (μ)
    episode_ids: list[int] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.n_wins / self.n_episodes if self.n_episodes else 0.0


def build_submission_table(
    filtered_agents_csv: str | Path,
) -> dict[str, SubmissionStats]:
    """抽出済みEpisodeAgents.csvを SubmissionId 単位に集計する。

    - final_score: EpisodeId最大(=最新)行の UpdatedScore
    - 勝敗: Reward (+1/-1/0 想定。欠損はdraw扱い)
    """
    table: dict[str, SubmissionStats] = {}
    with open(filtered_agents_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sub = row["SubmissionId"]
            st = table.get(sub)
            if st is None:
                st = table[sub] = SubmissionStats(submission_id=sub)
            ep_id = int(row["EpisodeId"])
            st.n_episodes += 1
            st.episode_ids.append(ep_id)
            reward_raw = row.get("Reward", "")
            try:
                reward = float(reward_raw)
            except (TypeError, ValueError):
                reward = 0.0
            if reward > 0:
                st.n_wins += 1
            elif reward < 0:
                st.n_losses += 1
            else:
                st.n_draws += 1
            if ep_id > st.latest_episode_id:
                st.latest_episode_id = ep_id
                try:
                    st.final_score = float(row.get("UpdatedScore") or "nan")
                except ValueError:
                    st.final_score = float("nan")
    return table


def top_submissions(
    table: dict[str, SubmissionStats],
    top_n: int,
    min_episodes: int = 1,
) -> list[SubmissionStats]:
    """最終レーティング降順で上位提出を返す。"""
    ranked = [
        st for st in table.values()
        if st.n_episodes >= min_episodes and st.final_score == st.final_score
    ]
    ranked.sort(key=lambda st: st.final_score, reverse=True)
    return ranked[:top_n]


def write_submission_table(
    table: dict[str, SubmissionStats], out_csv: str | Path
) -> None:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "SubmissionId", "FinalScore", "Episodes",
            "Wins", "Losses", "Draws", "WinRate", "LatestEpisodeId",
        ])
        for st in sorted(
            table.values(),
            key=lambda s: (s.final_score == s.final_score, s.final_score),
            reverse=True,
        ):
            writer.writerow([
                st.submission_id, f"{st.final_score:.2f}", st.n_episodes,
                st.n_wins, st.n_losses, st.n_draws,
                f"{st.win_rate:.3f}", st.latest_episode_id,
            ])
    os.replace(tmp, out_csv)


# ---------------------------------------------------------------------------
# 3. エピソードJSONのダウンロード（atomic・manifest・resume）
# ---------------------------------------------------------------------------

@dataclass
class DownloadReport:
    requested: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: list[int] = field(default_factory=list)


class EpisodeDownloader:
    """kaggleusercontent からエピソードJSONを収集する。

    - 保存: `<out_dir>/<episode_id>.json`（tmp書き→os.replaceでatomic）
    - manifest: `<out_dir>/manifest.jsonl` に sha256/サイズ/チーム/報酬を追記
    - resume: manifest記載済み or 検証可能な既存ファイルはスキップ
    - 検証: JSONとしてparse可能・steps非空・TeamNames存在
    """

    def __init__(
        self,
        out_dir: str | Path,
        sleep_sec: float = 1.0,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        fetch: Callable[[int], bytes] | None = None,
        rate_limit_wait: float = 30.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "manifest.jsonl"
        self.sleep_sec = sleep_sec
        self.rate_limit_wait = rate_limit_wait
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._fetch = fetch or self._fetch_http
        self._session = requests.Session()
        self._done: set[int] = self._load_manifest_ids()

    def _load_manifest_ids(self) -> set[int]:
        done: set[int] = set()
        if self.manifest_path.exists():
            with open(self.manifest_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(int(json.loads(line)["episode_id"]))
                    except (ValueError, KeyError, json.JSONDecodeError):
                        continue
        return done

    def _fetch_http(self, episode_id: int) -> bytes:
        url = EPISODE_URL.format(episode_id=episode_id)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.get(url, timeout=self.timeout_sec)
                if resp.status_code == 429:
                    # レート制限。通常の指数バックオフ(1,2,4秒)では全く足りず、
                    # 一度踏むと以降の全リクエストが連鎖失敗する（実測: 並列6本で
                    # 8,138件が429で落ちた）。Retry-After を尊重し、無ければ
                    # 分オーダーで待つ。
                    wait = self.rate_limit_wait * (2 ** attempt)
                    try:
                        wait = max(wait, float(resp.headers.get("Retry-After", 0)))
                    except (TypeError, ValueError):
                        pass
                    print(
                        f"[episodes] 429 rate limit: {wait:.0f}秒待機 "
                        f"(episode {episode_id}, attempt {attempt + 1})",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.content
            except requests.RequestException as e:  # 通信断は指数バックオフ
                last_error = e
                time.sleep(self.sleep_sec * (2 ** attempt))
        raise RuntimeError(f"episode {episode_id} の取得に失敗: {last_error}")

    @staticmethod
    def validate_episode(data: dict) -> None:
        """学習データとして最低限成立するかを検証する。失敗時ValueError。"""
        steps = data.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps が空")
        teams = (data.get("info") or {}).get("TeamNames")
        if not isinstance(teams, list) or len(teams) != 2:
            raise ValueError("info.TeamNames が不正")
        rewards = data.get("rewards")
        if not isinstance(rewards, list) or len(rewards) != 2:
            raise ValueError("rewards が不正")

    def download(self, episode_id: int) -> str:
        """1エピソードを取得する。'downloaded' / 'skipped' を返す。"""
        out_path = self.out_dir / f"{episode_id}.json"
        if episode_id in self._done and out_path.exists():
            return "skipped"
        raw = self._fetch(episode_id)
        data = json.loads(raw)
        self.validate_episode(data)
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, out_path)
        entry = {
            "episode_id": episode_id,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size": len(raw),
            "teams": data["info"]["TeamNames"],
            "rewards": data["rewards"],
            "n_steps": len(data["steps"]),
        }
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._done.add(episode_id)
        return "downloaded"

    def download_many(
        self,
        episode_ids: Iterable[int],
        log_every: int = 20,
    ) -> DownloadReport:
        report = DownloadReport()
        ids = list(episode_ids)
        report.requested = len(ids)
        for i, ep_id in enumerate(ids):
            try:
                status = self.download(ep_id)
            except Exception as e:
                print(f"[episodes] FAIL {ep_id}: {e}", flush=True)
                report.failed.append(ep_id)
                continue
            if status == "downloaded":
                report.downloaded += 1
                time.sleep(self.sleep_sec)
            else:
                report.skipped += 1
            if (i + 1) % log_every == 0:
                print(
                    f"[episodes] {i + 1}/{len(ids)} "
                    f"(new={report.downloaded} skip={report.skipped} "
                    f"fail={len(report.failed)})",
                    flush=True,
                )
        return report


# ---------------------------------------------------------------------------
# 4. 監査（チーム名・デッキリスト・決定数）
# ---------------------------------------------------------------------------

def extract_decklists(episode: dict) -> list[tuple[int, ...] | None]:
    """各agentの60枚デッキリスト(昇順タプル)を返す。見つからなければNone。

    最初期のstepで action が60要素のcard ID列になっている行動を探す。
    """
    decks: list[tuple[int, ...] | None] = [None, None]
    for step in episode.get("steps", [])[:5]:
        for i, agent in enumerate(step):
            if decks[i] is not None:
                continue
            action = agent.get("action")
            if isinstance(action, list) and len(action) == DECK_SIZE:
                decks[i] = tuple(sorted(int(c) for c in action))
    return decks


def count_decisions(episode: dict) -> list[int]:
    """各agentの意思決定数（selectに対するaction応答）を数える。

    デッキリスト提出step(action長60)は除外する。
    """
    counts = [0, 0]
    for step in episode.get("steps", []):
        for i, agent in enumerate(step):
            action = agent.get("action")
            if not action:
                continue
            if isinstance(action, list) and len(action) == DECK_SIZE:
                continue
            counts[i] += 1
    return counts


def deck_fingerprint(deck: tuple[int, ...] | None) -> str:
    """デッキリストの短縮ID（同一構築の同定用）。"""
    if deck is None:
        return "unknown"
    h = hashlib.sha256(",".join(map(str, deck)).encode()).hexdigest()
    return h[:12]


@dataclass
class TeamAudit:
    team: str
    n_episodes: int = 0
    n_wins: int = 0
    n_decisions: int = 0
    decks: Counter = field(default_factory=Counter)  # fingerprint -> 試合数
    submissions: set[str] = field(default_factory=set)


def audit_episode_dir(
    episode_dir: str | Path,
    episode_to_submissions: dict[int, dict[int, str]] | None = None,
) -> tuple[dict[str, TeamAudit], dict[str, tuple[int, ...]]]:
    """ダウンロード済みディレクトリを走査してチーム別に集計する。

    Returns:
        (team名 -> TeamAudit, deck fingerprint -> 60枚card IDタプル)
    """
    episode_dir = Path(episode_dir)
    teams: dict[str, TeamAudit] = {}
    deck_index: dict[str, tuple[int, ...]] = {}
    for path in sorted(episode_dir.glob("*.json")):
        if path.name.endswith(".tmp"):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                ep = json.load(f)
            EpisodeDownloader.validate_episode(ep)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[audit] skip {path.name}: {e}", flush=True)
            continue
        ep_id = int(path.stem) if path.stem.isdigit() else -1
        names = ep["info"]["TeamNames"]
        rewards = ep["rewards"]
        decks = extract_decklists(ep)
        decisions = count_decisions(ep)
        sub_map = (episode_to_submissions or {}).get(ep_id, {})
        for i, name in enumerate(names):
            ta = teams.get(name)
            if ta is None:
                ta = teams[name] = TeamAudit(team=name)
            ta.n_episodes += 1
            reward_i = rewards[i] if rewards[i] is not None else 0
            reward_j = rewards[1 - i] if rewards[1 - i] is not None else 0
            if reward_i > reward_j:
                ta.n_wins += 1
            ta.n_decisions += decisions[i]
            fp = deck_fingerprint(decks[i])
            ta.decks[fp] += 1
            if decks[i] is not None:
                deck_index[fp] = decks[i]
            if i in sub_map:
                ta.submissions.add(sub_map[i])
    return teams, deck_index


def episode_submission_map(
    filtered_agents_csv: str | Path,
) -> dict[int, dict[int, str]]:
    """EpisodeId -> {agent Index -> SubmissionId} の対応表。"""
    out: dict[int, dict[int, str]] = {}
    with open(filtered_agents_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["EpisodeId"])
            out.setdefault(ep, {})[int(row["Index"])] = row["SubmissionId"]
    return out


def iter_episode_files(episode_dir: str | Path) -> Iterator[Path]:
    for path in sorted(Path(episode_dir).glob("*.json")):
        if not path.name.endswith(".tmp"):
            yield path


def load_card_names(card_csv: str | Path) -> dict[int, str]:
    """カードID -> カード名（JP/EN Card Data.csv、先頭2列を使用）。"""
    names: dict[int, str] = {}
    with open(card_csv, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2 and row[0].isdigit():
                names[int(row[0])] = row[1]
    return names


def describe_deck(
    deck: tuple[int, ...],
    card_names: dict[int, str],
    top_k: int = 6,
) -> str:
    """デッキの代表カード（ポケモン系を優先せず枚数順）を人が読める形で返す。"""
    counts = Counter(deck)
    parts = [
        f"{card_names.get(cid, f'#{cid}')}x{n}"
        for cid, n in counts.most_common(top_k)
    ]
    return " / ".join(parts)
