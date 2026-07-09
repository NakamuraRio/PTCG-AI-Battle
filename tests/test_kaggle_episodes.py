"""kaggle_episodes（他チームリプレイ収集・監査）のテスト。ネットワーク不使用。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ptcg_rl.data.kaggle_episodes import (
    DECK_SIZE,
    EpisodeDownloader,
    audit_episode_dir,
    build_submission_table,
    count_decisions,
    deck_fingerprint,
    episode_submission_map,
    extract_decklists,
    filter_episode_agents_csv,
    filter_episodes_csv,
    load_episode_ids,
    top_submissions,
    write_submission_table,
)

COMP_ID = 116727


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def episodes_csv(tmp_path: Path) -> Path:
    return _write(tmp_path / "Episodes.csv", "\n".join([
        "Id,Type,CompetitionId,CreateTime,EndTime",
        f"100,1,{COMP_ID},06/20/2026,06/20/2026",
        "101,1,99999,06/20/2026,06/20/2026",
        f"102,1,{COMP_ID},06/21/2026,06/21/2026",
        f"103,1,{COMP_ID},06/22/2026,06/22/2026",
    ]) + "\n")


@pytest.fixture
def agents_csv(tmp_path: Path) -> Path:
    header = ("Id,EpisodeId,Index,Reward,State,SubmissionId,"
              "InitialConfidence,InitialScore,UpdatedConfidence,UpdatedScore")
    return _write(tmp_path / "EpisodeAgents.csv", "\n".join([
        header,
        "1,100,0,1,2,555,,600,,640",
        "2,100,1,-1,2,777,,600,,580",
        "3,101,0,1,2,888,,600,,610",   # 他コンペ
        "4,102,0,-1,2,555,,640,,620",
        "5,102,1,1,2,777,,580,,615",
        "6,103,0,1,2,555,,620,,660",
        "7,103,1,-1,2,777,,615,,590",
    ]) + "\n")


def _make_episode(
    teams=("alpha", "beta"),
    rewards=(1, -1),
    decision_counts=(3, 2),
    decks=None,
) -> dict:
    """デッキ提出step + 交互の意思決定stepを持つ最小エピソード。"""
    if decks is None:
        decks = (
            list(range(1, DECK_SIZE + 1)),
            list(range(101, 101 + DECK_SIZE)),
        )
    steps = [
        [{"action": [], "observation": {}}, {"action": [], "observation": {}}],
        [
            {"action": list(decks[0]), "observation": {}},
            {"action": list(decks[1]), "observation": {}},
        ],
    ]
    for i in range(max(decision_counts)):
        step = []
        for agent in range(2):
            act = [i % 3] if i < decision_counts[agent] else []
            step.append({
                "action": act,
                "observation": {"select": {"option": [{}, {}, {}]}},
            })
        steps.append(step)
    return {
        "info": {"TeamNames": list(teams), "EpisodeId": 100},
        "rewards": list(rewards),
        "steps": steps,
    }


class TestMetaFilter:
    def test_filter_episodes(self, episodes_csv, tmp_path):
        out = tmp_path / "out" / "episodes.csv"
        n = filter_episodes_csv(episodes_csv, out, COMP_ID)
        assert n == 3
        assert load_episode_ids(out) == {"100", "102", "103"}

    def test_filter_agents_by_episode_ids(self, agents_csv, tmp_path):
        out = tmp_path / "out" / "agents.csv"
        n = filter_episode_agents_csv(agents_csv, {"100", "102", "103"}, out)
        assert n == 6
        text = out.read_text()
        assert "888" not in text  # 他コンペの行は落ちる
        assert text.splitlines()[0].startswith("Id,EpisodeId")

    def test_filter_agents_quoted_format(self, tmp_path):
        """実物のMeta Kaggleは全フィールドがクォート付き。"""
        header = ('"Id","EpisodeId","Index","Reward","State","SubmissionId",'
                  '"InitialConfidence","InitialScore","UpdatedConfidence",'
                  '"UpdatedScore"')
        src = _write(tmp_path / "quoted.csv", "\n".join([
            header,
            '"1","100","0","1","Complete","555","20.1","600","20.0","640"',
            '"2","101","0","1","Complete","888","20.1","600","20.0","610"',
        ]) + "\n")
        out = tmp_path / "out.csv"
        n = filter_episode_agents_csv(src, {"100"}, out)
        assert n == 1
        table = build_submission_table(out)
        assert table["555"].final_score == 640.0


class TestSubmissionTable:
    def test_build_and_rank(self, agents_csv, tmp_path):
        out = tmp_path / "agents.csv"
        filter_episode_agents_csv(agents_csv, {"100", "102", "103"}, out)
        table = build_submission_table(out)
        assert set(table) == {"555", "777"}
        st = table["555"]
        assert (st.n_episodes, st.n_wins, st.n_losses) == (3, 2, 1)
        assert st.latest_episode_id == 103
        assert st.final_score == 660.0  # 最新エピソードのUpdatedScore
        ranked = top_submissions(table, top_n=2)
        assert [s.submission_id for s in ranked] == ["555", "777"]

    def test_write_table(self, agents_csv, tmp_path):
        out = tmp_path / "agents.csv"
        filter_episode_agents_csv(agents_csv, {"100", "102", "103"}, out)
        table = build_submission_table(out)
        csv_out = tmp_path / "submissions.csv"
        write_submission_table(table, csv_out)
        lines = csv_out.read_text().splitlines()
        assert lines[0].startswith("SubmissionId,FinalScore")
        assert lines[1].startswith("555,660.00,3")

    def test_episode_submission_map(self, agents_csv, tmp_path):
        out = tmp_path / "agents.csv"
        filter_episode_agents_csv(agents_csv, {"100", "102", "103"}, out)
        m = episode_submission_map(out)
        assert m[100] == {0: "555", 1: "777"}


class TestEpisodeParsing:
    def test_extract_decklists(self):
        ep = _make_episode()
        decks = extract_decklists(ep)
        assert decks[0] == tuple(range(1, DECK_SIZE + 1))
        assert decks[1] == tuple(range(101, 101 + DECK_SIZE))

    def test_count_decisions_excludes_decklist(self):
        ep = _make_episode(decision_counts=(3, 2))
        assert count_decisions(ep) == [3, 2]

    def test_deck_fingerprint_stable(self):
        deck = tuple(range(1, DECK_SIZE + 1))
        assert deck_fingerprint(deck) == deck_fingerprint(deck)
        assert deck_fingerprint(None) == "unknown"
        other = tuple(range(2, DECK_SIZE + 2))
        assert deck_fingerprint(deck) != deck_fingerprint(other)


class TestDownloader:
    def test_download_atomic_manifest_resume(self, tmp_path):
        ep = _make_episode()
        raw = json.dumps(ep).encode()
        calls = []

        def fake_fetch(episode_id: int) -> bytes:
            calls.append(episode_id)
            return raw

        dl = EpisodeDownloader(tmp_path / "raw", sleep_sec=0, fetch=fake_fetch)
        assert dl.download(42) == "downloaded"
        assert (tmp_path / "raw" / "42.json").exists()
        manifest = [
            json.loads(line)
            for line in (tmp_path / "raw" / "manifest.jsonl").read_text().splitlines()
        ]
        assert manifest[0]["episode_id"] == 42
        assert manifest[0]["teams"] == ["alpha", "beta"]

        # resume: 新インスタンスでもmanifest既載ならfetchしない
        dl2 = EpisodeDownloader(tmp_path / "raw", sleep_sec=0, fetch=fake_fetch)
        assert dl2.download(42) == "skipped"
        assert calls == [42]

    def test_download_rejects_invalid(self, tmp_path):
        def bad_fetch(episode_id: int) -> bytes:
            return json.dumps({"steps": []}).encode()

        dl = EpisodeDownloader(tmp_path / "raw", sleep_sec=0, fetch=bad_fetch)
        with pytest.raises(ValueError):
            dl.download(43)
        assert not (tmp_path / "raw" / "43.json").exists()

    def test_download_many_reports(self, tmp_path):
        ep = json.dumps(_make_episode()).encode()

        def flaky_fetch(episode_id: int) -> bytes:
            if episode_id == 2:
                raise RuntimeError("boom")
            return ep

        dl = EpisodeDownloader(tmp_path / "raw", sleep_sec=0, fetch=flaky_fetch)
        report = dl.download_many([1, 2, 3])
        assert (report.requested, report.downloaded) == (3, 2)
        assert report.failed == [2]


class TestAudit:
    def test_audit_episode_dir(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        ep1 = _make_episode(teams=("alpha", "beta"), rewards=(1, -1),
                            decision_counts=(4, 3))
        ep2 = _make_episode(teams=("alpha", "gamma"), rewards=(-1, 1),
                            decision_counts=(2, 5))
        (raw / "100.json").write_text(json.dumps(ep1))
        (raw / "200.json").write_text(json.dumps(ep2))
        (raw / "broken.json").write_text("{not json")

        sub_map = {100: {0: "555", 1: "777"}}
        teams, deck_index = audit_episode_dir(raw, sub_map)
        alpha = teams["alpha"]
        assert (alpha.n_episodes, alpha.n_wins, alpha.n_decisions) == (2, 1, 6)
        assert alpha.submissions == {"555"}
        assert teams["gamma"].n_wins == 1
        # 同一デッキは同一fingerprintに集約される
        assert len(alpha.decks) == 1
        fp = next(iter(alpha.decks))
        assert deck_index[fp] == tuple(range(1, DECK_SIZE + 1))
