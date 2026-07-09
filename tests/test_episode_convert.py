"""episode_convert（人間リプレイ→v3サンプル変換）のテスト。

合成エピソードは実測仕様を再現する:
  - steps[t][i].action は steps[t-1][i].observation への応答
  - 意思決定 = status(t-1)=='ACTIVE' かつ select が存在
  - 60要素actionはデッキリスト提出
  - 空action + minCount==0 はパス
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ptcg_rl.data.episode_convert import (
    SCHEMA_VERSION_HUMAN,
    convert_dir,
    convert_episode,
    episode_meta,
    iter_decisions,
    load_human_samples,
)
from ptcg_rl.data.kaggle_episodes import DECK_SIZE

REAL_EPISODE = (
    Path(__file__).resolve().parent.parent
    / "analysis" / "TG_Aetheryx" / "81487460.json"
)


def _obs(me: int, n_options: int, min_count: int = 1, max_count: int = 1,
         turn: int = 1, logs: list | None = None) -> dict:
    """encode_observation_v3 が通る最小の観測。"""
    player = {
        "active": [{"id": 10 + me, "hp": 60, "maxHp": 60, "energies": [],
                    "energyCards": [], "tools": [], "preEvolution": []}],
        "bench": [], "discard": [], "hand": [], "prize": [None] * 6,
        "deckCount": 40, "handCount": 5,
    }
    opp = dict(player)
    opp = {**player, "active": [{"id": 20 + me, "hp": 70, "maxHp": 70,
                                 "energies": [], "energyCards": [],
                                 "tools": [], "preEvolution": []}],
           "hand": None}
    players = [None, None]
    players[me] = player
    players[1 - me] = opp
    return {
        "current": {
            "yourIndex": me, "turn": turn, "players": players,
            "stadium": [], "looking": None, "energyAttached": False,
            "firstPlayer": 0, "supporterPlayed": False,
        },
        "select": {
            "context": 0, "contextCard": None, "effect": None,
            "minCount": min_count, "maxCount": max_count,
            "option": [{"index": i, "type": 7} for i in range(n_options)],
            "type": 1,
        },
        "logs": logs or [],
    }


def _agent(status: str, action=None, obs: dict | None = None) -> dict:
    return {"status": status, "action": action,
            "observation": obs or {"current": {}, "select": None, "logs": []}}


def _make_episode(tmp_id: int = 900) -> dict:
    """agent0: 決定2回(うち1回パス) / agent1: 決定1回。"""
    deck0 = list(range(1, DECK_SIZE + 1))
    deck1 = list(range(101, 101 + DECK_SIZE))
    steps = [
        # step0: 初期
        [_agent("ACTIVE"), _agent("ACTIVE")],
        # step1: デッキリスト提出（両者）
        [_agent("ACTIVE", deck0), _agent("INACTIVE", deck1)],
        # step2: agent0 が step2のobsで手番に（応答はstep3のaction）
        [_agent("ACTIVE", None, _obs(0, 3, logs=[{"type": 6, "playerIndex": 0,
                                                  "cardId": 5}])),
         _agent("INACTIVE", None)],
        # step3: agent0 の行動 [2]。agent1 が手番に
        [_agent("INACTIVE", [2]),
         _agent("ACTIVE", None, _obs(1, 4, turn=2))],
        # step4: agent1 の行動 [0]。agent0 がminCount=0の手番に
        [_agent("ACTIVE", None, _obs(0, 2, min_count=0, max_count=1, turn=3)),
         _agent("INACTIVE", [0])],
        # step5: agent0 はパス（空action）
        [_agent("INACTIVE", []), _agent("INACTIVE", None)],
    ]
    return {
        "info": {"TeamNames": ["alpha", "beta"], "EpisodeId": tmp_id},
        "rewards": [1, -1],
        "steps": steps,
    }


class TestIterDecisions:
    def test_prev_step_pairing_and_pass(self):
        ep = _make_episode()
        decs = list(iter_decisions(ep, 0))
        # step3の[2]（obs=step2）と step5のパス（obs=step4）
        assert [(d.step, d.action) for d in decs] == [(3, [2]), (5, [])]
        assert decs[0].observation["select"]["option"][2]["index"] == 2
        assert [d.decision_index for d in decs] == [0, 1]

    def test_decklist_step_excluded(self):
        ep = _make_episode()
        for agent in (0, 1):
            for d in iter_decisions(ep, agent):
                assert len(d.action) != DECK_SIZE

    def test_out_of_range_action_raises(self):
        ep = _make_episode()
        ep["steps"][3][0]["action"] = [9]  # 選択肢3個に対して9
        with pytest.raises(ValueError):
            list(iter_decisions(ep, 0))


class TestConvertEpisode:
    def test_samples_have_labels_and_provenance(self):
        ep = _make_episode()
        samples = convert_episode(ep)
        assert len(samples) == 3  # agent0: 2決定, agent1: 1決定
        s = samples[0]
        assert s["selected"] == [2]
        assert s["value"] == 1.0 and s["won"] is True
        assert s["team"] == "alpha" and s["opponent"] == "beta"
        assert s["deck_fp"] != s["opponent_deck_fp"]
        assert len(s["candidate_type_ids"]) == 3
        # パス決定はselected=[]
        assert samples[1]["selected"] == []
        # agent1は負け側
        assert samples[2]["value"] == -1.0 and samples[2]["won"] is False

    def test_history_accumulates_only_decision_obs(self):
        ep = _make_episode()
        samples = convert_episode(ep, agent_indices=(0,))
        # 1決定目: step2のlogs 1件が履歴に入る
        assert samples[0]["history_type_ids"].shape[0] == 1


class TestConvertDir:
    def _write_episodes(self, tmp_path: Path, n: int = 3) -> Path:
        raw = tmp_path / "raw"
        raw.mkdir()
        for k in range(n):
            ep = _make_episode(tmp_id=900 + k)
            (raw / f"{900 + k}.json").write_text(json.dumps(ep))
        return raw

    def test_convert_and_load_roundtrip(self, tmp_path):
        raw = self._write_episodes(tmp_path)
        out = tmp_path / "out"
        report = convert_dir(raw, out)
        assert report.episodes_converted == 3
        assert report.samples == 9
        samples = load_human_samples(str(out / "shard_*.pt"))
        assert len(samples) == 9
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["schema"] == SCHEMA_VERSION_HUMAN
        assert manifest["samples"] == 9

    def test_filters(self, tmp_path):
        raw = self._write_episodes(tmp_path)
        out = tmp_path / "out"
        # チームフィルタ: alphaのみ → 2決定/episode
        report = convert_dir(raw, out, teams={"alpha"})
        assert report.samples == 6
        # 勝者のみ: alphaが勝ちなので同数
        report = convert_dir(raw, out, teams={"alpha"}, winners_only=True,
                             overwrite=True)
        assert report.samples == 6
        # betaの勝ちのみ → 0
        report = convert_dir(raw, out, teams={"beta"}, winners_only=True,
                             overwrite=True)
        assert report.samples == 0 and report.episodes_skipped == 3

    def test_deck_card_filter(self, tmp_path):
        raw = self._write_episodes(tmp_path)
        out = tmp_path / "out"
        # card id 1 は agent0(deck 1..60)のみ
        report = convert_dir(raw, out, required_card_ids={1})
        assert report.samples == 6

    def test_approved_agents_filter(self, tmp_path):
        raw = self._write_episodes(tmp_path, n=3)
        out = tmp_path / "out"
        # episode 900 の agent0 のみ承認 → 2決定だけ
        report = convert_dir(raw, out, approved_agents={(900, 0)})
        assert report.samples == 2
        samples = load_human_samples(str(out / "shard_*.pt"))
        assert all(s["game_id"] == 900 and s["side"] == 0 for s in samples)

    def test_no_silent_overwrite(self, tmp_path):
        raw = self._write_episodes(tmp_path)
        out = tmp_path / "out"
        convert_dir(raw, out)
        with pytest.raises(FileExistsError):
            convert_dir(raw, out)


@pytest.mark.skipif(not REAL_EPISODE.exists(), reason="実エピソード無し")
class TestRealEpisode:
    def test_full_episode_converts(self):
        ep = json.loads(REAL_EPISODE.read_text())
        meta = episode_meta(ep)
        assert meta.teams == ["yomogi mochi", "TG_Aetheryx"]
        samples = convert_episode(ep)
        assert len(samples) == 152  # 実測: agent0=37 + agent1=115
        wins = {s["team"] for s in samples if s["won"]}
        assert wins == {"TG_Aetheryx"}
        for s in samples:
            n = len(s["candidate_type_ids"])
            assert all(0 <= a < n for a in s["selected"])
            assert s["history_type_ids"].shape[0] <= 96
