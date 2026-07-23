"""LLMPolicy のフォールバック階段とログ保存のテスト（LLMサーバ不要・モック）。

fallback率はGate判定の前提条件（要件§7: 5%超なら勝率無効）なので、
「どの失敗がどう数えられるか」をここで固定しておく。
"""
from __future__ import annotations

import json

import pytest

from ptcg_rl.llm_agent.client import LLMResult
from ptcg_rl.llm_agent.policy import DecisionLogger, LLMPolicy


class FakeClient:
    """chat() が返す応答列をスクリプトで与えるスタブ。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, system, user, json_schema=None, assistant_prefix=None):
        self.calls.append(user)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r, finish_reason="stop", prompt_tokens=100,
                         completion_tokens=50, cached_tokens=90, latency_s=0.1)


def _obs(n_options=3, lo=1, hi=1):
    return {
        "current": {
            "turn": 3, "turnActionCount": 0, "yourIndex": 0, "firstPlayer": 0,
            "supporterPlayed": False, "stadiumPlayed": False,
            "energyAttached": False, "retreated": False, "result": -1,
            "stadium": [], "looking": None,
            "players": [
                {"active": [], "bench": [], "benchMax": 5, "deckCount": 40,
                 "discard": [], "prize": [None] * 6, "handCount": 0, "hand": [],
                 "poisoned": False, "burned": False, "asleep": False,
                 "paralyzed": False, "confused": False},
                {"active": [], "bench": [], "benchMax": 5, "deckCount": 40,
                 "discard": [], "prize": [None] * 6, "handCount": 3, "hand": None,
                 "poisoned": False, "burned": False, "asleep": False,
                 "paralyzed": False, "confused": False},
            ],
        },
        "select": {
            "type": 0, "context": 0, "minCount": lo, "maxCount": hi,
            "remainDamageCounter": 0, "remainEnergyCost": 0,
            "option": [{"type": 14} for _ in range(n_options)],
            "deck": None, "contextCard": None, "effect": None,
        },
        "logs": [],
    }


def _policy(responses, bc=None, logger=None):
    return LLMPolicy(
        client=FakeClient(responses),
        system_prompt="SYS",
        deck_csv="decks/Alakazam/deck.csv",
        bc_fallback=bc,
        logger=logger,
        game_id="g0",
    )


def test_first_try_success():
    p = _policy(['{"indices": [1], "scores": [1,2,3], "reason": "r", "plan": "p"}'])
    assert p(_obs()) == [1]
    assert p.stats.llm_ok_first == 1 and p.stats.bc_fallbacks == 0


def test_retry_on_invalid_then_success():
    p = _policy([
        '{"indices": [9]}',                      # 範囲外 -> 棄却
        '{"indices": [0], "scores": [1,2,3]}',   # リトライで成功
    ])
    assert p(_obs()) == [0]
    assert p.stats.llm_ok_retry == 1 and p.stats.parse_errors == 1
    assert p.stats.bc_fallbacks == 0
    # リトライプロンプトには棄却理由が載る
    assert "rejected" in p.client.calls[1]


def test_falls_back_to_bc_after_two_failures():
    p = _policy(['garbage', 'still garbage'], bc=lambda obs: [2])
    assert p(_obs()) == [2]
    assert p.stats.bc_fallbacks == 1 and p.stats.parse_errors == 2


def test_transport_error_counts_and_falls_back():
    p = _policy([RuntimeError("boom"), RuntimeError("boom")], bc=lambda obs: [0])
    assert p(_obs()) == [0]
    assert p.stats.transport_errors == 2 and p.stats.bc_fallbacks == 1


def test_bc_history_is_fed_every_decision():
    """BCは履歴GRUを持つので、退避時だけでなく毎手 observe されねばならない。"""
    seen = []

    class BC:
        def observe(self, obs):
            seen.append(obs["current"]["turn"])

        def __call__(self, obs):
            return [0]

    p = _policy(['{"indices": [1], "scores": [1,2,3]}'], bc=BC())
    p(_obs())
    assert seen == [3]     # LLMが成功した手でもBC側の履歴は積まれている


def test_single_option_skips_llm():
    p = _policy([])        # 応答を1つも用意しない = 呼ばれたら IndexError
    assert p(_obs(n_options=1)) == [0]
    assert p.stats.trivial_skips == 1 and p.stats.llm_ok_first == 0


def test_fallback_without_bc_is_deterministic():
    p = _policy(['bad', 'bad'])          # BC未指定
    assert p(_obs(n_options=3, lo=1, hi=1)) == [0]
    assert p.stats.bc_fallbacks == 1


def test_multi_select_indices():
    p = _policy(['{"indices": [0, 2], "scores": [50,10,60], "reason": "", "plan": ""}'])
    assert p(_obs(n_options=3, lo=2, hi=2)) == [0, 2]


def test_logger_records_distillation_payload(tmp_path):
    path = tmp_path / "decisions.jsonl"
    p = _policy(['{"indices": [1], "scores": [10,90,5], "reason": "why", "plan": "plan"}'],
                logger=DecisionLogger(path))
    p(_obs())
    rec = json.loads(path.read_text().strip())
    # 蒸留に必要な3点: 生option・全候補スコア・理由
    assert rec["scores"] == [10, 90, 5]
    assert len(rec["options"]) == rec["n_options"] == 3
    assert rec["reason"] == "why" and rec["plan"] == "plan"
    assert rec["source"] == "llm" and rec["indices"] == [1]


def test_stats_summary_reports_fallback_rate():
    p = _policy(['bad', 'bad', '{"indices": [0], "scores": [1,2,3]}'], bc=lambda o: [1])
    p(_obs())
    p(_obs())
    s = p.stats.summary()
    assert s["decisions"] == 2 and s["bc_fallbacks"] == 1
    assert s["fallback_rate"] == pytest.approx(0.5)
