#!/usr/bin/env python
"""正準トークン表の同期テスト（要件書§4末尾・F1の最初のタスクの回帰固定）。

提出物は自己完結でなければならないため、正準トークン表はエージェント側にも
複製されている。**複製がずれると「同じ行動が別の語で記録される」という、
まさに解消したかった不整合が復活する**ので、ここで一致を固定する。

  .venv/bin/python scripts/test_plan_tokens_sync.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import ptcg_plan_tokens as T  # noqa: E402
from ptcg_rl.envs import sdk_adapter  # noqa: E402

sdk_adapter.load_sdk()
AGENT = REPO / "decks/HydrappleV31/plan_probes/f1_frame/rulebase_port"


def main() -> int:
    old = os.getcwd()
    os.chdir(AGENT)
    try:
        spec = importlib.util.spec_from_file_location(
            "_f1_tok", AGENT / "rule_agent_hydrapple_v31.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        os.chdir(old)

    fails = []
    if m.F1_CANON != T.CASE4_TO_CANON:
        fails.append(f"F1_CANON != CASE4_TO_CANON\n  agent={m.F1_CANON}\n  canon={T.CASE4_TO_CANON}")
    if m.F1_ABILITY_CARD != T.CASE4_ABILITY_CARD:
        fails.append(f"F1_ABILITY_CARD != CASE4_ABILITY_CARD")
    # 正準トークンの値域: エージェントが吐く canon はすべて正準集合に入ること
    unknown = set(m.F1_CANON.values()) - set(T.CANONICAL_TOKENS)
    if unknown:
        fails.append(f"未定義の正準トークン: {sorted(unknown)}")
    # サーチ札の集合も1か所（要件§2-1のプラン内定対象）
    if set(m._F1_SEARCH_CARDS) != set(T.PLANNED_SEARCH):
        fails.append(f"_F1_SEARCH_CARDS != PLANNED_SEARCH: "
                     f"{sorted(m._F1_SEARCH_CARDS)} vs {sorted(T.PLANNED_SEARCH)}")
    if m.Boss_Orders != T.BOSS_ORDERS:
        fails.append("Boss_Orders の不一致")
    if fails:
        print("FAIL (%d):" % len(fails))
        for f in fails:
            print("  -", f)
        return 1
    print("PASS: 正準トークン表の同期（エージェント埋め込み == scripts/ptcg_plan_tokens.py）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
