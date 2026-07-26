#!/usr/bin/env python
"""人間対局CLI — 公式ビジュアライザのライブ盤面 × ターミナルで手を選ぶ。

人間介入ライン（docs/人間介入学習ライン設計案.md）の対局インフラ。
2モード:
  手動対局      : 人間が自側の全決定を選ぶ（--policy なし）
  テイクオーバー: AIが自動で打ち、要所だけ停止して人間が選ぶ
                  （--policy CKPT --takeover。停止条件は --stop-contexts /
                   特性を含む main action で必ず停止）

全決定の生obs（search_begin_input込み）を data/human_matches/<セッション>/ に
JSONL記録する。これが開始状態プール・介入ラベル・レビューHTMLの素材になる。

例:
  # 手動でイオルブ相手に1戦（ブラウザで http://<このマシン>:8765/ を開く）
  .venv/bin/python scripts/human_play_cli.py --deck Dragapult --opp ionos

  # 5M方策のテイクオーバー対局（要所のみ人間）
  .venv/bin/python scripts/human_play_cli.py --deck Dragapult --opp mega_lucario \
      --policy decks/Dragapult/models/userdeck_ppo5m/soft_ppo_best.pt --takeover
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# 装着カード22/貼り先21・ダメカン移動系13-16,39,40・エネ操作26/30-33 は無条件停止
# （ctx40はアドレナブレインの「何個動かすか」。ctx43「効果を発動するか?」は
#   模範プレイブックと照合の上で追加を判断する）
DEFAULT_STOP_CONTEXTS = (13, 14, 15, 16, 21, 22, 26, 30, 31, 32, 33, 39, 40)
ABILITY_OPTION_TYPE = 10
ATTACH_OPTION_TYPE = 8   # エネ/どうぐの装着（main actionに直接現れる）
JP_CARD_CSV = _REPO / "data" / "raw" / "JP_Card_Data.csv"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", default="Dragapult", help="decks/<名>/deck.csv を使う")
    ap.add_argument("--deck-file", default=None, help="デッキCSVの明示パス")
    ap.add_argument("--opp", default="ionos",
                    choices=["mega_lucario", "ionos", "dragapult",
                             "mega_abomasnow", "random"])
    ap.add_argument("--side", type=int, default=0, choices=[0, 1],
                    help="人間側のプレイヤー番号（0=先攻抽選側）")
    ap.add_argument("--policy", default=None,
                    help="v3チェックポイント。AI推奨表示とテイクオーバーに使用")
    ap.add_argument("--takeover", action="store_true",
                    help="要所以外はAIが自動で打つ（--policy 必須）")
    ap.add_argument("--actor", default="human", choices=["human", "llm", "policy"],
                    help="要所の決定者。llm=デッキ知識入りLLMが人間の代役"
                         "（--policy 必須・再現性のあるデモ生成用）。"
                         "policy=全決定をベース方策（対照ベースライン収集用）")
    ap.add_argument("--llm-endpoint", default="http://127.0.0.1:8000/v1",
                    help="OpenAI互換エンドポイント（make llm-serve-bg のvLLM等）")
    ap.add_argument("--llm-knowledge",
                    default="docs/LLM_combo_knowledge_dragapult.md",
                    help="システムプロンプトに追加するデッキ知識ファイル")
    ap.add_argument("--llm-thinking-tokens", type=int, default=512,
                    help="LLMの思考トークン上限（0=思考無効。速度と質のトレードオフ）")
    ap.add_argument("--stop-scope", default="wide",
                    choices=["wide", "attach-advisor"],
                    help="main actionの停止範囲。attach-advisor=方策がATTACHを"
                         "選ぶ時と特性がある時のみ（LLMの決定範囲を絞る）")
    ap.add_argument("--stop-contexts", default=None,
                    help="停止するselect.contextのカンマ区切り（既定: エネ/装着/ダメカン系）")
    ap.add_argument("--history-events", type=int, default=96)
    ap.add_argument("--serve", type=int, default=8765,
                    help="ライブ盤面のHTTPポート（0で無効）")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--out-root", default="data/human_matches")
    ap.add_argument("--session", default=None, help="セッション名（既定: 日時）")
    ap.add_argument("--yes", action="store_true", help="確定確認を省略（検証用）")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


# ---------- 表示 ----------

def _jp_names() -> dict[int, str]:
    try:
        from ptcg_rl.data.kaggle_episodes import load_card_names
        return load_card_names(JP_CARD_CSV)
    except Exception:
        return {}


def _print_decision(obs: dict, names: dict[int, str],
                    suggest: list[int] | None = None) -> None:
    from ptcg_rl.llm_agent.serialize import (CONTEXT_NAME, describe_option,
                                             render_board)
    from ptcg_rl.envs.sdk_adapter import option_card_id
    cur = obs["current"]
    sel = obs["select"]
    me = int(cur["yourIndex"])
    options = sel.get("option") or []
    n = len(options)
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    ctx = int(sel.get("context", 0))
    print()
    print("=" * 72)
    print(render_board(cur))
    print("-" * 72)
    print(f"■ 決定内容: {CONTEXT_NAME.get(ctx, f'context{ctx}')} (context={ctx})")
    eff = sel.get("effect")
    if eff:
        nm = names.get(int(eff.get("id", 0)))
        print(f"  発生源: {nm or eff.get('id')}")
    print(f"  {lo}〜{hi}個を選択"
          + ("（Enterのみ=見送り）" if lo == 0 else ""))
    for i, opt in enumerate(options):
        desc = describe_option(opt, cur, me, sel)
        cid = option_card_id(opt, obs.get("current") or {}, me)
        jp = names.get(int(cid)) if cid else None
        print(f"  [{i:>2}] {desc}" + (f"  〔{jp}〕" if jp else ""))
    if suggest is not None:
        print(f"  ★ AI推奨: {suggest if suggest else '（見送り）'}")
    hint = "番号を空白区切り" + ("（Enter=見送り）" if lo == 0 else "")
    if suggest is not None:
        hint += " / a=AI推奨を採用"
    print(f"  入力: {hint} / b=盤面再表示 / q=中断して保存")


def _selection_ok(idx: list[int], sel: dict) -> bool:
    """index列が現在のselect制約（範囲・重複・個数）を満たすか。"""
    options = sel.get("option") or []
    n = len(options)
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    return (len(idx) == len(set(idx))
            and all(0 <= i < n for i in idx)
            and lo <= len(idx) <= hi)


def _parse_selection(text: str, sel: dict) -> list[int] | None:
    """入力テキスト -> index列。不正ならNone（メッセージ表示済み）。"""
    options = sel.get("option") or []
    n = len(options)
    lo = max(0, min(int(sel.get("minCount", 0)), n))
    hi = max(lo, min(int(sel.get("maxCount", 0)), n))
    text = text.strip().replace(",", " ")
    if text == "":
        idx: list[int] = []
    else:
        try:
            idx = [int(t) for t in text.split()]
        except ValueError:
            print("  → 数字（空白区切り）で入力してください")
            return None
    if len(idx) != len(set(idx)):
        print("  → 同じ番号は重複して選べません")
        return None
    if any(i < 0 or i >= n for i in idx):
        print(f"  → 番号は 0〜{n - 1} の範囲です")
        return None
    if not (lo <= len(idx) <= hi):
        print(f"  → 選択数は {lo}〜{hi} 個です（現在 {len(idx)} 個）")
        return None
    return idx


def _ask_human(obs: dict, names: dict[int, str],
               suggest: list[int] | None, auto_yes: bool) -> list[int] | str:
    """人間に1決定を尋ねる。戻り値: index列 or 'quit'。"""
    sel = obs["select"]
    _print_decision(obs, names, suggest)
    while True:
        try:
            raw = input("選択> ").strip()
        except EOFError:
            return "quit"
        low = raw.lower()
        if low == "q":
            return "quit"
        if low == "b":
            _print_decision(obs, names, suggest)
            continue
        if low == "a":
            if suggest is None:
                print("  → --policy 未指定のためAI推奨はありません")
                continue
            idx = list(suggest)
            if not _selection_ok(idx, sel):
                print("  → AI推奨が現在の制約に合いません。番号で入力してください")
                continue
        else:
            parsed = _parse_selection(raw, sel)
            if parsed is None:
                continue
            idx = parsed
        if not auto_yes:
            try:
                ans = input(f"  {idx if idx else '（見送り）'} で確定? [Y/n] "
                            ).strip().lower()
            except EOFError:
                return "quit"  # Ctrl-D/入力枯渇 → 中断保存（記録は失わない）
            if ans in ("n", "no"):
                continue
        return idx


# ---------- 対局 ----------

def _load_policy(path: str, history_events: int):
    from ptcg_rl.soft_distill_v3.model import SoftDistillPolicy, load_checkpoint
    net, _ = load_checkpoint(path, "cpu")
    return SoftDistillPolicy(net, device="cpu", history_events=history_events)


class _SuggestFallback:
    """LLM失敗時のフォールバック=ベース方策の推奨手（LLMPolicy契約に適合）。"""

    def __init__(self) -> None:
        self.idx: list[int] = []
        self.used = False

    def set(self, idx: list[int]) -> None:
        self.idx = list(idx)
        self.used = False

    def __call__(self, obs: dict) -> list[int]:
        self.used = True
        return list(self.idx)


def _build_llm(args, deck_file: str, match_dir: Path, game_id: str,
               fallback: "_SuggestFallback"):
    """デッキ知識入りシステムプロンプトのLLMデモンストレータを構築する。"""
    from ptcg_rl.llm_agent.client import LLMClient, LLMConfig
    from ptcg_rl.llm_agent.policy import DecisionLogger, LLMPolicy
    from ptcg_rl.llm_agent.serialize import build_system_prompt

    system = build_system_prompt(deck_file)
    kpath = Path(args.llm_knowledge)
    if not kpath.is_absolute():
        kpath = _REPO / kpath
    if kpath.exists():
        system += ("\n\n# Deck strategy knowledge (curated, follow this)\n"
                   + kpath.read_text(encoding="utf-8"))
    else:
        print(f"⚠ デッキ知識ファイルが見つかりません: {kpath} — 基本プロンプトのみで進行")
    cfg = LLMConfig(endpoints=(args.llm_endpoint,),
                    thinking=args.llm_thinking_tokens > 0,
                    max_thinking_tokens=max(args.llm_thinking_tokens, 1))
    return LLMPolicy(
        client=LLMClient(cfg, endpoint_index=0),
        system_prompt=system,
        deck_csv=deck_file,
        bc_fallback=fallback,
        logger=DecisionLogger(match_dir / "llm_decisions.jsonl"),
        game_id=game_id,
    )


def _should_stop(sel: dict, stop_contexts: frozenset[int],
                 suggest: list[int] | None = None,
                 scope: str = "wide") -> bool:
    """テイクオーバー時にこの決定で人間/LLMへ渡すか。

    main action(ctx0) の停止条件は scope で切り替える:
      wide           : 特性 or 装着オプションが存在（v2/v3構成）。装着完了まで
                       毎main actionが停止対象になり決定範囲が膨張する副作用あり
      attach-advisor : 特性がある時と「ベース方策がATTACHを選ぼうとしている」時
                       だけ停止（v4構成）。攻撃・展開のテンポは方策に委ね、
                       誤装着の発生点だけを添削する
    """
    ctx = int(sel.get("context", 0))
    if ctx in stop_contexts:
        return True
    if ctx != 0:
        return False
    opts = sel.get("option") or []
    has_ability = any(int(o.get("type", -1)) == ABILITY_OPTION_TYPE
                      for o in opts)
    if scope == "wide":
        return has_ability or any(int(o.get("type", -1)) == ATTACH_OPTION_TYPE
                                  for o in opts)
    if has_ability:
        return True
    if suggest:
        return any(0 <= i < len(opts)
                   and int(opts[i].get("type", -1)) == ATTACH_OPTION_TYPE
                   for i in suggest)
    return False


def play_one_game(args, game_index: int, names: dict[int, str],
                  session_dir: Path) -> dict:
    from ptcg_rl.envs import load_deck, random_policy
    from ptcg_rl.envs.ptcg_env import PTCGGame
    from ptcg_rl.data.human_match_recorder import HumanMatchRecorder
    from ptcg_rl.eval.live_view import LiveViewer

    rng = random.Random(args.seed + game_index if args.seed is not None else None)
    deck_file = args.deck_file or str(_REPO / "decks" / args.deck / "deck.csv")
    my_deck = load_deck(deck_file)

    if args.opp == "random":
        opp_deck, opp_policy = list(my_deck), random_policy(rng)
        opp_label = "random"
    else:
        from ptcg_rl.eval.rule_based_opponents import load_opponent
        opp_deck, opp_policy = load_opponent(args.opp)
        opp_label = args.opp

    me = int(args.side)
    decks = [my_deck, opp_deck] if me == 0 else [opp_deck, my_deck]
    human_name = f"you({args.deck})"
    team_names = ([human_name, opp_label] if me == 0
                  else [opp_label, human_name])

    policy = (_load_policy(args.policy, args.history_events)
              if args.policy else None)
    if policy is not None:
        policy.reset()
    stop_contexts = (frozenset(int(x) for x in args.stop_contexts.split(","))
                     if args.stop_contexts else frozenset(DEFAULT_STOP_CONTEXTS))

    match_dir = session_dir / f"game{game_index:02d}"
    rec = HumanMatchRecorder(match_dir, meta={
        "deck": args.deck, "deck_file": deck_file, "opponent": opp_label,
        "human_side": me, "takeover": bool(args.takeover),
        "actor": args.actor,
        "llm_endpoint": args.llm_endpoint if args.actor == "llm" else None,
        "llm_knowledge": args.llm_knowledge if args.actor == "llm" else None,
        "policy": args.policy, "team_names": team_names,
        "stop_contexts": sorted(stop_contexts),
        "decks": {"player0": decks[0], "player1": decks[1]},
    })

    llm = None
    llm_fb = _SuggestFallback()
    if args.actor == "llm":
        llm = _build_llm(args, deck_file, match_dir,
                         f"{opp_label}#g{game_index}", llm_fb)

    viewer = None
    if args.serve:
        for port in (args.serve, 0):  # 使用中なら空きポートへフォールバック
            try:
                viewer = LiveViewer(team_names, port=port,
                                    title=f"{human_name} vs {opp_label}",
                                    viewer_side=me)  # 実バトル同様に情報を制限
                url = viewer.start()
                break
            except OSError as e:
                viewer = None
                if port == 0:
                    print(f"⚠ ライブ盤面サーバを起動できません（{e}）。"
                          "ターミナルのみで続行します")
        if viewer:
            print(f"\n◆ ライブ盤面: {url} "
                  f"（同一LANなら http://<このマシンのIP>:{url.rsplit(':', 1)[1]}）")

    g = PTCGGame(decks[0], decks[1])
    obs = g.reset()
    if viewer:
        viewer.update(json.loads(g.visualize()))
    steps = 0
    aborted = False
    try:
        while not g.is_terminal() and steps < 20000:
            sel = obs.get("select")
            if sel is None:
                obs = g.step([])
                steps += 1
                continue
            actor = g.acting_player
            t0 = time.monotonic()
            if actor != me:
                chosen = [int(i) for i in (opp_policy(obs) or [])]
                source = "opponent"
                suggest = None
            else:
                suggest = ([int(i) for i in (policy(obs) or [])]
                           if policy is not None else None)
                stop_here = (_should_stop(sel, stop_contexts,
                                          suggest=suggest,
                                          scope=args.stop_scope)
                             or not _selection_ok(list(suggest or []), sel))
                if args.actor == "policy":  # 対照ベースライン: 停止なし
                    chosen, source = list(suggest or []), "policy"
                elif llm is not None:
                    # LLMデモンストレータ: 要所はLLM、他はベース方策
                    if stop_here:
                        llm_fb.set(list(suggest or []))
                        try:
                            chosen = [int(i) for i in (llm(obs) or [])]
                        except Exception:
                            chosen = list(suggest or [])
                            llm_fb.used = True
                        if llm_fb.used or not _selection_ok(chosen, sel):
                            chosen, source = list(suggest or []), "policy"
                        else:
                            source = "llm"
                    else:
                        llm.history.observe(obs)  # 履歴の欠落防止
                        chosen, source = list(suggest or []), "policy"
                elif (not args.takeover) or stop_here:
                    ans = _ask_human(obs, names, suggest, args.yes)
                    if ans == "quit":
                        aborted = True
                        break
                    chosen, source = ans, "human"
                else:
                    chosen, source = list(suggest or []), "policy"
            wall_ms = (time.monotonic() - t0) * 1000
            obs_prev = obs
            obs = g.step(chosen)  # 失敗した決定は記録しない（進行とのズレ防止）
            rec.record(actor, obs_prev, chosen, source, wall_ms, suggest)
            steps += 1
            if viewer:
                viewer.update(json.loads(g.visualize()))
    except KeyboardInterrupt:
        aborted = True
        print("\n（中断: ここまでの記録を保存します）")
    except Exception:
        import traceback
        aborted = True
        (match_dir / "error.txt").write_text(traceback.format_exc(),
                                             encoding="utf-8")
        print(f"\n（エラー発生: ここまでの記録を保存します。詳細 {match_dir}/error.txt）")

    # ここから先はどの経路でも記録を保存しきる（絶対に落とさない）
    winner = -1 if aborted else g.winner()
    turns = int(g.current.get("turn", 0)) if g.current else 0
    try:
        viz = json.loads(g.visualize())
    except Exception:
        viz = []
    if viewer:
        try:
            viewer.update(viz, done=True,
                          rewards=None if winner < 0 else
                          [1 if winner == 0 else -1, 1 if winner == 1 else -1])
        except Exception:
            pass
    try:
        g.finish()
    except Exception:
        pass

    result = rec.finalize(winner, turns, steps, viz, team_names,
                          aborted=aborted, viewer_side=me)
    outcome = ("中断" if aborted else
               "引き分け" if winner < 0 else
               "勝ち" if winner == me else "負け")
    print(f"\n◆ 対局終了: {outcome}（turns={turns}, 決定数={rec.n_decisions}）")
    if llm is not None:
        s = llm.stats.summary()
        (match_dir / "llm_stats.json").write_text(
            json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  LLM統計: 1発OK {s['llm_ok_first']} / リトライOK {s['llm_ok_retry']}"
              f" / フォールバック {s['bc_fallbacks']} (率{s['fallback_rate']:.0%})")
    print(f"  記録: {match_dir}/  （decisions.jsonl / replay.html）")

    if viewer:
        if sys.stdin.isatty():
            try:
                input("ブラウザで確認後、Enterで終了> ")
            except (EOFError, KeyboardInterrupt):
                pass
        viewer.stop()
    result["aborted"] = aborted
    return result


def main() -> None:
    args = _parse_args()
    if args.takeover and not args.policy:
        raise SystemExit("--takeover には --policy が必要です")
    if args.actor in ("llm", "policy") and not args.policy:
        raise SystemExit(f"--actor {args.actor} には --policy（ベース方策）が必要です")
    names = _jp_names()
    if not names:
        print(f"⚠ 和名CSVが読めません: {JP_CARD_CSV} — カード名は英語のみで表示されます")
    session = args.session or datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = _REPO / args.out_root / session
    # 同一セッション再実行では既存対局を上書きせず次の番号から続ける
    existing = [int(p.name[4:]) for p in session_dir.glob("game*")
                if p.is_dir() and p.name[4:].isdigit()]
    start = (max(existing) + 1) if existing else 0
    if start:
        print(f"◆ セッション再開: 既存 {len(existing)} 対局 → game{start:02d} から")
    print(f"◆ セッション: {session_dir}")
    for i in range(start, start + args.games):
        r = play_one_game(args, i, names, session_dir)
        if r.get("aborted"):
            if not sys.stdin.isatty():
                break
            try:
                ans = input("この対局は中断しました。次の対局へ進みますか? [y/N] ")
            except (EOFError, KeyboardInterrupt):
                break
            if ans.strip().lower() not in ("y", "yes"):
                break


if __name__ == "__main__":
    main()
