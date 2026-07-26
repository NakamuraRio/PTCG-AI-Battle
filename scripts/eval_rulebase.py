#!/usr/bin/env python
"""デッキのルールベース vs サンプルルールベースの勝率を算出する。

cgエンジン(SDK)上で実戦と同一ロジックの試合を回し、対戦相手別＋総合の勝率を出す。
先攻/後攻は1戦ごとに自動で入れ替える（先攻有利の偏りを打ち消すため）。

ルールベース本体は decks/<deck>/rulebase/rule_agent_*.py、
サンプル対戦相手は opponents/<name>/main.py を流用する（チェックポイント不要）。

使い方:
  # Alakazam(フーディン) のルールベースをサンプル4種と各100戦（デフォルト）
  python scripts/eval_rulebase.py --deck Alakazam --games 100

  # 相手を絞る / 試合数を変える
  python scripts/eval_rulebase.py --deck Alakazam --games 30 --opponents dragapult,ionos

  # 結果を JSON 保存
  python scripts/eval_rulebase.py --deck Alakazam --out results/alakazam_rule_vs_rule.json
"""
from __future__ import annotations
import argparse
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

# src/ 配下の ptcg_rl を editable install なしで使えるよう追加
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE / "src") not in sys.path:
    sys.path.insert(0, str(_HERE / "src"))


def rulebase_dir(deck: str, sub: str = "rulebase") -> Path:
    """decks/<deck>/<sub>/ を返す（sub 既定は従来どおり rulebase/）。"""
    return _HERE / "decks" / deck / sub


@contextlib.contextmanager
def _chdir(path: Path):
    """一時的にカレントディレクトリを変更する。"""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_rulebase_agent(deck: str, sub: str = "rulebase") -> tuple[list[int], "callable"]:
    """decks/<deck>/<sub> の cgルールベースを (deck_ids, policy) で返す。

    rule_agent_*.py は冒頭で cwd の deck.csv を読み込むため、
    モジュール読み込み中だけ rulebase ディレクトリへ chdir する。
    """
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()  # `import cg` を解決（先に呼ばないと exec で失敗する）

    rb = rulebase_dir(deck, sub)
    cands = sorted(rb.glob("rule_agent_*.py"))
    if not cands:
        raise FileNotFoundError(
            f"{rb}/rule_agent_*.py が見つかりません。decks/{deck}/{sub}/ を確認してください。"
        )
    main_py = cands[0]

    with _chdir(rb):
        spec = importlib.util.spec_from_file_location(f"_rulebase_{deck}", main_py)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]

    deck_ids = [int(x) for x in (rb / "deck.csv").read_text().split() if x.strip()][:60]
    # rule_agent_*.py は state.turn==0 でログ状態を自己リセットするため、
    # ゲーム間のラッパは不要（mod.agent をそのまま使える）。
    return deck_ids, mod.agent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="デッキのルールベース vs サンプルルールベース 勝率算出"
    )
    ap.add_argument("--deck", default="Alakazam",
                    help="評価するデッキ名 (decks/<deck>/<rulebase-dir>/ を使用)")
    ap.add_argument("--rulebase-dir", default="rulebase",
                    help="decks/<deck>/ 配下のルールベースディレクトリ名 "
                         "(デフォルト: rulebase。改良版は rulebase_v2 等)")
    ap.add_argument("--games", type=int, default=100,
                    help="対戦相手ごとの試合数 (デフォルト: 100)")
    ap.add_argument("--opponents", default="dragapult,ionos,mega_lucario,mega_abomasnow",
                    help="カンマ区切りの対戦相手名 (opponents/<name>/)")
    ap.add_argument("--out", default=None, help="結果を JSON 保存するパス")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    from ptcg_rl.envs import play_game
    from ptcg_rl.eval.rule_based_opponents import load_opponent, OPPONENT_NAMES

    our_deck, our_policy = load_rulebase_agent(args.deck, args.rulebase_dir)
    opp_names = [o.strip() for o in args.opponents.split(",") if o.strip()]

    print(f"=== {args.deck} ルールベース({args.rulebase_dir}) vs サンプルルールベース ===")
    print(f"  試合数/相手 : {args.games}（先攻/後攻を1戦ごとに交互）")
    print(f"  対戦相手    : {', '.join(opp_names)}\n")

    results: dict = {}
    for name in opp_names:
        if name not in OPPONENT_NAMES:
            results[name] = {"error": f"未知の対戦相手（有効: {list(OPPONENT_NAMES)}）"}
            print(f"  vs {name:<16} SKIP（未知の対戦相手）")
            continue
        try:
            opp_deck, opp_policy = load_opponent(name)
        except Exception as e:  # noqa: BLE001
            results[name] = {"error": str(e)}
            print(f"  vs {name:<16} SKIP（{e}）")
            continue

        w = l = d = 0
        for i in range(args.games):
            side = i % 2  # 0: Alakazam先攻 / 1: 後攻
            if side == 0:
                res = play_game(our_policy, opp_policy, our_deck, deck1=opp_deck, record=False)
            else:
                res = play_game(opp_policy, our_policy, opp_deck, deck1=our_deck, record=False)
            if res.winner < 0:
                d += 1
            elif res.winner == side:
                w += 1
            else:
                l += 1
        total = w + l + d
        wr = w / total if total else 0.0
        results[name] = {"games": total, "wins": w, "losses": l, "draws": d, "winrate": wr}
        print(f"  vs {name:<16} 勝率 {wr:6.1%}  ({w}W {l}L {d}D / {total})")

    valid = {k: v for k, v in results.items() if "error" not in v}
    if valid:
        tot_g = sum(v["games"] for v in valid.values())
        tot_w = sum(v["wins"] for v in valid.values())
        mean_wr = sum(v["winrate"] for v in valid.values()) / len(valid)
        print("-" * 52)
        print(f"  総合勝率(全試合合算) : {tot_w / tot_g:6.1%}  ({tot_w}/{tot_g})")
        print(f"  平均勝率(相手ごと平均): {mean_wr:6.1%}")
    else:
        print("\n[警告] 評価できた対戦相手がありません。"
              "opponents/ が未セットアップなら `python scripts/setup_opponents.py` を実行してください。")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n結果を保存: {args.out}")


if __name__ == "__main__":
    main()
