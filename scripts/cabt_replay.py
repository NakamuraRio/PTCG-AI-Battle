#!/usr/bin/env python
"""公式 cabt 環境で対戦し、HTMLリプレイを保存する（チームメイト方式と同方法）。

デッキ中心レイアウト: --deck <名> で decks/<名>/ を入出力ルートにする。
  入力デッキ : decks/<deck>/deck.csv
  既定モデル : decks/<deck>/models/policy_latest.pt（あれば自動利用）
  出力HTML   : decks/<deck>/replays/cabt_<opp>.html（-oで上書き可）

例:
  python scripts/cabt_replay.py --deck ver01 --opp random
  python scripts/cabt_replay.py --deck ver01 --opp self --model <任意の重み.pt>
公式ビジュアライザ assets/cabt_visualizer.html（scripts/build_cabt_visualizer.sh で生成）が
あれば Kaggle 同様の official 描画HTML、無ければ可視化JSONにフォールバックする。
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path

import torch
from ptcg_rl.envs import load_deck, random_policy
from ptcg_rl.agents.pointer_policy import PointerActorCritic
from ptcg_rl.eval import cabt_replay as C

RULE_BASED_OPPS = ["mega_lucario", "ionos", "dragapult", "mega_abomasnow"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="ver01", help="デッキ名。decks/<deck>/ を入出力に使う")
    ap.add_argument("--decks-dir", default="decks", help="デッキ群のルート")
    ap.add_argument("--model", default=None,
                    help="学習済み重み。無指定なら decks/<deck>/models/policy_latest.pt")
    ap.add_argument("--deck-file", default=None, help="デッキCSVの明示パス")
    ap.add_argument("--opp", default="mega_lucario",
                    choices=["self", "random"] + RULE_BASED_OPPS,
                    help=f"相手: self|random|{' |'.join(RULE_BASED_OPPS)}")
    ap.add_argument("-o", "--output", default=None, help="出力HTMLパス（既定: decks/<deck>/replays/）")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--card-emb", type=int, default=32,
                    help="カード埋め込みサイズ（学習時と一致必須。BCは64）")
    ap.add_argument("--visualizer", default=None,
                    help="公式ビジュアライザ(単一HTML)のパス。既定 assets/cabt_visualizer.html")
    ap.add_argument("--renderer", default=None,
                    help="[後方互換] 関数レンダラJS(cabt_renderer.js)のパス")
    args = ap.parse_args()

    deck_root = Path(args.decks_dir) / args.deck
    deck_file = args.deck_file or str(deck_root / "deck.csv")
    if args.model is None:
        cand = deck_root / "models" / "policy_latest.pt"
        args.model = str(cand) if cand.exists() else None
    if args.output is None:
        args.output = str(deck_root / "replays" / f"cabt_{args.opp}.html")

    deck = load_deck(deck_file)
    net = PointerActorCritic(hidden=args.hidden, card_emb=args.card_emb)
    if args.model:
        net.load_state_dict(torch.load(args.model, map_location="cpu"))
    net.eval()

    a0 = C.make_cabt_agent(net, deck, device="cpu", deterministic=True)

    if args.opp == "random":
        rp = random_policy(random.Random(0))
        a1 = lambda obs: (list(deck) if obs.get("select") is None else rp(obs))
        opp_label = "random"
    elif args.opp == "self":
        a1 = C.make_cabt_agent(net, deck, device="cpu", deterministic=True)
        opp_label = f"{args.deck}(self)"
    else:
        # ルールベース対戦相手
        from ptcg_rl.eval.rule_based_opponents import load_opponent
        opp_deck, opp_policy = load_opponent(args.opp)

        def a1(obs: dict) -> list:
            if obs.get("select") is None:
                return list(opp_deck)
            return opp_policy(obs)

        opp_label = args.opp

    names = [f"{args.deck}", opp_label]
    env = C.run_cabt(a0, a1)
    info = C.save_cabt_html(env, args.output, visualizer_html=args.visualizer,
                            renderer_js=args.renderer, agent_names=names)
    print(f"保存: {info['output']}  (renderer={info['renderer']}, steps={info['steps']})")
    if info["renderer"] == "official":
        print("→ ブラウザで開くとKaggle同様にステップ送りで盤面を再生できます。")
    elif info["renderer"] == "json":
        print("※ 公式ビジュアライザ未配置のため official 描画(HTML)は生成できません。"
              "保存した .json は KaggleリーダーボードのAgents→Open Visualizer で再生できます。\n"
              "  ローカルでHTML描画したい場合は bash scripts/build_cabt_visualizer.sh で\n"
              "  assets/cabt_visualizer.html を生成してから再実行してください。")


if __name__ == "__main__":
    main()
