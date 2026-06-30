import random
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/ptcg-ai-battle/vendor/cg-lib")

import torch

from lib.deck import load_deck

_DEFAULT_MODEL_PATH = Path(__file__).parent / "out" / "model4.pth"
_DEFAULT_SEARCH_COUNT = 10


def make_agent(deck_name: str | None = None, model_path: Path | str | None = None, search_count: int = _DEFAULT_SEARCH_COUNT):
    """デッキ名と学習済みモデルを固定したエージェント関数を返す。

    model_path が None または存在しない場合はランダムにフォールバックする。
    """
    deck = load_deck(deck_name)

    model = None
    if model_path is None:
        model_path = _DEFAULT_MODEL_PATH

    model_path = Path(model_path)
    if model_path.exists():
        try:
            from lib.mcts_agent import load_model
            model = load_model(model_path, device="cpu")
        except Exception as e:
            print(f"[agent] model load failed ({e}), falling back to random", flush=True)

    def agent(obs_dict: dict) -> list[int]:
        if obs_dict.get("select") is None:
            return deck

        if model is not None:
            try:
                from lib.mcts_agent import mcts_agent as _mcts
                with torch.inference_mode():
                    selected, _ = _mcts(obs_dict, deck, model, search_count)
                return selected
            except Exception as e:
                print(f"[agent] mcts error ({e}), falling back to random", flush=True)

        options = obs_dict["select"]["option"]
        max_count = obs_dict["select"]["maxCount"]
        return random.sample(list(range(len(options))), max_count)

    return agent


# ローカル開発用。提出時は scripts/build_submission.py で main.py を生成する。
agent = make_agent()
