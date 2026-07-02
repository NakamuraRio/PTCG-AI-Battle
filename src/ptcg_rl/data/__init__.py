from .cards import CardDB, load_cards
from .replays import ReplayDataset, parse_replay
__all__ = ["CardDB", "load_cards", "ReplayDataset", "parse_replay"]


def __getattr__(name):  # expert_gen は重い import（SDK）を伴うため遅延公開
    if name in {"generate", "load_samples", "to_featurized", "load_rulebase"}:
        from . import expert_gen
        return getattr(expert_gen, name)
    raise AttributeError(name)
