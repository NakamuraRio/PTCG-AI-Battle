"""PPO自己対戦＋監視の最小スモーク。実SDK未取得なら自動スキップ。"""
import glob
import os
import pytest

from ptcg_rl.envs import sdk_adapter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _find_deck():
    """実在する deck.csv を解決（configs/ → decks/<deck>/ の順）。無ければ None。"""
    cands = [os.path.join(REPO, "configs", "deck.csv")]
    cands += sorted(glob.glob(os.path.join(REPO, "decks", "*", "deck.csv")))
    return next((c for c in cands if os.path.exists(c)), None)


DECK = _find_deck()


def _ready() -> bool:
    try:
        sdk_adapter.load_sdk()
        return DECK is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="cg SDK / deck.csv 未取得")


def _trainer():
    from ptcg_rl.envs import load_deck
    from ptcg_rl.agents.pointer_policy import PointerActorCritic
    from ptcg_rl.training.ppo_ptcg import PPOPTCGTrainer
    cfg = dict(device="cpu", lr=3e-4, gamma=0.997, gae_lambda=0.95, clip_eps=0.2,
               epochs=1, minibatch_size=128, vf_coef=0.5, ent_coef=0.01,
               max_grad_norm=0.5)
    net = PointerActorCritic(hidden=32)
    return PPOPTCGTrainer(net, load_deck(DECK), cfg)


def test_collect_and_update():
    tr = _trainer()
    data, stats = tr.collect(n_games=2)
    assert stats["samples"] > 0 and len(data) == stats["samples"]
    # adv/ret が各遷移に入っている
    assert all(hasattr(t, "adv") for t in data)
    losses = tr.update(data)
    assert set(losses) == {"pg", "vf", "ent", "kl"}
    assert tr.global_step == stats["samples"]


def test_full_resume_roundtrip(tmp_path):
    import torch
    tr = _trainer()
    data, _ = tr.collect(n_games=1)
    tr.update(data)
    step_before, upd_before = tr.global_step, tr.updates
    ck = str(tmp_path / "resume.pt")
    tr.save_full(ck)
    tr2 = _trainer()
    tr2.load_full(ck)
    assert tr2.global_step == step_before and tr2.updates == upd_before
    # optimizer状態も復元されている
    assert len(tr2.opt.state_dict()["state"]) > 0


def test_evaluate_and_replay(tmp_path):
    from ptcg_rl.eval import monitor
    tr = _trainer()
    ev = monitor.evaluate(tr.net, tr.deck, games=4, device="cpu")
    assert 0.0 <= ev["winrate"] <= 1.0
    assert ev["games"] == 4
    info = monitor.save_replay(tr.net, tr.deck, str(tmp_path / "step_00000001.json"),
                               device="cpu", keep=4)
    # 公式可視化フォーマットの JSON を保存する（Kaggle Visualizer にそのまま投入可）
    assert info["json"].endswith(".json") and os.path.exists(info["json"])
    assert os.path.getsize(info["json"]) > 2  # "[]" より大きい実データ
    assert info["winner"] in (-1, 0, 1)
