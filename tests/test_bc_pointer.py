"""BC トレーナ(PointerActorCritic) のスモーク。SDK 不要（合成サンプル）。"""
import numpy as np
import torch

from ptcg_rl import features as F


def _make_sample(rng: np.random.Generator, n_ent: int, n_opt: int,
                 k_label: int = 1) -> dict:
    return {
        "entity_card_ids": rng.integers(0, F.NUM_CARD_IDS, n_ent).astype(np.int64),
        "entity_cont": rng.standard_normal((n_ent, F.ENTITY_CONT_DIM)).astype(np.float32),
        "global_feats": rng.standard_normal(F.GLOBAL_DIM).astype(np.float32),
        "option_type_ids": rng.integers(0, F.NUM_OPTION_TYPES, n_opt).astype(np.int64),
        "option_card_ids": rng.integers(0, F.NUM_CARD_IDS, n_opt).astype(np.int64),
        "option_cont": rng.standard_normal((n_opt, F.OPTION_CONT_DIM)).astype(np.float32),
        "label": list(rng.choice(n_opt, size=min(k_label, n_opt), replace=False)),
        "value": float(rng.choice([-1.0, 0.0, 1.0])),
    }


def _dataset(n: int = 40) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        n_opt = int(rng.integers(2, 6))
        n_ent = int(rng.integers(1, 8))
        # 一部は複数選択ラベル（set_logprob_entropy の経路を踏ませる）
        k = 2 if (i % 5 == 0 and n_opt >= 2) else 1
        s = _make_sample(rng, n_ent, n_opt, k)
        s["label"] = [int(x) for x in s["label"]]
        out.append(s)
    return out


def test_bc_train_step_finite_and_loadable(tmp_path):
    from ptcg_rl.training.bc_pointer import train_bc

    samples = _dataset(40)
    save = tmp_path / "bc_init.pt"
    net = train_bc(samples, hidden=32, card_emb=8, epochs=2, batch_size=8,
                   lr=1e-3, val_split=0.2, device="cpu", save_path=str(save))
    assert save.exists()

    # 保存重みが同一アーキの PointerActorCritic にロードできる
    from ptcg_rl.agents.pointer_policy import PointerActorCritic
    net2 = PointerActorCritic(hidden=32, card_emb=8)
    net2.load_state_dict(torch.load(save, map_location="cpu"))

    # forward が有限
    from ptcg_rl.agents.pointer_policy import collate
    from ptcg_rl.data.expert_gen import to_featurized
    fos = [to_featurized(s)[0] for s in samples[:4]]
    b = collate(fos, "cpu")
    logits, value = net2(b)
    assert torch.isfinite(logits[b.opt_mask]).all()
    assert torch.isfinite(value).all()


def test_net_kwargs_roundtrip():
    from ptcg_rl.agents.pointer_policy import PointerActorCritic, net_kwargs_of
    net = PointerActorCritic(hidden=48, card_emb=12)
    kw = net_kwargs_of(net)
    assert kw == {"hidden": 48, "card_emb": 12}
    # 抽出した次元で再構築 → state_dict をロードできる
    net2 = PointerActorCritic(**kw)
    net2.load_state_dict(net.state_dict())
