"""教師データ生成のスモーク。実SDK + Alakazam rulebase 必須なら実行、無ければskip。"""
import os
import pytest

from ptcg_rl.envs import sdk_adapter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULEBASE = os.path.join(REPO, "decks", "Alakazam", "rulebase")


def _ready() -> bool:
    try:
        sdk_adapter.load_sdk()
        return os.path.exists(os.path.join(RULEBASE, "deck.csv"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="cg SDK / Alakazam rulebase 未取得")


def test_generate_mirror_smoke(tmp_path):
    from ptcg_rl.data.expert_gen import generate, load_samples, to_featurized
    from ptcg_rl import features as F

    # ミラーのみ（opponents/ のセットアップ不要）で少数ゲーム
    total = generate(deck="Alakazam", n_games=4, epsilon=0.2,
                     opponents=["mirror"], out_dir=str(tmp_path), seed=0,
                     shard_size=1000)
    assert total > 0

    samples = load_samples(str(tmp_path / "shard_*.pt"))
    assert len(samples) == total

    for s in samples[:50]:
        fo, label, value = to_featurized(s)
        # 次元整合
        assert fo.global_feats.shape == (F.GLOBAL_DIM,)
        assert fo.entity_cont.shape[1] == F.ENTITY_CONT_DIM
        assert fo.option_cont.shape[1] == F.OPTION_CONT_DIM
        n_opt = fo.n_options
        # ラベルは合法（option範囲内・重複なし）
        assert all(0 <= a < n_opt for a in label)
        assert len(set(label)) == len(label)
        # 価値は終端報酬
        assert value in (-1.0, 0.0, 1.0)


def test_mirror_instances_are_independent():
    """ミラー用の2インスタンスがグローバル状態を共有しないこと。"""
    from ptcg_rl.data.expert_gen import load_rulebase

    _, agent_a = load_rulebase("Alakazam", instance="a")
    _, agent_b = load_rulebase("Alakazam", instance="b")
    # 別モジュールの関数 = 別グローバル名前空間
    assert agent_a.__globals__ is not agent_b.__globals__
