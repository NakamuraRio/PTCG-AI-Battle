"""CardDB ローダのスモーク（小フィクスチャCSV）。"""
from ptcg_rl.data import load_cards


def test_load_cards(tmp_path):
    csv = tmp_path / "cards.csv"
    csv.write_text(
        "Card ID,Name,Category,HP\n"
        "1,Pikachu,Pokemon,60\n"
        "2,Potion,Trainer,\n",
        encoding="utf-8",
    )
    db = load_cards(csv)
    assert db.num_cards == 2
    assert db.get(1)["name"] == "Pikachu"
