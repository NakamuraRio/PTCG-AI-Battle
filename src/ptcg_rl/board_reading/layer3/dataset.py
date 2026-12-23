"""ラベルレコード → 残差モデルの入力サンプル。

保存しているのは**生観測と生ログ列**であり、特徴量化した配列ではない。
理由は2つ。

- 特徴スキーマ（`soft_distill_v3.features.SCHEMA_VERSION`）は凍結対象で、提出物と
  1ビットも違ってはいけない。学習時に凍結モジュールを通して符号化すれば、
  データ生成時とのズレが構造的に起きない
- 後から特徴を足したくなってもラベルを作り直さずに済む

**不変条件**: ここで組んだサンプルを Δ=0 の残差モデルへ通したとき、選ぶ手は
教師の実選択と厳密に一致しなければならない。一致しないなら、符号化・履歴・
教師スコアの受け渡しのどこかが本番経路とズレている。`check_teacher_identity`
がそれを全レコードで検査する。
"""
from __future__ import annotations

import glob
import gzip
import pickle
from pathlib import Path

import numpy as np


def load_records(dirs: list[str]) -> list[dict]:
    recs: list[dict] = []
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "labels" / "*.pkl.gz"))):
            payload = pickle.load(gzip.open(f, "rb"))
            s = payload["summary"]
            real = 0.5 if s["winner"] < 0 else float(s["winner"] == s["side"])
            for r in payload["records"]:
                r.setdefault("carrier_outcome", real)
                recs.append(r)
    return recs


def lethal_option_indices(rec: dict) -> set[int]:
    """この決定で「証明済みに確実リーサル」な選択肢の index 集合（f4 または f5b）。

    f4 = 打点 ≥ 残HP ∧ 護りなし ∧ そのKOで残りサイドを取り切る（＝勝ち）。
    f5b = ボス対象版。どちらも**公開情報だけで数式的に決まる**ので、
    ここに測定ノイズ由来の縮小をかける理由が無い（G2b・D29の③）。
    """
    try:
        from ..oracle_features import candidate_oracle_features
        orc = candidate_oracle_features(rec["obs"])
    except Exception:                                           # noqa: BLE001
        return set()
    return {i for i in range(len(orc))
            if float(orc[i][3]) > 0.5 or float(orc[i][5]) > 0.5}


def encode_record(rec: dict, gate: str = "") -> dict:
    """1レコードを `collate_v3` が食える形へ。配備時 `SoftDistillPolicy` と同一経路。"""
    from ...soft_distill_v3 import features as V3

    obs = rec["obs"]
    me = int(obs["current"]["yourIndex"])
    history = V3.encode_history(list(rec["history_events"]), me)
    sample = V3.encode_observation_v3(obs, history)
    # 残差経路の入力。推論側（`SoftDistillPolicy.__call__`）と同じキー・同じ型。
    sample["selected"] = list(rec["chosen"])
    sample["teacher_scores"] = np.asarray(rec["scores"], dtype=np.float32)
    if gate:
        # ゲート付きの重みは、バッチに residual_gate が無いと例外になる（黙って
        # 全開にしない設計）。学習・推論で同じ述語を通すため、ここで付ける。
        from ...soft_distill_v3.decision_gate import get_gate
        sample["residual_gate"] = 1.0 if get_gate(gate)(rec["obs"]) else 0.0
    return sample


def check_teacher_identity(net, recs: list[dict], device: str = "cpu",
                           limit: int | None = None, gate: str = "") -> dict:
    """Δ=0 の残差モデルが、全レコードで教師と同じ手を選ぶかを検査する。

    残差蒸留の全ての価値は「Δ=0 なら教師と厳密一致」に乗っている。学習前に
    これが崩れていたら、そのあとの学習・評価・提出は全部その上に積まれる。
    """
    import torch

    from ...soft_distill_v3.model import collate_v3, topk_stable

    bad: list[dict] = []
    n = 0
    for rec in recs[:limit] if limit else recs:
        sample = encode_record(rec, gate)
        batch = collate_v3([sample], device)
        with torch.no_grad():
            logits, count_logits, _ = net(batch)
        sel = rec["obs"]["select"]
        n_opt = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n_opt, 60)
        mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
        mask[lo:hi + 1] = True
        k = int(count_logits[0].masked_fill(~mask, -1e9).argmax().item())
        act = topk_stable(logits[0, :n_opt], k) if k > 0 else []
        n += 1
        if act != list(rec["chosen"]):
            bad.append({"opponent": rec["opponent"], "seed": rec["seed"],
                        "decision_index": rec["decision_index"],
                        "model": act, "teacher": rec["chosen"],
                        "ctx": rec["context"]})
    return {"n": n, "mismatch": len(bad), "examples": bad[:5]}
