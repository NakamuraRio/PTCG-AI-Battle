"""T7: C3 コーパス（実メタ人間対戦・72型）上のプローブ経路。

@legacy9 ロールアウト（9型・自己生成）と違い、型読みの評価を実メタ分布で行う（D5裁定）。

- 対象: `data/board_reading/pretrain/{val,test,test_palsystem}/shard_*.pt`
  （C3 所有。**読み出しのみ**。サンプルは v3 エンコード済みで collate_v3 に直結できる）
- プローブの学習と評価の分割:
    fit / model-select … コーパス **val 分割**の試合を試合単位 85/15 で分ける
    評価              … コーパス **test 分割の全792試合**（指令の「test分割で評価」に一致）
    test_palsystem    … 同じプローブを当てて**報告のみ**（判定に使わない）
  こうすると評価 n を削らずに、プローブ学習と評価が試合単位で完全に分離される。
- ラベル:
  (a) `lab_opp_archetype` — クラス表は manifest の分布キー（頻度降順）を正典として固定
  (b) ボス在否 — `lab_opp_hand_missing == ""`（known）のレコードのみ。1182 ∈ lab_opp_hand_ids
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

BOSS_ID = 1182

# collate_v3 が消費するキー（余計なラベルキーを渡さないための射影）
_V3_KEYS = (
    "entity_card_ids", "entity_cont", "entity_pos", "global_feats",
    "candidate_type_ids", "candidate_source_card_ids", "candidate_target_card_ids",
    "candidate_context_ids", "candidate_select_type_ids",
    "candidate_context_card_ids", "candidate_effect_card_ids",
    "candidate_attack_ids", "candidate_cont", "equiv_ids",
    "history_type_ids", "history_player_ids", "history_card_ids",
    "history_target_card_ids", "history_attack_ids", "history_cont",
    "min_count", "max_count",
)


def load_manifest(corpus_dir: str) -> dict:
    return json.loads((Path(corpus_dir) / "manifest.json").read_text())


def archetype_classes(manifest: dict) -> list[str]:
    """クラス表の正典: manifest の試合×側分布を頻度降順・同数は名前順で固定する。"""
    dist = manifest["opp_archetype_dist_by_game_side"]
    return [k for k, _v in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))]


def shard_paths(corpus_dir: str, split: str) -> list[Path]:
    return sorted((Path(corpus_dir) / split).glob("shard_*.pt"))


def encode_split(encoder, corpus_dir: str, split: str, classes: list[str],
                 batch_size: int = 256, max_shards: int | None = None,
                 ablate_history: bool = False, log=print) -> dict[str, np.ndarray]:
    """split の全 shard を流して h とラベル配列を返す（shard 単位のストリーミング）。

    ablate_history=True は履歴フィールドを空にして encode する（バッテリーの
    アブレーションと同じ定義: history_lengths=0 → GRU 寄与が厳密に 0）。
    """
    import torch

    from ..soft_distill_v3.model import collate_v3

    cls_index = {c: i for i, c in enumerate(classes)}
    hs, glob, arch, boss, gid, turn = [], [], [], [], [], []
    n_unknown_arch = 0
    t0 = time.time()
    paths = shard_paths(corpus_dir, split)
    if max_shards is not None:
        paths = paths[:max_shards]
    for pi, p in enumerate(paths):
        payload = torch.load(p, map_location="cpu", weights_only=False)
        samples = payload["samples"]
        for i in range(0, len(samples), batch_size):
            chunk = samples[i:i + batch_size]
            feats = []
            for s in chunk:
                f = {k: s[k] for k in _V3_KEYS}
                if ablate_history:
                    f = dict(f)
                    for hk in ("history_type_ids", "history_player_ids",
                               "history_card_ids", "history_target_card_ids",
                               "history_attack_ids"):
                        f[hk] = np.zeros(0, dtype=np.int64)
                    f["history_cont"] = np.zeros((0, s["history_cont"].shape[1]),
                                                 dtype=np.float32)
                feats.append(f)
            b = collate_v3(feats, encoder.device)
            with torch.no_grad():
                state = encoder.net._encode(b)[0]
            hs.append(state.cpu().numpy())
            for s in chunk:
                glob.append(np.asarray(s["global_feats"], dtype=np.float32))
                a = cls_index.get(str(s["lab_opp_archetype"]), -1)
                if a < 0:
                    n_unknown_arch += 1
                arch.append(a)
                if s.get("lab_opp_hand_missing"):
                    boss.append(-1)                      # 欠測
                else:
                    ids = s.get("lab_opp_hand_ids") or []
                    boss.append(1 if BOSS_ID in ids else 0)
                gid.append(str(s["game_id"]))
                turn.append(int(s.get("turn", 0)))
        if (pi + 1) % 4 == 0:
            log(f"[corpus/{split}] shard {pi+1}/{len(paths)}  {time.time()-t0:.0f}s")
    log(f"[corpus/{split}] {sum(len(x) for x in hs)}件  {time.time()-t0:.0f}s")
    return {
        "h": np.concatenate(hs, 0).astype(np.float32),
        "glob": np.stack(glob).astype(np.float32),
        "arch": np.asarray(arch, dtype=np.int64),
        "boss": np.asarray(boss, dtype=np.int64),
        "game_id": np.asarray(gid),
        "turn": np.asarray(turn, dtype=np.int64),
        "n_unknown_arch": np.asarray([n_unknown_arch]),
    }


def _fit_select_split(game_ids: np.ndarray, frac_fit: float = 0.85) -> np.ndarray:
    """val 分割内の試合を fit / model-select に分ける（md5 ハッシュで決定的）。"""
    import hashlib

    def bucket(g: str) -> bool:
        return int(hashlib.md5(f"probe_{g}".encode()).hexdigest(), 16) % 100 \
            < frac_fit * 100

    uniq = {g: bucket(g) for g in np.unique(game_ids)}
    return np.asarray([uniq[g] for g in game_ids])


def run_corpus_probes(corpus_dir: str, encoder, device: str = "cpu",
                      seed: int = 0, max_shards: int | None = None,
                      ablate_history: bool = False,
                      return_proba: bool = False, log=print) -> dict:
    """コーパスプローブ一式: (a)72型アーキタイプ / (b)ボス在否 × (h / raw_global)。

    返り値には test（判定用）と test_palsystem（報告のみ）の両方を含む。
    """
    from .probes import run_probe

    manifest = load_manifest(corpus_dir)
    classes = archetype_classes(manifest)
    enc_args = dict(batch_size=256, max_shards=max_shards,
                    ablate_history=ablate_history, log=log)
    val = encode_split(encoder, corpus_dir, "val", classes, **enc_args)
    test = encode_split(encoder, corpus_dir, "test", classes, **enc_args)
    pals = encode_split(encoder, corpus_dir, "test_palsystem", classes, **enc_args)

    fit_mask = _fit_select_split(val["game_id"])
    out: dict = {"corpus_dir": corpus_dir, "n_classes": len(classes),
                 "ablate_history": ablate_history,
                 "probe_train": "corpus val split (fit85/select15 by game)",
                 "labels": {}}

    def probe_for(label_key: str, n_classes: int, extra_valid=None) -> dict:
        res_label: dict = {}
        for eval_name, ev in (("test", test), ("test_palsystem", pals)):
            xs, ys, gs, ts = {}, {}, {}, {}
            for name, data, mask in (
                ("train", val, fit_mask),
                ("val", val, ~fit_mask),
                ("test", ev, np.ones(len(ev["h"]), dtype=bool)),
            ):
                v = data[label_key] >= 0
                if extra_valid is not None:
                    v &= extra_valid(data)
                m = v & mask
                xs[name] = {"h": data["h"][m], "glob": data["glob"][m]}
                ys[name] = data[label_key][m]
                gs[name] = data["game_id"][m]
                ts[name] = data["turn"][m]
            variants = {}
            for vari, key, shuf in (("h", "h", False),
                                    ("h_shuffled", "h", True),
                                    ("raw_global", "glob", False)):
                variants[vari] = run_probe(
                    {sp: xs[sp][key] for sp in xs}, ys, gs, ts, n_classes,
                    seed=seed, device=device,
                    with_turn_curve=(vari == "h" and eval_name == "test"),
                    shuffle_control=shuf,
                    return_proba=(return_proba and vari == "h"
                                  and eval_name == "test"))
                log(f"[corpus-probe] {label_key}/{eval_name}/{vari}: "
                    f"retained={variants[vari]['retained_bits']} "
                    f"auc={variants[vari]['auc']}")
            res_label[eval_name] = variants
        return res_label

    out["labels"]["arch_72"] = probe_for("arch", len(classes))
    out["labels"]["boss_in_opp_hand"] = probe_for("boss", 2)
    out["boss_known_stats"] = {
        "test_known": int((test["boss"] >= 0).sum()),
        "test_missing": int((test["boss"] < 0).sum()),
        "test_positive_rate": round(float(
            (test["boss"] == 1).sum() / max(1, (test["boss"] >= 0).sum())), 4),
        "val_known": int((val["boss"] >= 0).sum()),
    }
    out["arch_unknown_records"] = int(val["n_unknown_arch"][0]
                                      + test["n_unknown_arch"][0]
                                      + pals["n_unknown_arch"][0])
    return out
