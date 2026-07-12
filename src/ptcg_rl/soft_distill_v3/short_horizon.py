"""H6 step1b: 短地平線アドバンテージのターゲット抽出。REQUIREMENTS §8.8.8-8.8.9。

序盤プランは最終勝敗をほぼ動かさない（§8.8.7でV_eot序盤AUC0.63が上限）。代わりに
「そのターンのプランが動かす近未来の実利」を葉ターゲットにする。近未来の実利＝
盤面ポテンシャル Φ=state_value(サイド差0.75+盤面0.20+山0.05, デッキ非依存) の
H手先までの前進。prize は序盤スパースだが Φ の盤面項(HP+エネ+ベンチ)は序盤から動く。

各 end-of-turn 局面 (game_id, side, turn=t) に対し:
  won        = 最終勝敗（value>0）
  short_prize= H手先の prize lead が現在より増えたか
  short_pot  = H手先の Φ が現在より増えたか（推奨・盤面込みで序盤も密）
  delta_phi  = ΔΦ（回帰用の連続ターゲット）
を生エピソードから復元する。Φ・prize はいずれも公開情報なので片側obsで足りる。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..mcts_expert.heuristics import state_value

_REPO = Path(__file__).resolve().parents[3]
RAW_DIR = _REPO / "data" / "episodes" / "pokemon-tcg-ai-battle" / "raw"


def turn_series(episode: dict) -> dict[int, dict]:
    """global turn -> {"prize": (p0残,p1残), "phi": {0:Φ0, 1:Φ1}}。

    各ステップの各agent観測から prize残数と Φ を記録する（公開情報）。同一turnが
    複数回現れる場合は後勝ち（そのターンの最終状態に寄せる）。
    """
    out: dict[int, dict] = {}
    for st in episode.get("steps") or []:
        for agent in (0, 1):
            if agent >= len(st):
                continue
            obs = st[agent].get("observation") or {}
            cur = obs.get("current") or {}
            pl = cur.get("players") or []
            if len(pl) < 2:
                continue
            t = cur.get("turn")
            if t is None:
                continue
            t = int(t)
            rec = out.setdefault(t, {"prize": None, "phi": {}})
            rec["prize"] = (len(pl[0].get("prize") or []), len(pl[1].get("prize") or []))
            # Φ はどちらのagent視点でも公開盤面から同値。両側分を埋める。
            rec["phi"][agent] = float(state_value(obs, agent))
            other = 1 - agent
            if other not in rec["phi"]:
                rec["phi"][other] = float(state_value(obs, other))
    return out


def _lead(prize: tuple[int, int], side: int) -> int:
    """side視点の prize lead = 相手残 − 自残（大きいほど自分が多く取っている）。"""
    p0, p1 = prize
    return (p1 - p0) if side == 0 else (p0 - p1)


def build_targets(
    samples: list[dict], eot_idx: list[int], horizon: int,
    raw_dir: Path | str = RAW_DIR,
) -> tuple[list[int], dict[str, np.ndarray]]:
    """end-of-turn 各局面へ won/short_prize/short_pot/delta_phi を付ける。

    H手先 = 「t より大きい記録済み turn のうち t+horizon 以上で最小」、無ければ最終turn。
    復元できた局面の index リストと、各ターゲットの配列(dict)を返す。
    """
    raw_dir = Path(raw_dir)
    need = {samples[i]["game_id"] for i in eot_idx}
    series: dict[int, dict[int, dict]] = {}
    for g in need:
        f = raw_dir / f"{g}.json"
        if not f.exists():
            continue
        try:
            series[g] = turn_series(json.load(open(f, encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue

    keep: list[int] = []
    won, sp, spot, dphi = [], [], [], []
    for i in eot_idx:
        s = samples[i]
        g, side, t = s["game_id"], int(s["side"]), int(s["turn"])
        ser = series.get(g)
        if not ser or t not in ser:
            continue
        turns = sorted(ser)
        future = [tt for tt in turns if tt >= t + horizon]
        tt = future[0] if future else turns[-1]
        now, fut = ser[t], ser[tt]
        # prize
        sp_ok = 0.0
        if now["prize"] is not None and fut["prize"] is not None:
            sp_ok = 1.0 if _lead(fut["prize"], side) > _lead(now["prize"], side) else 0.0
        # Φ
        phi_now = now["phi"].get(side)
        phi_fut = fut["phi"].get(side)
        if phi_now is None or phi_fut is None:
            continue
        keep.append(i)
        won.append(float(s["value"] > 0))
        sp.append(sp_ok)
        spot.append(1.0 if phi_fut > phi_now else 0.0)
        dphi.append(float(phi_fut - phi_now))
    return keep, {
        "won": np.asarray(won, dtype=np.float32),
        "short_prize": np.asarray(sp, dtype=np.float32),
        "short_pot": np.asarray(spot, dtype=np.float32),
        "delta_phi": np.asarray(dphi, dtype=np.float32),
    }


def cache_targets(
    glob_pat: str, horizon: int, out_path: str,
    raw_dir: Path | str = RAW_DIR,
) -> dict:
    """全 end-of-turn 局面のターゲットを (game_id, side, turn) キーで保存する。

    step2 の学習が生エピソード再パースなしで won/short_pot を引けるようにする。
    """
    import torch

    from .veot import build_end_of_turn_indices
    from ..data.episode_convert import load_human_samples

    samples = load_human_samples(glob_pat)
    eot = build_end_of_turn_indices(samples)
    keep, tgts = build_targets(samples, eot, horizon, raw_dir)
    table: dict[tuple, dict] = {}
    for pos, i in enumerate(keep):
        s = samples[i]
        key = (int(s["game_id"]), int(s["side"]), int(s["turn"]))
        table[key] = {k: float(v[pos]) for k, v in tgts.items()}
    payload = {"horizon": horizon, "glob": glob_pat, "n": len(table), "table": table}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return {"n_eot": len(eot), "n_labeled": len(keep), "out": out_path}
