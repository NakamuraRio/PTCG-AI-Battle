#!/usr/bin/env python
"""C4: 本番転移測定 — 自提出（教師と挙動同一）の Kaggle 実対局で層2胴体の読みを測る。

指令: docs/board_reading/orders/C4.md（発注根拠 decisions.md D8）

why: フェーズ2の胴体はコーパス（本番ラダー上位帯）では読めたが、ローカル評価軸
@legacy9 へは転移しなかった。@legacy9 が試験場としてズレている可能性を、
**配備分布そのもの**（Δ=0 で教師と厳密同一に振る舞う自提出の本番対局）で確かめる。

段階:
  collect    ListEpisodes で自提出の全エピソードを列挙し JSON を回収（冪等）
  quarantine 自席の記録行動が教師ルールベースの出力と一致するかを全決定で照合
             （v3/v5 のような縮退エピソードを混ぜないための検疫）
  convert    C3 の変換器（build_reading_pretrain.convert_game）を import 再利用し、
             **自席視点のレコードだけ**を prod split として書き出す
  probe      C1 の器具（corpus_probe / probes）を import 再利用。プローブの fit は
             コーパス val 分割、評価は本番データのみ。3線（after/before/reservoir）
  report     prod_transfer.md / .json

例:
  OMP_NUM_THREADS=1 .venv/bin/python scripts/measure_prod_transfer.py \
      --stage collect --stage quarantine --stage convert --max-episodes 5
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = _REPO / "data" / "board_reading" / "prod_eval"
RAW_DIR = OUT_DIR / "raw"
RESULT_DIR = _REPO / "results" / "board_reading"
EP_URL = "https://www.kaggleusercontent.com/episodes/{eid}.json"

# 対象提出（orders/C4.md T1）。v3/v5 は本番で全決定が縮退した別分布なので絶対に含めない。
TARGET_SUBS = {
    55358276: "v6_pathA-residual-inline",
}
# 検疫の参照＝教師ルールベース本体。v6 は「v2 のルールベースをそのままインライン
# ＋Δ=0 の NN 層」なので、v2 パッケージの main.py が本番で走ったロジックそのもの。
# `tar xzf submissions/v2_kamitsuorochi_orig/v2_kamitsuorochi-orig.tar.gz -C <dir>`
TEACHER_PKG_DEFAULT = str(OUT_DIR / "teacher_pkg")


# ---------------------------------------------------------------- collect

def stage_collect(args) -> dict:
    """自提出のエピソードを列挙して JSON を回収する（既存ファイルは再取得しない）。"""
    import requests

    from collect_self_episodes import build_table, call

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict]] = {}
    for sid, tag in TARGET_SUBS.items():
        d = call({"submissionId": sid})
        eps = d.get("episodes") or []
        rows = build_table(eps, sid)
        for r in rows:
            r["submission_id"] = sid
            r["submission_tag"] = tag
        tables[str(sid)] = rows
        print(f"[collect] {tag}({sid}): {len(rows)}戦 "
              f"(自己対戦{sum(1 for r in rows if r['self_play'])})", flush=True)
        time.sleep(4)

    rows_all = [r for rows in tables.values() for r in rows]
    todo = [r["id"] for r in rows_all if not (RAW_DIR / f"{r['id']}.json").exists()]
    if args.max_episodes:
        todo = todo[: args.max_episodes]
    print(f"[collect] 未取得 {len(todo)} 件をDL", flush=True)
    dl = fail = 0
    for eid in todo:
        try:
            r = requests.get(EP_URL.format(eid=eid), timeout=120)
            if r.status_code == 200:
                tmp = (RAW_DIR / f"{eid}.json").with_suffix(".tmp")
                tmp.write_text(r.text)
                tmp.rename(RAW_DIR / f"{eid}.json")
                dl += 1
            else:
                fail += 1
                if r.status_code == 429:
                    time.sleep(60)
        except requests.RequestException:
            fail += 1
        time.sleep(0.8)
    have = sorted(int(p.stem) for p in RAW_DIR.glob("*.json"))
    payload = {
        "collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_subs": {str(k): v for k, v in TARGET_SUBS.items()},
        "tables": tables,
        "downloaded": dl, "download_failed": fail,
        "raw_present": len(have),
    }
    _write_json(OUT_DIR / "collect.json", payload)
    print(f"[collect] DL {dl} / 失敗 {fail} / 手元 {len(have)} 件", flush=True)
    return payload


# ---------------------------------------------------------------- quarantine

def stage_quarantine(args) -> dict:
    """自席の記録行動 vs 教師ルールベースの出力を全決定で照合する。

    v3/v5 の本番事故（全決定が `list(range(minCount))` へ縮退）と同型の異常を、
    測定に混ぜないための検疫。ルールベースは決定論なので健全なら一致率は 1.0。
    """
    from fingerprint_live_agent import iter_my_decisions, load_agent

    collect = json.loads((OUT_DIR / "collect.json").read_text())
    rows = [r for rows in collect["tables"].values() for r in rows]
    agent_fn, pkg = load_agent(Path(args.teacher_pkg).resolve(), "teacher")

    per_ep, tally = [], Counter()
    limit = args.max_episodes or len(rows)
    n_seen = 0
    for row in rows:
        path = RAW_DIR / f"{row['id']}.json"
        if not path.exists():
            continue
        n_seen += 1
        if n_seen > limit:
            break
        if row["self_play"]:
            # 自己対戦（提出直後のバリデーション戦）は相手も自分＝実相手ではない。
            # 検疫では両席を見ておくが、本測定からは除外する（reason で残す）。
            seats = [0, 1]
        else:
            seats = [int(row["my_index"])]
        ep = {"episode": row["id"], "submission_tag": row["submission_tag"],
              "self_play": row["self_play"], "seats": {}}
        for seat in seats:
            decisions = list(iter_my_decisions(path, seat))
            match = err = 0
            examples = []
            cwd = os.getcwd()
            os.chdir(pkg)
            try:
                for obs, act in decisions:
                    try:
                        got = agent_fn(json.loads(json.dumps(obs)))
                    except Exception as ex:                      # noqa: BLE001
                        err += 1
                        got = f"<{type(ex).__name__}>"
                    if got == act:
                        match += 1
                    elif len(examples) < 3:
                        examples.append({
                            "turn": (obs.get("current") or {}).get("turn"),
                            "recorded": act, "teacher": got,
                            "context": (obs.get("select") or {}).get("context"),
                        })
            finally:
                os.chdir(cwd)
            ep["seats"][str(seat)] = {
                "decisions": len(decisions), "match": match, "error": err,
                "rate": round(match / len(decisions), 4) if decisions else None,
                "mismatch_examples": examples,
            }
        # 判定: 本測定に使う席（自己対戦は除外）の一致率が閾値以上
        if row["self_play"]:
            ep["verdict"] = "excluded_selfplay"
        else:
            s = ep["seats"][str(int(row["my_index"]))]
            if not s["decisions"]:
                ep["verdict"] = "no_decisions"
            elif s["rate"] is not None and s["rate"] >= args.quarantine_min:
                ep["verdict"] = "pass"
            else:
                ep["verdict"] = "fail_divergent"
        tally[ep["verdict"]] += 1
        per_ep.append(ep)
        print(f"[quarantine] ep {row['id']} {ep['verdict']} "
              + " ".join(f"seat{k}={v['match']}/{v['decisions']}"
                         for k, v in ep["seats"].items()), flush=True)

    payload = {"teacher_pkg": str(pkg), "min_rate": args.quarantine_min,
               "verdicts": dict(tally), "per_episode": per_ep}
    _write_json(OUT_DIR / "quarantine.json", payload)
    print(f"[quarantine] {dict(tally)}", flush=True)
    return payload


# ---------------------------------------------------------------- convert

def stage_convert(args) -> dict:
    """検疫を通ったエピソードを C3 変換器で prod split へ（自席視点レコードのみ）。"""
    import torch

    from build_reading_pretrain import (SCHEMA_PRETRAIN, convert_game,
                                        turn_band)
    from deck_archetype_census import load_card_meta
    from ptcg_rl.soft_distill_v3.features import SCHEMA_VERSION

    quarantine = json.loads((OUT_DIR / "quarantine.json").read_text())
    collect = json.loads((OUT_DIR / "collect.json").read_text())
    seat_of = {r["id"]: (None if r["self_play"] else int(r["my_index"]))
               for rows in collect["tables"].values() for r in rows}
    tag_of = {r["id"]: r["submission_tag"]
              for rows in collect["tables"].values() for r in rows}
    ok = [e["episode"] for e in quarantine["per_episode"]
          if e["verdict"] == "pass"]
    if args.max_episodes:
        ok = ok[: args.max_episodes]
    print(f"[convert] 対象 {len(ok)} 試合", flush=True)

    cards = load_card_meta(_REPO / "data" / "raw" / "JP_Card_Data.csv")
    records: list[dict] = []
    agg = Counter()
    band_hand: Counter = Counter()
    per_game = []
    failed = Counter()
    for eid in ok:
        res, meta, stats = convert_game(str(RAW_DIR / f"{eid}.json"), cards)
        if res is None:
            failed[str(meta)] += 1
            continue
        seat = seat_of[eid]
        mine = [r for r in res if int(r["side"]) == seat]
        for r in mine:
            r["submission_tag"] = tag_of[eid]
        # 品質集計は自席レコードだけで取り直す（stats は両視点ぶんのため）
        known = sum(1 for r in mine if not r["lab_opp_hand_missing"])
        for r in mine:
            reason = r["lab_opp_hand_missing"] or "known"
            band_hand[(turn_band(int(r["turn"])), reason)] += 1
            agg[f"missing:{reason}"] += 1
        agg["records"] += len(mine)
        agg["known"] += known
        agg["snap_checked"] += stats.snap_checked
        agg["snap_failed"] += stats.snap_failed
        agg["opp_hand_visible_leak"] += stats.opp_hand_visible_leak
        agg["handcount_mismatch"] += stats.handcount_mismatch
        per_game.append({"episode": eid, "seat": seat, "records": len(mine),
                         "known": known,
                         "opp_archetype": mine[0]["lab_opp_archetype"] if mine else None})
        records.extend(mine)

    split_dir = OUT_DIR / "prod"
    split_dir.mkdir(parents=True, exist_ok=True)
    for old in split_dir.glob("shard_*.pt"):
        old.unlink()
    for i in range(0, len(records), args.shard_size):
        chunk = records[i:i + args.shard_size]
        path = split_dir / f"shard_{i // args.shard_size:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"schema": SCHEMA_PRETRAIN, "obs_schema": SCHEMA_VERSION,
                    "split": "prod", "samples": chunk}, tmp)
        os.replace(tmp, path)
        print(f"[convert] prod/{path.name} samples={len(chunk)}", flush=True)

    manifest = {
        "schema": SCHEMA_PRETRAIN,
        "obs_schema": SCHEMA_VERSION,
        "source": "Kaggle本番エピソード（自提出・教師と挙動同一）",
        "target_subs": {str(k): v for k, v in TARGET_SUBS.items()},
        "games": len(per_game),
        "games_failed": dict(failed),
        "records": int(agg["records"]),
        "label_quality": {
            "opp_hand_known": int(agg["known"]),
            "opp_hand_known_rate": round(agg["known"] / max(agg["records"], 1), 4),
            "missing_reasons": {k.split(":", 1)[1]: v for k, v in agg.items()
                                if k.startswith("missing:") and k != "missing:known"},
            "handcount_mismatch": int(agg["handcount_mismatch"]),
            "snapshots_checked": int(agg["snap_checked"]),
            "snapshots_failed": int(agg["snap_failed"]),
            "opp_hand_visible_leak_records": int(agg["opp_hand_visible_leak"]),
        },
        "opp_hand_by_turn_band": {f"{b}/{r}": n
                                  for (b, r), n in sorted(band_hand.items())},
        "per_game": per_game,
    }
    _write_json(OUT_DIR / "manifest_prod.json", manifest)
    print(json.dumps(manifest["label_quality"], ensure_ascii=False, indent=2))
    return manifest


# ---------------------------------------------------------------- probe

# 3線（battery_after_pretrain.md と同一の対象）
LINES = {
    "after": str(_REPO / "decks/HydrapplePathA/models/reading_pretrain"
                 "/reading_pretrain_best.pt"),
    "before": str(_REPO / "decks/HydrapplePathA/models/bc_soft_distill_pathA_v3_2.pt"),
    "reservoir": None,          # 乱数初期化 seed=0（C1 と同一）
}


def _prod_prior_retained(proba: np.ndarray, y: np.ndarray, groups: np.ndarray,
                         n_classes: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """参考列（Q-C4-001=B の裁定）: **本番自身の周辺分布**を分母にした保持bit。

    事前登録の主指標は「コーパスtrainの周辺分布」を分母にした保持bitのままで、
    こちらは判定に使わない。本番のボス正例率がコーパスと大きく違うため、
    絶対水準を読むときに分母のズレと表現の良し悪しを混同しないための参考値。
    """
    from ptcg_rl.board_reading.probes import _ce_bits, prior_ce_bits

    marg = np.bincount(y, minlength=n_classes).astype(float)
    marg /= marg.sum()
    point = prior_ce_bits(marg, y) - _ce_bits(proba, y)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    boots = []
    for _ in range(n_boot):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(prior_ce_bits(marg, y[idx]) - _ce_bits(proba[idx], y[idx]))
    return {
        "prior_ce_bits_prod": round(float(prior_ce_bits(marg, y)), 4),
        "retained_bits_prod_prior": round(float(point), 4),
        "retained_bits_prod_prior_ci95": (
            [round(float(np.percentile(boots, 2.5)), 4),
             round(float(np.percentile(boots, 97.5)), 4)]
            if len(boots) >= 100 else None),
    }


def _band_stats(y: np.ndarray, turns: np.ndarray) -> list[dict]:
    """ターン帯別の n と正例率（turn_auc の読み取り補助）。"""
    out = []
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 99)):
        m = (turns >= lo) & (turns <= hi)
        out.append({"turns": f"{lo}-{hi}", "n": int(m.sum()),
                    "positive_rate": (round(float((y[m] == 1).mean()), 4)
                                      if m.sum() else None)})
    return out


def _probe_one_line(enc, corpus_dir: str, classes: list[str], device: str,
                    max_shards: int | None, log=print) -> dict:
    """1本の胴体について: コーパス val で fit → **本番データで評価**。

    fit をコーパス val に固定するのが要点（orders/C4.md T3）。本番データで fit すると
    「本番で読めるか」でなく「本番で学べるか」を測ってしまう。器具は C1 と同一
    （corpus_probe.encode_split / _fit_select_split / probes.run_probe）。
    """
    from ptcg_rl.board_reading import corpus_probe as cp
    from ptcg_rl.board_reading.probes import run_probe

    val = cp.encode_split(enc, corpus_dir, "val", classes,
                          max_shards=max_shards, log=log)
    prod = cp.encode_split(enc, str(OUT_DIR), "prod", classes, log=log)
    fit_mask = cp._fit_select_split(val["game_id"])

    out: dict = {"labels": {}}
    for label_key, n_classes in (("boss", 2), ("arch", len(classes))):
        xs, ys, gs, ts = {}, {}, {}, {}
        for name, data, mask in (("train", val, fit_mask),
                                 ("val", val, ~fit_mask),
                                 ("test", prod, np.ones(len(prod["h"]), bool))):
            v = data[label_key] >= 0          # -1 = 欠測/クラス表外
            m = v & mask
            xs[name] = {"h": data["h"][m], "glob": data["glob"][m]}
            ys[name] = data[label_key][m]
            gs[name] = data["game_id"][m]
            ts[name] = data["turn"][m]
        variants = {}
        for vari, key, shuf in (("h", "h", False), ("h_shuffled", "h", True),
                                ("raw_global", "glob", False)):
            variants[vari] = run_probe(
                {sp: xs[sp][key] for sp in xs}, ys, gs, ts, n_classes,
                seed=0, device=device, with_turn_curve=(vari == "h"),
                shuffle_control=shuf, return_proba=(vari == "h"))
            log(f"[prod-probe] {label_key}/{vari}: "
                f"retained={variants[vari]['retained_bits']} "
                f"auc={variants[vari]['auc']} n={variants[vari]['n_test']}")
        # 参考列（判定不使用）: 本番自身の周辺分布を分母にした保持bit
        h = variants["h"]
        h.update(_prod_prior_retained(h["_proba_test"], h["_y_test"],
                                      h["_groups_test"], n_classes))
        if label_key == "boss":
            h["turn_bands"] = _band_stats(ys["test"], ts["test"])
        out["labels"][label_key] = variants
    out["prod_stats"] = {
        "records": int(len(prod["h"])),
        "boss_known": int((prod["boss"] >= 0).sum()),
        "boss_missing": int((prod["boss"] < 0).sum()),
        "boss_positive_rate": round(float((prod["boss"] == 1).sum()
                                          / max(1, (prod["boss"] >= 0).sum())), 4),
        "arch_unknown": int(prod["n_unknown_arch"][0]),
        "games": int(len(set(prod["game_id"].tolist()))),
    }
    return out


def stage_probe(args) -> dict:
    """3線 × (ボス在否 / 相手型) を本番データで評価し、ペア差 CI を出す。"""
    import torch

    from ptcg_rl.board_reading import corpus_probe as cp
    from ptcg_rl.board_reading.encode import FrozenEncoder
    from ptcg_rl.board_reading.probes import paired_delta_bits_ci
    from ptcg_rl.envs import sdk_adapter

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    torch.set_num_threads(4)
    sdk_adapter.load_sdk()

    classes = cp.archetype_classes(cp.load_manifest(args.corpus_dir))
    results = {}
    for tag, ckpt in LINES.items():
        print(f"[prod-probe] === {tag} ===", flush=True)
        enc = FrozenEncoder(ckpt, device=device,
                            random_init_seed=(0 if tag == "reservoir" else None))
        results[tag] = _probe_one_line(enc, args.corpus_dir, classes, device,
                                       args.max_shards)
        del enc
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    paired = {}
    for label in ("boss", "arch"):
        for a_tag, b_tag in (("after", "reservoir"), ("before", "reservoir"),
                             ("after", "before")):
            a = results[a_tag]["labels"][label]["h"]
            b = results[b_tag]["labels"][label]["h"]
            if not np.array_equal(a["_y_test"], b["_y_test"]):
                raise ValueError(f"{label}: test行が {a_tag}/{b_tag} で不一致")
            paired[f"{label}:{a_tag}-{b_tag}"] = paired_delta_bits_ci(
                a["_proba_test"], b["_proba_test"], a["_y_test"], a["_groups_test"])
            print(f"[prod-probe] Δ {label} {a_tag}-{b_tag}: "
                  f"{paired[f'{label}:{a_tag}-{b_tag}']}", flush=True)

    clean = {tag: _strip_private(res) for tag, res in results.items()}
    payload = {"corpus_dir": args.corpus_dir, "device": device,
               "lines": {k: (v or "random_init_seed=0") for k, v in LINES.items()},
               "probe_fit": "corpus val split (fit85/select15 by game)",
               "eval_on": "本番エピソード（自席視点のみ）",
               "results": clean, "paired": paired}
    _write_json(RESULT_DIR / "prod_transfer.json", payload)
    return payload


def _strip_private(obj):
    """`_proba_test` 等のプライベート配列を JSON 保存前に落とす（C1 と同じ作法）。"""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items()
                if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


# ---------------------------------------------------------------- 共通

def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, path)
    print(f"保存: {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", action="append", required=True,
                    choices=["collect", "quarantine", "convert", "peek", "probe"])
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="スモーク用: 先頭 n 試合のみ")
    ap.add_argument("--teacher-pkg", default=TEACHER_PKG_DEFAULT)
    ap.add_argument("--quarantine-min", type=float, default=1.0)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--corpus-dir",
                    default=str(_REPO / "data/board_reading/pretrain"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-shards", type=int, default=None,
                    help="スモーク用: コーパス val の先頭 n shard のみで fit")
    args = ap.parse_args()

    for stage in args.stage:
        if stage == "collect":
            stage_collect(args)
        elif stage == "quarantine":
            stage_quarantine(args)
        elif stage == "convert":
            stage_convert(args)
        elif stage == "peek":
            stage_peek(args)
        elif stage == "probe":
            stage_probe(args)


def stage_peek(args) -> None:
    """関門提出物: 変換レコードを人が読める形で数件表示し、リーク検査を再確認する。"""
    import torch

    from ptcg_rl.board_reading.corpus_probe import BOSS_ID

    shards = sorted((OUT_DIR / "prod").glob("shard_*.pt"))
    payload = torch.load(shards[0], map_location="cpu", weights_only=False)
    samples = payload["samples"]
    print(f"[peek] {shards[0].name} samples={len(samples)} schema={payload['schema']}")
    idxs = [0, len(samples) // 2, len(samples) - 1]
    for i in idxs:
        s = samples[i]
        boss = ("欠測" if s["lab_opp_hand_missing"]
                else int(BOSS_ID in (s["lab_opp_hand_ids"] or [])))
        print(f"--- #{i} ep={s['game_id']} side={s['side']} turn={s['turn']} "
              f"tag={s.get('submission_tag')}")
        print(f"    相手型={s['lab_opp_archetype']} / 自型={s['lab_my_archetype']}")
        print(f"    相手手札枚数={s['opp_hand_count']} 復元={s['lab_opp_hand_ids']} "
              f"欠測理由={s['lab_opp_hand_missing']!r} ボス在={boss}")
        print(f"    次の相手行動 type={s['lab_next_opp_type']} card={s['lab_next_opp_card']} "
              f"forced={s['lab_next_opp_forced']} / サイド収支Δ2={s['lab_prize_delta_2']} "
              f"勝敗={s['lab_final_result']}")
        print(f"    entity_card_ids={len(s['entity_card_ids'])} "
              f"history={len(s['history_type_ids'])} 候補={len(s['candidate_type_ids'])}")
    sides = Counter(int(s["side"]) for s in samples)
    print(f"[peek] side分布={dict(sides)}（自席のみのはず）")


if __name__ == "__main__":
    main()
