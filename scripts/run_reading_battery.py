"""盤面読み計測バッテリーの一発実行（board_reading ライン C1）。

段階:
  rollout   : T1 データ生成（教師 vs @legacy9。再開可能）
  cache     : 凍結 ckpt から h/value/ラベルの npz キャッシュを作る
  probe     : T2 プローブ（--ablate-history で T4 のアブレーション測定）
  mono      : T3 単調性違反率
  agree     : T4 決定一致率（履歴あり/なし vs 教師）
  selfcheck : T5 バッテリー自己検定（乱数初期化h・ノイズ注入）
  l2-trace  : L2 復元の対応表を1試合ぶん出力（関門レビュー提出物）
  report    : 断片jsonを battery_baseline.json / .md に統合

例（スモーク）:
  OMP_NUM_THREADS=1 .venv/bin/python scripts/run_reading_battery.py \
      --stage rollout --games-per-opp 2 --workers 6
  .venv/bin/python scripts/run_reading_battery.py --stage cache --stage probe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PTCG_SDK_DIR", str(_HERE / "engine_seeded" / "sdk"))

DEFAULT_CKPT = str(_HERE / "decks/HydrapplePathA/models/bc_soft_distill_pathA.pt")
DEFAULT_DATA = str(_HERE / "results/board_reading/battery_dataset")
DEFAULT_OUT = str(_HERE / "results/board_reading")


def _encoder(args, random_init: int | None = None):
    from ptcg_rl.board_reading.encode import FrozenEncoder
    from ptcg_rl.envs import sdk_adapter
    sdk_adapter.load_sdk()
    return FrozenEncoder(None if random_init is not None else args.ckpt,
                         device=args.device, random_init_seed=random_init)


def _save(args, name: str, payload: dict) -> None:
    p = Path(args.out_dir) / f"battery_frag_{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str))
    print(f"保存: {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", required=True,
                    choices=["rollout", "cache", "probe", "mono", "agree",
                             "selfcheck", "l2-trace", "report",
                             "corpus-smoke", "corpus-baseline"])
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--games-per-opp", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=20260810)
    ap.add_argument("--workers", type=int, default=6)
    # フェーズ2: cuda:0 は C3 の学習が使うため既定を cuda:1 にする（REV5）
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--corpus-dir",
                    default=str(_HERE / "data/board_reading/pretrain"))
    ap.add_argument("--ablate-history", action="store_true")
    ap.add_argument("--agree-n", type=int, default=450)
    ap.add_argument("--trace-game", default=None,
                    help="l2-trace の対象 game_key（省略時は test 分割の先頭）")
    args = ap.parse_args()

    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"
    torch.set_num_threads(4)

    from ptcg_rl.board_reading import battery
    ck = Path(args.ckpt).stem
    for stage in args.stage:
        if stage == "rollout":
            from ptcg_rl.board_reading.rollout import generate_dataset
            generate_dataset(args.data_dir, args.games_per_opp,
                             args.base_seed, args.workers)
        elif stage == "cache":
            for abl in ([False, True]):
                enc = _encoder(args)
                battery.build_cache(args.data_dir, enc, abl,
                                    f"{ck}_{'abl' if abl else 'full'}")
        elif stage == "probe":
            abl = args.ablate_history
            cache = Path(args.data_dir) / "cache" / \
                f"{ck}_{'abl' if abl else 'full'}.npz"
            if not cache.exists():
                enc = _encoder(args)
                battery.build_cache(args.data_dir, enc, abl, cache.stem)
            res = battery.run_probes_on_cache(str(cache), device=args.device)
            _save(args, f"probe_{'abl' if abl else 'full'}", res)
        elif stage == "mono":
            enc = _encoder(args)
            # REV3: value_head と L4線形プローブの2系統で測る（頭の弱さと表現の問題を分離）
            cache = Path(args.data_dir) / "cache" / f"{ck}_full.npz"
            if not cache.exists():
                battery.build_cache(args.data_dir, enc, False, cache.stem)
            probe = battery.fit_l4_probe_np(str(cache), device=args.device)
            recs = [battery.load_game(f) for f in battery.game_files(args.data_dir)
                    if battery.split_of(f.name[:-len(".pkl.gz")]) == "test"]
            res = battery.run_monotonicity_entry(recs, enc, l4_probe=probe)
            res["l4_probe_meta"] = {"l2": probe["l2"], "n_train": probe["n_train"]}
            _save(args, "mono", res)
        elif stage == "agree":
            enc = _encoder(args)
            res = battery.run_agreement(args.data_dir, enc, n_target=args.agree_n)
            _save(args, "agree", res)
        elif stage == "selfcheck":
            # (1) 乱数初期化モデルの h でプローブ（保持ビット≈0のはず）
            enc = _encoder(args, random_init=0)
            cache = battery.build_cache(args.data_dir, enc, False, "randominit_full")
            rand_probe = battery.run_probes_on_cache(str(cache), device=args.device)
            # (2) 乱数初期化モデルの単調性。1つの乱数ネットは決定的な関数なので
            # 編集への応答符号はネットごとに固定される（違反率が0%/100%に張り付く）。
            # 「≈50%」は**乱数シードの分布に対する期待値**なので、5シードで平均する。
            recs = [battery.load_game(f) for f in battery.game_files(args.data_dir)
                    if battery.split_of(f.name[:-len(".pkl.gz")]) == "test"]
            per_seed = []
            for rs in range(5):
                enc_rs = _encoder(args, random_init=rs)
                per_seed.append(battery.run_monotonicity_entry(recs[:40], enc_rs))
            rand_mono = {"per_seed_violation": {
                name: [s["edits"][name]["value_head"]["violation_rate"]
                       for s in per_seed]
                for name in per_seed[0]["edits"]}}
            rand_mono["mean_violation"] = {
                name: (round(sum(v) / len([x for x in v if x is not None]), 4)
                       if all(x is not None for x in v) else None)
                for name, v in rand_mono["per_seed_violation"].items()}
            # (3) 学習済み h へのノイズ注入（単調劣化のはず）
            base_cache = Path(args.data_dir) / "cache" / f"{ck}_full.npz"
            noise = {}
            if base_cache.exists():
                for sigma in (0.5, 1.0, 2.0):
                    noise[str(sigma)] = battery.run_probes_on_cache(
                        str(base_cache), device=args.device, noise_sigma=sigma)
            _save(args, "selfcheck", {"random_init_probe": rand_probe,
                                      "random_init_mono": rand_mono,
                                      "noise_injection": noise})
        elif stage == "l2-trace":
            files = battery.game_files(args.data_dir)
            if args.trace_game:
                files = [f for f in files if f.name.startswith(args.trace_game)]
            rec = battery.load_game(files[0])
            from ptcg_rl.board_reading.battery import l2_trace
            out = Path(args.out_dir) / "battery_l2_trace.md"
            out.write_text(l2_trace(rec))
            print(f"保存: {out}")
        elif stage == "corpus-smoke":
            # 関門提出物: 1shard の h 抽出＋ラベル対応3件の目視＋known マスク確認
            import numpy as np

            from ptcg_rl.board_reading import corpus_probe as cp
            enc = _encoder(args)
            manifest = cp.load_manifest(args.corpus_dir)
            classes = cp.archetype_classes(manifest)
            print(f"クラス表: {len(classes)}型 先頭5={classes[:5]}")
            data = cp.encode_split(enc, args.corpus_dir, "test", classes,
                                   max_shards=1)
            print(f"h shape={data['h'].shape}  型ラベル未知={data['n_unknown_arch'][0]}")
            known = data["boss"] >= 0
            print(f"knownマスク: known={known.sum()} 欠測={(~known).sum()} "
                  f"正例率={float((data['boss']==1).sum())/max(1,known.sum()):.4f}")
            import torch
            payload = torch.load(
                cp.shard_paths(args.corpus_dir, "test")[0],
                map_location="cpu", weights_only=False)
            for i in (0, len(payload["samples"]) // 2, len(payload["samples"]) - 1):
                s = payload["samples"][i]
                print(f"--- サンプル{i}: game={s['game_id']} turn={s['turn']} "
                      f"arch={s['lab_opp_archetype']} -> class="
                      f"{classes.index(str(s['lab_opp_archetype'])) if str(s['lab_opp_archetype']) in classes else -1} | "
                      f"hand_missing={s['lab_opp_hand_missing']!r} "
                      f"boss={'欠測' if s['lab_opp_hand_missing'] else int(cp.BOSS_ID in (s['lab_opp_hand_ids'] or []))} "
                      f"hand={s['lab_opp_hand_ids']}")
                assert data["arch"][i] == (classes.index(str(s["lab_opp_archetype"]))
                                           if str(s["lab_opp_archetype"]) in classes else -1)
        elif stage == "corpus-baseline":
            # 現行 ckpt と reservoir の2本で基準値を取り、T6 の副指標欄を埋める。
            # REV6: 判定用に ckpt↔reservoir のペア差 Δbits CI（同一test試合クラスタ）も出す
            from ptcg_rl.board_reading import corpus_probe as cp
            from ptcg_rl.board_reading.probes import paired_delta_bits_ci
            results = {}
            for tag, rinit in (("ckpt", None), ("reservoir", 0)):
                enc = _encoder(args, random_init=rinit)
                res = cp.run_corpus_probes(args.corpus_dir, enc,
                                           device=args.device, return_proba=True)
                results[tag] = res
                _save(args, f"corpus_{tag}", battery.strip_private(res))
            paired = {}
            for lab in ("arch_72", "boss_in_opp_hand"):
                a = results["ckpt"]["labels"][lab]["test"]["h"]
                b = results["reservoir"]["labels"][lab]["test"]["h"]
                import numpy as np
                if not np.array_equal(a["_y_test"], b["_y_test"]):
                    raise ValueError(f"{lab}: test行が ckpt/reservoir で不一致")
                paired[lab] = paired_delta_bits_ci(
                    a["_proba_test"], b["_proba_test"],
                    a["_y_test"], a["_groups_test"])
            _save(args, "corpus_paired_ckpt_vs_reservoir", paired)
        elif stage == "report":
            merged = {}
            for f in sorted(Path(args.out_dir).glob("battery_frag_*.json")):
                merged[f.stem.replace("battery_frag_", "")] = \
                    json.loads(f.read_text())
            merged_out = {"ckpt": args.ckpt, "data_dir": args.data_dir,
                          "probes": merged.pop("probe_full", None), **merged}
            # REV4: 乱数初期化 h を reservoir 参照線として全プローブ表に恒久併記
            sc = merged_out.get("selfcheck")
            pr = merged_out.get("probes")
            if sc and pr:
                for lab, res in sc["random_init_probe"]["labels"].items():
                    if lab in pr.get("labels", {}) and "h" in res:
                        pr["labels"][lab]["h_reservoir"] = res["h"]
            outj = Path(args.out_dir) / "battery_baseline.json"
            outj.write_text(json.dumps(merged_out, ensure_ascii=False, indent=1,
                                       default=str))
            battery.write_markdown(merged_out,
                                   str(Path(args.out_dir) / "battery_baseline.md"))
            print(f"保存: {outj}")


if __name__ == "__main__":
    main()
