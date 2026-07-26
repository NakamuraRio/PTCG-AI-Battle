"""人間対局セッションの完全記録。

人間介入ライン（docs/人間介入学習ライン設計案.md Phase 0/2）の収穫器。
1決定=1行のJSONLで生obs（`search_begin_input` 込み）を保存するため、
そのまま次の3用途に使える:
  1. 開始状態プール素材（search_begin復元 → PPOのrestart分布注入）
  2. 介入ラベル抽出（source="human" の決定だけ抜けば標的アンカーBC素材）
  3. 公式ビジュアライザでのレビュー（replay.html / visualize.json）

保存レイアウト（1対局=1ディレクトリ）:
  <out_dir>/meta.json        デッキ・手番・相手・開始時刻
  <out_dir>/decisions.jsonl  全決定（両プレイヤー・生obs・選択・出所・所要ms）
  <out_dir>/result.json      勝敗・ターン数・ステップ数（中断時は aborted=true）
  <out_dir>/visualize.json   SDK可視化配列（全手番・完全情報）
  <out_dir>/replay.html      公式ビジュアライザの自己完結リプレイ
"""
from __future__ import annotations
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA = "human_match_v1"


class HumanMatchRecorder:
    def __init__(self, out_dir: str | Path, meta: dict) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        # 既存記録の破壊は絶対に許さない（人間セッションは再収集不能な資産）
        existing = self.dir / "decisions.jsonl"
        if existing.exists() and existing.stat().st_size > 0:
            raise FileExistsError(
                f"{existing} には既に対局記録があります。上書きを拒否しました"
                "（別の --session か別のgame番号を使ってください）")
        self._n = 0
        payload = dict(meta)
        payload.setdefault("schema", SCHEMA)
        payload.setdefault("started_at",
                           datetime.now(timezone.utc).isoformat())
        (self.dir / "meta.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        self._fh = existing.open("w", encoding="utf-8")

    # -- 記録 ---------------------------------------------------------------
    def record(self, player: int, obs: dict, chosen: list[int], source: str,
               wall_ms: float = 0.0, suggest: Optional[list[int]] = None) -> None:
        """1決定を記録する。source: human / policy / opponent。"""
        cur = obs.get("current") or {}
        sel = obs.get("select") or {}
        row = {
            "i": self._n,
            "player": int(player),
            "turn": int(cur.get("turn", -1)),
            "context": int(sel.get("context", -1)),
            "n_options": len(sel.get("option") or []),
            "chosen": [int(x) for x in chosen],
            "source": source,
            "wall_ms": round(float(wall_ms), 1),
            "suggest": ([int(x) for x in suggest]
                        if suggest is not None else None),
            "obs": obs,
        }
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._n += 1

    @property
    def n_decisions(self) -> int:
        return self._n

    # -- 終了処理 -------------------------------------------------------------
    def finalize(self, winner: int, turns: int, steps: int, viz: list,
                 team_names: list[str], aborted: bool = False,
                 save_html: bool = True,
                 viewer_side: Optional[int] = None) -> dict:
        """対局を確定保存する。viewer_side を渡すと完全情報版 replay.html に
        加えて、そのプレイヤー視点（隠れ情報なし）の replay_player.html も出す。"""
        result = {
            "winner": int(winner),
            "turns": int(turns),
            "steps": int(steps),
            "decisions": self._n,
            "aborted": bool(aborted),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            (self.dir / "result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1),
                encoding="utf-8")
            (self.dir / "visualize.json").write_text(
                json.dumps(viz, ensure_ascii=False), encoding="utf-8")
            if save_html:
                try:
                    from ..eval.live_view import save_static_html
                    rewards = ([0, 0] if winner < 0 else
                               [1 if winner == 0 else -1,
                                1 if winner == 1 else -1])
                    save_static_html(viz, self.dir / "replay.html", team_names,
                                     done=not aborted, rewards=rewards,
                                     title=f"{self.dir.name}（完全情報・検討用）")
                    result["replay_html"] = str(self.dir / "replay.html")
                    if viewer_side is not None:
                        save_static_html(
                            viz, self.dir / "replay_player.html", team_names,
                            done=not aborted, rewards=rewards,
                            title=f"{self.dir.name}（対局視点）",
                            viewer_side=viewer_side)
                        result["replay_player_html"] = str(
                            self.dir / "replay_player.html")
                except FileNotFoundError:
                    pass  # ビジュアライザ未配置でも記録自体は成立させる
                except Exception as e:  # HTMLは再生成可能・記録を優先
                    print(f"replay.html生成失敗（記録は保存済み・visualize.json"
                          f"から再生成可能）: {e}", file=sys.stderr)
        finally:
            self._fh.close()
        return result
