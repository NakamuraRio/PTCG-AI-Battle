"""C1 が逃げルール（T25）から呼ぶための推論インタフェース（C3 納品・REV:12 D35）。

設計方針（親 REV:12 の指示と C3 の実測に基づく）:

1. **交代「後」の盤面で評価する**。交代「前」の盤面で判断すると平均予測 0.369 に対し
   実測 0.111 で「逃げても危険」と**3倍過大**に言う（AUC 0.6075 → 0.7838・
   ECE 0.2573 → 0.0544 の実測差。`results/board_reading/threat_v12_final.md` §3）。
   反実仮想盤面の生成は **C1 の `tier2_lethal.obs_with_my_active`**（D28 一本化）を使う。
2. **`has_unknown` のときは警報を出さない**（親指示）。C7 テーブルに未知の技が混じる行では
   束縛が不完全で `max_now` が真の最大を下回りうる。危険の主張を控える＝逃げ損ねだけを作る。
3. **θ は呼び出し側が選ぶ**。既定は出さない。感度（0.2 / 0.3 / 0.5）を並べて返す。
   T9 は「ぎりぎり合格」（§0）なので、単一 θ に依存した運用は避けること。
4. torch 非依存（sklearn/joblib のみ）。特徴生成は `threat_features.build_features`。

使い方:

    from ptcg_rl.board_reading.threat_predictor import ThreatPredictor
    tp = ThreatPredictor()                       # 既定の v1.2 モデル
    now = tp.predict(obs)                        # 現在の盤面（＝逃げない場合）
    opts = tp.retreat_options(obs)               # 逃げ候補ごとの評価（交代後の盤面）
    best = tp.best_retreat(obs)                  # 最も P(KO) が下がる候補（無ければ None）

履歴依存の特徴（前ターンのKO有無）は obs から復元できないため、呼び出し側が
`history=` で渡せる。渡さなければ NaN（モデルは欠測として扱う）。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .threat_features import build_features, feature_names, features_to_array

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = (_REPO / "decks/HydrapplePathA/models/threat_predictor"
                 / "threat_v13.joblib")   # v1.3（236列・T9合格・C7最新テーブル）
THETAS = (0.2, 0.3, 0.5)


@dataclass(frozen=True)
class ThreatEstimate:
    """1つの盤面に対する脅威推定。"""
    p_ko: float                    # 次の相手ターンに自アクティブがKOされる確率
    has_unknown: bool              # C7テーブルに未知層の技が混じる（束縛が不完全）
    suppressed: bool               # has_unknown により警報を抑制すべきか
    bound_max_now: float           # C7束縛: 今撃てる最大打点
    expected_now: float            # C7期待値側: 今撃てる最大打点（軽減未適用）
    my_active_hp: float
    alarms: dict[float, bool]      # θごとの警報（suppressed のとき全て False）

    def alarm_at(self, theta: float) -> bool:
        return bool(self.alarms.get(theta, self.p_ko >= theta and not self.suppressed))


@dataclass(frozen=True)
class RetreatOption:
    bench_index: int
    feasible: bool                 # にげるコストを払えるか
    estimate: ThreatEstimate | None
    delta_p_ko: float | None       # 交代後 − 現在（負なら安全になる）


class ThreatPredictor:
    """次ターン被KO確率の推論口。**モデルは読むだけ**で学習はしない。"""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL) -> None:
        import joblib
        payload = joblib.load(str(model_path))
        self.clf = payload["clf"]
        self.names = list(payload["names"])
        self.version = payload.get("version", "v1.2")
        if self.names != list(feature_names()):
            raise ValueError(
                "特徴の列順がモデルと一致しません。threat_features を変更したら"
                "モデルを作り直すこと（列順は feature_names() が正典）")

    # ------------------------------------------------------------- 単一盤面
    def predict(self, obs: dict, history: dict | None = None) -> ThreatEstimate:
        f = build_features(obs, int(obs["current"]["yourIndex"]), history)
        x = features_to_array(f).reshape(1, -1)
        p = float(self.clf.predict_proba(x)[0, 1])
        has_unknown = bool(f.get("at_has_unknown", 0.0) == 1.0)
        return ThreatEstimate(
            p_ko=p,
            has_unknown=has_unknown,
            suppressed=has_unknown,
            bound_max_now=float(f.get("at_max_now", float("nan"))),
            expected_now=float(f.get("at_expected_now", float("nan"))),
            my_active_hp=float(f.get("my_act_hp", float("nan"))),
            alarms={t: (p >= t and not has_unknown) for t in THETAS},
        )

    # ------------------------------------------------------------ 逃げ候補
    def retreat_options(self, obs: dict, history: dict | None = None,
                        pay_retreat_cost: bool = True) -> list[RetreatOption]:
        """ベンチ各体へ交代した**後**の盤面で評価する（REV9-①）。

        `obs_with_my_active` は にげるコストを払えない盤面では**入れ替えずに
        obs の複製を返す**仕様なので、その場合は feasible=False として返し、
        推定値は出さない（同じ盤面の予測を「逃げた後」と誤って渡さないため）。
        """
        from . import tier2_lethal as T2

        me = int(obs["current"]["yourIndex"])
        bench = (obs["current"]["players"][me].get("bench") or [])
        now = self.predict(obs, history)
        out: list[RetreatOption] = []
        for i, c in enumerate(bench):
            if not c:
                continue
            try:
                nxt = T2.obs_with_my_active(obs, i,
                                            pay_retreat_cost=pay_retreat_cost)
            except Exception:      # noqa: BLE001
                out.append(RetreatOption(i, False, None, None))
                continue
            if pay_retreat_cost and _same_active(obs, nxt, me):
                # 入れ替わっていない＝にげるコストを payable でなかった
                out.append(RetreatOption(i, False, None, None))
                continue
            est = self.predict(nxt, history)
            out.append(RetreatOption(i, True, est, est.p_ko - now.p_ko))
        return out

    def best_retreat(self, obs: dict, history: dict | None = None
                     ) -> RetreatOption | None:
        """P(KO) が最も下がる逃げ先。改善が無ければ None。

        判断（θ・どれだけ下がれば逃げる価値があるか）は**呼び出し側の責務**。
        ここは候補の順位付けだけを返す。
        """
        opts = [o for o in self.retreat_options(obs, history)
                if o.feasible and o.delta_p_ko is not None]
        if not opts:
            return None
        best = min(opts, key=lambda o: o.delta_p_ko)
        return best if best.delta_p_ko < 0 else None


def _same_active(a: dict, b: dict, me: int) -> bool:
    def serial(o: dict):
        arr = (o["current"]["players"][me].get("active") or [None])
        return arr[0].get("serial") if arr and arr[0] else None
    return serial(a) == serial(b)


@lru_cache(maxsize=1)
def default_predictor() -> ThreatPredictor:
    """プロセス内で使い回す既定インスタンス（モデルのロードは一度だけ）。"""
    return ThreatPredictor()
