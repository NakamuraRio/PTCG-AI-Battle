"""プレイブック由来の知識ガード付き行動空間（DeepNash式・推論時ガード）。

学習済み方策 (SoftDistillV3) の候補logitに、ドメイン知識から導いた規則で
介入してから既存の選択規則（count-head argmax → top-k）で行動を選ぶ。
DeepNash が違法手・自明な悪手を行動空間からマスクしたのと同じ発想で、
「学習なしで直せる誤りは行動空間の側で直す」のが目的。

規則は2種構造:
  - ハード禁止 (G1): 該当logitから ``ban_penalty`` を引き、他に選択肢がある限り
    絶対に選ばれないようにする（他が無い場合は自然に選ばれる＝安全弁内蔵）。
  - ソフトブースト (G2-G4): 該当logitに log(係数) を加算する。確率解釈では
    「その選択肢の非正規化確率を係数倍する」ことと等価で、方策の選好を
    完全には上書きしない。

実装済みの規則（docs/ドラパルトマシマシラ模範プレイブック.md 由来）:
  G1(色規律)       : 悪エネ→マシマシラ以外 を禁止。手貼り(main)では
                     「マシマシラへ付けられる」か「別のエネを装着できる」限り
                     禁止する（悪はマシマシラ専用・温存が正。プレイブック§3）。
                     悪しか装着手段が無くマシマシラ不在の場合のみ許可（安全弁）。
                     逆に 超/炎→マシマシラ も禁止（同じエネを他へ付けられる
                     場合のみ）。効果起点の装着（アカマツ等）にも適用:
                     付け先選択(context=21)と装着カード選択(context=22)の両方。
  G2(手貼り厳守)   : エネ手貼り選択肢が存在する決定で、装着系選択肢を
                     ``g2_boost`` 倍ブースト（手貼りサボり率26%への対処）。
  G3(サポート消化) : サポート未使用のターン後半（turnActionCount ≥ 閾値）に
                     サポート使用選択肢を ``g3_boost`` 倍ブースト。
  G4(アドレナ促進) : 自分の場にダメカンあり ∧ マシマシラ武装(悪エネ付き) の
                     とき、その特性使用選択肢を ``g4_boost`` 倍ブースト。

汎用フレームワークとしての設計:
  規則の実体（カードID・係数・閾値）はすべて ``GuardConfig`` に隔離してあり、
  デッキ固有知識はプレイブック（人手）や LLM 生成 spec から JSON で供給される
  構造を想定する（``GuardConfig.from_dict``）。選択肢の意味判定（どれがエネ装着
  で対象は誰か）は obs["select"]["option"] の構造フィールドから行い、
  scripts/analyze_battle_logs.py と同じ解決規則（_card_at）を用いる。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
from typing import Iterable

import numpy as np
import torch

from ..llm_agent.serialize import _card_at
from . import features as V3
from .model import SoftDistillPolicy, _NEG, collate_v3

# --- 選択肢の構造定数（cg/api.py enum と一致。serialize.py 参照） ---
CTX_MAIN = 0            # メイン行動
CTX_ATTACH_TARGET = 21  # 「カードを付けるポケモン」の選択（アカマツ等の効果）
CTX_ATTACH_CARD = 22    # 「付けるカード」の選択（アカマツの装着エネ選択）
OPT_PLAY, OPT_ATTACH, OPT_ABILITY = 7, 8, 10
AREA_HAND, AREA_ACTIVE, AREA_BENCH = 2, 4, 5

ALL_RULES = ("g1", "g2", "g3", "g4")
# ハード禁止規則（行動空間の再定義として学習時マスクに使える規則）。
# G2-4はソフトブースト＝logit汚染になるため学習時には適用してはならない。
HARD_RULES = ("g1",)


# ---------------------------------------------------------------------------
# 規則テーブル（デッキ知識のconfig化。プレイブック/LLM specから供給される想定）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GuardConfig:
    """知識ガードのカードID・係数テーブル（ユーザー原案Dragapultの既定値）。

    ID系はカードDB(1267種)のカードID。``dark_energy_type`` のみ
    PokemonEnergies enum（poke["energies"] の要素。D=7）である点に注意。
    """

    # -- デッキ知識（カードID） --
    munkidori_id: int = 112                  # マシマシラ
    dark_energy_id: int = 7                  # 基本悪エネルギー
    color_energy_ids: tuple[int, ...] = (2, 5)   # 攻撃コスト色: 炎 / 超
    basic_energy_ids: tuple[int, ...] = (2, 5, 7)
    supporter_ids: tuple[int, ...] = (1227, 1231, 1182, 1198, 1213)
    dark_energy_type: int = 7                # energies リスト内の悪タイプ enum

    # -- 係数・閾値 --
    ban_penalty: float = 1e4    # G1: logitから引く量（他候補がある限り選外へ）
    g2_boost: float = 2.0       # G2: エネ装着選択肢の確率倍率
    g3_boost: float = 1.5       # G3: サポート使用選択肢の確率倍率
    g4_boost: float = 2.0       # G4: アドレナブレイン選択肢の確率倍率
    g3_min_action: int = 2      # 「ターン後半」の代理: turnActionCount ≥ この値

    @classmethod
    def from_dict(cls, spec: dict) -> "GuardConfig":
        """プレイブック/LLM生成のJSON specから規則テーブルを構築する。"""
        names = {f.name for f in fields(cls)}
        clean = {}
        for k, v in spec.items():
            if k not in names:
                raise KeyError(f"GuardConfigに無いキー: {k!r}")
            clean[k] = tuple(v) if isinstance(v, list) else v
        return cls(**clean)


# ---------------------------------------------------------------------------
# 選択肢の意味判定（analyze_battle_logs.py と同じ _card_at 解決規則）
# ---------------------------------------------------------------------------
def _opt_player(opt: dict, me: int) -> int:
    pi = opt.get("playerIndex")
    return me if pi is None else int(pi)


def _card_id_at(cur: dict, pi: int, area, index, sel: dict) -> int:
    c = _card_at(cur, pi, area, index, sel)
    return int(c.get("id", 0)) if c else 0


def _iter_hand_energy_attach(
    options: list[dict], cur: dict, me: int, sel: dict, cfg: GuardConfig
) -> Iterable[tuple[int, int, int]]:
    """main行動中の「手札の基本エネ装着」選択肢を (index, エネID, 付け先ID) で列挙。"""
    for i, opt in enumerate(options):
        if opt.get("type") != OPT_ATTACH:
            continue
        pi = _opt_player(opt, me)
        src = _card_id_at(cur, pi, opt.get("area"), opt.get("index"), sel)
        if src not in cfg.basic_energy_ids:
            continue
        dst = _card_id_at(
            cur, pi, opt.get("inPlayArea"), opt.get("inPlayIndex"), sel
        )
        yield i, src, dst


def _munkidori_in_play(cur: dict, me: int, cfg: GuardConfig) -> bool:
    """自分の場（バトル＋ベンチ）にマシマシラがいるか。"""
    ps = (cur.get("players") or [{}, {}])[me]
    return any(
        mon and int(mon.get("id", 0)) == cfg.munkidori_id
        for mon in [*(ps.get("active") or []), *(ps.get("bench") or [])]
    )


def _my_field_has_damage(cur: dict, me: int) -> bool:
    """自分の場（バトル＋ベンチ）にダメカンが1個でも乗っているか。"""
    ps = (cur.get("players") or [{}, {}])[me]
    for mon in [*(ps.get("active") or []), *(ps.get("bench") or [])]:
        if not mon:
            continue
        hp, max_hp = mon.get("hp"), mon.get("maxHp")
        if hp is not None and max_hp is not None and hp < max_hp:
            return True
    return False


# ---------------------------------------------------------------------------
# ガード本体: obs → (logit加算ベクトル, 発火規則, 禁止index)
# ---------------------------------------------------------------------------
def compute_guard_adjustments(
    obs: dict,
    cfg: GuardConfig,
    rules: frozenset[str] = frozenset(ALL_RULES),
) -> tuple[np.ndarray, set[str], list[int]]:
    """1決定分のlogit加算ベクトルを計算する（方策には依存しない純規則関数）。

    Returns:
        adjust: shape [n_options] のfloat32加算ベクトル（禁止= -ban_penalty、
                ブースト= +log(係数)、非該当= 0）。
        fired : 実際に1つ以上の選択肢を調整した規則名の集合。
        banned: G1で禁止した選択肢indexのリスト（統計用）。
    """
    cur = obs["current"]
    sel = obs["select"]
    options = sel.get("option") or []
    n = len(options)
    adjust = np.zeros(n, dtype=np.float32)
    fired: set[str] = set()
    banned: list[int] = []
    if n == 0:
        return adjust, fired, banned
    ctx = int(sel.get("context", 0) or 0)
    me = int(cur.get("yourIndex", 0))

    if ctx == CTX_MAIN:
        attach = list(_iter_hand_energy_attach(options, cur, me, sel, cfg))

        # --- G1(色規律): 手貼りの付け先制約（ハード禁止） ---
        if "g1" in rules and attach:
            dark = [(i, dst) for i, src, dst in attach
                    if src == cfg.dark_energy_id]
            # 悪→マシマシラ以外: 「マシマシラへ付けられる」または「別のエネを
            # 装着できる」限り禁止（悪を温存して別エネで手貼りする方が常に良い）。
            # 悪しか装着手段が無くマシマシラ不在の場合のみ素通し（安全弁）。
            has_munki_dark = any(dst == cfg.munkidori_id for _, dst in dark)
            has_other_energy = any(
                src != cfg.dark_energy_id for _, src, _ in attach
            )
            if has_munki_dark or has_other_energy:
                for i, dst in dark:
                    if dst != cfg.munkidori_id:
                        adjust[i] -= cfg.ban_penalty
                        banned.append(i)
            # 超/炎→マシマシラ: 同じエネを他へ付けられる場合のみ禁止（悪枠温存）
            by_color: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for i, src, dst in attach:
                if src in cfg.color_energy_ids:
                    by_color[src].append((i, dst))
            for lst in by_color.values():
                if any(dst != cfg.munkidori_id for _, dst in lst):
                    for i, dst in lst:
                        if dst == cfg.munkidori_id:
                            adjust[i] -= cfg.ban_penalty
                            banned.append(i)
            if banned:
                fired.add("g1")

        # --- G2(手貼り厳守): 装着系選択肢を一括ブースト（ソフト） ---
        if "g2" in rules and attach and not cur.get("energyAttached"):
            for i, _, _ in attach:
                adjust[i] += math.log(cfg.g2_boost)
            fired.add("g2")

        # --- G3(サポート消化): ターン後半のサポート使用をブースト（ソフト） ---
        if (
            "g3" in rules
            and not cur.get("supporterPlayed")
            and int(cur.get("turnActionCount", 0) or 0) >= cfg.g3_min_action
        ):
            hit = False
            for i, opt in enumerate(options):
                if opt.get("type") != OPT_PLAY:
                    continue
                cid = _card_id_at(
                    cur, _opt_player(opt, me), AREA_HAND, opt.get("index"), sel
                )
                if cid in cfg.supporter_ids:
                    adjust[i] += math.log(cfg.g3_boost)
                    hit = True
            if hit:
                fired.add("g3")

        # --- G4(アドレナブレイン促進): 武装マシマシラの特性をブースト（ソフト） ---
        if "g4" in rules and _my_field_has_damage(cur, me):
            hit = False
            for i, opt in enumerate(options):
                if opt.get("type") != OPT_ABILITY:
                    continue
                pi = _opt_player(opt, me)
                mon = _card_at(cur, pi, opt.get("area"), opt.get("index"), sel)
                if (
                    mon
                    and int(mon.get("id", 0)) == cfg.munkidori_id
                    and cfg.dark_energy_type in (mon.get("energies") or [])
                ):
                    adjust[i] += math.log(cfg.g4_boost)
                    hit = True
            if hit:
                fired.add("g4")

    elif ctx == CTX_ATTACH_TARGET and "g1" in rules:
        # 効果による付け先選択（アカマツ等）。contextCard = 今付けるエネ。
        energy = int(((sel.get("contextCard") or {}).get("id")) or 0)
        if energy in cfg.basic_energy_ids:
            targets: list[tuple[int, int]] = []
            for i, opt in enumerate(options):
                pi = _opt_player(opt, me)
                if pi != me:
                    continue  # 相手の場への装着は色規律の対象外
                cid = _card_id_at(cur, pi, opt.get("area"), opt.get("index"), sel)
                if cid:
                    targets.append((i, cid))
            if energy == cfg.dark_energy_id:
                if any(t == cfg.munkidori_id for _, t in targets):
                    for i, t in targets:
                        if t != cfg.munkidori_id:
                            adjust[i] -= cfg.ban_penalty
                            banned.append(i)
            elif energy in cfg.color_energy_ids:
                if any(t != cfg.munkidori_id for _, t in targets):
                    for i, t in targets:
                        if t == cfg.munkidori_id:
                            adjust[i] -= cfg.ban_penalty
                            banned.append(i)
            if banned:
                fired.add("g1")

    elif ctx == CTX_ATTACH_CARD and "g1" in rules:
        # 効果でどのカードを装着するか選ぶ（アカマツの装着エネ選択）。
        # マシマシラ不在なら悪エネの装着は必ず誤装着に終わるため、
        # 他のエネを選べるときは悪を禁止（悪は手札温存側に回る）。
        ids = [
            (i, _card_id_at(cur, _opt_player(opt, me),
                            opt.get("area"), opt.get("index"), sel))
            for i, opt in enumerate(options)
        ]
        darks = [i for i, c in ids if c == cfg.dark_energy_id]
        others = [i for i, c in ids
                  if c in cfg.basic_energy_ids and c != cfg.dark_energy_id]
        if darks and others and not _munkidori_in_play(cur, me, cfg):
            for i in darks:
                adjust[i] -= cfg.ban_penalty
                banned.append(i)
            fired.add("g1")

    return adjust, fired, banned


def hard_ban_indices(
    obs: dict, cfg: GuardConfig, rules: Iterable[str]
) -> list[int]:
    """ハード禁止規則(G1)が禁止する選択肢indexのみを返す（学習時マスク用）。

    ``compute_guard_adjustments`` と同一の判定ロジックを共有する薄いラッパ。
    ``rules`` からハード規則だけを抽出して評価するため、呼び出し側が
    "g1,g2" 等を渡してもソフトブーストが学習経路へ混入することはない。
    """
    hard = frozenset(rules) & set(HARD_RULES)
    if not hard:
        return []
    _, _, banned = compute_guard_adjustments(obs, cfg, hard)
    return banned


# ---------------------------------------------------------------------------
# 発動統計
# ---------------------------------------------------------------------------
@dataclass
class GuardStats:
    """ガード発動の累積カウンタ（試合をまたいで加算。games は評価側で管理）。"""

    games: int = 0
    decisions: int = 0                       # ガード評価した学習側決定数
    fired: Counter = field(default_factory=Counter)       # 規則→発火決定数
    changed: int = 0                         # ガードで最終選択が変わった決定数
    changed_by: Counter = field(default_factory=Counter)  # 変化時に発火していた規則
    g1_banned_options: int = 0               # G1が禁止した選択肢の延べ数
    g1_prevented: int = 0                    # 素の方策が禁止選択肢を選んでいた決定数

    def as_dict(self) -> dict:
        g = max(self.games, 1)
        return {
            "games": self.games,
            "decisions": self.decisions,
            "fired": dict(self.fired),
            "fired_per_game": {k: round(v / g, 3) for k, v in self.fired.items()},
            "changed_decisions": self.changed,
            "changed_per_game": round(self.changed / g, 3),
            "changed_by": dict(self.changed_by),
            "g1_banned_options": self.g1_banned_options,
            "g1_prevented": self.g1_prevented,
            "g1_prevented_per_game": round(self.g1_prevented / g, 3),
        }

    def merge(self, other: "GuardStats | dict") -> None:
        if isinstance(other, GuardStats):
            other = other.as_dict()
        self.games += other.get("games", 0)
        self.decisions += other.get("decisions", 0)
        self.fired.update(other.get("fired", {}))
        self.changed += other.get("changed_decisions", 0)
        self.changed_by.update(other.get("changed_by", {}))
        self.g1_banned_options += other.get("g1_banned_options", 0)
        self.g1_prevented += other.get("g1_prevented", 0)


# ---------------------------------------------------------------------------
# 推論ラッパ
# ---------------------------------------------------------------------------
class GuardedPolicy(SoftDistillPolicy):
    """SoftDistillPolicy互換の知識ガード付き推論ラッパ。

    選択規則は親と同一（count-head argmax で選択数kを決め、logit top-k）。
    違いは top-k の直前に ``compute_guard_adjustments`` の加算を挟む点のみ。
    ``enabled=False`` なら親と完全に同じ挙動（ベースライン比較用）。
    """

    def __init__(
        self,
        net,
        device: str = "cpu",
        history_events: int = 96,
        config: GuardConfig | None = None,
        rules: Iterable[str] = ALL_RULES,
        enabled: bool = True,
    ) -> None:
        super().__init__(net, device=device, history_events=history_events)
        self.config = config or GuardConfig()
        self.rules = frozenset(rules)
        unknown = self.rules - set(ALL_RULES)
        if unknown:
            raise ValueError(f"未知のガード規則: {sorted(unknown)}")
        self.enabled = enabled
        self.stats = GuardStats()

    def reset(self) -> None:
        super().reset()
        self.stats.games += 1

    @torch.no_grad()
    def __call__(self, obs: dict) -> list[int]:
        sel = obs.get("select")
        if sel is None:
            return []
        history = self.history.observe(obs)
        sample = V3.encode_observation_v3(obs, history)
        batch = collate_v3([sample], self.device)
        logits, count_logits, _ = self.net(batch)
        n = len(sel["option"])
        lo = max(0, int(sel["minCount"]))
        hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
        count_mask = torch.zeros_like(count_logits[0], dtype=torch.bool)
        count_mask[lo:hi + 1] = True
        k = int(count_logits[0].masked_fill(~count_mask, _NEG).argmax().item())
        if k <= 0:
            return []
        base = logits[0, :n]
        raw_choice = base.topk(k=k, largest=True, sorted=True).indices.tolist()
        if not self.enabled:
            return raw_choice

        self.stats.decisions += 1
        adjust, fired, banned = compute_guard_adjustments(
            obs, self.config, self.rules
        )
        if not fired:
            return raw_choice
        guarded = base + torch.from_numpy(adjust).to(base)
        choice = guarded.topk(k=k, largest=True, sorted=True).indices.tolist()

        st = self.stats
        for r in fired:
            st.fired[r] += 1
        if banned:
            st.g1_banned_options += len(banned)
            if any(i in banned for i in raw_choice):
                st.g1_prevented += 1
        if sorted(choice) != sorted(raw_choice):
            st.changed += 1
            for r in fired:
                st.changed_by[r] += 1
        return choice
