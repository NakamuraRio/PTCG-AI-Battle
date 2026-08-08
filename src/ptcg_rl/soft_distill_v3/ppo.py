"""Soft Distill v3 方策の PPO 自己対戦トレーナ（v3専用・旧PPOと非互換）。

設計:
  - 行動 = (count head から選ぶ枚数 k) × (candidate logits から非復元で選ぶ k 個)。
    log π(a|s) = log P(k) + Σ_j log P(option_j)。旧ポインタ方策の集合log-probに
    count 項を足した形。
  - encode_observation_v3 が履歴を各決定の配列へ焼き込むため、遷移は「その決定の
    特徴dict」を保持すれば良く、更新時は collate_v3 でバッチ化して再forwardするだけ
    （recurrent BPTT 不要）。HistoryTracker は収集時のみ試合ごとに保持する。
  - critic は value_head を流用。BC v3 への KL アンカー（減衰付き）で忘却抑制。
  - 相手は 自己対戦 : 相手プール を self_play_ratio で混合。相手プールは既定で
    ルールベース4種、fit(opponents=...) で任意の {name: (deck, Policy)} を注入可能
    （H8-A エクスプロイター訓練は凍結checkpoint 1体だけを注入し ratio=0 で使う）。
"""
from __future__ import annotations

import random as _random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..envs.ptcg_env import PTCGGame
from ..eval import monitor
from ..eval.rating import RatingTracker
from ..eval.rule_based_opponents import load_all_opponents
from ..utils.logging import TBLogger, get_logger
from . import features as V3
from .guarded_policy import (ALL_RULES, HARD_RULES, GuardConfig, GuardedPolicy,
                             hard_ban_indices)
from .model import (BatchV3, ModelConfig, PrivilegedCritic, SoftDistillPolicy,
                    SoftDistillV3, collate_v3, load_checkpoint, pool_opp_hand)

log = get_logger("soft_ppo")
_NEG = -1e9
Policy = Callable[[dict], list[int]]


# ----------------------------- 行動サンプリング / log-prob -----------------------------
def _count_mask(k_dim: int, lo: int, hi: int, device) -> torch.Tensor:
    counts = torch.arange(k_dim, device=device)
    return (counts >= lo) & (counts <= hi)


@torch.no_grad()
def sample_action(
    cand_logits: torch.Tensor,   # [C]（無効は既に _NEG）
    count_logits: torch.Tensor,  # [K1]
    valid: torch.Tensor,         # [C] bool
    lo: int,
    hi: int,
    deterministic: bool = False,
) -> tuple[int, list[int], torch.Tensor]:
    """(k, 選択index列, log_prob) を返す。log_prob = log P(k) + Σ log P(option)。"""
    cmask = _count_mask(count_logits.shape[-1], lo, hi, count_logits.device)
    cl = count_logits.masked_fill(~cmask, _NEG)
    if deterministic:
        k = int(cl.argmax().item())
    else:
        k = int(torch.distributions.Categorical(logits=cl).sample().item())
    logp = torch.log_softmax(cl, -1)[k]

    avail = valid.clone()
    chosen: list[int] = []
    for _ in range(k):
        if int(avail.sum().item()) == 0:
            break
        masked = cand_logits.masked_fill(~avail, _NEG)
        ls = torch.log_softmax(masked, -1)
        if deterministic:
            c = int(masked.argmax().item())
        else:
            c = int(torch.distributions.Categorical(logits=masked).sample().item())
        logp = logp + ls[c]
        chosen.append(c)
        avail = avail.clone()
        avail[c] = False
    return k, chosen, logp


def action_logprob_entropy(
    cand_logits: torch.Tensor,
    count_logits: torch.Tensor,
    valid: torch.Tensor,
    lo: int,
    hi: int,
    k: int,
    chosen: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """保存した (k, chosen) の log-prob と エントロピー（微分可能・更新時用）。

    エントロピー = H(count分布) + H(初手candidate選択)。sample_action と同じマスク
    （count は [lo,hi]、集合は valid の非復元）を用いるので比率計算が厳密整合する。
    """
    cmask = _count_mask(count_logits.shape[-1], lo, hi, count_logits.device)
    cl = count_logits.masked_fill(~cmask, _NEG)
    log_c = torch.log_softmax(cl, -1)
    logp = log_c[k]
    count_ent = -(log_c.exp() * log_c).masked_fill(~cmask, 0.0).sum()

    avail = valid.clone()
    first_ent = cand_logits.new_zeros(())
    for j, c in enumerate(chosen):
        masked = cand_logits.masked_fill(~avail, _NEG)
        ls = torch.log_softmax(masked, -1)
        if j == 0:
            first_ent = -(ls.exp() * ls).masked_fill(~avail, 0.0).sum()
        logp = logp + ls[c]
        avail = avail.clone()
        avail[c] = False
    return logp, count_ent + first_ent


# ----------------------------- 遷移 -----------------------------
@dataclass
class TransitionV3:
    sample: dict            # encode_observation_v3 の出力（履歴込み特徴）
    chosen: list[int]
    k: int
    lo: int
    hi: int
    logp: float
    value: float
    reward: float = 0.0
    adv: float = 0.0
    ret: float = 0.0
    # H8-W2 オラクル進捗ポテンシャル Φ_total（収集時に oracle_reward の
    # mixin が焼き込む。素の SoftPPOTrainer では常に 0.0 のまま＝完全後方互換）。
    oracle_phi: float = 0.0
    # Φ_total のうちダメカン経済成分 Φ_dmg（統計ログ用。shaping は oracle_phi 側で
    # 合成済みなので、この値自体は報酬へ二重加算されない）。
    oracle_dmg: float = 0.0
    # Φ_total のうち LLM 抽出コンボ即応度の自相差分 Φ_combo(自)−Φ_combo(相)
    # （H8-W4。統計ログ用・oracle_dmg と同じく報酬へ二重加算されない）。
    oracle_combo: float = 0.0
    # H8-W5 知識ガード(G1)が収集時にハード禁止した選択肢index。update() の
    # logp再計算でも同じマスクを適用し on-policy 整合を保つ。空= ガード非発火
    # またはガード無効（既定＝完全後方互換）。
    banned: tuple[int, ...] = ()


def pbrs_shaped_rewards(
    rewards: list[float],
    phis: list[float],
    coef: float,
    gamma: float,
) -> list[float]:
    """PBRS: r'_t = r_t + λ(γΦ(s_{t+1}) − Φ(s_t))。終端はΦ=0（方策不変の必要条件）。

    望遠鏡和により Σshaping = λ(γ^T·0 − Φ(s_0)) となり最適方策を変えない
    (Ng et al. 1999)。Φは凍結した人間ログ勝率予測器の value 出力。
    """
    n = len(rewards)
    out = list(rewards)
    for t in range(n):
        next_phi = phis[t + 1] if t + 1 < n else 0.0
        out[t] += coef * (gamma * next_phi - phis[t])
    return out


def _device(d: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


def _bounds(sel: dict, n: int) -> tuple[int, int]:
    hi = min(int(sel["maxCount"]), n, V3.MAX_SELECT_COUNT)
    lo = max(0, min(int(sel["minCount"]), hi))
    return lo, hi


def _own_hand_ids(obs: dict) -> list[int]:
    """手番プレイヤー自身の手札カードID列（相手手番でキャッシュ→特権Criticへ）。"""
    cur = obs.get("current") or {}
    players = cur.get("players") or []
    me = int(cur.get("yourIndex", 0))
    if not 0 <= me < len(players):
        return []
    hand = players[me].get("hand") or []
    return [int(c.get("id", 0)) for c in hand if c]


# ----------------------------- トレーナ -----------------------------
class SoftPPOTrainer:
    def __init__(self, net: SoftDistillV3, deck: list[int], cfg: dict) -> None:
        self.cfg = cfg
        self.device = _device(cfg.get("device", "auto"))
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        self.net = net.to(self.device)
        # PPOではdropoutを無効化する: (1) GRUのcudnn backwardはtrainモード必須、
        # (2) dropout有効だと収集時とlogp再計算時でマスクが変わりPPO比率がずれる。
        # BC推論でもdropoutはoffなので0化は挙動整合的。以後は常にtrainモードで回す。
        for m in self.net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
            elif isinstance(m, torch.nn.MultiheadAttention):
                # MultiheadAttention の dropout は nn.Dropout 子モジュールではなく
                # float属性→関数適用のため、上の走査では0化されない。trainモードの
                # 収集forwardとupdate再forwardで注意重みのマスクが変わり logp/比率が
                # 確率的にずれる（ガード導入時のon-policy整合テストで発覚）ので0化する。
                m.dropout = 0.0
        self.net.train()
        self.deck = deck
        # 残差蒸留: 方策 = alpha*正規化(教師スコア) + Δ。ロールアウトでも更新でも
        # 教師スコアが要るので、ここで教師モジュールを席ぶん読む。自己対戦は
        # 2席が同時進行するため**必ず別インスタンス**にすること（ルールベースは
        # モジュール全域変数で試合状態を持つので、共有すると互いの簿記を壊す）。
        self._teachers: list = []
        if getattr(self.net.config, "residual_teacher", False):
            rel = cfg.get("residual_rulebase")
            if not rel:
                raise ValueError(
                    "residual_teacher=True の重みには cfg.residual_rulebase "
                    "（例 'HydrapplePathA/rulebase'）が必要です")
            from .residual_teacher import load_teacher_instances
            self._teachers = load_teacher_instances(rel, n=2)
            if float(getattr(self.net.config, "teacher_dropout", 0.0)) > 0.0:
                raise ValueError(
                    "PPOはロールアウトを train モードで回すため teacher_dropout>0 "
                    "だとRL中に教師入力が確率的に消えます。0にしてください")
            log.info("残差蒸留: 教師=%s ・席ごとに独立インスタンス%d体", rel,
                     len(self._teachers))
        # 非対称(特権情報)Critic: state + 相手手札プール → V。Actorとは別モジュール
        # にすることで既存チェックポイント互換を保つ。
        self.critic = PrivilegedCritic(
            state_dim=self.net.config.hidden_dim,
            card_emb_dim=self.net.config.card_emb_dim,
            hidden=int(cfg.get("critic_hidden", self.net.config.hidden_dim)),
        ).to(self.device).train()
        # --- LoRA（省略時は完全後方互換＝全パラメータ学習） ---------------
        # ルールベース複製で得た基礎を凍結し、低ランク差分だけをRLで動かす。
        # 挿入時点で出力は不変なので、複製した忠実度を1ptも落とさずに始められる。
        # 注意: LoRAは表現力の制約であって分布の制約ではないため、BCへのKL
        # アンカー(kl_coef)の代替にはならない。両方使うこと。
        self._lora_names: list[str] = []
        lora_cfg = cfg.get("lora") or {}
        if lora_cfg.get("enabled"):
            from .lora import DEFAULT_TARGETS, apply_lora, mark_only_lora_trainable
            targets = tuple(lora_cfg.get("targets") or DEFAULT_TARGETS)
            self._lora_names = apply_lora(
                self.net,
                r=int(lora_cfg.get("r", 8)),
                alpha=int(lora_cfg.get("alpha", 16)),
                dropout=0.0,          # PPO比率整合のためdropoutは常に0
                targets=targets,
            )
            self.net.to(self.device)
            trainable, total = mark_only_lora_trainable(self.net)
            if self._teachers and lora_cfg.get("train_teacher_scale", True):
                # 残差蒸留のとき、教師バイアスの重み alpha/beta も学習対象に含める。
                # LoRAは既定で全パラメータを凍結するため、これを外すと「教師の
                # 引きを全体的に弱める」という**唯一の大域的な逃げ道**が塞がれる。
                # たった2パラメータで、方策全体の教師依存度を連続的に下げられる。
                for name in ("teacher_alpha", "teacher_beta"):
                    p = getattr(self.net, name, None)
                    if p is not None:
                        p.requires_grad_(True)
                        trainable += p.numel()
                log.info("残差: teacher_alpha/beta も学習対象（教師依存度を"
                         "RLが下げられるようにする）")
            log.info("LoRA有効 r=%d alpha=%d targets=%s | 学習対象 %d / %d "
                     "(%.2f%%) ・%d層",
                     int(lora_cfg.get("r", 8)), int(lora_cfg.get("alpha", 16)),
                     ",".join(targets), trainable, total,
                     100.0 * trainable / max(1, total), len(self._lora_names))
        actor_params = [p for p in self.net.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(
            actor_params + list(self.critic.parameters()),
            lr=float(cfg["lr"]),
        )
        # 新Criticを座らせるウォームアップ（pg/ent/kl を止め vf のみ学習）反復数。
        self._warmup_left = 0
        self._critic_loaded = False
        self.history_events = int(cfg.get("history_events", 96))
        self.global_step = 0
        self.updates = 0
        self.tb: Optional[TBLogger] = None
        self._rng = _random.Random(int(cfg.get("seed", 42)))
        # BC アンカー
        self._bc_net: Optional[SoftDistillV3] = None
        self._kl_coef = 0.0
        # PBRS-Φ（凍結勝率ポテンシャル）。Noneまたはλ=0で完全無効。
        self._phi_net: Optional[SoftDistillV3] = None
        self._pbrs_coef = 0.0
        # --- 知識ガード（学習時ハードマスク）。guard_rules 未指定＝完全後方互換 ---
        # ハード禁止(G1)のみを収集/更新/評価の行動空間へ適用する。マスクは
        # 「行動空間の再定義」であり方策勾配と整合する一方、ソフトブースト
        # (G2-4)は収集logitの汚染になるため学習時には決して適用しない。
        spec = cfg.get("guard_rules") or ""
        if isinstance(spec, str):
            spec = [r for r in spec.replace(",", " ").split() if r]
        requested = frozenset(spec)
        unknown = requested - set(ALL_RULES)
        if unknown:
            raise ValueError(f"未知の guard_rules: {sorted(unknown)}")
        self._guard_rules = requested & set(HARD_RULES)
        if requested - self._guard_rules:
            log.warning("学習時ガードはハード規則のみ適用（logit汚染防止）。無視: %s",
                        sorted(requested - self._guard_rules))
        self._guard_cfg = GuardConfig.from_dict(dict(cfg.get("guard_config") or {}))
        if self._guard_rules:
            log.info("学習時知識ガード有効: %s（G1ハードマスク＝行動空間の再定義）",
                     sorted(self._guard_rules))
        self._guard_ctr: Counter = Counter()  # collect毎にリセットする発火統計
        # 相手プール（ルールベース）
        self._opponents: dict[str, tuple[list[int], Policy]] = {}
        # TrueSkill μ（旧PPOと同じくローカルスキル推定, μ0=600）
        self._rating = RatingTracker()

    # ---- 1決定の forward → サンプル ----
    def _act(self, obs: dict, tracker: V3.HistoryTracker,
             opp_hand_ids: list[int] | None = None, seat: int = 0):
        sel = obs["select"]
        sample = V3.encode_observation_v3(obs, tracker.observe(obs))
        # 特権情報: 相手の直近手番でキャッシュした手札IDを遷移へ焼き込む。
        sample["opp_hand_ids"] = np.asarray(opp_hand_ids or [], dtype=np.int64)
        if self._teachers:
            # 残差蒸留: 教師スコアを毎決定つける。**遷移(sample)に焼き込む**ので、
            # 更新時の再forwardでも収集時と同じ logits が再現される（ここを
            # 落とすとPPO比率が壊れる）。教師は席ごとに独立インスタンスで、
            # 全決定で呼ぶこと（内部簿記が呼び出し列に依存するため）。
            teacher = self._teachers[seat % len(self._teachers)]
            sample["selected"] = list(teacher.agent(obs))
            sample["teacher_scores"] = np.asarray(
                teacher.last_option_scores, dtype=np.float32)
        batch = collate_v3([sample], self.device)
        cand_logits, count_logits, _, state = self.net(batch, return_state=True)
        opp_pool = pool_opp_hand(self.net.card_emb, batch)
        value = self.critic(state, opp_pool)
        n = int(batch.candidate_mask[0].sum().item())
        lo, hi = _bounds(sel, n)
        valid = batch.candidate_mask[0]
        banned: tuple[int, ...] = ()
        if self._guard_rules:
            banned = self._guard_ban(obs, valid, lo)
            if banned:
                # ハードマスク＝行動空間の再定義。禁止候補を valid から外すと
                # sample_action 内の log_softmax が残候補だけで正規化されるため、
                # 保存する logp は自動的に「マスク後分布」の値になる。
                valid = valid.clone()
                valid[list(banned)] = False
                hi = min(hi, int(valid.sum().item()))
        k, chosen, logp = sample_action(
            cand_logits[0], count_logits[0], valid, lo, hi
        )
        tr = TransitionV3(
            sample=sample, chosen=chosen, k=k, lo=lo, hi=hi,
            logp=float(logp), value=float(value[0]), banned=banned,
        )
        return tr, chosen

    def _guard_ban(self, obs: dict, valid: torch.Tensor, lo: int) -> tuple[int, ...]:
        """G1ハード禁止の選択肢index列（安全弁・発火統計込み）。

        安全弁: マスク後の残候補数が最低選択数 max(lo,1) を割る場合は
        マスクを見送る（-inf化は絶対禁止なので、必要枚数を満たせなくなる
        決定ではガードより行動可能性を優先する）。
        """
        self._guard_ctr["decisions"] += 1
        banned = [i for i in hard_ban_indices(obs, self._guard_cfg, self._guard_rules)
                  if i < int(valid.shape[0]) and bool(valid[i])]
        if not banned:
            return ()
        remain = int(valid.sum().item()) - len(banned)
        if remain < max(int(lo), 1):
            self._guard_ctr["safety_skip"] += 1
            return ()
        self._guard_ctr["fired"] += 1
        self._guard_ctr["banned_options"] += len(banned)
        return tuple(banned)

    @torch.no_grad()
    def _play_self(self) -> tuple[list[TransitionV3], list[TransitionV3], int, int]:
        g = PTCGGame(self.deck)
        obs = g.reset()
        trackers = [V3.HistoryTracker(self.history_events),
                    V3.HistoryTracker(self.history_events)]
        bufs: tuple[list[TransitionV3], list[TransitionV3]] = ([], [])
        # 各プレイヤーが最後に自手番で見せた手札IDをキャッシュ（相手にとっての特権情報）。
        cached_hand: dict[int, list[int]] = {0: [], 1: []}
        steps = 0
        while not g.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            cached_hand[p] = _own_hand_ids(obs)
            tr, chosen = self._act(obs, trackers[p], cached_hand[1 - p], seat=p)
            bufs[p].append(tr)
            obs = g.step(chosen); steps += 1
        winner = g.winner()
        if winner not in (-1, 0, 1):
            winner = -1
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        for p in (0, 1):
            if bufs[p]:
                r = 0.0 if winner < 0 else (1.0 if winner == p else -1.0)
                bufs[p][-1].reward = r
        return bufs[0], bufs[1], winner, turns

    @torch.no_grad()
    def _play_vs_opp(
        self, opp_policy: Policy, opp_deck: list[int]
    ) -> tuple[list[TransitionV3], bool, int]:
        side = self._rng.randint(0, 1)
        deck0 = self.deck if side == 0 else opp_deck
        deck1 = opp_deck if side == 0 else self.deck
        # 状態を持つ相手（ルールベースのモジュール変数・凍結方策の履歴Tracker）を
        # 試合ごとに初期化する。rule_based_opponents の契約どおり「select=None を
        # 経由しない呼び出し元は開始前に reset を呼ぶ」。reset の無い相手は素通し。
        opp_reset = getattr(opp_policy, "reset", None)
        if callable(opp_reset):
            opp_reset()
        g = PTCGGame(deck0, deck1)
        obs = g.reset()
        tracker = V3.HistoryTracker(self.history_events)
        buf: list[TransitionV3] = []
        opp_cached: list[int] = []  # 相手(ルールベース)の直近手番の手札ID
        steps = 0
        while not g.is_terminal() and steps < 20000:
            if obs.get("select") is None:
                obs = g.step([]); steps += 1; continue
            p = g.acting_player
            if p == side:
                tr, chosen = self._act(obs, tracker, opp_cached)
                buf.append(tr)
                obs = g.step(chosen)
            else:
                opp_cached = _own_hand_ids(obs)
                obs = g.step(opp_policy(obs))
            steps += 1
        winner = g.winner()
        if winner not in (-1, 0, 1):
            winner = -1
        turns = int(g.current["turn"]) if g.current else 0
        g.finish()
        won = (winner == side)
        r = 0.0 if winner < 0 else (1.0 if won else -1.0)
        if buf:
            buf[-1].reward = r
        return buf, won, turns

    # ---- 開始状態プール（HSD-RC Phase 1: restart分布への注入） ----
    def _ensure_start_pool(self) -> bool:
        """cfg.start_pool_path からプールを遅延ロードする（相手プール確定後）。"""
        if getattr(self, "_start_pool", None) is not None:
            return True
        path = self.cfg.get("start_pool_path")
        if not path:
            return False
        from ..envs import sdk_adapter
        from .start_curriculum import StartPool
        weights = list(self.cfg.get("start_pool_layer_weights",
                                    [0.55, 0.25, 0.12, 0.08]))
        self._start_pool = StartPool.load(
            path, weights, allowed_opponents=set(self._opponents.keys()))
        self._pool_api, _ = sdk_adapter.load_sdk()
        self._pool_fail = 0
        log.info("開始状態プール: %s %s（逆カリキュラム・層0=終局側）",
                 path, self._start_pool.summary())
        return True

    @torch.no_grad()
    def _play_from_pool(self, entry: dict):
        """プール盤面から search_begin で再開し、終局まで1エピソード集める。

        自側は既存 _act（G1マスク・banned/logp整合そのまま）、相手側は
        entry.opponent の凍結ルールベース。特権Criticの相手手札は決定化値
        （=エンジンに注入した真値）で初期化し、相手手番の観測で更新する。
        戻り値 (buf, won, turns, adrena_fires) / 復元・相手不在は None。
        """
        from dataclasses import asdict as _asdict

        from ..mcts_expert.belief import _sample_hidden_zones
        api = self._pool_api
        obs = entry["obs"]
        seat = int(entry["seat"])
        opp = self._opponents.get(entry.get("opponent"))
        if opp is None:
            return None
        _, opp_policy = opp
        opp_reset = getattr(opp_policy, "reset", None)
        if callable(opp_reset):
            opp_reset()
        decks = [entry["decks"]["player0"], entry["decks"]["player1"]]
        try:
            y_deck, y_prize, _, _ = _sample_hidden_zones(
                obs, seat, list(decks[seat]), self._rng,
                include_hand=False, include_active=False)
            o_deck, o_prize, o_hand, o_active = _sample_hidden_zones(
                obs, 1 - seat, list(decks[1 - seat]), self._rng,
                include_hand=True, include_active=True)
            state = api.search_begin(
                api.to_observation_class(obs),
                your_deck=list(y_deck), your_prize=list(y_prize),
                opponent_deck=list(o_deck), opponent_prize=list(o_prize),
                opponent_hand=list(o_hand), opponent_active=list(o_active))
        except Exception:
            return None
        # 履歴シード: 記録時にこの席が見たイベント列でGRU文脈を復元する
        tracker = V3.HistoryTracker(self.history_events)
        for h in entry.get("history") or []:
            tracker.observe({"current": {"turn": int(h.get("turn", 0)),
                                         "yourIndex": seat},
                             "logs": h.get("logs") or []})
        buf: list[TransitionV3] = []
        opp_cached = [int(c) for c in o_hand]
        adrena = 0
        steps = 0
        cur_obs = _asdict(state.observation)
        try:
            while steps < 4000:
                cur = cur_obs.get("current") or {}
                if int(cur.get("result", -1)) >= 0:
                    break
                sel = cur_obs.get("select")
                if sel is None:
                    idx: list[int] = []
                elif int(cur.get("yourIndex", seat)) == seat:
                    eff = sel.get("effect") or {}
                    if (int(eff.get("id", 0)) == 112
                            and int(sel.get("context", -1)) == 16):
                        adrena += 1  # アドレナブレイン発動（移動元選択の開始）
                    tr, idx = self._act(cur_obs, tracker, opp_cached)
                    buf.append(tr)
                else:
                    opp_cached = _own_hand_ids(cur_obs)
                    try:
                        idx = [int(i) for i in (opp_policy(cur_obs) or [])]
                    except Exception:
                        mn = max(0, int(sel.get("minCount", 0)))
                        idx = list(range(min(mn, len(sel.get("option") or []))))
                try:
                    state = api.search_step(state.searchId, idx)
                except Exception:
                    break  # 進行不能 → 打ち切り（報酬0）
                cur_obs = _asdict(state.observation)
                steps += 1
        finally:
            try:
                api.search_end()
            except Exception:
                pass
        cur = (cur_obs or {}).get("current") or {}
        result = int(cur.get("result", -1))
        turns = int(cur.get("turn", 0))
        won = (result == seat) if result >= 0 else False
        r = 0.0
        if result >= 0:
            r = 0.0 if result == 2 else (1.0 if won else -1.0)
        if buf:
            buf[-1].reward = r
        return buf, won, turns, adrena

    @torch.no_grad()
    def _apply_pbrs(self, traj: list[TransitionV3]) -> None:
        """収集済み軌跡の reward へ PBRS-Φ 差分を加算する（_gaeの前に呼ぶ）。"""
        if self._phi_net is None or self._pbrs_coef <= 0.0 or not traj:
            return
        phis: list[float] = []
        for s in range(0, len(traj), 512):
            batch = collate_v3([tr.sample for tr in traj[s:s + 512]], self.device)
            _, _, v = self._phi_net(batch)
            phis.extend(v.float().cpu().tolist())
        shaped = pbrs_shaped_rewards(
            [tr.reward for tr in traj], phis,
            self._pbrs_coef, float(self.cfg["gamma"]),
        )
        for tr, r in zip(traj, shaped):
            tr.reward = r

    def _gae(self, traj: list[TransitionV3]) -> None:
        gamma = float(self.cfg["gamma"]); lam = float(self.cfg["gae_lambda"])
        gae = 0.0
        for t in reversed(range(len(traj))):
            nv = 0.0 if t == len(traj) - 1 else traj[t + 1].value
            nonterm = 0.0 if t == len(traj) - 1 else 1.0
            delta = traj[t].reward + gamma * nv * nonterm - traj[t].value
            gae = delta + gamma * lam * nonterm * gae
            traj[t].adv = gae
            traj[t].ret = gae + traj[t].value

    def collect(self, n_games: int) -> tuple[list[TransitionV3], dict]:
        data: list[TransitionV3] = []
        self._guard_ctr = Counter()
        wins = {-1: 0, 0: 0, 1: 0}
        opp_wins = 0; opp_games = 0
        turns_all: list[int] = []
        ratio = float(self.cfg.get("self_play_ratio", 0.5))
        names = list(self._opponents.keys())
        pool_ratio = float(self.cfg.get("start_pool_ratio", 0.0))
        use_pool = pool_ratio > 0.0 and self._ensure_start_pool()
        pool_ctr = Counter()          # games/wins/adrena_games 全体
        pool_layer = Counter()        # (layer, "games"/"wins"/"adrena")
        for _ in range(n_games):
            if use_pool and self._rng.random() < pool_ratio:
                entry = self._start_pool.sample(self._rng)
                out = self._play_from_pool(entry)
                if out is not None:
                    buf, won, turns, adrena = out
                    self._apply_pbrs(buf)
                    self._gae(buf)
                    data.extend(buf)
                    layer = int(entry.get("layer", 0))
                    pool_ctr["games"] += 1
                    pool_layer[(layer, "games")] += 1
                    if won:
                        pool_ctr["wins"] += 1
                        pool_layer[(layer, "wins")] += 1
                    if adrena > 0:
                        pool_ctr["adrena_games"] += 1
                        pool_layer[(layer, "adrena")] += 1
                    turns_all.append(turns)
                    self.global_step += len(buf)
                    continue
                self._pool_fail += 1  # 復元失敗→この試合は通常経路へ
            if names and self._rng.random() >= ratio:
                name = self._rng.choice(names)
                opp_deck, opp_policy = self._opponents[name]
                buf, won, turns = self._play_vs_opp(opp_policy, opp_deck)
                self._apply_pbrs(buf)
                self._gae(buf)
                data.extend(buf)
                opp_games += 1; opp_wins += int(won)
                turns_all.append(turns)
                self.global_step += len(buf)
            else:
                b0, b1, winner, turns = self._play_self()
                self._apply_pbrs(b0); self._apply_pbrs(b1)
                self._gae(b0); self._gae(b1)
                data.extend(b0); data.extend(b1)
                wins[winner] += 1; turns_all.append(turns)
                self.global_step += len(b0) + len(b1)
        stats = {
            "samples": len(data),
            "mean_turns": float(np.mean(turns_all)) if turns_all else 0.0,
            "vs_opp_winrate": opp_wins / max(opp_games, 1),
            "opp_games": opp_games,
        }
        if use_pool:
            pg = pool_ctr["games"]
            stats["pool_games"] = pg
            stats["pool_share"] = pg / max(n_games, 1)
            stats["pool_restore_fail"] = self._pool_fail
            if pg:
                stats["pool_winrate"] = pool_ctr["wins"] / pg
                stats["pool_adrena_rate"] = pool_ctr["adrena_games"] / pg
            l0 = pool_layer[(0, "games")]
            if l0:
                stats["pool_layer0_winrate"] = pool_layer[(0, "wins")] / l0
                stats["pool_layer0_adrena_rate"] = pool_layer[(0, "adrena")] / l0
        if self._guard_rules:
            gc = self._guard_ctr
            stats["guard_g1_fire_rate"] = gc["fired"] / max(gc["decisions"], 1)
            stats["guard_g1_banned_options"] = gc["banned_options"]
            stats["guard_safety_skips"] = gc["safety_skip"]
        return data, stats

    def update(self, data: list[TransitionV3]) -> dict:
        self.net.train()  # GRUのcudnn backwardに必須（evaluate後の復帰も兼ねる）
        dev = self.device
        adv = torch.tensor([t.adv for t in data], device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ret = torch.tensor([t.ret for t in data], device=dev)
        old_lp = torch.tensor([t.logp for t in data], device=dev)
        idx = np.arange(len(data))
        mb = int(self.cfg["minibatch_size"]); clip = float(self.cfg["clip_eps"])
        use_kl = self._bc_net is not None and self._kl_coef > 0
        # ウォームアップ中は特権Criticのみ学習し、方策(pg/ent/kl)は据え置く。
        warmup = self._warmup_left > 0
        agg = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "kl_bc": 0.0}
        nb = 0
        for _ in range(int(self.cfg["epochs"])):
            np.random.shuffle(idx)
            for s in range(0, len(idx), mb):
                sl = idx[s:s + mb]
                batch = collate_v3([data[i].sample for i in sl], dev)
                cand_logits, count_logits, _, state = self.net(
                    batch, return_state=True)
                # 特権Critic: state と相手手札を detach し、隠れ情報を方策表現へ
                # 逆伝播させない（推論時にActorが使えない情報で trunk を歪めない）。
                opp_pool = pool_opp_hand(self.net.card_emb, batch).detach()
                value = self.critic(state.detach(), opp_pool)
                lps, ents = [], []
                for r, i in enumerate(sl):
                    # 収集時にG1でマスクした遷移は、更新時のlogp/エントロピーも
                    # 同じマスク後分布で計算する（on-policy整合。banned空=従来通り）。
                    valid_r = batch.candidate_mask[r]
                    if data[i].banned:
                        valid_r = valid_r.clone()
                        valid_r[list(data[i].banned)] = False
                    lp, ent = action_logprob_entropy(
                        cand_logits[r], count_logits[r], valid_r,
                        data[i].lo, data[i].hi, data[i].k, data[i].chosen,
                    )
                    lps.append(lp); ents.append(ent)
                new_lp = torch.stack(lps)
                entropy = torch.stack(ents).mean()
                r_t = torch.exp(new_lp - old_lp[sl])
                a = adv[sl]
                pg = -torch.min(
                    r_t * a, torch.clamp(r_t, 1 - clip, 1 + clip) * a
                ).mean()
                vf = 0.5 * (ret[sl] - value).pow(2).mean()
                loss = float(self.cfg["vf_coef"]) * vf
                if not warmup:
                    loss = loss + pg - float(self.cfg["ent_coef"]) * entropy
                    if use_kl:
                        # KL(π‖π_BC) は意図的に「ガード前の全有効候補」で取る。
                        # 禁止候補は logp（方策勾配）から完全に遮断済みなので
                        # 汚染はなく、正則化は分布形状の忘却抑制としてのみ働く。
                        # 遷移ごとのbanned差でBC側supportを削るとklBC系列の
                        # 比較可能性も失われるため従来定義を維持する。
                        with torch.no_grad():
                            bc_logits, _, _ = self._bc_net(batch)
                        valid = batch.candidate_mask
                        log_p = F.log_softmax(
                            cand_logits.masked_fill(~valid, _NEG), -1)
                        log_q = F.log_softmax(
                            bc_logits.masked_fill(~valid, _NEG), -1)
                        kl_bc = (log_p.exp() * (log_p - log_q)).masked_fill(
                            ~valid, 0.0).sum(-1).mean()
                        loss = loss + self._kl_coef * kl_bc
                        agg["kl_bc"] += float(kl_bc.detach())
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.net.parameters()) + list(self.critic.parameters()),
                    float(self.cfg["max_grad_norm"]))
                self.opt.step()
                with torch.no_grad():
                    agg["kl"] += float((old_lp[sl] - new_lp).mean())
                agg["pg"] += float(pg.detach()); agg["vf"] += float(vf.detach())
                agg["ent"] += float(entropy.detach()); nb += 1
        if warmup:
            self._warmup_left -= 1
        self.updates += 1
        out = {k: v / max(nb, 1) for k, v in agg.items()}
        out["warmup"] = 1.0 if warmup else 0.0
        return out

    @torch.no_grad()
    def evaluate(self, games: int) -> dict[str, dict]:
        """相手別に 勝率・平均ターン・サイド取得・行動タイプ・カード使用 を集計。

        play_game の decisions は方策非依存で記録されるため、旧PPOと同じ monitor の
        集計ヘルパをそのまま流用できる（1_成績/2_カード使用回数/3_行動タイプに使う）。
        """
        from ..envs import play_game
        self.net.eval()
        results: dict[str, dict] = {}
        if self._guard_rules:
            # 学習(収集)と同じハード規則のみで評価し、行動空間を一致させる。
            learner = GuardedPolicy(
                self.net, self.device, self.history_events,
                config=self._guard_cfg, rules=self._guard_rules,
            )
        else:
            learner = SoftDistillPolicy(self.net, self.device, self.history_events)
        for name, (opp_deck, opp_policy) in self._opponents.items():
            w = l = d = 0
            turns: list[int] = []
            beh: Counter = Counter()
            usage: Counter = Counter()
            prizes: list[int] = []
            opp_reset = getattr(opp_policy, "reset", None)
            for gi in range(games):
                learner.reset()
                if callable(opp_reset):  # 状態持ち相手の試合毎初期化（_play_vs_oppと同契約）
                    opp_reset()
                side = gi % 2
                if side == 0:
                    res = play_game(learner, opp_policy, self.deck, deck1=opp_deck)
                else:
                    res = play_game(opp_policy, learner, opp_deck, deck1=self.deck)
                if res.winner < 0:
                    d += 1
                elif res.winner == side:
                    w += 1
                else:
                    l += 1
                turns.append(res.turns)
                beh += monitor._behavior(res.decisions, side)
                usage += monitor._card_usage(res.decisions, side)
                prizes.append(monitor._prizes_taken(res.final_obs, side))
            tot = max(w + l + d, 1)
            results[name] = {
                "games": games, "wins": w, "losses": l, "draws": d,
                "winrate": w / tot,
                "mean_turns": float(np.mean(turns)) if turns else 0.0,
                "mean_prizes_taken": float(np.mean(prizes)) if prizes else 0.0,
                "behavior": dict(beh), "card_usage": dict(usage),
            }
        if isinstance(learner, GuardedPolicy):
            log.info("[評価ガード] %s", learner.stats.as_dict())
        self.net.train()
        return results

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Actor は既存フォーマットのまま（eval-soft / load_checkpoint 互換）、
        # 特権Critic は追加キーで保存する（読み手が無視できる）。
        if self._lora_names:
            # LoRA学習中は state_dict のキーが base.* にずれるため、**畳み込み済みの
            # 複製**を保存する。こうすると評価・提出側は複製BCと同じ経路のまま動く。
            # アダプタ単体も併記する（対面別スナップショットの再利用用・数百KB）。
            import copy

            from .lora import lora_state_dict, merge_lora
            adapter = lora_state_dict(self.net)
            merged = copy.deepcopy(self.net)
            merge_lora(merged)
            payload = merged.checkpoint(
                global_step=self.global_step, updates=self.updates)
            payload["lora"] = {"adapter": adapter, "layers": self._lora_names}
        else:
            payload = self.net.checkpoint(
                global_step=self.global_step, updates=self.updates)
        payload["critic"] = self.critic.state_dict()
        tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def resume_from(self, payload: dict) -> None:
        """既存チェックポイントから学習を継続する。

        Actor重みは呼び出し側で load_checkpoint 済み（この payload の "model"）。
        ここでは 学習ステップ数 と 特権Critic を復元する。特権Criticが無い旧
        soft_ppo チェックポイントの場合はフレッシュのままウォームアップに委ねる。
        """
        self.global_step = int(payload.get("global_step", 0))
        self.updates = int(payload.get("updates", 0))
        if "critic" in payload:
            self.critic.load_state_dict(payload["critic"])
            self._critic_loaded = True
            log.info("特権Criticを復元 (step=%d)。ウォームアップをスキップ",
                     self.global_step)
        else:
            log.info("特権Critic未保存のcheckpoint。フレッシュCriticをウォームアップ"
                     "で座らせる (step=%d から継続)", self.global_step)

    def fit(
        self,
        total_steps: int,
        games_per_iter: int,
        save_dir: str,
        tb_dir: Optional[str] = None,
        eval_every: int = 10,
        eval_games: int = 40,
        bc_checkpoint: Optional[str] = None,
        kl_coef: float = 0.0,
        kl_coef_end: float = 0.0,
        kl_decay_steps: int = 0,
        pbrs_checkpoint: Optional[str] = None,
        pbrs_coef: float = 0.0,
        pbrs_coef_end: float = 0.0,
        pbrs_decay_steps: int = 0,
        opponents: Optional[dict[str, tuple[list[int], Policy]]] = None,
    ) -> None:
        self.tb = TBLogger(tb_dir) if tb_dir else None
        # 相手プール注入（H8-A等）。省略時は従来どおりルールベース4種＝完全後方互換。
        self._opponents = opponents if opponents is not None else load_all_opponents()
        log.info("相手プール: %s | self_play_ratio=%.2f",
                 list(self._opponents.keys()), float(self.cfg.get("self_play_ratio", 0.5)))
        if bc_checkpoint:
            self._bc_net, _ = load_checkpoint(bc_checkpoint, self.device)
            for p in self._bc_net.parameters():
                p.requires_grad_(False)
            self._bc_net.eval()
            log.info("BC アンカー: %s  β=%.4f→%.4f over %d steps",
                     bc_checkpoint, kl_coef, kl_coef_end, kl_decay_steps)
        if pbrs_checkpoint and pbrs_coef > 0.0:
            self._phi_net, _ = load_checkpoint(pbrs_checkpoint, self.device)
            for p in self._phi_net.parameters():
                p.requires_grad_(False)
            self._phi_net.eval()
            log.info("PBRS-Φ: %s  λ=%.4f→%.4f over %d steps（方策不変シェーピング）",
                     pbrs_checkpoint, pbrs_coef, pbrs_coef_end, pbrs_decay_steps)

        # フレッシュな特権Criticのみウォームアップする（復元済みなら不要）。
        self._warmup_left = (
            0 if self._critic_loaded
            else int(self.cfg.get("critic_warmup_iters", 0)))
        if self._warmup_left > 0:
            log.info("特権Criticウォームアップ: 最初の%d反復はvfのみ学習(方策据え置き)",
                     self._warmup_left)

        save = Path(save_dir)
        best = -1.0
        it = 0
        while self.global_step < total_steps:
            # KL 係数の線形減衰
            if kl_decay_steps > 0:
                frac = min(1.0, self.global_step / kl_decay_steps)
                self._kl_coef = kl_coef + (kl_coef_end - kl_coef) * frac
            else:
                self._kl_coef = kl_coef
            # PBRS λ の線形減衰（分布シフト対策で後半は弱める）
            if self._phi_net is not None:
                if pbrs_decay_steps > 0:
                    frac = min(1.0, self.global_step / pbrs_decay_steps)
                    self._pbrs_coef = pbrs_coef + (pbrs_coef_end - pbrs_coef) * frac
                else:
                    self._pbrs_coef = pbrs_coef

            data, cstats = self.collect(games_per_iter)
            ustats = self.update(data) if data else {}
            it += 1
            guard_note = (
                f" | G1発火{cstats['guard_g1_fire_rate']:.3f}"
                if "guard_g1_fire_rate" in cstats else ""
            )
            pool_note = ""
            if cstats.get("pool_games"):
                pool_note = (
                    f" | pool{cstats['pool_games']}戦"
                    f" 勝率{cstats.get('pool_winrate', 0):.2f}"
                    f" アドレナ{cstats.get('pool_adrena_rate', 0):.2f}"
                )
            log.info(
                "[反復%d] step%d | ターン%.1f vs相手勝率%.2f | pg%.4f vf%.4f ent%.3f KL%.4f klBC%.4f β%.4f%s%s",
                it, self.global_step, cstats["mean_turns"], cstats["vs_opp_winrate"],
                ustats.get("pg", 0), ustats.get("vf", 0), ustats.get("ent", 0),
                ustats.get("kl", 0), ustats.get("kl_bc", 0), self._kl_coef,
                guard_note, pool_note,
            )
            if self.tb:
                # タグ名は旧PPO(ppo_ptcg)と揃え、TensorBoardで同一グラフに比較できるようにする
                tag = {
                    "pg": "4_学習PPO/policy_loss",
                    "vf": "4_学習PPO/value_loss",
                    "ent": "4_学習PPO/entropy",
                    "kl": "4_学習PPO/approx_KL",
                    "kl_bc": "4_学習PPO/KL_BC_reg",
                    "beta_kl": "4_学習PPO/beta_kl",
                    "mean_turns": "5_その他/収集ターン数_平均",
                    "samples": "5_その他/収集サンプル数",
                    "vs_opp_winrate": "5_その他/vs相手_勝率",
                    "guard_g1_fire_rate": "6_ガード/G1発火率_収集",
                    "guard_g1_banned_options": "6_ガード/G1禁止選択肢数_収集",
                    "guard_safety_skips": "6_ガード/安全弁スキップ数_収集",
                    "pool_share": "7_開始プール/エピソード比率",
                    "pool_winrate": "7_開始プール/勝率",
                    "pool_adrena_rate": "7_開始プール/アドレナ発動試合率",
                    "pool_layer0_winrate": "7_開始プール/勝率_層0(終局側)",
                    "pool_layer0_adrena_rate": "7_開始プール/アドレナ発動試合率_層0",
                    "pool_restore_fail": "7_開始プール/復元失敗累計",
                }
                for k, v in {**cstats, **ustats, "beta_kl": self._kl_coef}.items():
                    if isinstance(v, (int, float)):
                        self.tb.log_scalar(tag.get(k, f"5_その他/{k}"),
                                           float(v), self.global_step)

            self.save(str(save / "soft_ppo_latest.pt"))
            if it % eval_every == 0:
                results = self.evaluate(eval_games)
                gs = self.global_step
                mean_wr = float(np.mean([r["winrate"] for r in results.values()])) if results else 0.0
                self._rating.update(
                    "agent", "opponents",
                    1 if mean_wr > 0.5 else (-1 if mean_wr < 0.5 else 0))
                mu = self._rating.mu("agent")
                log.info("[評価] step%d 平均勝率%.3f μ%.0f | %s", gs, mean_wr, mu,
                         " ".join(f"{k[:4]}:{r['winrate']:.2f}" for k, r in results.items()))
                if self.tb:
                    # --- 1_成績 ---
                    self.tb.log_scalar("1_成績/勝率(平均_vs_ルールベース4種)", mean_wr, gs)
                    self.tb.log_scalar("1_成績/TrueSkill μ", mu, gs)
                    for name, r in results.items():
                        self.tb.log_scalar(f"1_成績/勝率_vs_{name}", r["winrate"], gs)
                    self.tb.log_scalar(
                        "1_成績/サイド取得数_平均",
                        float(np.mean([r["mean_prizes_taken"] for r in results.values()])), gs)
                    self.tb.log_scalar(
                        "1_成績/試合ターン数_平均",
                        float(np.mean([r["mean_turns"] for r in results.values()])), gs)
                    # --- 2_カード使用回数 ---
                    merged_usage: dict = {}
                    total_g = 0
                    for r in results.values():
                        for cid, cnt in r["card_usage"].items():
                            merged_usage[cid] = merged_usage.get(cid, 0) + cnt
                        total_g += r["games"]
                    rows = monitor.card_usage_report(merged_usage, self.deck, max(total_g, 1))
                    for row in rows:
                        self.tb.log_scalar(f"2_カード使用回数/{row['name']}", row["per_game"], gs)
                    self.tb.log_scalar("1_成績/未使用カード数",
                                       len([r for r in rows if r["count"] == 0]), gs)
                    # --- 3_行動タイプ比率 ---
                    merged_beh: dict = {}
                    for r in results.values():
                        for bt, cnt in r["behavior"].items():
                            merged_beh[bt] = merged_beh.get(bt, 0) + cnt
                    for bname, frac in monitor.summarize_behavior(merged_beh).items():
                        self.tb.log_scalar(f"3_行動タイプ比率/{bname}", frac, gs)
                if mean_wr > best:
                    best = mean_wr
                    self.save(str(save / "soft_ppo_best.pt"))
                    log.info("  best更新 → soft_ppo_best.pt (%.3f)", best)
        if self.tb:
            self.tb.close()
        log.info("学習完了。best平均勝率=%.3f", best)
