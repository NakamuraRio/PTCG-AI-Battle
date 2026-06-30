# Alakazam（フーディン）ルールベース土台

`KaiharaJP/ptcg-ai-battle`（upstream commit `5ad8e08`, 2026-06-20）から取得した
**フーディンデッキ専用のルールベースエージェント**を、本リポジトリの Alakazam デッキ配下に整理したもの。

方針: **ゼロからのRLは収束が難しいため、この強いルールベースを土台（F0）とし、IL/MCTS/PPOで補強していく。**
（README.md の「ルールベースF0土台 → PIMC-MCTS拡張」方針と一致）

## 中身

| パス | 役割 | 状態 |
|---|---|---|
| `rule_agent_alakazam.py` | **本命のルールベースagent**（1838行）。エントリポイントは `agent(obs_dict) -> list[int]` | ✅ 取得済 |
| `deck.csv` | このagentが想定する60枚デッキ（フーディン） | ✅ 取得済 |
| `cg/` | agentが依存する cabt エンジンSDK（`cg.api`）。同梱して自己完結化 | ✅ 取得済 |
| `mcts_agent/` | upstreamの「エージェント本体」= MCTS+NN推論ラッパ（コードのみ） | ⚠️ コードのみ |
| **RLチェックポイント** | upstreamの学習済み重み | ❌ **リポジトリに存在せず** |

### RLチェックポイントが無い理由

upstream の `.gitignore` が学習成果物を全て除外している:

```
out/                  # Training outputs (large)  ← MCTSモデル model4.pth はここ
submit/model.pth      # 提出用の重み
```

GitHub Releases / LFS にも無し。したがって upstream の**学習済み重みは取得不能**。
`mcts_agent/agent.py` は `out/model4.pth` を読もうとし、無ければ**ランダムにフォールバック**する作りなので、
現状 `mcts_agent/` はそのままでは強さを発揮しない（コードのみ）。

→ 本リポジトリ側の学習済み重みは別系統で存在する: [`../models/policy_latest.pt`](../models/)（`ptcg_rl` 系, PointerActorCritic）。
upstreamの `cg.api` 系とは**別SDK・別モデル形式**である点に注意。

## デッキ構成

upstream `decks/Alakazam.csv` と 本リポジトリ [`../deck.csv`](../deck.csv) は
**カード60枚の多重集合が完全一致**（並び順のみ差異）。よって同一デッキとして扱える。

戦略の核（`rule_agent_alakazam.py` 冒頭コメントより）:
**フーディンの「パワフルハンド（Powerful Hand）」で手札枚数に比例したダメージを与え、サイドを取り切る。**
アブラ→ユンゲラー→フーディン進化、ふしぎなアメ加速、対ドラパルト/ナンジャモのメタ分岐、
デッキアウト管理、聖なるはい回収などを内蔵。

## 依存と互換性（重要）

- このagentは **cabt エンジンの `cg.api` SDK**（matsuoinstitute系, `cg/libcg.so`・`cg/cg.dll`）に依存。
  同梱したので `decks/Alakazam/rulebase/` を `sys.path` に通せば `import cg` が解決する。
- 本リポジトリ本体の提出系（[`../../../submission/main.py`](../../../submission/main.py)）は
  `ptcg_rl` + 独自SDKを使う**別スタック**。両者は同じKaggle "cabt" 環境を対象とするが Python API は異なる。
- 観測規約は共通: `obs.select is None` のときデッキ(60 ID)を返し、それ以外は選択肢indexのlistを返す。

## 使い方（例）

```python
import sys; sys.path.insert(0, "decks/Alakazam/rulebase")  # 同梱 cg を解決
from importlib import import_module
agent = import_module("rule_agent_alakazam").agent  # Kaggle規約準拠の agent(obs_dict)
```

## 出自

- upstream: https://github.com/KaiharaJP/ptcg-ai-battle (`5ad8e08`)
- 元ファイル: `kernels/a-sample-rule-based-agent-alakazam-deck/rule_agent_alakazam.py`
- SDK: `vendor/cg-lib/cg/`
- MCTSラッパ: `agent.py` + `lib/{mcts_agent,rule_agents,deck}.py`
