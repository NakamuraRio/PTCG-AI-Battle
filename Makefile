# 開発タスクの入口。`make <target>` で実行。
PY ?= .venv/bin/python
VENV ?= .venv

# デッキ中心レイアウト: 成果物は decks/<DECK>/{runs/<RUN>,models,replays/<RUN>} にまとまる。
# 既定デッキは ver01。別デッキは `make selfplay DECK=ver02` のように上書き。
# RUN: TensorBoard の run 識別名。省略時はスクリプトが config から自動決定する。
#       同デッキで複数の手法/バージョンを比較したい場合に指定する。
#       例: make selfplay-bg DECK=Alakazam RUN=pfsp_v2
DECK      ?= ver01
RUN       ?=
# セッション名に RUN を含めると、同デッキの複数 run を並列実行できる
_RUN_SUFFIX = $(if $(RUN),-$(RUN),)
SESS      ?= ptcg-$(DECK)$(_RUN_SUFFIX)
SESS_PBRS ?= ptcg-pbrs-$(DECK)$(_RUN_SUFFIX)
# --run-name オプション（空なら渡さない → スクリプトが自動決定）
_RUN_OPT  = $(if $(RUN),--run-name $(RUN),)

# HTMLリプレイ用: 特定モデルとアーキを指定（省略時は policy_latest.pt / デフォルト次元）
#   例: make replay-all DECK=Alakazam MODEL=decks/Alakazam/models/bc_init.pt HIDDEN=256 CARD_EMB=64
MODEL     ?=
HIDDEN    ?=
CARD_EMB  ?=
_MODEL_OPT = $(if $(MODEL),--model $(MODEL),) $(if $(HIDDEN),--hidden $(HIDDEN),) $(if $(CARD_EMB),--card-emb $(CARD_EMB),)

.PHONY: setup test selfplay selfplay-bg selfplay-resume-bg attach \
        selfplay-pbrs selfplay-pbrs-bg selfplay-pbrs-resume-bg \
        tb tb-bg replay replay-all show train il gen-expert bc bc-dagger \
        gen-soft-expert bc-soft bc-soft-bg eval-soft soft-ppo soft-ppo-bg bcrl-bg bcrl-resume-bg \
        arena eval submit clean

setup:                ## venv作成 + 依存導入 + editable install
	# この環境の python3.13 は ensurepip 非搭載のため virtualenv を使う
	# (未導入なら: python3 -m pip install --user virtualenv)
	virtualenv -p python3.13 $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pip install -e .

test:                 ## 全テスト（dummy_envでグリーン）
	$(PY) -m pytest

selfplay:             ## デッキ別PPO自己対戦（フォアグラウンド）。DECK/STEPS/RUNで上書き可
	$(PY) scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT)

selfplay-bg:          ## screenバックグラウンド学習（SSH切断耐性あり）。DECK/STEPS/RUNで上書き可
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train.log 2>&1" \
	&& echo "バックグラウンド学習を開始: セッション=$(SESS)  run=$(or $(RUN),auto)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK) RUN=$(RUN))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"
	@echo "  停止   : screen -S $(SESS) -X stuff ''"

selfplay-resume-bg:   ## resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数, RUN=run名（同じ曲線に続く）
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train.log 2>&1" \
	&& echo "バックグラウンド再開: セッション=$(SESS)  run=$(or $(RUN),auto)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK) RUN=$(RUN))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"

attach:               ## 学習中のscreenセッションに再接続。DECK/RUN指定可
	screen -r $(SESS)

selfplay-pbrs:        ## PBRS付きPPO自己対戦（フォアグラウンド）。DECK/STEPS/RUNで上書き可
	$(PY) scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT)

selfplay-pbrs-bg:     ## PBRS付き screenバックグラウンド学習。DECK/STEPS/RUNで上書き可
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train_pbrs.log 2>&1" \
	&& echo "PBRS学習を開始: セッション=$(SESS_PBRS)  run=$(or $(RUN),pbrs)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train_pbrs.log"
	@echo "  停止   : screen -S $(SESS_PBRS) -X stuff ''"

selfplay-pbrs-resume-bg: ## PBRS付き resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay_pbrs.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train_pbrs.log 2>&1" \
	&& echo "PBRS再開: セッション=$(SESS_PBRS)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train_pbrs.log"

setup-opponents:      ## 公式サンプルエージェントを opponents/ から抽出（要: kaggle kernels pull 済み）
	$(PY) scripts/setup_opponents.py

replay:               ## 公式SDK(cabt)でHTMLリプレイ生成（DECK指定。OPP=... MODEL=... HIDDEN=... CARD_EMB=...）
	$(PY) scripts/cabt_replay.py --deck $(DECK) --opp $(or $(OPP),mega_lucario) $(_MODEL_OPT)

replay-all:           ## ルールベース4種＋ミラーのHTMLリプレイを一括生成。DECK/MODEL/HIDDEN/CARD_EMB指定可
	@echo "=== リプレイ一括生成: $(DECK) $(if $(MODEL),(model=$(MODEL)),) ==="
	@for opp in mega_lucario ionos dragapult mega_abomasnow self; do \
	    echo "→ vs $$opp ..."; \
	    $(PY) scripts/cabt_replay.py --deck $(DECK) --opp $$opp $(_MODEL_OPT) || echo "[スキップ] $$opp"; \
	done
	@echo "=== 完了 ==="
	@ls -lt decks/$(DECK)/replays/*.html 2>/dev/null | head -6

show:                 ## 直近リプレイをCLI要約（DECK指定。RUN=<run名> で特定 run に絞り込み。FILE=...で個別指定可）
	$(PY) scripts/show_replay.py $(or \
	    $(FILE), \
	    $(shell find decks/$(DECK)/replays/$(or $(RUN),.) -name 'step_*.json' 2>/dev/null \
	            | xargs -r ls -t 2>/dev/null | head -1))

train:                ## PPO自己対戦（dummy環境でスモーク）
	$(PY) scripts/train_ppo.py --config configs/ppo_selfplay.yaml --env dummy --total-steps 4000

il:                   ## [非推奨] dummy環境のBC配線スモーク（旧MaskedActorCritic）。実体は gen-expert + bc
	$(PY) scripts/train_ppo.py --config configs/il_pretrain.yaml --env dummy --il

gen-expert:           ## 教師データ生成（rule-base vs 4種+ミラー）。DECK/GAMES/EPSILON 指定可
	$(PY) scripts/gen_expert_data.py --deck $(DECK) --games $(or $(GAMES),3000) \
	    $(if $(EPSILON),--epsilon $(EPSILON),)

bc:                   ## PointerActorCritic を BC で温め → decks/<DECK>/models/bc_init.pt。DECK/EPOCHS 指定可
	$(PY) scripts/train_bc.py --deck $(DECK) $(if $(EPOCHS),--epochs $(EPOCHS),)

bc-dagger:            ## DAgger+MARWILでBC温め（ロールイン再ラベル反復）→ bc_init.pt。DECK/ITERS/GAMES/PTEACHER/MARWIL 指定可
	$(PY) scripts/train_bc_dagger.py --deck $(DECK) \
	    $(if $(ITERS),--iters $(ITERS),) $(if $(GAMES),--games $(GAMES),) \
	    $(if $(PTEACHER),--p-teacher $(PTEACHER),) $(if $(MARWIL),--marwil-beta $(MARWIL),)

gen-soft-expert:      ## v3 Soft Rule-Score教師データ生成（旧教師データと分離）
	$(PY) scripts/gen_soft_distill_data.py --deck $(DECK) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(EPSILON),--epsilon $(EPSILON),)

bc-soft:              ## v3 Soft Distillation BC（Candidate/同値Count/History GRU）
	$(PY) scripts/train_soft_distill.py --deck $(DECK) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),)

bc-soft-bg:           ## v3 Soft Distillation BCをscreen背景実行
	screen -dmS ptcg-softbc-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_soft_distill.py --deck $(DECK) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	        > decks/$(DECK)/train_soft_v3.log 2>&1" \
	&& echo "Soft Distillation v3開始: ptcg-softbc-$(DECK)$(_RUN_SUFFIX)" \
	|| { echo "同名セッションが起動中です"; exit 1; }

eval-soft:            ## v3 Soft Distillationモデルを4相手で評価
	$(PY) scripts/eval_soft_distill.py --deck $(DECK) \
	    --checkpoint $(or $(CHECKPOINT),decks/$(DECK)/models/bc_soft_distill_v3.pt) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(OUT),--out $(OUT),)

soft-ppo:             ## v3 BC→PPO自己対戦（フォアグラウンド）。DECK/STEPS/INIT/RUN/RESUME指定可
	$(PY) scripts/train_soft_ppo.py --deck $(DECK) \
	    $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT)

soft-ppo-bg:          ## v3 BC→PPO自己対戦をscreen背景実行。DECK/STEPS/INIT/RUN/RESUME指定可（RESUME=1でINITから継続）
	screen -dmS ptcg-softppo-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_soft_ppo.py --deck $(DECK) \
	        $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT) > decks/$(DECK)/train_soft_ppo.log 2>&1" \
	&& echo "v3 PPO開始: ptcg-softppo-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/train_soft_ppo.log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

bcrl-bg:              ## BC初期化+KLアンカーでRL移行（screen背景）。要 bc_init.pt。DECK/RUN/STEPS 指定可
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) \
	        --config configs/ppo_bc_rl.yaml \
	        --init decks/$(DECK)/models/bc_init.pt \
	        --bc-checkpoint decks/$(DECK)/models/bc_init.pt \
	        --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train.log 2>&1" \
	&& echo "BC→RL学習を開始: セッション=$(SESS)  run=$(or $(RUN),pfsp)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : make attach DECK=$(DECK) RUN=$(RUN)"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"
	@echo "  停止   : screen -S $(SESS) -X stuff ''"

bcrl-resume-bg:       ## BC→RL を resume_latest.pt から追加学習（KLアンカー維持）。STEPS=追加分
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) \
	        --config configs/ppo_bc_rl.yaml \
	        --bc-checkpoint decks/$(DECK)/models/bc_init.pt \
	        --resume decks/$(DECK)/models/resume_latest.pt \
	        --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/train.log 2>&1" \
	&& echo "BC→RL再開: セッション=$(SESS)  (--steps=$(or $(STEPS),2000000) は追加分)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : make attach DECK=$(DECK) RUN=$(RUN)"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"

arena:                ## ベースライン対戦 + rating
	$(PY) scripts/run_arena.py --a random --b random --games 50

# TensorBoard共通フラグ: 30秒ごとに再走査/多ファイル対応/全点表示/外部アクセス許可。
# 表示が消える対策に reload_multifile と長めの inactive 保持を付与。
_TB_FLAGS = --logdir decks --port 6006 --reload_interval 30 --reload_multifile true \
            --reload_multifile_inactive_secs 86400 --samples_per_plugin scalars=0 --bind_all

tb:                   ## TensorBoard起動（port6006, 30秒毎自動更新, フォアグラウンド）
	$(VENV)/bin/tensorboard $(_TB_FLAGS)

tb-bg:                ## TensorBoardをscreen背景起動（port6006, 30秒毎自動更新, 表示安定化）
	screen -dmS ptcg-tb bash -c "cd $(CURDIR) && .venv/bin/tensorboard $(_TB_FLAGS)" \
	&& echo "TensorBoard: http://localhost:6006  (セッション: ptcg-tb / 30秒毎に再走査)" \
	|| echo "TensorBoard は起動中: screen -r ptcg-tb"

eval:                 ## エージェント評価（統一窓口）。AGENT=policy(既定)|rulebase。DECK/GAMES/CHECKPOINT/OUT 指定可
	@case "$(or $(AGENT),policy)" in \
	  policy) set -x; $(PY) scripts/eval_policy.py --deck $(DECK) \
	      --checkpoint $(or $(CHECKPOINT),decks/$(DECK)/models/policy_latest.pt) \
	      $(if $(GAMES),--games $(GAMES),) $(if $(OUT),--out $(OUT),) ;; \
	  rulebase) set -x; $(PY) scripts/eval_rulebase.py --deck $(DECK) \
	      $(if $(GAMES),--games $(GAMES),) $(if $(OUT),--out $(OUT),) ;; \
	  *) echo "AGENT は policy か rulebase を指定してください（指定値: $(AGENT)）"; exit 1 ;; \
	esac

submit:               ## 提出zip生成。DECK/VER/NAME/MODEL で指定 (例: make submit DECK=ver01 VER=v1 NAME=ppo-selfplay)
	$(PY) scripts/build_submission.py \
	    --deck $(DECK) \
	    --version $(or $(VER),v1) \
	    --name $(or $(NAME),submission) \
	    $(if $(MODEL),--model $(MODEL),)

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
