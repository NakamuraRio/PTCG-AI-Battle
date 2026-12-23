# 開発タスクの入口。`make <target>` で実行。
PY ?= .venv/bin/python
VENV ?= .venv

# デッキ中心レイアウト: 成果物は decks/<DECK>/{runs/<RUN>,models,replays/<RUN>} にまとまる。
# 既定デッキは ver01。別デッキは `make selfplay DECK=ver02` のように上書き。
# RUN: TensorBoard の run 識別名。省略時はスクリプトが config から自動決定する。
#       同デッキで複数の手法/バージョンを比較したい場合に指定する。
#       例: make selfplay-bg DECK=Alakazam RUN=pfsp_v2
DECK      ?= Alakazam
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
        gen-soft-expert bc-soft bc-soft-bg eval-soft clone-fidelity eval-hybrid eval-turn-search eval-turn-search-bg rollout-labels rollout-labels-bg rollout-labels-gate rudder-phase0 rudder-collect rudder-collect-bg rudder-validate rudder-phase2 rudder-phase2-bg rudder-phase3 rudder-phase3-bg soft-ppo soft-ppo-bg train-exploiter train-exploiter-bg train-nashpg train-nashpg-bg train-nashpg-oracle train-nashpg-oracle-bg bcrl-bg bcrl-resume-bg \
        episodes-filter episodes-leaderboard episodes-download episodes-audit episodes-convert \
        human-bc human-bc-bg value-phi value-phi-bg eval-phi \
        arena eval eval-screen eval-full eval-compare eval-replay submit clean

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
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train.log 2>&1" \
	&& echo "バックグラウンド学習を開始: セッション=$(SESS)  run=$(or $(RUN),auto)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK) RUN=$(RUN))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train.log"
	@echo "  停止   : screen -S $(SESS) -X stuff ''"

selfplay-resume-bg:   ## resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数, RUN=run名（同じ曲線に続く）
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train.log 2>&1" \
	&& echo "バックグラウンド再開: セッション=$(SESS)  run=$(or $(RUN),auto)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK) RUN=$(RUN))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train.log"

attach:               ## 学習中のscreenセッションに再接続。DECK/RUN指定可
	screen -r $(SESS)

selfplay-pbrs:        ## PBRS付きPPO自己対戦（フォアグラウンド）。DECK/STEPS/RUNで上書き可
	$(PY) scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT)

selfplay-pbrs-bg:     ## PBRS付き screenバックグラウンド学習。DECK/STEPS/RUNで上書き可
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train_pbrs.log 2>&1" \
	&& echo "PBRS学習を開始: セッション=$(SESS_PBRS)  run=$(or $(RUN),pbrs)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train_pbrs.log"
	@echo "  停止   : screen -S $(SESS_PBRS) -X stuff ''"

selfplay-pbrs-resume-bg: ## PBRS付き resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay_pbrs.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train_pbrs.log 2>&1" \
	&& echo "PBRS再開: セッション=$(SESS_PBRS)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train_pbrs.log"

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

gen-soft-expert:      ## v3 Soft Rule-Score教師データ生成（旧教師データと分離）。RBDIR/OPPONENTS/POOL指定可
	$(PY) scripts/gen_soft_distill_data.py --deck $(DECK) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(EPSILON),--epsilon $(EPSILON),) \
	    $(if $(RBDIR),--rulebase-dir $(RBDIR),) \
	    $(if $(OPPONENTS),--opponents $(OPPONENTS),) $(if $(POOL),--pool $(POOL),)

bc-soft:              ## v3 Soft Distillation BC（Candidate/同値Count/History GRU）。CONFIG指定可
	$(PY) scripts/train_soft_distill.py --deck $(DECK) \
	    $(if $(CONFIG),--config $(CONFIG),) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),)

bc-soft-bg:           ## v3 Soft Distillation BCをscreen背景実行。CONFIG指定可
	screen -dmS ptcg-softbc-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_soft_distill.py --deck $(DECK) \
	        $(if $(CONFIG),--config $(CONFIG),) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	        > decks/$(DECK)/logs/train_soft_v3.log 2>&1" \
	&& echo "Soft Distillation v3開始: ptcg-softbc-$(DECK)$(_RUN_SUFFIX)" \
	|| { echo "同名セッションが起動中です"; exit 1; }

eval-soft:            ## v3 Soft Distillationモデルを評価。OPPONENTS=@legacy9 等で軸指定可
	$(PY) scripts/eval_soft_distill.py --deck $(DECK) \
	    --checkpoint $(or $(CHECKPOINT),decks/$(DECK)/models/bc_soft_distill_v3.pt) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(OUT),--out $(OUT),) \
	    $(if $(OPPONENTS),--opponents $(OPPONENTS),) $(if $(POOL),--pool $(POOL),)

clone-fidelity:       ## ルールベース複製NNの忠実度ゲート（offline/on-policy一致率）
	$(PY) scripts/measure_clone_fidelity.py --deck $(DECK) \
	    --ckpt $(or $(CHECKPOINT),decks/$(DECK)/models/bc_soft_distill_v3.pt) \
	    $(if $(RBDIR),--rulebase-dir $(RBDIR),) \
	    $(if $(OPPONENTS),--opponents $(OPPONENTS),) $(if $(POOL),--pool $(POOL),) \
	    $(if $(HOLDOUT),--holdout-games $(HOLDOUT),) \
	    $(if $(ONPOLICY),--onpolicy-games $(ONPOLICY),) $(if $(OUT),--out $(OUT),)

eval-hybrid:          ## Opening Rule + PPO + Critical/Endgame PIMC-MCTS評価
	$(PY) scripts/eval_hybrid_mcts.py \
	    --config configs/mcts_expert_v1.yaml \
	    $(if $(GAMES),--games $(GAMES),) $(if $(OPPONENTS),--opponents $(OPPONENTS),) \
	    $(if $(TIME_BUDGET),--time-budget $(TIME_BUDGET),) \
	    $(if $(DETS),--determinizations $(DETS),) $(if $(SIMS),--simulations $(SIMS),) \
	    $(if $(OUT),--out $(OUT),) $(if $(STATE),--state $(STATE),) \
	    $(if $(RESUME),--resume,) $(if $(OVERWRITE),--overwrite,)

eval-turn-search:     ## H6 序盤BC+終盤MCTS(葉=V_eot,PW枝刈り)を評価。GAMES/WORKERS/TIME_BUDGET/NDET/SIMS/VEOT/LEAF/EARLY_BC/PW_ALPHA/PW_C/CAND_CAP/POOL_CAP/ROOT_NOISE/OUT指定可
	$(PY) scripts/eval_turn_search.py --deck $(DECK) \
	    --policy $(or $(POLICY),decks/$(DECK)/models/human_bc_v1.pt) \
	    --veot $(or $(VEOT),decks/$(DECK)/models/veot_v1.pt) \
	    --early-bc-turns $(or $(EARLY_BC),8) \
	    $(if $(LEAF),--leaf $(LEAF),) $(if $(LEAF_EVAL),--leaf-eval $(LEAF_EVAL),) \
	    $(if $(ROLLOUT_MAX),--rollout-max-decisions $(ROLLOUT_MAX),) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(OPPONENTS),--opponents $(OPPONENTS),) \
	    $(if $(WORKERS),--workers $(WORKERS),) \
	    $(if $(TIME_BUDGET),--time-budget $(TIME_BUDGET),) \
	    $(if $(NDET),--n-det $(NDET),) $(if $(SIMS),--sims $(SIMS),) \
	    $(if $(PW_ALPHA),--pw-alpha $(PW_ALPHA),) $(if $(PW_C),--pw-c $(PW_C),) \
	    $(if $(CAND_CAP),--candidate-cap $(CAND_CAP),) $(if $(POOL_CAP),--pool-cap $(POOL_CAP),) \
	    $(if $(ROOT_NOISE),--root-dirichlet-frac $(ROOT_NOISE),) \
	    $(if $(DEVICE),--device $(DEVICE),) \
	    $(if $(PROGRESS),--progress-every $(PROGRESS),) \
	    $(if $(OUT),--out $(OUT),)

eval-turn-search-bg:  ## eval-turn-search をscreen背景実行。WORKERS/LEAF指定可。ログ=decks/$(DECK)/logs/eval_turn_search.log
	screen -dmS ptcg-eval-turn-$(DECK) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/eval_turn_search.py --deck $(DECK) \
	        --policy $(or $(POLICY),decks/$(DECK)/models/human_bc_v1.pt) \
	        --veot $(or $(VEOT),decks/$(DECK)/models/veot_v1.pt) \
	        --early-bc-turns $(or $(EARLY_BC),8) \
	        $(if $(LEAF),--leaf $(LEAF),) \
	        $(if $(ROLLOUT_MAX),--rollout-max-decisions $(ROLLOUT_MAX),) \
	        $(if $(GAMES),--games $(GAMES),) $(if $(OPPONENTS),--opponents $(OPPONENTS),) \
	        $(if $(WORKERS),--workers $(WORKERS),) \
	        $(if $(TIME_BUDGET),--time-budget $(TIME_BUDGET),) \
	        $(if $(NDET),--n-det $(NDET),) $(if $(SIMS),--sims $(SIMS),) \
	        $(if $(MAX_ACTIONS),--max-actions $(MAX_ACTIONS),) \
	        $(if $(DEVICE),--device $(DEVICE),) \
	        $(if $(PROGRESS),--progress-every $(PROGRESS),) \
	        $(if $(OUT),--out $(OUT),) \
	        > decks/$(DECK)/logs/eval_turn_search.log 2>&1"
	@echo "背景起動: screen -r ptcg-eval-turn-$(DECK) / ログ decks/$(DECK)/logs/eval_turn_search.log"

rollout-labels:       ## §8.8.13 ロールアウト・ラベル生成。GAMES/WORKERS/DEVICE/ROLLOUTS/PLANS/FORK_TURN/OUT_DIR/SEED指定可
	$(PY) scripts/gen_rollout_labels.py --deck $(DECK) \
	    --policy $(or $(POLICY),decks/$(DECK)/models/human_bc_v1.pt) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(WORKERS),--workers $(WORKERS),) \
	    $(if $(DEVICE),--device $(DEVICE),) \
	    $(if $(ROLLOUTS),--rollouts $(ROLLOUTS),) $(if $(PLANS),--plans $(PLANS),) \
	    $(if $(FORK_TURN),--fork-turn $(FORK_TURN),) \
	    $(if $(SEED),--seed $(SEED),) $(if $(SHARD_GAMES),--shard-games $(SHARD_GAMES),) \
	    $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(OVERWRITE),--overwrite,)

rollout-labels-bg:    ## rollout-labels をscreen背景実行。ログ=decks/$(DECK)/logs/gen_rollout_labels.log
	screen -dmS ptcg-labels-$(DECK) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/gen_rollout_labels.py --deck $(DECK) \
	        --policy $(or $(POLICY),decks/$(DECK)/models/human_bc_v1.pt) \
	        $(if $(GAMES),--games $(GAMES),) $(if $(WORKERS),--workers $(WORKERS),) \
	        $(if $(DEVICE),--device $(DEVICE),) \
	        $(if $(ROLLOUTS),--rollouts $(ROLLOUTS),) $(if $(PLANS),--plans $(PLANS),) \
	        $(if $(FORK_TURN),--fork-turn $(FORK_TURN),) \
	        $(if $(SEED),--seed $(SEED),) $(if $(SHARD_GAMES),--shard-games $(SHARD_GAMES),) \
	        $(if $(OUT_DIR),--out-dir $(OUT_DIR),) $(if $(OVERWRITE),--overwrite,) \
	        > decks/$(DECK)/logs/gen_rollout_labels.log 2>&1"
	@echo "背景起動: screen -r ptcg-labels-$(DECK) / ログ decks/$(DECK)/logs/gen_rollout_labels.log"

rollout-labels-gate:  ## Gate-D判定（探索ヘッドルーム実測）。DIR/OUT指定可
	$(PY) scripts/analyze_rollout_labels.py \
	    $(if $(DIR),--dir $(DIR),) $(if $(OUT),--out $(OUT),)

leaf-rank:            ## §8.8.13 ランキング葉の学習+Gate-M判定。LABELS_DIR/EPOCHS/DEVICE/OUT指定可
	$(PY) scripts/train_pairwise_value.py --deck $(DECK) \
	    $(if $(LABELS_DIR),--labels-dir $(LABELS_DIR),) \
	    $(if $(INIT),--init $(INIT),) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(DEVICE),--device $(DEVICE),) \
	    $(if $(SEED),--seed $(SEED),) $(if $(OUT),--out $(OUT),)

rudder-phase0:        ## 既存v3教師データでRUDDERオフライン成立確認。EPOCHS/MAX_GAMES指定可
	$(PY) scripts/rudder_phase0.py --deck $(DECK) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(MAX_GAMES),--max-games $(MAX_GAMES),)

rudder-collect:       ## Phase 1 trajectory収集。GAMES/SHARD_GAMES/RESUME/OVERWRITE指定可
	$(PY) scripts/collect_rudder_phase1.py --deck $(DECK) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(SHARD_GAMES),--shard-games $(SHARD_GAMES),) \
	    $(if $(RESUME),--resume,) $(if $(OVERWRITE),--overwrite,)

rudder-collect-bg:    ## Phase 1 trajectoryをscreen背景収集
	screen -dmS ptcg-rudder-$(DECK)-phase1 bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/collect_rudder_phase1.py --deck $(DECK) \
	        $(if $(GAMES),--games $(GAMES),) $(if $(SHARD_GAMES),--shard-games $(SHARD_GAMES),) \
	        $(if $(RESUME),--resume,) $(if $(OVERWRITE),--overwrite,) \
	        > decks/$(DECK)/logs/collect_rudder_phase1.log 2>&1" \
	&& echo "RUDDER Phase 1収集開始: ptcg-rudder-$(DECK)-phase1" \
	|| { echo "同名セッションが起動中です"; exit 1; }

rudder-validate:      ## Phase 1 shardのschema・行動・propensity整合性を全検証
	$(PY) scripts/validate_rudder_phase1.py data/rudder/$(DECK)/phase1_v1

rudder-phase2:        ## Phase 1 exact-actionデータでRUDDER寄与を再検証。MAX_GAMES/EPOCHS指定可
	$(PY) scripts/rudder_phase2.py --deck $(DECK) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(MAX_GAMES),--max-games $(MAX_GAMES),)

rudder-phase2-bg:     ## Phase 2をscreen背景実行（Phase 1完了後）。MAX_GAMES/EPOCHS指定可
	screen -dmS ptcg-rudder-$(DECK)-phase2 bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/rudder_phase2.py --deck $(DECK) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(MAX_GAMES),--max-games $(MAX_GAMES),) \
	        > decks/$(DECK)/logs/rudder_phase2.log 2>&1" \
	&& echo "RUDDER Phase 2開始: ptcg-rudder-$(DECK)-phase2" \
	|| { echo "同名セッションが起動中です"; exit 1; }

rudder-phase3:        ## Phase 2 gate通過後にoff-policy estimatorを検証
	$(PY) scripts/rudder_phase3.py --deck $(DECK) \
	    $(if $(MAX_GAMES),--max-games $(MAX_GAMES),)

rudder-phase3-bg:     ## Phase 3をscreen背景実行
	screen -dmS ptcg-rudder-$(DECK)-phase3 bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/rudder_phase3.py --deck $(DECK) \
	        > decks/$(DECK)/logs/rudder_phase3.log 2>&1" \
	&& echo "RUDDER Phase 3開始: ptcg-rudder-$(DECK)-phase3" \
	|| { echo "同名セッションが起動中です"; exit 1; }

episodes-filter:      ## Meta Kaggle CSV(要DL済)から本コンペのEpisodes/EpisodeAgentsを抽出
	$(PY) scripts/collect_episodes.py filter

episodes-leaderboard: ## 提出レーティング表を作成し上位を表示。TOP_N指定可
	$(PY) scripts/collect_episodes.py leaderboard $(if $(TOP_N),--top-n $(TOP_N),)

episodes-download:    ## 上位提出のエピソードJSONを取得(resume対応)。TOP_N/PER_SUB/SLEEP指定可
	$(PY) scripts/collect_episodes.py download \
	    $(if $(TOP_N),--top-n $(TOP_N),) $(if $(PER_SUB),--per-submission $(PER_SUB),) \
	    $(if $(SLEEP),--sleep $(SLEEP),)

episodes-audit:       ## 取得済みエピソードのチーム別試合数・勝率・決定数・デッキ分布を集計
	$(PY) scripts/collect_episodes.py audit

episodes-convert:     ## エピソード→v3互換サンプル変換。DECK_CARD/TEAMS/SUBS_FILE/WINNERS_ONLY/MAX_EP/OVERWRITE指定可
	$(PY) scripts/convert_episodes.py \
	    $(if $(DECK_CARD),--deck-card "$(DECK_CARD)",) $(if $(TEAMS),--teams "$(TEAMS)",) \
	    $(if $(SUBS_FILE),--submissions-file "$(SUBS_FILE)",) \
	    $(if $(WINNERS_ONLY),--winners-only,) $(if $(MAX_EP),--max-episodes $(MAX_EP),) \
	    $(if $(OVERWRITE),--overwrite,)

human-bc:             ## H2a: 人間リプレイ hard-label BC + MARWIL（フォアグラウンド）。EPOCHS/BATCH/BETA/OUT指定可
	$(PY) scripts/train_human_bc.py --deck $(DECK) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	    $(if $(BETA),--marwil-beta $(BETA),) $(if $(OUT),--out $(OUT),)

human-bc-bg:          ## H2a human-BCをscreen背景実行。EPOCHS/BATCH/BETA指定可
	screen -dmS ptcg-humanbc-$(DECK) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_human_bc.py --deck $(DECK) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	        $(if $(BETA),--marwil-beta $(BETA),) > decks/$(DECK)/logs/train_human_bc.log 2>&1" \
	&& echo "H2a human-BC開始: ptcg-humanbc-$(DECK)  ログ: decks/$(DECK)/logs/train_human_bc.log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

value-phi:            ## Φ v2学習（フォアグラウンド）。CONFIG/INIT/OUT/RUN/EPOCHS/BATCH指定可
	$(PY) scripts/train_human_bc.py --deck $(DECK) \
	    --config $(or $(CONFIG),configs/value_phi_v2_alakazam.yaml) \
	    $(if $(INIT),--init $(INIT),) $(if $(OUT),--out $(OUT),) $(_RUN_OPT) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),)

value-phi-bg:         ## Φ v2学習をscreen背景実行。RUN名がログ名にもなる
	screen -dmS ptcg-valuephi-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_human_bc.py --deck $(DECK) \
	        --config $(or $(CONFIG),configs/value_phi_v2_alakazam.yaml) \
	        $(if $(INIT),--init $(INIT),) $(if $(OUT),--out $(OUT),) $(_RUN_OPT) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	        > decks/$(DECK)/train_$(or $(RUN),value_phi).log 2>&1" \
	&& echo "Φ v2学習開始: ptcg-valuephi-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/train_$(or $(RUN),value_phi).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }
	@echo "  再接続 : screen -r ptcg-valuephi-$(DECK)$(_RUN_SUFFIX)"
	@echo "  ログ確認: tail -f decks/$(DECK)/train_$(or $(RUN),value_phi).log"

eval-phi:             ## Φ checkpoint評価。CHECKPOINT/DATA/OUT/GAMMA/DEVICE指定可
	$(PY) scripts/eval_phi.py \
	    --checkpoint $(CHECKPOINT) \
	    --expert-glob "$(or $(DATA),data/human_replay/pokemon-tcg-ai-battle/shard_*.pt)" \
	    --out $(or $(OUT),results/value_phi_metrics.json) \
	    $(if $(GAMMA),--gamma $(GAMMA),) $(if $(DEVICE),--device $(DEVICE),)

veot:                 ## H6 step1: End-of-Turn Value学習+校正+gate判定。CONFIG/INIT/OUT/RUN/EPOCHS/BATCH/FREEZE指定可
	$(PY) scripts/train_veot.py --deck $(DECK) \
	    --config $(or $(CONFIG),configs/veot_v1.yaml) \
	    $(if $(INIT),--init $(INIT),) $(if $(OUT),--out $(OUT),) \
	    $(if $(RUN),--run-name $(RUN),) \
	    $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	    $(if $(FREEZE),--freeze-encoder,)

veot-bg:              ## H6 step1 V_eot学習をscreen背景実行。RUN名がログ名にもなる
	screen -dmS ptcg-veot-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_veot.py --deck $(DECK) \
	        --config $(or $(CONFIG),configs/veot_v1.yaml) \
	        $(if $(INIT),--init $(INIT),) $(if $(OUT),--out $(OUT),) \
	        $(if $(RUN),--run-name $(RUN),) \
	        $(if $(EPOCHS),--epochs $(EPOCHS),) $(if $(BATCH),--batch-size $(BATCH),) \
	        $(if $(FREEZE),--freeze-encoder,) \
	        > decks/$(DECK)/train_$(or $(RUN),veot).log 2>&1" \
	&& echo "V_eot学習開始: ptcg-veot-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/train_$(or $(RUN),veot).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

soft-ppo:             ## v3 BC→PPO自己対戦（フォアグラウンド）。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可
	$(PY) scripts/train_soft_ppo.py --deck $(DECK) \
	    $(if $(CONFIG),--config $(CONFIG),) \
	    $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT)

soft-ppo-bg:          ## v3 BC→PPO自己対戦をscreen背景実行。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可（RESUME=1でINITから継続）
	screen -dmS ptcg-softppo-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_soft_ppo.py --deck $(DECK) \
	        $(if $(CONFIG),--config $(CONFIG),) \
	        $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT) > decks/$(DECK)/logs/train_soft_ppo$(_RUN_SUFFIX).log 2>&1" \
	&& echo "v3 PPO開始: ptcg-softppo-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/logs/train_soft_ppo$(_RUN_SUFFIX).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

train-exploiter:      ## H8-A: 凍結TARGETへのエクスプロイター訓練（フォアグラウンド）。TARGET必須。DECK/STEPS/CONFIG/BC_INIT/OUT/EVAL_GAMES/RUN指定可
	$(PY) scripts/train_exploiter.py --target-checkpoint $(TARGET) --deck $(DECK) \
	    $(if $(CONFIG),--config $(CONFIG),) \
	    $(if $(STEPS),--steps $(STEPS),) $(if $(BC_INIT),--bc-init $(BC_INIT),) \
	    $(if $(OUT),--out $(OUT),) $(if $(EVAL_GAMES),--eval-games $(EVAL_GAMES),) $(_RUN_OPT)

train-exploiter-bg:   ## H8-A エクスプロイター訓練をscreen背景実行。TARGET必須。DECK/STEPS/CONFIG/BC_INIT/OUT/EVAL_GAMES/RUN指定可
	screen -dmS ptcg-exploiter-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_exploiter.py --target-checkpoint $(TARGET) --deck $(DECK) \
	        $(if $(CONFIG),--config $(CONFIG),) \
	        $(if $(STEPS),--steps $(STEPS),) $(if $(BC_INIT),--bc-init $(BC_INIT),) \
	        $(if $(OUT),--out $(OUT),) $(if $(EVAL_GAMES),--eval-games $(EVAL_GAMES),) $(_RUN_OPT) > decks/$(DECK)/logs/train_exploiter$(_RUN_SUFFIX).log 2>&1" \
	&& echo "エクスプロイター訓練開始: ptcg-exploiter-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/logs/train_exploiter$(_RUN_SUFFIX).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

train-nashpg:         ## H8-B: NashPG/R-NaD均衡探索セルフプレイ（フォアグラウンド）。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可
	$(PY) scripts/train_nashpg.py --deck $(DECK) \
	    $(if $(CONFIG),--config $(CONFIG),) \
	    $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT)

train-nashpg-bg:      ## H8-B NashPG学習をscreen背景実行。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可（RESUME=1でINITから継続）
	screen -dmS ptcg-nashpg-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_nashpg.py --deck $(DECK) \
	        $(if $(CONFIG),--config $(CONFIG),) \
	        $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT) > decks/$(DECK)/logs/train_nashpg$(_RUN_SUFFIX).log 2>&1" \
	&& echo "NashPG学習開始: ptcg-nashpg-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/logs/train_nashpg$(_RUN_SUFFIX).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

train-nashpg-oracle:  ## H8-W2: NashPG＋オラクル中間報酬（フォアグラウンド）。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可
	$(PY) scripts/train_nashpg_oracle.py --deck $(DECK) \
	    $(if $(CONFIG),--config $(CONFIG),) \
	    $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT)

train-nashpg-oracle-bg: ## H8-W2 NashPG＋オラクル中間報酬をscreen背景実行。DECK/STEPS/INIT/RUN/RESUME/CONFIG指定可
	screen -dmS ptcg-nashorc-$(DECK)$(_RUN_SUFFIX) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_nashpg_oracle.py --deck $(DECK) \
	        $(if $(CONFIG),--config $(CONFIG),) \
	        $(if $(STEPS),--steps $(STEPS),) $(if $(INIT),--init $(INIT),) $(if $(RESUME),--resume,) $(_RUN_OPT) > decks/$(DECK)/logs/train_nashpg_oracle$(_RUN_SUFFIX).log 2>&1" \
	&& echo "NashPG+Oracle学習開始: ptcg-nashorc-$(DECK)$(_RUN_SUFFIX)  ログ: decks/$(DECK)/logs/train_nashpg_oracle$(_RUN_SUFFIX).log" \
	|| { echo "同名セッションが起動中です"; exit 1; }

bcrl-bg:              ## BC初期化+KLアンカーでRL移行（screen背景）。要 bc_init.pt。DECK/RUN/STEPS 指定可
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) \
	        --config configs/ppo_bc_rl.yaml \
	        --init decks/$(DECK)/models/bc_init.pt \
	        --bc-checkpoint decks/$(DECK)/models/bc_init.pt \
	        --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train.log 2>&1" \
	&& echo "BC→RL学習を開始: セッション=$(SESS)  run=$(or $(RUN),pfsp)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : make attach DECK=$(DECK) RUN=$(RUN)"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train.log"
	@echo "  停止   : screen -S $(SESS) -X stuff ''"

bcrl-resume-bg:       ## BC→RL を resume_latest.pt から追加学習（KLアンカー維持）。STEPS=追加分
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/train_selfplay.py --deck $(DECK) \
	        --config configs/ppo_bc_rl.yaml \
	        --bc-checkpoint decks/$(DECK)/models/bc_init.pt \
	        --resume decks/$(DECK)/models/resume_latest.pt \
	        --steps $(or $(STEPS),2000000) $(_RUN_OPT) > decks/$(DECK)/logs/train.log 2>&1" \
	&& echo "BC→RL再開: セッション=$(SESS)  (--steps=$(or $(STEPS),2000000) は追加分)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : make attach DECK=$(DECK) RUN=$(RUN)"
	@echo "  ログ確認: tail -f decks/$(DECK)/logs/train.log"

VLLM_PY := .venv-vllm/bin/vllm
VLLM_MODEL := Qwen/Qwen3.6-27B-FP8
# Qwen3.5系のハイブリッド線形注意カーネルはnvccでJITコンパイルされる。
# この機体に /usr/local/cuda は無いので、pip同梱のCUDA Toolkitを指す。
VLLM_CUDA_HOME := $(CURDIR)/.venv-vllm/lib/python3.13/site-packages/nvidia/cu13
VLLM_ENV := CUDA_HOME=$(VLLM_CUDA_HOME) PATH=$(VLLM_CUDA_HOME)/bin:$$PATH

llm-serve-a:          ## H7 vLLMレプリカA(GPU0:8000)を起動。docs/LLM_PoC要件.md §3.2
	CUDA_VISIBLE_DEVICES=0 $(VLLM_ENV) $(VLLM_PY) serve $(VLLM_MODEL) --port 8000 \
	    --tensor-parallel-size 1 --max-model-len $(or $(MAXLEN),16384) \
	    --gpu-memory-utilization $(or $(GPUUTIL),0.92) \
	    --structured-outputs-config.reasoning_parser qwen3 \
	    --limit-mm-per-prompt '{"image":0,"video":0}'

llm-serve-b:          ## H7 vLLMレプリカB(GPU1:8001)を起動
	CUDA_VISIBLE_DEVICES=1 $(VLLM_ENV) $(VLLM_PY) serve $(VLLM_MODEL) --port 8001 \
	    --tensor-parallel-size 1 --max-model-len $(or $(MAXLEN),16384) \
	    --gpu-memory-utilization $(or $(GPUUTIL),0.92) \
	    --structured-outputs-config.reasoning_parser qwen3 \
	    --limit-mm-per-prompt '{"image":0,"video":0}'

llm-serve-bg:         ## レプリカA/Bをscreenで両方起動。ログ=logs/vllm_{a,b}.log
	@mkdir -p logs
	screen -dmS ptcg-vllm-a bash -c "cd $(CURDIR) && CUDA_VISIBLE_DEVICES=0 $(VLLM_ENV) $(VLLM_PY) serve $(VLLM_MODEL) \
	    --port 8000 --tensor-parallel-size 1 --max-model-len $(or $(MAXLEN),16384) \
	    --gpu-memory-utilization $(or $(GPUUTIL),0.92) \
	    --structured-outputs-config.reasoning_parser qwen3 \
	    --limit-mm-per-prompt '{\"image\":0,\"video\":0}' > logs/vllm_a.log 2>&1"
	screen -dmS ptcg-vllm-b bash -c "cd $(CURDIR) && CUDA_VISIBLE_DEVICES=1 $(VLLM_ENV) $(VLLM_PY) serve $(VLLM_MODEL) \
	    --port 8001 --tensor-parallel-size 1 --max-model-len $(or $(MAXLEN),16384) \
	    --gpu-memory-utilization $(or $(GPUUTIL),0.92) \
	    --structured-outputs-config.reasoning_parser qwen3 \
	    --limit-mm-per-prompt '{\"image\":0,\"video\":0}' > logs/vllm_b.log 2>&1"
	@echo "起動待ち: tail -f logs/vllm_a.log  (Application startup complete で準備完了)"

llm-serve-stop:       ## vLLMレプリカを停止
	-pkill -f "vllm serve" && echo "停止しました" || echo "起動中のvLLMはありません"

eval-llm:             ## H7 Gate-LLM0: LLM単体を4相手と対戦評価。GAMES/OPPONENTS/WORKERS/THINK_TOKENS/LOG/OUT指定可
	$(PY) scripts/eval_llm.py --deck $(DECK) \
	    $(if $(GAMES),--games $(GAMES),) $(if $(OPPONENTS),--opponents $(OPPONENTS),) \
	    $(if $(WORKERS),--workers $(WORKERS),) \
	    $(if $(THINK_TOKENS),--think-tokens $(THINK_TOKENS),) \
	    $(if $(ENDPOINTS),--endpoints $(ENDPOINTS),) \
	    $(if $(NO_THINKING),--no-thinking,) $(if $(NO_BC),--no-bc,) \
	    $(if $(LOG),--log-jsonl $(LOG),) \
	    $(if $(OUT),--out $(OUT),)

eval-llm-bg:          ## eval-llm をscreen背景実行。ログ=decks/$(DECK)/logs/eval_llm.log
	screen -dmS ptcg-eval-llm-$(DECK) bash -c \
	    "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/python -u scripts/eval_llm.py --deck $(DECK) \
	        $(if $(GAMES),--games $(GAMES),) $(if $(OPPONENTS),--opponents $(OPPONENTS),) \
	        $(if $(WORKERS),--workers $(WORKERS),) \
	        $(if $(THINK_TOKENS),--think-tokens $(THINK_TOKENS),) \
	        $(if $(ENDPOINTS),--endpoints $(ENDPOINTS),) \
	        $(if $(NO_THINKING),--no-thinking,) $(if $(NO_BC),--no-bc,) \
	        $(if $(LOG),--log-jsonl $(LOG),) \
	        $(if $(OUT),--out $(OUT),) > decks/$(DECK)/logs/eval_llm.log 2>&1"
	@echo "ログ: tail -f decks/$(DECK)/logs/eval_llm.log"

arena:                ## ベースライン対戦 + rating
	$(PY) scripts/run_arena.py --a random --b random --games 50

# TensorBoard共通フラグ: 30秒ごとに再走査/多ファイル対応/全点表示/外部アクセス許可。
# 表示が消える対策に reload_multifile と長めの inactive 保持を付与。
_TB_FLAGS = --logdir decks --port 6006 --reload_interval 30 --reload_multifile true \
            --reload_multifile_inactive_secs 86400 --samples_per_plugin scalars=0 --bind_all

tb:                   ## TensorBoard起動（port6006, 30秒毎自動更新, フォアグラウンド）
	$(VENV)/bin/tensorboard $(_TB_FLAGS)

tb-bg:                ## TensorBoardをscreen背景起動（port6006, 30秒毎自動更新, 表示安定化）
	screen -dmS ptcg-tb bash -c "cd $(CURDIR) && mkdir -p decks/$(DECK)/logs && .venv/bin/tensorboard $(_TB_FLAGS)" \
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

# --- 公式評価プロトコル v1（docs/エージェント評価プロトコル.md）-----------------
# 勝率は非劣性ガードであり主判定ではない。必ず S1→S2→S3→S4 の順に踏むこと。
#   例) make eval-screen DECK=Hydrapple A=rb:decks/Hydrapple/rulebase B=nn:base.pth SLUG=boss_relax
_EVAL_DECK_CSV = decks/$(DECK)/deck.csv
_EVAL_ARMS = --arm-a $(A) --label-a new --arm-b $(B) --label-b base

eval-screen:          ## S1 スクリーニング（相手プール×50ペア）。A/B/SLUG必須。DECK/POOL/PAIRS指定可
	$(PY) scripts/paired_eval.py $(_EVAL_ARMS) --deck-csv $(_EVAL_DECK_CSV) \
	    --opponents $(or $(POOL),@legacy9) --pairs $(or $(PAIRS),50) \
	    --base-seed $(or $(BASE_SEED),20260809) --workers $(or $(WORKERS),12) \
	    --tag $(SLUG)_screen --out results/eval/$(SLUG)_screen.json

eval-full:            ## S2 本審査（正準バッテリー受験）。A/B/SLUG必須。BATTERY指定可
	$(PY) scripts/paired_eval.py $(_EVAL_ARMS) --deck-csv $(_EVAL_DECK_CSV) \
	    --battery $(or $(BATTERY),results/seed_battery_v1.json) \
	    --workers $(or $(WORKERS),12) --tag $(SLUG) --out results/eval/$(SLUG).json

eval-compare:         ## S3 多観点集計＋リプレイ指名。SLUG必須。PREREG指定推奨
	$(PY) scripts/eval_compare.py \
	    --a results/eval/$(SLUG).json --label-a new \
	    --b results/eval/$(SLUG).json --label-b base \
	    $(if $(PREREG),--prereg $(PREREG),) --out results/eval/$(SLUG)_cmp

eval-replay:          ## S4 指名試合の分岐比較。SLUG/OPP/SEED/SIDE必須
	$(PY) scripts/eval_replay.py \
	    --result results/eval/$(SLUG).json --label new \
	    --result-b results/eval/$(SLUG).json --label-b base \
	    --opponent $(OPP) --seed $(SEED) --side $(SIDE) --diff

submit:               ## 提出zip生成。DECK/VER/NAME/MODEL で指定 (例: make submit DECK=ver01 VER=v1 NAME=ppo-selfplay)
	$(PY) scripts/build_submission.py \
	    --deck $(DECK) \
	    --version $(or $(VER),v1) \
	    --name $(or $(NAME),submission) \
	    $(if $(MODEL),--model $(MODEL),)

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
