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

.PHONY: setup test selfplay selfplay-bg selfplay-resume-bg attach \
        selfplay-pbrs selfplay-pbrs-bg selfplay-pbrs-resume-bg \
        tb tb-bg replay replay-all show train il arena eval-policy submit clean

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

replay:               ## 公式SDK(cabt)でHTMLリプレイ生成（DECK指定。OPP=self|random|mega_lucario|ionos|dragapult|mega_abomasnow）
	$(PY) scripts/cabt_replay.py --deck $(DECK) --opp $(or $(OPP),mega_lucario)

replay-all:           ## ルールベース4種＋ミラーのHTMLリプレイを一括生成。DECK指定
	@echo "=== リプレイ一括生成: $(DECK) ==="
	@for opp in mega_lucario ionos dragapult mega_abomasnow self; do \
	    echo "→ vs $$opp ..."; \
	    $(PY) scripts/cabt_replay.py --deck $(DECK) --opp $$opp || echo "[スキップ] $$opp"; \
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

il:                   ## 模倣学習(BC)でpolicy温め
	$(PY) scripts/train_ppo.py --config configs/il_pretrain.yaml --env dummy --il

arena:                ## ベースライン対戦 + rating
	$(PY) scripts/run_arena.py --a random --b random --games 50

tb:                   ## TensorBoardで全デッキの学習進捗を比較（port 6006、フォアグラウンド）
	$(VENV)/bin/tensorboard --logdir decks --port 6006

tb-bg:                ## TensorBoardをscreenバックグラウンドで起動（port 6006）
	screen -dmS ptcg-tb bash -c \
	    "cd $(CURDIR) && .venv/bin/tensorboard --logdir decks --port 6006" \
	&& echo "TensorBoard: http://localhost:6006  (セッション: ptcg-tb)" \
	|| echo "TensorBoard は起動中: screen -r ptcg-tb"

eval-policy:          ## チェックポイントをルールベース4種で評価。DECK/CHECKPOINT/GAMES で指定
	$(PY) scripts/eval_policy.py \
	    --deck $(DECK) \
	    --checkpoint $(or $(CHECKPOINT),decks/$(DECK)/models/policy_latest.pt) \
	    --games $(or $(GAMES),40)

submit:               ## 提出zip生成。DECK/VER/NAME/MODEL で指定 (例: make submit DECK=ver01 VER=v1 NAME=ppo-selfplay)
	$(PY) scripts/build_submission.py \
	    --deck $(DECK) \
	    --version $(or $(VER),v1) \
	    --name $(or $(NAME),submission) \
	    $(if $(MODEL),--model $(MODEL),)

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
