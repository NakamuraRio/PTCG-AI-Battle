# 開発タスクの入口。`make <target>` で実行。
PY ?= .venv/bin/python
VENV ?= .venv

# デッキ中心レイアウト: 成果物は decks/<DECK>/{runs,models,replays} にまとまる。
# 既定デッキは ver01。別デッキは `make selfplay DECK=ver02` のように上書き。
DECK      ?= ver01
SESS      ?= ptcg-$(DECK)
SESS_PBRS ?= ptcg-pbrs-$(DECK)

.PHONY: setup test selfplay selfplay-bg selfplay-resume-bg attach \
        selfplay-pbrs selfplay-pbrs-bg selfplay-pbrs-resume-bg \
        tb tb-bg replay show train il arena submit clean

setup:                ## venv作成 + 依存導入 + editable install
	# この環境の python3.13 は ensurepip 非搭載のため virtualenv を使う
	# (未導入なら: python3 -m pip install --user virtualenv)
	virtualenv -p python3.13 $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt
	$(VENV)/bin/pip install -e .

test:                 ## 全テスト（dummy_envでグリーン）
	$(PY) -m pytest

selfplay:             ## デッキ別PPO自己対戦（フォアグラウンド）。DECK/STEPSで上書き可
	$(PY) scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000)

selfplay-bg:          ## screenバックグラウンド学習（SSH切断耐性あり）。DECK/STEPSで上書き可
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python scripts/train_selfplay.py --deck $(DECK) --steps $(or $(STEPS),2000000) > decks/$(DECK)/train.log 2>&1" \
	&& echo "バックグラウンド学習を開始: セッション=$(SESS)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"
	@echo "  停止   : screen -S $(SESS) -X stuff ''"

selfplay-resume-bg:   ## resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数
	screen -dmS $(SESS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python scripts/train_selfplay.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) > decks/$(DECK)/train.log 2>&1" \
	&& echo "バックグラウンド再開: セッション=$(SESS)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS) は起動中。次を実行: screen -r $(SESS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS)  (または: make attach DECK=$(DECK))"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train.log"

attach:               ## 学習中のscreenセッションに再接続。DECK指定可
	screen -r $(SESS)

selfplay-pbrs:        ## PBRS付きPPO自己対戦（フォアグラウンド）。DECK/STEPSで上書き可
	$(PY) scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000)

selfplay-pbrs-bg:     ## PBRS付き screenバックグラウンド学習。DECK/STEPSで上書き可
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python scripts/train_selfplay_pbrs.py --deck $(DECK) --steps $(or $(STEPS),2000000) > decks/$(DECK)/train_pbrs.log 2>&1" \
	&& echo "PBRS学習を開始: セッション=$(SESS_PBRS)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train_pbrs.log"
	@echo "  停止   : screen -S $(SESS_PBRS) -X stuff ''"

selfplay-pbrs-resume-bg: ## PBRS付き resume_latest.pt からscreenバックグラウンド再開。STEPS=追加ステップ数
	screen -dmS $(SESS_PBRS) bash -c \
	    "cd $(CURDIR) && .venv/bin/python scripts/train_selfplay_pbrs.py --deck $(DECK) --resume decks/$(DECK)/models/resume_latest.pt --steps $(or $(STEPS),2000000) > decks/$(DECK)/train_pbrs.log 2>&1" \
	&& echo "PBRS再開: セッション=$(SESS_PBRS)  (--steps=$(or $(STEPS),2000000) は追加ステップ数)" \
	|| { echo "セッション $(SESS_PBRS) は起動中。次を実行: screen -r $(SESS_PBRS)"; exit 1; }
	@echo "  再接続 : screen -r $(SESS_PBRS)"
	@echo "  デタッチ: Ctrl-a -> d"
	@echo "  ログ確認: tail -f decks/$(DECK)/train_pbrs.log"

setup-opponents:      ## 公式サンプルエージェントを opponents/ から抽出（要: kaggle kernels pull 済み）
	$(PY) scripts/setup_opponents.py

replay:               ## 公式SDK(cabt)でHTMLリプレイ生成（DECK指定。OPP=self|random|mega_lucario|ionos|dragapult|mega_abomasnow）
	$(PY) scripts/cabt_replay.py --deck $(DECK) --opp $(or $(OPP),mega_lucario)

show:                 ## 直近リプレイをCLI要約（DECK指定、FILE=...で個別指定可）
	$(PY) scripts/show_replay.py $(or $(FILE),$(shell ls -t decks/$(DECK)/replays/*.json 2>/dev/null | head -1))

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

submit:               ## 提出zip生成。DECK/VER/NAME/MODEL で指定 (例: make submit DECK=ver01 VER=v1 NAME=ppo-selfplay)
	$(PY) scripts/build_submission.py \
	    --deck $(DECK) \
	    --version $(or $(VER),v1) \
	    --name $(or $(NAME),submission) \
	    $(if $(MODEL),--model $(MODEL),)

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
