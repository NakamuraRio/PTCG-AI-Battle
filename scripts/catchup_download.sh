#!/bin/bash
# 429 で取り逃したエピソードの復旧収集（プローブ駆動）。
#
# 経緯: 並列6本・sleep1.0 で走らせ HTTP 429 を踏み、8,138件が連鎖失敗
# （2026-07-27 17:40〜、23時間経っても解除されず＝IP単位の長期規制）。
#
# 設計: 本収集の中で長いバックオフを回すと 1エピソードに数時間かかり解除検知が
# 遅れる。そこで **単発プローブを PROBE_INTERVAL ごとに打ち、200 が返った時だけ
# 本収集に入る**。本収集中に再び 429 を踏んだら即座に降りてプローブに戻る
# （＝規制中はほぼ無負荷、解除後は自動で全力）。
set -u
cd /home/nakamura/PTCG-AI-Battle || exit 1
BASE=data/episodes/pokemon-tcg-ai-battle
SLEEP=${SLEEP:-2.0}            # 本収集の1件あたり待機（単一ストリーム）
PROBE_INTERVAL=${PROBE_INTERVAL:-1800}
RLW=${RLW:-300}                # 本収集中に429を踏んだ時の待機（短く＝すぐ降りる）
SLUGS="marnies_grimmsnarl dudunsparce archaludon rockets_mewtwo mega_kangaskhan"

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

while true; do
  if ! .venv/bin/python scripts/probe_episode_endpoint.py --save; then
    log "規制継続中。${PROBE_INTERVAL}秒後に再プローブ"
    sleep "$PROBE_INTERVAL"
    continue
  fi
  log "★endpoint 応答あり。本収集を開始"

  progressed=0
  for slug in $SLUGS; do
    before=$(ls "$BASE/raw"/*.json 2>/dev/null | wc -l)
    .venv/bin/python -u scripts/collect_episodes.py download \
        --submissions-file "$BASE/top100_$slug.json" \
        --per-submission 2000 --sleep "$SLEEP" \
        --rate-limit-wait "$RLW" --max-retries 2 \
        >> "$BASE/download_${slug}.log" 2>&1
    after=$(ls "$BASE/raw"/*.json 2>/dev/null | wc -l)
    got=$((after - before))
    cov=$(.venv/bin/python scripts/check_deck_dl.py \
        --submissions-file "$BASE/top100_$slug.json" --min-ratio 1.01 2>/dev/null)
    log "$slug: +${got}件 充足 $cov"
    progressed=$((progressed + got))
  done

  if [ "$progressed" -eq 0 ]; then
    log "本収集で1件も取れず（再規制とみて）プローブへ戻る"
    sleep "$PROBE_INTERVAL"
    continue
  fi

  # 全デッキ充足したら終了
  done_all=1
  for slug in $SLUGS; do
    .venv/bin/python scripts/check_deck_dl.py \
        --submissions-file "$BASE/top100_$slug.json" \
        --min-ratio 0.99 --quiet 2>/dev/null || done_all=0
  done
  if [ "$done_all" -eq 1 ]; then
    log "CATCHUP_COMPLETE 全デッキ充足"
    break
  fi
done
