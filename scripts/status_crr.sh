#!/usr/bin/env bash
# Dragapult 検証ラインの進捗を1画面にまとめる（監視レポート用）
cd "$(dirname "$0")/.."
echo "===== $(date '+%m/%d %H:%M') ====="

echo "--- ラベル生成 ---"
for d in mc_v2 mc_v3 mc_v4 diag_selfcont; do
  L=$(ls -t decks/Dragapult/logs/*label*${d#mc_}*.log decks/Dragapult/logs/mc_label*.log 2>/dev/null | head -1)
  M=data/rollout_labels/Dragapult/$d/manifest.json
  [ -f "$M" ] && .venv/bin/python -c "
import json;m=json.load(open('$M'));t=m.get('totals',{})
print(f\"  $d: blocks {m.get('blocks_done',0)}  fork {t.get('forks',0):,}  plans {t.get('samples',0):,}\")" 2>/dev/null
done
grep -h "block" decks/Dragapult/logs/mc_label_v3.log 2>/dev/null | tail -1 | sed 's/^/  v3最新: /'

echo "--- 学習 ---"
for f in train_crr_mc_v4 crr_iter2 crr_iter2b; do
  E=$(grep -oE "epoch=[0-9]+/[0-9]+" decks/Dragapult/logs/$f.log 2>/dev/null | tail -1)
  [ -n "$E" ] && printf "  %-16s %s\n" "$f" "$E"
done

echo "--- 評価 ---"
tail -2 decks/Dragapult/logs/v4_baseline_8100.log 2>/dev/null | sed 's/^/  /'

echo "--- 最近の結果ファイル ---"
ls -1t results/*.json 2>/dev/null | head -5 | sed 's/^/  /'

echo "--- 稼働 ---"
printf "  label=%s train=%s eval=%s dl=%s  load=%s\n" \
  "$(pgrep -f gen_rollout_labels | wc -l)" \
  "$(pgrep -f train_human_bc | wc -l)" \
  "$(pgrep -f "eval_rulebase|analyze_battle_logs|eval_pool" | wc -l)" \
  "$(pgrep -f collect_episodes | wc -l)" \
  "$(cut -d' ' -f1-3 /proc/loadavg)"
free -g | sed -n 2p | awk '{printf "  mem used=%sG avail=%sG\n",$3,$7}'
