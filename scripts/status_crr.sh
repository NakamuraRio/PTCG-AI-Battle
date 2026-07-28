#!/usr/bin/env bash
# CRR-MC 反復2周目の進捗を1画面にまとめる（監視レポート用）
cd "$(dirname "$0")/.."
echo "===== $(date '+%m/%d %H:%M') ====="
echo "--- ラベル生成 (mc_v2) ---"
grep "block" decks/Dragapult/logs/crr_iter2.log 2>/dev/null | tail -1 || echo "  (未開始)"
echo "--- 条件A チェーン (run_crr_iter2.sh) ---"
grep -vE "^\[" decks/Dragapult/logs/crr_iter2.log 2>/dev/null | grep -E "epoch=|総合勝率|\[crr\] shard" | tail -2
tail -1 <(grep -E "^\[20" decks/Dragapult/logs/crr_iter2.log 2>/dev/null)
echo "--- 条件B/C チェーン (run_crr_iter2b.sh) ---"
tail -2 decks/Dragapult/logs/crr_iter2b.log 2>/dev/null
echo "--- 完成した結果 ---"
ls -1t results/battle_analysis_crr_mc_v3*.json 2>/dev/null | head -6 | sed 's/^/  /' || echo "  (まだ)"
echo "--- 稼働 ---"
printf "  label=%s  train=%s  eval=%s  load=%s\n" \
  "$(pgrep -f gen_rollout_labels | wc -l)" \
  "$(pgrep -f train_human_bc | wc -l)" \
  "$(pgrep -f analyze_battle_logs | wc -l)" \
  "$(cut -d' ' -f1-3 /proc/loadavg)"
free -g | sed -n 2p | awk '{printf "  mem used=%sG avail=%sG\n",$3,$7}'
