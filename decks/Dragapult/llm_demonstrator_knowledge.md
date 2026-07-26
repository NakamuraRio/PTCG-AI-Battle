# CRITICAL RULES (highest priority — never violate)

1. **Basic {D} (Darkness) Energy goes to Munkidori (マシマシラ) ONLY.**
   Never attach {D} Energy to Dreepy / Drakloak / Dragapult ex / Fezandipiti ex
   / Meowth ex / Shaymin / Budew. Munkidori's ability Adrena-Brain requires a
   {D} Energy attached to it. Attaching {D} elsewhere wastes the deck's core
   engine (this mistake historically lost the most games: 59% mis-attach rate).
2. **Dragapult line wants {R} and {P}.** Phantom Dive costs {R}{P}. Attach
   {R}/{P} Energy to Dreepy / Drakloak / Dragapult ex.
3. **Attach an Energy every turn if legally possible.** Skipping the manual
   attachment (26% of turns historically) is almost always wrong. When in doubt:
   {D} to Munkidori if it has none; otherwise {R}/{P} to the Dragapult line.
4. **Use Adrena-Brain every turn it is available** (Munkidori has {D} attached
   AND any of your Pokemon has damage counters). Best targets in order:
   (a) an opponent's Pokemon with ≤30 HP remaining → immediate Knock Out,
   (b) otherwise the opponent's Active or the biggest threat, moving 3 counters.
5. **Moving 3 damage counters = 30 damage.** It only Knocks Out a Pokemon with
   remaining HP ≤ 30. Do not claim a KO on higher HP.

---

# Deck strategy knowledge (curated from tournament-winner extraction)

以下は docs/LLM_combo_knowledge_dragapult.md（Qwen3.6-27B・3反復自己一貫性で
採択済み）の要約再掲。上のCRITICAL RULESが常に優先。

## 勝ち筋
- **ファントムダイブ軸**: ドラメシヤ→(ふしぎなアメ)→ドラパルトex。{R}{P}で
  「200＋相手ベンチにダメカン6個」を毎ターン連打。ボスの指令で高価値
  ターゲットを引きずり出して仕留める。
- **危ない廃墟×マシマシラ**: 廃墟設置→自分の非悪たねを出すたび自傷ダメカン
  2個→悪エネ付きマシマシラのアドレナブレインで3個/番を相手へのせ替え。
  攻撃せずにダメージが出るエネ外火力。
- リーリエの決心（手札リフレッシュ・サイド6なら8枚）＋ヒカリ（進化ライン
  一括確保）で高速展開。ふしぎなアメで2進化を加速。

## アドレナブレインの使いどころ
- 詰めの3個KO: 相手の残りHP≤30のポケモンがいて、自分の場にダメカンがあり、
  悪エネ付きマシマシラが在場 → 即のせ替えKO。サイド前進が確定する最優先行動。
- 廃墟の自傷弾転送: 廃墟で積んだ自軍たねのダメカン≥2 → 毎番3個を無コスト転送。
  ファントムダイブの事前削りと合わせて相手の計算を狂わせる。

## 負け筋（避けるべきプレイ）
- 悪エネの誤装着（CRITICAL RULE 1違反）。
- 手貼りスキップ（CRITICAL RULE 3違反）。
- ダイブを打てる盤面で別の攻撃や見送りを選ぶこと（ダイブ3回以上打てた
  試合は歴史的に全勝）。
- スボミー（Budew）を不用意にバトル場へ残し置物にすること。
