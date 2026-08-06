"""カミツオロチex×メガニウム ルールベース V31移植版 (hydrapple_v31 port v1)

本家 decks/Hydrapple/rulebase/rule_agent_hydrapple.py（9体プール48.62%・
要素B,C,G,I,J,K,L採用済み）を、HydrappleV31構築（本家と10枚差）のID体系へ移植。
差分カードの属性は全て cg.api エンジン実測で確定（2026-08-04）:
  - カジッチュ 346→149 (草HP40・スプレーフルーイド194=草1/20)
  - カミッチュ 347→93  (草HP80・Do the Wave 115=草1/ベンチ×20。エネ需要1は347と同じ)
  - チコリータ 708→917 (草HP70・Growl1322/SeedBomb1323)
  - プライムキャッチャー1088 → アンフェアスタンプ1080 (ACE SPEC・pre_ko限定:
    両者手札を山に戻し自5ドロー相手2ドロー)
  - ポケギア1122/ヒカリ1231 → 暗号マニアの解読1188 (山札2枚を選び山上へ)
  - (新規) ロケット団の監視塔1256 (両者の無色ポケ特性停止。自軍ニャースex1071が
    無色のため反シナジー → 相手スタジアム上書き時のみ使用の保守運用)
  - ハイパーボール3→2 / ポケパッド1→2（枚数のみ・ロジック不変）
戦略ロジック・スコア体系・要素スイッチは本家と同一。V31固有カードの追加分岐は
最小限に留め、以後の改良は本家と同じ8,100戦測定規約で1変数ずつ判定する。

デッキの骨格（エンジン実測 2026-07-30）:
  主砲   カミツオロチex(150) HP330: 特性じゅくせいチャージ(手札の基本草を任意の
         自ポケモンへ+30回復) / みつあめストーム(195, 無無)=30+自場の草エネ数×30
  倍化   メガニウム(710): 特性おいしげる=自場の基本草エネが草2個分（重複しない）
  加速   オーガポンみどりのめんex(96, tera): 特性みどりのまい(手札の基本草を自身へ
         +1ドロー) / まんようしぐれ(120, 草草草)=30+両バトル場のエネ数×30
  初動   セレビィ(655): ときをめぐる(945, 草)=山から草ポケモン+スタジアム計3枚
  基盤   活力の森(1261)=草ポケモンは出した番でも進化できる（同一ターン多段進化）

中核方針（プレイブック§1〜§7の初版実装）:
  1. 初動: セレビィ立て→ときをめぐる/むしとりセットで 活力の森+進化ラインを収集
  2. 2〜3ターン目: 活力の森下でチコリータ→ベイリーフ→メガニウム、
     カジッチュ→カミッチュ→カミツオロチex を同一ターン多段進化で成立させる
  3. エネ: 毎ターン手貼り＋みどりのまい全機＋じゅくせいチャージで基本草を場に積む。
     おいしげる成立後は基本草5枚で みつあめストーム330（メガex級ワンパン）
  4. 攻撃: みつあめストームを主軸に、KO可能ならボスの指令で呼ぶ。
     クルーエルアロー(キチキギスex)=ベンチ100狙撃の詰め筋
"""
import json
import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, Log, LogType, Observation, SelectContext, OptionType, Card, Pokemon, State, all_attack, all_card_data, to_observation_class

# ---------------------------------------------------------------------------
# deck.csv 3段探索（Kaggle本番は exec() で __file__ が無い。rulebase_v4 と同じ）
# ---------------------------------------------------------------------------
import pathlib as _pl


def _locate_deck_csv() -> _pl.Path:
    cands = []
    _here = globals().get("__file__")
    if _here:
        cands.append(_pl.Path(_here).resolve().parent / "deck.csv")
    cands.append(_pl.Path("deck.csv"))                            # cwd
    cands.append(_pl.Path("/kaggle_simulations/agent/deck.csv"))  # 本番展開先
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError("deck.csv が見つかりません: "
                            + ", ".join(str(c) for c in cands))


_deck_csv = _locate_deck_csv()
my_deck = [int(x) for x in _deck_csv.read_text().split() if x.strip()][:60]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}
attack_table = {a.attackId: a for a in all_attack()}  # 要素N: 相手打点の汎用推定用

# ===========================================================================
# v10 詰みパッケージ（plan_probes/v10_candidate・常時ON・環境変数スイッチなし）
#
# 系譜: 案1(2手詰みプランナー plan_probes/case1) の LOO で「勝率寄与は全て1手詰み
# の全アタッカー化＋防御テキスト判定由来・2手詰み層はゼロ」が実証された
# （案1 50.99% / 2手詰み層OFF 50.78%・差 -0.21pt z=-0.27）。そこで
# **2手詰み層を既定OFF**にした abl_no2step 構成を正本とし、要件書§10-2の
# A2（0ダメ検知の一般化＋ワザ効果シールド汎化）と A3（ボス抑止の限定）を積む。
#
# 本体 rulebase_port からの差分は本ブロックと agent() 内の [PLAN] 印の節のみ:
#   (1) ボスプラン打点の全アタッカー化（みつあめ195専用ゲートの解除）
#   (2) 2手詰み判定（今ターン準備 → 次ターン ボス+KO の決定論算術）※既定OFF
#   (3) 防御テキスト判定（無効化/軽減/コイン耐え/ワザ効果シールドは can_ko=False）
#   (4) プラン準拠スコア帯 plan_close（既存60000帯の上）
#   (5) プランログ（PTCG_PLAN_LOG=<path.jsonl>・既定OFF＝提出物に影響しない）
#   (A2-a) ワザ効果シールドの汎化: 244/1266の2件決め打ち → attack_table 全走査で
#          「相手の次の番ダメージ無効/軽減」無効21+軽減17件を自動抽出し防御判定へ入れる
#   (A2-c) 壁限定のエネ再配分: 主軸が構造的に0の番だけ、打点が通るルートへ貼る
#          （ユーザー承認の独立アーム。主砲がコスト未充足の番は回さない安全弁つき）
#   (A2-b) 0ダメ検知の攻撃選択への一般化: 防御適用後の実効打点でワザを採点し、
#          確定0ダメの番は非ex/非特性ルート（ソーラービーム/つきとばす/Do the Wave）
#          へ主軸を切り替える（本番v8の最大単発損失 -84.9pt=0ダメ15連打の一般解）
#   (A3)   ボス抑止の限定: 詰みプランがボスを壊す番だけ抑止し、それ以外は legacy
# 防御判定の参考実装: kaihara-ptcg-ai-battle lib/threat_model.py:apply_defense
# ===========================================================================
import atexit as _atexit
import re as _re

_RE_LESS = _re.compile(r"takes? (\d+) less damage")
_RE_THRESH = _re.compile(r"damage is (\d+) or more")
_TYPE_TOKEN = (("{G}", 1), ("{R}", 2), ("{W}", 3), ("{L}", 4), ("{P}", 5),
               ("{F}", 6), ("{D}", 7), ("{M}", 8), ("{N}", 9))
DODGE_ATTACKS = (244, 1266)   # Splashing Dodge（ホップのボクレー878/Flittle 185）

# ---- v10 部品スイッチ ----
# 採用部品（A2/A2c）は既定ON。LOO測定時のみ PTCG_V10_OFF="A2,A2C" で落とす。
# オプトイン部品（A3/A4）は**実測で採用しなかったもの**なので既定OFF。
# 再測定したいときだけ PTCG_V10_ON="A3" のように明示する（提出物の既定は常にOFF）。
_V10_OFF = {s.strip().upper() for s in
            (os.environ.get("PTCG_V10_OFF") or "").split(",") if s.strip()}
_V10_ON = {s.strip().upper() for s in
           (os.environ.get("PTCG_V10_ON") or "").split(",") if s.strip()}
# A3: ボス抑止の限定（hand_scoreをlegacyへ戻す）。8,100戦LOOで
#     「単独では -2.29pt(z=-2.91) / A2+A2cと併用しても +0.14pt(z=+0.21)＝寄与なし」。
#     とくに A2 無しでは legacy のボス呼び出し先評価が防御を見ないため
#     **偽リーサルを増幅**し、対dudunsparce 72.0%→60.8% まで落ちた。不採用。
# A4: 2手詰み層。案1のLOOでは寄与ゼロ（-0.21pt z=-0.27・厳格達成20.4%）だったが、
#     それは**コミット規律が無い**状態の測定（宣言3,515回に対し実行742回=21%＝
#     宣言だけしてボスを温存し、翌ターンの誘惑で捨てる「浮気problem」）。
#     F1 では R1（新情報時のみ再計画＋乗換マージン）を付けて復活させ、
#     機構ゲート「完遂率 21%→60%」で規律の効果を直接測る（ユーザー確定 2026-08-07）。
_V10_OPTIN = ("A3",)


def _v10(part: str) -> bool:
    """v10部品が有効か。採用部品は既定ON / オプトイン部品は既定OFF。"""
    p = part.upper()
    if p in _V10_OPTIN:
        return p in _V10_ON
    return p not in _V10_OFF


PLAN_TWO_STEP = _v10("A4")


# ---- [A2-a] ワザ効果シールドの汎化（attack_table 全走査・カードIDの決め打ちを廃止） ----
# 案1は Splashing Dodge の 244/1266 だけを見ていたが、「相手の次の番、自分への
# ダメージを無効/軽減する」ワザは全カードプールに 39件（無効22・軽減17）ある。
# 決め打ちのままだと Dunsparce65(atk75)・Archaludon840(atk1212)・
# メガユキノオーex723(atk1047 -30) 等が素通りし、**偽リーサル→0ダメ攻撃**
# （＋そのためにボスを切る）という基線割れ経路になる（要件書§10-2 A2）。
_RE_THRESH_MAX = _re.compile(r"damage is (\d+) or less")


def _scan_shield_attacks() -> dict:
    """attackId -> (kind, amount, coin_required, text)。

    kind="prevent": amount は「N以下のダメージのみ無効」の上限（0=無条件）
    kind="less"   : amount は軽減値
    coin_required : 「コインが表なら」条件。ATTACKログ直後のCOIN(head)で確定する
                    （静的テキストだけでは成否が分からないため。実証済み手順）
    """
    out = {}
    for aid, a in attack_table.items():
        text = (getattr(a, "text", "") or "").replace("’", "'")
        low = text.lower()
        if "your opponent's next turn" not in low:
            continue          # 「相手の次の番」に効く防御文だけが対象
        coin = "flip a coin" in low
        if "prevent all damage" in low and "damage counter" not in low:
            m = _RE_THRESH_MAX.search(text)
            out[aid] = ("prevent", int(m.group(1)) if m else 0, coin, text)
            continue
        m = _RE_LESS.search(text)
        if m:
            out[aid] = ("less", int(m.group(1)), coin, text)
    return out


SHIELD_ATTACKS = _scan_shield_attacks()

# プラン準拠スコア帯（plan_close）: 既存の最上位帯（ボス hand_score 60000 /
# 森 56000 / たね出し 51000）を壊さずに「プランに関わる決定だけ」を引き上げる
PLAN_BOSS_HAND = 62000     # 詰みプランのボスは他サポートより確実に先
PLAN_ATTACH = 34000        # プランのアタッカーへのコスト充足貼り（要素C 33000の上）
PLAN_RETREAT = 13000       # プランのアタッカーがベンチに居る番の交代（要素B 12000の上）
PLAN_ATTACK = 900          # プランのワザ（既存の最大 850 の上）
PLAN_TARGET_PICK = 200000  # クルーエルアロー等の対象選択（既存 100000+ の上）

_rule_cache: dict = {}


def _defense_rules(card_id: int) -> tuple:
    """カードの防御テキストを解析済みルール列にして返す（カードID単位でキャッシュ）。

    ルール種:
      ("prevent", threshold, text)  ダメージ無効（条件句はtextで判定・閾値付きはDrednaw）
      ("less", n, head_types, tail_types)  n軽減（head=防御側の型限定 / tail=攻撃側の型限定）
      ("noko", full_only)  「きぜつしない」（full_only=満HP限定 / Falseはコイン等=非確定）
    """
    rules = _rule_cache.get(card_id)
    if rules is not None:
        return rules
    out = []
    cd = card_table.get(card_id)
    for skill in (cd.skills if cd is not None else None) or []:
        text = (skill.text or "").replace("’", "'")
        if not text:
            continue
        head, _sep, tail = text.partition("opponent's")
        htypes = tuple(et for tok, et in _TYPE_TOKEN if tok in head)
        ttypes = tuple(et for tok, et in _TYPE_TOKEN if tok in tail)
        # 「ダメカンを置かせない」(バトルケージ1264等)はワザのダメージ無効ではない
        if "Prevent all damage" in text and "damage counter" not in text:
            m = _RE_THRESH.search(text)
            # 末尾は必ず text（呼び出し側が rule[-1] で対象限定句を読むため）
            out.append(("prevent", int(m.group(1)) if m else 0, text))
        m = _RE_LESS.search(text)
        if m:
            out.append(("less", int(m.group(1)), htypes, ttypes, text))
        if "would be Knocked Out" in text and "not Knocked Out" in text:
            out.append(("noko", "full HP" in text, text))
    rules = tuple(out)
    _rule_cache[card_id] = rules
    return rules


def _prevent_applies(text: str, threshold: int, damage: int, target_is_bench: bool,
                     attacker_cd, target_cd, src: str) -> bool:
    """無効化文が「この攻撃・この対象」に効くか（解釈できない限定句は適用=保守側）。"""
    if threshold and damage < threshold:
        return False                      # Drednaw158: 200以上のみ無効
    if "Benched Pok" in text and not target_is_bench:
        return False
    if "Rule Box" in text and target_cd is not None and (target_cd.ex or target_cd.megaEx):
        return False                      # シェイミ343/中和ゾーン1247: ルールボックス持ちは対象外
    if src != "self" and "this Pok" in text:
        return False                      # 他個体/スタジアムの「このポケモン」は自分のこと
    if attacker_cd is None:
        return True
    if "Basic Pok" in text and "{ex}" in text:
        return bool(attacker_cd.basic and attacker_cd.ex)   # ハピナスex83等
    if "{ex}" in text:
        return bool(attacker_cd.ex)                          # イワパレス345/ニンフィア330
    if "Basic Pok" in text:
        return bool(attacker_cd.basic)
    if "Tera Pok" in text:
        return bool(attacker_cd.tera)                        # ミロカロスex207（オーガポンexが該当）
    if "have an Ability" in text:
        return bool(attacker_cd.skills)                      # いしずえのめん117（主砲/オーガポン/メガニウムが該当）
    if "Special Energy" in text:
        return False                                         # V31構築に特殊エネは無い
    return True


def _less_applies(head_types: tuple, tail_types: tuple, attacker_cd, target_cd) -> bool:
    """軽減文の型限定。head=防御側（「{M}ポケモンは30軽減」）/ tail=攻撃側（「相手の{R}から」）。"""
    if head_types:
        if target_cd is None or int(target_cd.energyType) not in head_types:
            return False
    if tail_types:
        if attacker_cd is None or int(attacker_cd.energyType) not in tail_types:
            return False
    return True


# ---- プランログ（§3スキーマ・PTCG_PLAN_LOG が無ければ完全に無効） ----
_PLAN_LOG_PATH = os.environ.get("PTCG_PLAN_LOG")
# 試合IDの前置詞（プロセス×モジュールインスタンスで一意。agent()内では組み込みの
# id が for ループ変数に潰されているため、ここで先に確定させる）
_PLAN_INST = "%d-%04x" % (os.getpid(), id(attack_table) & 0xffff)
_plan_fp = None
_plan_game_id = ""
_plan_game_seq = 0
_plan_decision = 0
_plan_last_turn = -1


def _plan_log_write(rec: dict) -> None:
    global _plan_fp
    if not _PLAN_LOG_PATH:
        return
    try:
        if _plan_fp is None:
            # 並列ワーカ（プロセス）ごと・モジュールインスタンスごとに**排他生成**で
            # 別ファイルを取る（1本のJSONLへ複数が書くと行が混ざる）。集計前に cat で結合。
            base = _PLAN_LOG_PATH
            suf = ".jsonl"
            if base.endswith(".jsonl"):
                base = base[:-6]
            k = 0
            while True:
                p = "%s.%d-%d%s" % (base, os.getpid(), k, suf)
                try:
                    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    k += 1
            _plan_fp = os.fdopen(fd, "w", encoding="utf-8")
            _atexit.register(_plan_log_close)
        _plan_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _plan_log_close() -> None:
    global _plan_fp
    try:
        if _plan_fp is not None:
            _plan_fp.flush()
            _plan_fp.close()
    except Exception:
        pass
    _plan_fp = None


class KillPlan:
    """宣言中の取り切りプラン（1手詰み/2手詰み）。"""
    kind = None            # None / "one_step_kill" / "two_step_kill"
    target_serial = 0
    target_pos = -1        # 0=相手バトル場, i+1=相手ベンチi
    target_id = 0
    attacker_serial = 0
    attacker_id = 0
    attack_id = 0
    needs_boss = False
    needs_retreat = False
    need_cost = 0          # プランのアタッカーに足りないエネ個数
    damage = 0
    requires: list = []
    turn_no = 0

    def reset(self):
        self.kind = None
        self.target_serial = 0
        self.target_pos = -1
        self.target_id = 0
        self.attacker_serial = 0
        self.attacker_id = 0
        self.attack_id = 0
        self.needs_boss = False
        self.needs_retreat = False
        self.need_cost = 0
        self.damage = 0
        self.requires = []
        self.turn_no = 0

    def goal(self) -> str:
        return "serial:%d" % self.target_serial if self.target_serial else ""


plan_k = KillPlan()
plan_declared: dict = {}     # serial -> {"kind","turn","pos","id"}  達成率の追跡用

# ---- 60枚のカードID（V31構築・エンジン実測 2026-08-04） ----
Applin = 149               # カジッチュ ×2 (MC 草HP40。本家346と同HP・攻194)
Dipplin = 93               # カミッチュ ×2 (SV8a 草HP80。Do the Wave 115=草1/ベンチ×20)
Hydrapple_ex = 150         # カミツオロチex ×2 (じゅくせいチャージ/みつあめストーム195)
Chikorita = 917            # チコリータ ×2 (MC 草HP70)
Bayleef = 709              # ベイリーフ ×2 (つきとばす1027: 草無50・相手入替)
Meganium = 710             # メガニウム ×2 (おいしげる/ソーラービーム1028: 草草無無140)
Ogerpon_ex = 96            # オーガポンみどりのめんex ×4 (みどりのまい/まんようしぐれ120)
Celebi = 655               # セレビィ ×2 (ときをめぐる945/ソーラーカッター946)
Fezandipiti_ex = 140       # キチキギスex ×1 (さかてにとる/クルーエルアロー183)
Meowth_ex = 1071           # ニャースex ×1 (おくのてキャッチ/しっぽをまく1546。無色=監視塔停止対象)
Ultra_Ball = 1121          # ハイパーボール ×2
Bug_Catching_Set = 1094    # むしとりセット ×4 (山上7枚→草ポケモン+基本草 計2枚)
Terastal_Orb = 1127        # テラスタルオーブ ×1 (対象はオーガポンexのみ: 150はtera=False)
Poke_Pad = 1152            # ポケパッド ×2 (非ルールポケモンサーチ)
Night_Stretcher = 1097     # 夜のタンカ ×1
Unfair_Stamp = 1080        # アンフェアスタンプ ×1 (ACE SPEC: pre_ko限定・自5ドロー相手2)
Ciphermaniac = 1188        # 暗号マニアの解読 ×1 (サポート: 山札2枚を選び山上へ)
Lillie_Determination = 1227  # リーリエの決心 ×4 (手札を戻して6枚/サイド6なら8枚)
Judge = 1213               # ジャッジマン ×2
Boss_Orders = 1182         # ボスの指令 ×2
Lana_Aid = 1184            # スイレンのお世話 ×1 (トラッシュから非ルール+基本エネ計3枚)
Vitality_Forest = 1261     # 活力の森 ×3 (草ポケモンは出した番でも進化可)
Watchtower = 1256          # ロケット団の監視塔 ×1 (両者の無色ポケ特性停止)
Basic_Grass = 1            # 基本草エネルギー ×15

# ---- ワザID（エンジン実測） ----
ATK_SYRUP_STORM = 195      # みつあめストーム
ATK_MYRIAD_LEAF = 120      # まんようしぐれ
ATK_TRAVERSE_TIME = 945    # ときをめぐる
ATK_SOLAR_CUTTER = 946     # ソーラーカッター
ATK_DO_THE_WAVE = 115      # Do the Wave (カミッチュ93: 草1・ベンチ×20・非ex)
ATK_SEED_BOMB = 1323       # たねばくだん (チコリータ917: 草草30)
ATK_GROWL = 1322           # なきごえ (チコリータ917: 無1・打点0デバフ)
ATK_PUSH_DOWN = 1027       # つきとばす
ATK_SOLAR_BEAM = 1028      # ソーラービーム
ATK_CRUEL_ARROW = 183      # クルーエルアロー
ATK_TUCK_TAIL = 1546       # しっぽをまく

HYDRAPPLE_LINE = (Applin, Dipplin, Hydrapple_ex)
MEGANIUM_LINE = (Chikorita, Bayleef, Meganium)
GRASS_MONS = (Applin, Dipplin, Hydrapple_ex, Chikorita, Bayleef, Meganium,
              Ogerpon_ex, Celebi)  # energyType=GRASS（むしとりセット/ときをめぐる対象）

UNNECESSARY = -10000000

battle_stats: defaultdict = defaultdict(int)

_DEBUG_PATH = os.environ.get("PTCG_RULE_DEBUG")

# ---------------------------------------------------------------------------
# 新要素スイッチ（規約 HR7: 候補は既定OFFで1個ずつ8,100戦判定。v4と同じ機構）
#   PTCG_ABL_ENABLE="X"  … 候補Xを有効化（未実装キーは SystemExit）
#   PTCG_ABL_DISABLE="X" … 採用済みXを無効化（LOO測定用）
# 要素の定義（実装され次第追記）:
#   A: ex完封壁（イワパレス345等）対応。診断実測: 対bc_mega_kangaskhanで
#      イワパレスにまんようしぐれが hp290→290 のダメージ0のまま毎ターン空振り
#      して敗北。exアタッカーの攻撃が通らない相手には打点0として評価し、
#      非exルート（ソーラービーム/つきとばす）と呼び出し迂回を優先する。
#   B: 主砲昇格。診断実測: 場に草エネ26個（みつあめ810点圏）でもオーガポンが
#      バトル場に居座り、まんようしぐれ（打点半分以下）を連打していた。
#      ベンチの準備済みカミツオロチexのみつあめ期待打点が現アタッカーの
#      期待打点+60を超えるなら、active_ready でも交代して主砲を前に出す。
#   C: エネ分散。敗戦統計（対ionos/lucario 30戦）: 敗戦時の終局自エネ2〜4個
#      vs 勝利時12〜18個。積んだアタッカーごと毎ターン刈られてエネが枯れる。
#      みつあめストームは場全体参照なので、付け先を「コスト充足優先＋
#      過積載回避（積むほど減点）」に変え、1体併殺あたりのエネ損失を最小化する。
#   E: 進化元の温存出し。敗戦統計（対dragapult 30戦）: 敗戦の半数でメガニウムが
#      一度も成立しない（進化前HP40-70がベンチ狙撃で消える）。2ターン目以降の
#      ライン進化元は「その番に進化まで持っていける（森＋進化先あり）」か
#      「場の頭数が枯れている」ときだけベンチに出し、滞留時間を最小化する。
#   S: 後攻選択。現行は先攻固定（ドラパルト要素G+1.40ptに倣った初期値）。
#      このデッキは後攻T1に セレビィ「ときをめぐる」（森+パーツ3枚サーチ）が
#      撃てるため、後攻の価値が上回る可能性を測る。
#   F: キチキギス温存。ルーブリックR9実測: 早出し率67%（目標≤10%）。
#      PLAYゲートが card_score>0 のため pre_ko でない番の常時40点でも展開されていた。
#      pre_ko の番（さかてにとる即発動）以外はベンチに出さない。
#   G: ハイパーボール積極化。現行ゲート negative_hand_count>=2 は発火が稀で、
#      サーチ不足→ライン不成立（対dragapult敗戦の半数でメガニウム不成立）に寄与。
#      山に高価値ターゲット（不足ラインパーツ等 hand_score>=20000）が居れば使う。
#   H: 回復優先。ルーブリックR2実測58%: 手札の草エネが少ない番は みどりのまい
#      (47000)が先に弾を使い切り、じゅくせいチャージ(43000)が不発になる。
#      自分の場に被弾個体がいる番は じゅくせいチャージを48000に引き上げ、
#      「毎ターン30回復でワンパン合算ラインを外し続ける」（対ボム系の定石）を実装。
# --- ユーザーのリプレイ目視レビュー由来（2026-07-31）---
#   I: チコリータ1体制限。おいしげるは重複しないためメガニウムラインは場に1本
#      まで。2体目のチコリータはベンチ圧迫＋進化前狩りの的にしかならない。
#   J: 活力の森の温存。同一ターンに進化へ繋がらない番は置かない（相手ターンに
#      上書きされて1枚損するだけ）。相手スタジアム剥がし目的の設置も廃止。
#   K: セレビィのエネ優先。序盤(自分の番2まで)にセレビィがバトル場のときは
#      最優先で草エネを付け「ときをめぐる」で手札を潤す。それ以外の場面では
#      セレビィにエネを付けない（付け先の最後の選択肢へ降格）。
#   L: キチキギス/ニャースの温存とベンチ猶予。キチキギスexは味方きぜつの返し
#      にのみ出す（=要素Fの再測。単独では-1.12ptだったがI/J/Kと文脈が変わる）。
#      ベンチ最終枠(4体目以降)は3体目以降のオーガポン等の低価値展開で埋めず、
#      キチキギス/ニャースを出す猶予として温存する。
# ---------------------------------------------------------------------------
#   Q2: Qの草2枚拡張（2026-08-05夜間バッチ）。手札の草が2枚以下で、場の
#       カミツオロチexの不足エネ数(2-付きエネ)が手札の草枚数以上のとき
#       （＝全ての草を主砲に回さないと起動しない）、みどりのまいを32500へ降格。
#       Q(草1枚のみ)の条件を「不足数>=手持ち数」へ一般化する。
#   U: KO成立ターンのサーチ札温存（2026-08-05夜間バッチ・A5攻撃選択クラスタ）。
#      Coronelは「みつあめでKOできる番はハイボ/タンカ/パッドを使わず攻撃」
#      （彼=攻撃/我々=サーチ消費の不一致99件+END/ハイボ67件）。みつあめで
#      相手バトル場をKOできる番は任意サーチ札(ハイボ/パッド/タンカ/オーブ)を
#      温存し、手札とサーチ資源を将来ターンへ残す。
#   T: 犠打前出し（2026-08-05設計・A5不一致マイニング根拠）。前出し選択の
#      不一致143場面で上位者Coronelは1プライズの盾（カミッチュ/カジッチュ等）を
#      前に出し、我々はオーガポンexを出していた。準備済みアタッカーが居ない時は
#      「1プライズ・低エネ・盾進化可能（カミッチュ→前で耐えて次ターンHP330の
#      カミツオロチ）」を優先し、エネの載ったエンジン/主砲を晒さない。
#      ENERGY_STARVED（敗着62%）の真因候補への直接対策。
#   Q: 草1枚時の主砲優先（2026-08-05設計・A5不一致マイニング根拠）。上位者
#      Coronelとの最大の行動差=「彼は基本草を手貼り/我々はみどりのまい」421場面
#      （彼の勝ち試合内256）。手札の草が最後の1枚でカミツオロチexが起動未満
#      (エネ<2)のとき、みどりのまい(+1ドロー)を32500へ降格し、じゅくせいチャージ
#      (43000)や手貼り(33000)で主砲へ回す。ドロー1枚より貼り先の質を優先。
#   W: 監視塔の予防設置（2026-08-05設計・エンジン実測根拠）。相手盤面に
#      無色×特性持ち（メガガルーラex756 Run Errand=最弱対面10.8%の主砲ドロー/
#      ノココッチ66 Run Away Draw/Hop'sカビゴン304）がいる時、スタジアム空きなら
#      監視塔を置いて特性を全停止する。自軍の無色はニャースexのみで、
#      監視塔下ではベンチに出さないゲートを実装済み（反シナジー回避）。
#   R: ライン修復=暗号マニアのヒカリ化（2026-08-05設計）。本家のヒカリ1231
#      （欠けた進化ラインの一括補充・missing_line時46000）はV31に無く、
#      R4カミツオロチ成立が本家よりワンテンポ遅い（T4 vs T3・不成立20% vs 12.6%）。
#      暗号マニア1188を「ラインが欠けている時に山上へ進化パーツを積む」用途で
#      本家ヒカリと同じ条件・同じ優先度(46000)に引き上げて代替する。
#      山上2枚は次のドロー（みどりのまい/手番ドロー）で即回収される。
#   P: 終盤パッケージ（2026-08-05設計。M/N単独null後、本家IJKL方式の一括測定）:
#      P-1 攻撃的クロージングボス=残り2枚以下でリーリエより優先(46000)のロックボス
#      P-2 ジャッジ妨害=相手残り2枚以下＋相手手札4枚以上で21000
#      P-3 スタンプ緩和=相手残り2枚以下ならpre_ko時に手札品質条件なし
#   N: 脅威モデル=エネ節約（V31 Phase A実測 2026-08-05: 敗着の62%が
#      ENERGY_STARVED=終局時の場の草4個以下）。相手バトル場の「今の付きエネで
#      撃てる最大基礎打点」(oracle_phi.pyと同源の検証済み算術・弱点込み)を推定し、
#      次ターン落ちる自分のバトル場ポケモンへの銀行貼り（コスト充足後の
#      積み増し）を最下位に降格して、KOで失うエネを減らす。
#   M: 終盤ボス積極化（V31 Phase A実測 2026-08-05: 温存負け=負け試合の40%・
#      上位者Coronelは残りサイド2枚以下でボス使用率3.3倍/変換41%=非KO用途を許容）。
#      残りサイド2枚以下でKOプラン不成立でも「エネ0の相手をバトル場に縛って
#      時間を稼ぐロックボス」を解禁し、その際の呼び出し対象評価を
#      「高エネ高HP優先」から「エネ0・にげる重い・低脅威優先」に反転する。
_NEW_ELEMS: tuple = ("A", "B", "C", "E", "S", "F", "G", "H", "I", "J", "K", "L",
                     "M", "N", "P", "Q", "Q2", "R", "T", "U", "W")
# 採用確定（判定台帳: docs/Hydrappleルールベース要件.md §6）:
#   B: 主砲昇格       2026-07-30 単発+3.69pt p<1e-4 / 複製+2.07pt p=0.0074
#   C: エネ分散(B前提) 2026-07-31 単発+3.02pt p<1e-4 / 複製+2.92pt p<1e-4
#   G: ボール積極化    2026-07-31 単発+2.01pt p=0.003 / 複製+1.69pt p=0.013
#   I/J/K/L: ユーザーのリプレイ目視レビュー4点（2026-07-31）。
#     一括で 単発+1.78pt p=0.0089 / 複製+1.40pt p=0.04（対BCG基準）。
#     内訳: K(セレビィエネ優先)単独でも複製込み有意(+1.49/+1.43)。
#     I(チコリータ1体)±0.00・L(温存+ベンチ猶予)+0.07は勝率中立で方針再現向上。
#     J(森温存)は単独-1.10(n.s.)だがパッケージ内で吸収。
#   Q: 草1枚時の主砲優先 2026-08-05 6複製統合48,600戦 +0.76pt z=+2.27
#      （95%帯[+0.10,+1.42]・6run全正・A5 Coronel不一致マイニング由来）
_ADOPTED: tuple = ("B", "C", "G", "I", "J", "K", "L", "Q")

# exポケモンのワザダメージを受けない壁（v4の no_damage_dex と同源）
# 345=イワパレス(Crustle, 診断で0ダメ実測) / 158=Drednaw / 207=Milotic ex / 330=Sylveon
EX_IMMUNE_IDS = (345, 158, 207, 330)
EX_ATTACKERS = (150, 96, 140, 1071)  # うちのexアタッカー


def _new_resolve() -> set:
    dis = {t.strip().upper()
           for t in os.environ.get("PTCG_ABL_DISABLE", "").replace(";", ",").split(",")
           if t.strip()}
    on = {e for e in _ADOPTED if e not in dis and "ALL" not in dis}
    raw = os.environ.get("PTCG_ABL_ENABLE", "").strip()
    if raw:
        keep = {t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()}
        if "ALL" in keep:
            on |= set(_NEW_ELEMS)
        else:
            unknown = keep - set(_NEW_ELEMS)
            if unknown:
                raise SystemExit(
                    f"[ablation] PTCG_ABL_ENABLE に未実装の要素: {sorted(unknown)}"
                    f" / 実装済み: {list(_NEW_ELEMS)}")
            on |= {e for e in _NEW_ELEMS if e in keep}
    return on - dis


_NEW_ON = _new_resolve()
if _NEW_ON:
    sys.stderr.write("[ablation] 新要素ON: %s\n" % ",".join(sorted(_NEW_ON)))


def _o(key: str) -> bool:
    return key in _NEW_ON


# ---------------------------------------------------------------------------
# グローバル状態（state.turn == 0 で自己リセット）
# ---------------------------------------------------------------------------
class AttackPlan:
    attack: int = 0      # 攻撃/呼び出し対象（0=相手バトル場, 1..=ベンチ index+1）
    counter: list[int] = []
    # [A3] 詰みプランで上書きする前の legacy 値。「ボスを手札に持つ価値」
    # （＝捨て札/山戻しの候補になるか）は legacy のまま評価するために保持する
    legacy_attack: int = 0


can_switch = False
can_attack = False
can_main_attack = False       # みつあめストームが撃てる
use_support = 0
bench_attacker = False        # ベンチに攻撃準備済みのカミツオロチex/オーガポンex
pre_turn_log: list[Log] = []
current_turn_log: list[Log] = []

prize: list[int] = []
card_counts: defaultdict = defaultdict(int)
serial_set: set[int] = set()
plan_a = AttackPlan()


def prize_count(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """KO時に取れるサイド枚数（修飾カード込み）。"""
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == 12:  # Legacy Energy
                count -= 1
        for card in pokemon.tools:
            if card.id == 1172 and "Lillie" in data.name:  # Lillie's Pearl
                count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon, is_attack_damage: bool) -> int:
    """相手ポケモンを狙う価値のヒューリスティック評価。"""
    data = card_table[pokemon.id]
    score = prize_count(pokemon, is_attack_damage) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
    id = pokemon.id
    # システム系（倒してもテンポが出ない相手）は減点
    # Noctowl, Fan Rotom, Archaludon ex, Meowth ex
    if id == 173 or id == 174 or id == 190 or id == 1071:
        score -= 200
    score += pokemon.hp
    return score


def dmg_counters(pokemon: Pokemon) -> int:
    return max(0, (pokemon.maxHp - pokemon.hp) // 10)


def add_card_count(card, my_index: int):
    if card == None:
        return
    if isinstance(card, Pokemon) or card.playerIndex == my_index:
        if card.serial not in serial_set:
            card_counts[card.id] -= 1
            serial_set.add(card.serial)
    if isinstance(card, Pokemon):
        for c in card.energyCards:
            add_card_count(c, my_index)
        for c in card.tools:
            add_card_count(c, my_index)
        for c in card.preEvolution:
            add_card_count(c, my_index)


def set_card_counts(obs: Observation, my_index: int):
    card_counts.clear()
    serial_set.clear()
    for id in my_deck:
        card_counts[id] += 1

    state = obs.current
    my_state = state.players[my_index]
    for card in my_state.hand:
        add_card_count(card, my_index)
    for card in my_state.discard:
        add_card_count(card, my_index)
    for card in my_state.bench:
        add_card_count(card, my_index)
    for card in my_state.active:
        add_card_count(card, my_index)
    for card in state.stadium:
        add_card_count(card, my_index)
    if state.looking != None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def _debug_dump(obs: Observation, scores: list, output: list[int]) -> None:
    if not _DEBUG_PATH:
        return
    try:
        select = obs.select
        effect_id = 0 if select.effect is None else select.effect.id
        interesting = effect_id in (Hydrapple_ex, Ogerpon_ex, Meowth_ex,
                                    Bug_Catching_Set, Lana_Aid, Ciphermaniac,
                                    Unfair_Stamp)
        ctx = int(select.context)
        if ctx in (int(SelectContext.EFFECT_TARGET), int(SelectContext.DAMAGE),
                   int(SelectContext.ATTACH_FROM), int(SelectContext.ATTACH_TO)):
            interesting = True
        if not interesting:
            return
        opts = []
        for o in select.option:
            d = {"t": int(o.type)}
            for k in ("area", "index", "playerIndex", "number", "attackId"):
                v = getattr(o, k, None)
                if v is not None:
                    d[k] = int(v)
            if o.type == OptionType.CARD:
                c = get_card(obs, o.area, o.index, o.playerIndex)
                if c is not None:
                    d["cardId"] = int(c.id)
                    if isinstance(c, Pokemon):
                        d["hp"] = int(c.hp)
            opts.append(d)
        rec = {"turn": int(obs.current.turn), "ctx": ctx, "effect": effect_id,
               "min": int(select.minCount), "max": int(select.maxCount),
               "opts": opts, "scores": [int(s) for s in scores], "chosen": list(output)}
        with open(_DEBUG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass



# ===========================================================================
# 案4: 自ターン内の行動列プランニング（決定論列挙）
#   要件: docs/プランナー分離検証要件.md §1-案4。実装は case4 のみ・常時ON。
#
# 【境界（厳守・ユーザー承認済みの範囲）】
#   相手ターンのロールアウト・相手応手の模擬は**一切行わない**。自ターン内で
#   決定論的に結果が分かる行動だけを内部モデルで前進させ、ターン終了時盤面を
#   既存算術で評価して最良の行動列を選ぶ。未知情報（ドロー/サーチ結果）を伴う
#   行動はプランナーの管轄外。コイン依存の行動は当デッキに無い（悲観値の出番なし）。
#
# 【役割分担】
#   グリーディ層（既存スコア表・不可侵）= **どのカードを使うか**
#       展開/サーチ/サポート/スタジアム。採用済み要素 B,C,G,I,J,K,L,Q の
#       ゲートはすべてここに宿るので、プランナーはこの領域に手を出さない。
#   プランナー層（本ブロック）= **エネ/特性/進化/交代/攻撃をどの順にどこへ**
#       敗着62%の ENERGY_STARVED と、要素Q（草1枚の配分）が属する順序問題。
#       Qは「草が最後の1枚なら主砲へ」という1点のパッチだが、本層は
#       「ターン終了時の盤面と打点」を直接最大化することで一般解を狙う。
#
# 【探索】深さ0の合法手は**エンジンの選択肢そのもの**を使う（森/appearThisTurn等の
#   細則を取りこぼさない）。深さ1以降は内部モデルで生成する近似。
#   同型状態は署名でマージし、ビーム幅8・深さ8・ノード700・45msで打ち切る。
# ===========================================================================
import time as _time

_PLAN_BEAM = 8
_PLAN_MAX_DEPTH = 8
_PLAN_NODE_BUDGET = 700
_PLAN_TIME_BUDGET = 0.045      # §1の上限50msに安全マージン
# 既存スコア表を**事前分布**として探索へ持ち込む係数。
# グリーディの最大スコア70000×1e-4 = 7.0 で、草1エントリ(90)より必ず小さい。
# 効果: 終端評価が同点（＝列挙が優劣を証明できない）ときは既存の順序を再現し、
# 「本当に終端が良くなる」ときだけ上書きする。
# 【スモークで実測した失敗】この項が無かった版は貼り先の74%・にげるの68%を
# **恣意的なタイブレークで**上書きし、検証済み要素C（+3.02pt）の順序を壊していた。
_PLAN_PRIOR = 1e-4
# 要素Cの形（コスト充足優先＋過積載回避＋低HPたねへの積み増し回避）を
# 終端評価にも写す。深さ1以降の貼り先は事前分布が効かないため必要。
_PLAN_NEED = {Hydrapple_ex: 2, Ogerpon_ex: 3, Meganium: 4, Dipplin: 1}

# [F1/R2-1] 列挙器が「何を取るか」まで決めるサーチ札（ボスは別枠＝完全決定論）。
# 正準トークン表 scripts/ptcg_plan_tokens.py の PLANNED_SEARCH と同じ集合
_F1_SEARCH_CARDS = frozenset({Ultra_Ball, Poke_Pad, Night_Stretcher,
                              Bug_Catching_Set})

_F1_NONRULE = frozenset({Applin, Dipplin, Chikorita, Bayleef, Meganium, Celebi})


def _f1_search_targets(cid: int, deck_c, discard_c, field_ids, hand_n: int) -> tuple:
    """[R2-1] そのサーチ札で**何を取るか**をプラン時点で内定する。

    山札の中身は既存の差分推定（deck_counts）で我々が把握済み＝取得先は決定論。
    ただし むしとりセット は「山上7枚」なので中身が未知 → 内定はせず、
    実行後の state.looking（層2-c）で再計画に回す（嘘をつかない設計）。
    優先順は「今すぐ進化できる札 > 主砲/おいしげるライン > 基本草」。
    """
    if cid == Bug_Catching_Set:
        return (None,)                       # 中身未知＝取得先は内定しない
    src = discard_c if cid == Night_Stretcher else deck_c
    out = []
    for evo, pre in ((Hydrapple_ex, Dipplin), (Meganium, Bayleef),
                     (Dipplin, Applin), (Bayleef, Chikorita)):
        if src.get(evo, 0) > 0 and pre in field_ids:
            if cid == Poke_Pad and evo not in _F1_NONRULE:
                continue                     # ポケパッドは非ルールのみ
            out.append(evo)
    if cid in (Ultra_Ball, Night_Stretcher) and src.get(Basic_Grass, 0) > 0:
        out.append(Basic_Grass)              # 夜のタンカ/ハイボは基本エネも取れる
    if cid == Ultra_Ball and hand_n < 3:
        return ()                            # 手札コスト2枚が払えない
    return tuple(out[:2])                    # 枝を増やしすぎない（上位2つ）


_EVO_FROM = {Dipplin: Applin, Hydrapple_ex: Dipplin,
             Bayleef: Chikorita, Meganium: Bayleef}
_EVO_CARDS = frozenset(_EVO_FROM)

# 打点を持たないワザの「既存グリーディが認めている価値」を移植した効用
# （ときをめぐる750 vs ソーラーカッター360 等の序列を終端評価に持ち込むため）
# 打点を持たないワザの「既存グリーディが認めている価値」を移植した効用。
# 序盤/中盤以降で符号が変わる序列（ときをめぐる 750→300 vs ソーラーカッター 360）を
# 打点3倍スケール（30ダメ=90）に写す。
_PLAN_ATK_UTIL = {ATK_TRAVERSE_TIME: (1500, 45), ATK_PUSH_DOWN: (200, 200)}

# 場のポケモン1体の盤面価値（進化段階の価値をここで表現する）。
# 【スモークで実測した失敗】この項が無かった初版は「進化しても終端評価が
# 1点も増えない」ため、同値のときに短い列（=即END）が勝ち、**プランナーが
# 進化を丸ごと飛ばして**いた（3対面36戦で13.9%＝ベースライン46%圏から崩壊）。
# グリーディのEVOLVE=70000（全行動中の最上位）と同じ「進化は最優先」を、
# 打点3倍スケール（草1エントリ=90）に写した値。
_PLAN_MON_VALUE = {
    Hydrapple_ex: 900, Meganium: 900, Ogerpon_ex: 400,
    Dipplin: 300, Bayleef: 300, Applin: 100, Chikorita: 100,
    Celebi: 100, Fezandipiti_ex: 200, Meowth_ex: 150,
}

# プラン状態（試合内で持ち回る。turnが変わる/プランが壊れると作り直す）
_plan = {"turn": -1, "seq": None, "i": 0, "label": "", "pred": None,
         "goal": "", "decision": 0, "replans": 0}

# ---- プランログ（要件書§3・§5.1・既定OFF: PTCG_PLAN_LOG 未設定なら完全に無効） ----
_PLAN_LOG_PATH = os.environ.get("PTCG_PLAN_LOG")
_plan_fh = None
_plan_game = ""


def _plan_log(rec: dict) -> None:
    global _plan_fh
    if not _PLAN_LOG_PATH:
        return
    try:
        if _plan_fh is None:
            _plan_fh = open(_PLAN_LOG_PATH, "a", encoding="utf-8", buffering=1)
        rec.setdefault("game", _plan_game)
        _plan_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass   # ログ失敗で対戦を落とさない


def _pl_prizes(card_id: int) -> int:
    d = card_table[card_id]
    return 3 if d.megaEx else 2 if d.ex else 1


def _pl_mult(mons) -> int:
    """おいしげる: 場にメガニウムが居れば基本草1枚が2エントリ分になる。"""
    return 2 if any(m["id"] == Meganium for m in mons) else 1


def _pl_prov(m, mult: int) -> int:
    return m["g"] * mult + m["o"]


def _pl_find(mons, serial):
    for m in mons:
        if m["s"] == serial:
            return m
    return None


def _pl_cost_ok(cost, m, mult: int) -> bool:
    need_g = sum(1 for c in cost if c == 1)
    return (m["g"] * mult >= need_g) and (_pl_prov(m, mult) >= len(cost))


def _pl_attack_result(st, aid: int, ctx) -> tuple:
    """(相手への実ダメージ, KOするか, 取れるサイド数)。相手の応手は一切見ない。"""
    mons = st["m"]
    mult = _pl_mult(mons)
    act = None
    for m in mons:
        if m["act"]:
            act = m
            break
    if act is None:
        return (0, False, 0)
    if aid == ATK_CRUEL_ARROW:
        # ベンチ狙撃100: バトル場ではなく最良の狙撃先で評価する
        best = (0, False, 0)
        for t in ctx["opp"]:
            d = 100 * (2 if t["weak"] == 1 else 1)
            ko = d >= t["hp"]
            r = (d, ko, t["pz"] if ko else 0)
            if (r[1], r[2], r[0]) > (best[1], best[2], best[0]):
                best = r
        return best
    if not ctx["opp"]:
        return (0, False, 0)
    # [F1/R2] ボスを列に載せた場合、この番の「相手バトル場」は引きずり出した個体
    t = ctx["opp"][min(st.get("oppsw", 0), len(ctx["opp"]) - 1)]
    if aid == ATK_SYRUP_STORM:
        base = 30 + 30 * sum(m["g"] for m in mons) * mult
    elif aid == ATK_MYRIAD_LEAF:
        base = 30 + 30 * (_pl_prov(act, mult) + t["en"])
    elif aid == ATK_DO_THE_WAVE:
        base = 20 * sum(1 for m in mons if not m["act"])
    else:
        a = attack_table.get(aid)
        base = int(getattr(a, "damage", 0) or 0)
    if base <= 0:
        return (0, False, 0)
    if t["weak"] == 1:
        base *= 2
    ko = base >= t["hp"]
    return (base, ko, t["pz"] if ko else 0)


def _pl_eval(st, ctx) -> float:
    """ターン終了時盤面の評価（既存算術の合成）。

    打点3倍スケールに揃えている: 場の草1エントリ = 次ターンのみつあめ+30点 = 90。
    """
    mons = st["m"]
    mult = _pl_mult(mons)
    v = 90.0 * sum(m["g"] for m in mons) * mult + 30.0 * len(st["hg"])
    for m in mons:
        v += 120.0 + _PLAN_MON_VALUE.get(m["id"], 100)   # 頭数＋進化段階の価値
        pv = _pl_prov(m, mult)
        nd = _PLAN_NEED.get(m["id"])
        if nd is None:
            v -= 25.0 * pv                          # コスト不要な個体への積み増しは損
        else:
            v += 60.0 * min(pv, nd) - 25.0 * max(0, pv - nd)   # 充足優先＋過積載回避
        if m["id"] in (Applin, Chikorita):
            v -= 45.0 * m["g"] * mult               # 低HPたねは狙撃で消える
        if m["id"] == Hydrapple_ex and pv >= 2:
            v += 600.0 if m["act"] else 400.0       # 主砲が撃てる状態
        elif m["id"] == Ogerpon_ex and m["g"] * mult >= 3:
            v += 250.0
        if m["id"] == Meganium:
            v += 500.0                              # おいしげる
    v += 1.5 * st["heal"] + 150.0 * st["draw"]
    a = st["atk"]
    if a is None:
        v -= 300.0                                  # 攻撃しない番のテンポ損
    else:
        v += 3.0 * a[1] + _PLAN_ATK_UTIL.get(a[0], (0, 0))[0 if ctx["early"] else 1]
        if a[2]:
            v += 3000.0 + 2000.0 * a[3]
            if a[3] >= ctx["my_prize_left"]:
                v += 30000.0                        # 取り切り（勝ち）
    # next_turn_doomed 減点（要素Nと同じ公開情報算術。相手の応手模擬ではない）
    if ctx["opp_dmg"] > 0:
        for m in mons:
            if not m["act"]:
                continue
            d = ctx["opp_dmg"]
            w = card_table[m["id"]].weakness
            if w and ctx["opp_type"] and w == ctx["opp_type"]:
                d *= 2
            if d >= m["hp"]:
                # 減点は「失うエネの価値＋サイド」程度に留める。大きくすると
                # 逃げ回る挙動になり、棄却済みの要素T（犠打前出し -0.85pt）と
                # 要素N（銀行貼り抑制 -0.57pt）を再現してしまう
                v -= 200.0 * _pl_prizes(m["id"]) + 90.0 * m["g"] * mult
            break
    return v + st["pri"] - st.get("cost", 0.0)


def _pl_gen(st, ctx) -> list:
    """深さ1以降の行動生成（内部モデルによる近似）。"""
    if st["atk"] is not None or st["end"]:
        return []
    mons = st["m"]
    mult = _pl_mult(mons)
    acts = [("END", None, None, None)]
    forest = (st["sta"] == Vitality_Forest)

    seen = set()
    def _fresh(m):   # 同一スペックの対象は1つに畳む（枝の重複を潰す）
        k = (m["id"], m["g"], m["o"], m["hp"], m["act"])
        if k in seen:
            return False
        seen.add(k)
        return True

    # 手貼り
    if st["hg"] and not st["att"]:
        seen.clear()
        gs = st["hg"][0]
        for m in mons:
            if _fresh(m):
                acts.append(("ATT", gs, m["s"], None))
    # 特性
    for m in mons:
        if m["ab"] or not st["hg"]:
            continue
        if m["id"] == Ogerpon_ex and not ctx["deck_low"]:
            acts.append(("TEAL", m["s"], m["s"], None))
        elif m["id"] == Hydrapple_ex:
            seen.clear()
            for t in mons:
                if _fresh(t):
                    acts.append(("RIPEN", m["s"], t["s"], None))
    # 進化
    for ser, cid in st["hev"]:
        pre = _EVO_FROM[cid]
        for m in mons:
            if m["id"] != pre:
                continue
            if m["ap"] and not (forest and card_table[m["id"]].energyType == 1):
                continue
            acts.append(("EVO", ser, m["s"], cid))
    # にげる
    if not st["ret"]:
        act = next((m for m in mons if m["act"]), None)
        if act is not None and _pl_prov(act, mult) >= card_table[act["id"]].retreatCost:
            seen.clear()
            for m in mons:
                if not m["act"] and _fresh(m):
                    acts.append(("RET", None, m["s"], None))
    # [F1/R2-1] カード使用（ボス＋サーチ4種）。視野problem（決定の45%が
    # 「モデル化できない手」としてカード層へ委譲され、そこでプランが切れる）の本体対策。
    # サーチ先は**ここで内定**させ、列の1ステップとして評価する
    for cid, tgts in ctx["playable"].items():
        if cid in st["used"]:
            continue
        if cid == Boss_Orders:
            if st["sup"] or len(ctx["opp"]) < 2 or st.get("oppsw", 0):
                continue
            for k in range(1, len(ctx["opp"])):
                acts.append(("PLAY", Boss_Orders, k, None))
        else:
            for tgt in tgts:
                acts.append(("PLAY", cid, tgt, None))
    # 攻撃（先攻1ターン目など攻撃できない番では生成しない。スモークで
    #  「ATT→ATKのプランがATK不可で壊れる」を実測したための必須ガード）
    act = next((m for m in mons if m["act"]), None)
    if act is not None and not ctx["no_attack"]:
        for aid in (card_table[act["id"]].attacks or []):
            a = attack_table.get(aid)
            if a is not None and _pl_cost_ok(list(a.energies), act, mult):
                acts.append(("ATK", None, None, aid))
    return acts


def _pl_apply(st, a, ctx) -> dict:
    kind = a[0]
    ns = {"m": [dict(m) for m in st["m"]], "hg": list(st["hg"]),
          "hev": list(st["hev"]), "att": st["att"], "ret": st["ret"],
          "sta": st["sta"], "atk": st["atk"], "heal": st["heal"],
          "draw": st["draw"], "end": st["end"], "pri": st["pri"],
          "path": st["path"] + (a,),
          "sup": st.get("sup", False), "used": st.get("used", ()),
          "oppsw": st.get("oppsw", 0), "cost": st.get("cost", 0.0)}
    mons = ns["m"]
    mult = _pl_mult(mons)
    if kind == "ATT":
        t = _pl_find(mons, a[2])
        if t is not None and ns["hg"]:
            t["g"] += 1
            ns["hg"].pop(0)
            ns["att"] = True
    elif kind == "TEAL":
        m = _pl_find(mons, a[1])
        if m is not None and ns["hg"]:
            m["g"] += 1
            m["ab"] = True
            ns["hg"].pop(0)
            ns["draw"] += 1
    elif kind == "RIPEN":
        m = _pl_find(mons, a[1])
        t = _pl_find(mons, a[2])
        if m is not None and t is not None and ns["hg"]:
            t["g"] += 1
            heal = min(30, t["mx"] - t["hp"])
            t["hp"] += heal
            ns["heal"] += heal
            m["ab"] = True
            ns["hg"].pop(0)
    elif kind == "EVO":
        t = _pl_find(mons, a[2])
        if t is not None:
            nid = a[3]
            dmg = t["mx"] - t["hp"]
            # 【エンジン実測】進化すると場のポケモンの serial は**進化カードの
            # serial**に変わる（カジッチュ serial 7 → カミッチュ serial 6 を実測）。
            # 追随しないと、以後の行動（連続進化・貼り先指定）が古いserialを指して
            # 実行時に不一致となり、プランが壊れる（8,100戦部分ログで broken の
            # 過半 = EVO 683/ATT 408 がこれ）
            t["s"] = a[1]
            t["id"] = nid
            t["mx"] = card_table[nid].hp
            t["hp"] = max(10, t["mx"] - dmg)
            t["ap"] = True
            t["ab"] = False          # 進化後は新しいポケモン＝特性を使える
            ns["hev"] = [x for x in ns["hev"] if x[0] != a[1]]
    elif kind == "RET":
        old = next((m for m in mons if m["act"]), None)
        new = _pl_find(mons, a[2])
        if old is not None and new is not None:
            cost = card_table[old["id"]].retreatCost
            paid = 0
            while paid < cost and old["g"] > 0:
                old["g"] -= 1
                paid += mult
            while paid < cost and old["o"] > 0:
                old["o"] -= 1
                paid += 1
            old["act"] = False
            new["act"] = True
            ns["ret"] = True
    elif kind == "ATK":
        d, ko, pz = _pl_attack_result(ns, a[3], ctx)
        ns["atk"] = (a[3], d, ko, pz)
    elif kind == "PLAY":
        # [F1/R2-1] サーチ先を**プラン時点で内定**させ、列の1ステップにする。
        # a = ("PLAY", card_id, target(=取得カードID or 相手index), None)
        cid, tgt = a[1], a[2]
        ns["used"] = ns["used"] + (cid,)
        if cid == Boss_Orders:
            ns["sup"] = True
            ns["oppsw"] = int(tgt or 0)     # 引きずり出した相手を「バトル場」扱いにする
        else:
            # サーチ札: 内定した1枚が手札に入る（基本草なら貼れる/進化札なら進化可）
            if tgt == Basic_Grass:
                ns["hg"].append(-1)         # serial不明の内定枚（実行時に選び直す）
            elif tgt in _EVO_CARDS:
                ns["hev"].append((-1, tgt))
            ns["draw"] += 1 if cid == Bug_Catching_Set else 0
            if cid == Ultra_Ball:
                ns["cost"] += 120.0         # 手札2枚のコスト（草1エントリ90より重く）
    elif kind == "END":
        ns["end"] = True
    return ns


def _pl_sig(st) -> tuple:
    return (tuple(sorted((m["id"], m["g"], m["o"], m["hp"], m["act"])
                         for m in st["m"])),
            len(st["hg"]), tuple(sorted(c for _, c in st["hev"])),
            st["att"], st["ret"], st["sta"], st["atk"], st["end"],
            st.get("sup", False), tuple(sorted(st.get("used", ()))),
            st.get("oppsw", 0))


def _pl_search(st0, first_actions, ctx) -> tuple:
    """ビーム探索。first_actions は [(深さ0のエンジン合法手, 既存スコア)]。

    既存スコアは事前分布（_PLAN_PRIOR倍）として全子孫に伝播する。終端評価が
    同点なら既存の順序が勝ち、明確に良い終端が見つかったときだけ上書きになる。
    戻り値 (best_value, best_path)。時間/ノード上限に達したらそこまでの最良を返す。
    """
    t0 = _time.perf_counter()
    nodes = 0
    best_v, best_path = None, ()
    # 「初手が終端(攻撃/終了)でない最良列」も別に持つ。グリーディがまだ切りたい
    # カード（サーチ/展開/サポート＝プランナーには見えない手）が残っている番に
    # ターンを畳んでしまう事故を防ぐため（スクリーニングで実測した欠陥⑤）
    best_nv, best_npath = None, ()

    def _record(v, st):
        nonlocal best_v, best_path, best_nv, best_npath
        if best_v is None or v > best_v:
            best_v, best_path = v, st["path"]
        if st["path"] and st["path"][0][0] not in ("ATK", "END"):
            if best_nv is None or v > best_nv:
                best_nv, best_npath = v, st["path"]

    frontier = []
    for a, gs in first_actions:
        st0["pri"] = _PLAN_PRIOR * gs
        st = _pl_apply(st0, a, ctx)
        nodes += 1
        v = _pl_eval(st, ctx)
        if st["atk"] is not None or st["end"]:
            _record(v, st)
        else:
            _record(v, st)      # 非終端でも「初手が非終端の最良」候補になる
            frontier.append((v, st))
    frontier.sort(key=lambda x: -x[0])
    frontier = frontier[:_PLAN_BEAM]

    for _ in range(_PLAN_MAX_DEPTH - 1):
        if not frontier or nodes >= _PLAN_NODE_BUDGET:
            break
        if _time.perf_counter() - t0 > _PLAN_TIME_BUDGET:
            break
        nxt, seen = [], set()
        for _, st in frontier:
            for a in _pl_gen(st, ctx):
                st2 = _pl_apply(st, a, ctx)
                nodes += 1
                v = _pl_eval(st2, ctx)
                _record(v, st2)
                if st2["atk"] is not None or st2["end"]:
                    continue
                sg = _pl_sig(st2)
                if sg in seen:
                    continue
                seen.add(sg)
                nxt.append((v, st2))
            if nodes >= _PLAN_NODE_BUDGET:
                break
        nxt.sort(key=lambda x: -x[0])
        frontier = nxt[:_PLAN_BEAM]
    return (best_v, best_path, best_nv, best_npath, nodes,
            _time.perf_counter() - t0)


def _pl_normalize(path):
    """[Step1/§2-3-3] コスト0のドロー付き行動を列頭へ正規化する。

    みどりのまい(TEAL)は「手札の基本草を自身へ付けて1ドロー」でコスト0。
    基礎スコア表は**無料ドローで情報を得てから手貼り/展開**という順序で
    組まれているのに、列挙器は終端評価が同じなら任意の順序を選ぶため、
    ライブ乖離44件中19件(43%)がこの順序逆転だった（＝情報獲得順序の破壊）。
    終端盤面は順序に依らないので、前に出しても評価は変わらない。
    """
    if not path:
        return path
    head = [a for a in path if a[0] == "TEAL"]
    if not head:
        return path
    return tuple(head) + tuple(a for a in path if a[0] != "TEAL")


def _pl_label(path) -> str:
    return ">".join(a[0] for a in path[:6]) or "EMPTY"


def _pl_pred(st0, path, ctx) -> tuple:
    """終端予測の署名（達成率の判定に使う）: (草エントリ数, バトル場id, ワザ, KO)。"""
    st = st0
    for a in path:
        st = _pl_apply(st, a, ctx)
    mult = _pl_mult(st["m"])
    act = next((m for m in st["m"] if m["act"]), None)
    return (sum(m["g"] for m in st["m"]) * mult,
            act["id"] if act else 0,
            st["atk"][0] if st["atk"] else 0,
            bool(st["atk"][2]) if st["atk"] else False)


def _pl_options(obs, select, my_index, own_mons_p, opp_n=0, playable=None) -> list:
    """エンジンの合法手を「モデル化できる行動」へ翻訳する: [(action, option_index)]。

    深さ0の合法性はエンジンが正、という設計の要。じゅくせいチャージ(RIPEN)と
    にげる(RET)は**対象が後続の別文脈で決まる**ので、1つの選択肢に対して
    対象ごとの行動を複数生成し、対象はヒント経由で下流の文脈へ伝える。
    """
    out = []
    playable = playable or {}
    for i, o in enumerate(select.option):
        t = o.type
        if t == OptionType.ATTACH:
            c = get_card(obs, o.area, o.index, my_index)
            p = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if c is not None and p is not None and c.id == Basic_Grass:
                out.append((("ATT", c.serial, p.serial, None), i))
        elif t == OptionType.EVOLVE:
            c = get_card(obs, o.area, o.index, my_index)
            p = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if c is not None and p is not None and c.id in _EVO_CARDS:
                out.append((("EVO", c.serial, p.serial, c.id), i))
        elif t == OptionType.ABILITY:
            c = get_card(obs, o.area, o.index, my_index)
            if c is None:
                continue
            if c.id == Ogerpon_ex:
                out.append((("TEAL", c.serial, c.serial, None), i))
            elif c.id == Hydrapple_ex:
                for p, _act in own_mons_p:
                    out.append((("RIPEN", c.serial, p.serial, None), i))
        elif t == OptionType.RETREAT:
            for p, is_act in own_mons_p:
                if not is_act:    # 交代先はベンチのみ
                    out.append((("RET", None, p.serial, None), i))
        elif t == OptionType.ATTACK:
            out.append((("ATK", None, None, o.attackId), i))
        elif t == OptionType.END:
            out.append((("END", None, None, None), i))
        elif t == OptionType.PLAY:
            # [F1/R2-1] モデル化できるカードだけを列に載せる。
            # ボスは完全決定論（相手ベンチから選ぶだけ）、サーチ4種は山の中身を
            # 我々が推定済み＝取得先を決められる＝決定論として扱える
            c = get_card(obs, AreaType.HAND, o.index, my_index)
            if c is None:
                continue
            if c.id == Boss_Orders:
                for k in range(1, max(1, opp_n)):
                    out.append((("PLAY", Boss_Orders, k, None), i))
            elif c.id in playable:
                for tgt in playable[int(c.id)]:
                    out.append((("PLAY", int(c.id), tgt, None), i))
    return out


def _plan_arbitrate(obs, select, my_state, op_state, my_index, scores,
                    own_mons, opp_mons, turn, my_turn_no, deck_low,
                    deck_counts=None, discard_counts=None, new_info=True):
    """MAIN決定のプランナー裁定。担当できる場合だけ option index を返す。

    グリーディの第1候補が**モデル化できない手**（サーチ/サポート/展開など未知情報を
    伴う手）なら、そちらを優先して通す（＝カード選択は既存ロジックのまま）。
    """
    global _plan_switch_hint, _plan_attach_hint, _plan_search_hint, _plan_boss_hint
    # ヒントは1決定ぶんだけ有効（後続文脈で消費される）。毎回ここで落とす
    _plan_attach_hint = 0
    _plan_switch_hint = 0
    _plan_search_hint = 0
    _plan_boss_hint = 0
    if select.maxCount != 1 or select.minCount > 1 or len(scores) != len(select.option):
        return None
    own_p = [(p, a) for p, a in own_mons]          # [(Pokemon, is_active)]
    # [F1/R2-1] このターン列に載せられるカードと、その取得先の内定
    field_ids = {p.id for p, _ in own_mons}
    hand_n = len(my_state.hand)
    playable = {}
    if _f1_on("R2S"):
        _dc = deck_counts or {}
        _sc = discard_counts or {}
        for c in my_state.hand:
            cid = int(c.id)
            if cid in playable:
                continue
            if cid == Boss_Orders:
                playable[cid] = ()
            elif cid in _F1_SEARCH_CARDS:
                tg = _f1_search_targets(cid, _dc, _sc, field_ids, hand_n)
                if tg:
                    playable[cid] = tg
    acts = _pl_options(obs, select, my_index, own_p,
                       opp_n=len(opp_mons), playable=playable)
    if not acts:
        return None
    a2i = {}
    for a, i in acts:
        a2i.setdefault(a, i)
    g_idx = max(range(len(scores)), key=lambda i: scores[i])

    def _log(kind, action, consistent, note, extra=None, governed=True):
        # governed=False は「プランが統治していない決定」（カード層への委譲・
        # 保留）。§3の意味論では plan:null 側＝発火頻度の分母に入れる。
        # ここを plan名 で記録すると遵守率の分母が委譲で膨らみ、
        # 「プラン通りに動けているか」という指標が壊れる
        # [F1] 正準トークン表（scripts/ptcg_plan_tokens.py）で語彙を統一する。
        # src で出所を明示し、v10の詰み層(kill)と列挙器(enum)の二重記録を
        # 集計側で分離できるようにする（両者は同じ決定を別語彙で書いていた）
        _k = (kind.split("/", 1)[-1] if kind else "")
        rec = {"turn": turn, "decision": _plan["decision"], "src": "enum",
               "canon": F1_CANON.get(_k, _k),
               "plan": (_plan["label"] if (governed and _plan["seq"] is not None)
                        else None),
               "goal": _plan["goal"] if (governed and _plan["seq"] is not None) else "",
               "requires": [a[0] for a in (_plan["seq"] or ())[_plan["i"]:]][:6],
               "action_kind": kind, "action": action,
               "consistent": consistent, "note": note}
        if extra:
            rec.update(extra)
        _plan_log(rec)
        _plan["decision"] += 1

    if g_idx not in {i for _, i in acts}:
        # 未知情報を伴う手はグリーディへ委譲し、プランは破棄して後で再列挙する
        # （§1「未知情報が発生した時点で再列挙」）
        if _plan["seq"] is not None:
            _log("MAIN/greedy", None, None, "abandon_opaque", governed=False)
        _plan.update({"turn": turn, "seq": None, "i": 0, "label": "", "goal": ""})
        _log("MAIN/greedy", None, None, "opaque_defer", governed=False)
        return None

    # ---- 内部状態の構築（自分の場・手札のうち決定論的に扱える部分だけ） ----
    mult0 = 2 if any(p.id == Meganium for p, _ in own_mons) else 1
    mons = []
    for p, is_act in own_mons:
        gc = sum(1 for c in p.energyCards if c.id == Basic_Grass)
        mons.append({"s": p.serial, "id": p.id, "g": gc,
                     "o": max(0, len(p.energies) - gc * mult0),
                     "hp": p.hp, "mx": p.maxHp, "ap": bool(p.appearThisTurn),
                     "ab": True, "act": bool(is_act)})
    kinds = {a[0] for a, _ in acts}
    abil_serials = {a[1] for a, _ in acts if a[0] in ("TEAL", "RIPEN")}
    for m in mons:
        if m["s"] in abil_serials:
            m["ab"] = False
    hg = [c.serial for c in my_state.hand if c.id == Basic_Grass]
    hev = [(c.serial, c.id) for c in my_state.hand if c.id in _EVO_CARDS]
    stadium = 0
    for c in obs.current.stadium:
        stadium = c.id
    st0 = {"m": mons, "hg": hg, "hev": hev,
           "att": (bool(hg) and "ATT" not in kinds),
           "ret": ("RET" not in kinds),
           "sta": stadium, "atk": None, "heal": 0, "draw": 0,
           "end": False, "pri": 0.0, "path": (),
           # [F1/R2] カード使用（ボス＋サーチ4種）を列に載せるための枠
           "sup": bool(obs.current.supporterPlayed),   # サポート権
           "used": (),        # この番に使ったカードID（重複使用を防ぐ）
           "oppsw": 0,        # ボスで引きずり出した相手の index（0=バトル場のまま）
           "cost": 0.0}       # 手札コスト等の減点

    # 相手情報は**公開情報の静的な読み**のみ（応手の模擬はしない）
    opp = []
    for p, is_act in opp_mons:
        opp.append({"hp": p.hp, "weak": card_table[p.id].weakness,
                    "pz": _pl_prizes(p.id), "en": len(p.energies)})
    opp_dmg, opp_type = 0, 0
    if opp_mons and opp_mons[0][1]:
        oa = opp_mons[0][0]
        oc = card_table.get(oa.id)
        if oc is not None:
            opp_type = oc.energyType
            en = list(oa.energies)
            for aid in (oc.attacks or []):
                a = attack_table.get(aid)
                if a is not None and len(en) >= len(a.energies):
                    need = defaultdict(int)
                    for tp in a.energies:
                        if tp != 0:
                            need[tp] += 1
                    have = defaultdict(int)
                    for e in en:
                        try:
                            have[int(e)] += 1
                        except (TypeError, ValueError):
                            pass
                    if all(have[k] >= v for k, v in need.items()):
                        opp_dmg = max(opp_dmg, int(a.damage or 0))
    # 「この番は攻撃できない」の推定: 先攻1ターン目（エンジン規則）か、
    # バトル場がコストを満たしているのにエンジンが ATTACK を出していない場合
    # （特殊状態など）。深さ1以降で幻のATKを生成してプランを壊さないための安全弁。
    act0 = next((m for m in mons if m["act"]), None)
    can_pay = (act0 is not None and any(
        (a is not None and _pl_cost_ok(list(a.energies), act0, mult0))
        for a in (attack_table.get(x) for x in (card_table[act0["id"]].attacks or []))))
    ctx = {"opp": opp, "opp_dmg": opp_dmg, "opp_type": opp_type,
           "my_prize_left": len(my_state.prize), "deck_low": deck_low,
           "early": my_turn_no <= 2, "playable": playable,
           "no_attack": (turn == 1) or (can_pay and "ATK" not in kinds)}

    # ---- プランの継続 / 再列挙 ----
    if _plan["turn"] != turn:
        _plan.update({"turn": turn, "seq": None, "i": 0, "label": "", "goal": ""})

    # グリーディがまだ切りたいカード（サーチ/展開/サポート）が残っているか。
    # 攻撃の最高スコアは850なので、900以上＝「グリーディなら攻撃より先に使う札」。
    # この間はプランナーにターンを畳ませない（欠陥⑤の対策）
    modeled_i = {i for _, i in acts}
    opaque_live = any(scores[i] >= 900 for i in range(len(scores))
                      if i not in modeled_i)
    # [Step1/§2-3-2] **モデル化済み未採用行動の保護**。opaque_live は
    # 「モデル化*できない*札が残っているか」しか見ていなかったため、
    # モデル化済みの進化(EVOLVE=70000)等が列から脱落したままターンを畳む事故が
    # 起きた（v11: カミツオロチ線の進化スキップ＝ユーザー実観戦の指摘③）。
    # 基礎が攻撃(最高850)より先に使う modeled 行動が残っている間は畳ませない
    modeled_live = any(scores[i] >= 900 for i in modeled_i)

    note = "plan"
    if _plan.pop("redraw", False):
        note = "replan_after_draw"
    if _plan["seq"] is not None and _plan["i"] < len(_plan["seq"]):
        nxt = _plan["seq"][_plan["i"]]
        if (opaque_live or modeled_live) and nxt[0] in ("ATK", "END"):
            # 残りのカードを使う前に畳もうとしている → 破棄して組み直す
            _log("MAIN/hold", None, None, "hold_for_cards", governed=False)
            _plan.update({"seq": None, "i": 0})
            note = "replan_hold"
        elif nxt in a2i:
            idx = a2i[nxt]
            _plan["i"] += 1
            _pl_hint(nxt)
            _log(f"MAIN/{nxt[0]}", nxt[3] if nxt[3] else nxt[1], True, "follow",
                 {"override": idx != g_idx})
            _pl_finish_if_terminal(nxt, st0, ctx)
            return idx
        _log(f"MAIN/broken:{nxt[0]}", None, False, "broken")
        _plan["replans"] += 1
        note = "replan_broken"

    best_v, path, best_nv, npath, nodes, el = _pl_search(
        st0, [(a, scores[i]) for a, i in acts], ctx)
    # [Step1/§2-3-1] **価値比較ゲート**: プラン初手の基礎価値が、基礎の最高値を
    # 下回るなら乗換候補にしない。v11の敗着は「価値-20のENDを基礎の44000より
    # 優先して強制した」ことで起きた（手札にハイボがあるのにT1で畳んで単騎即死）
    if _s1_on("G1") and path:
        _fi = a2i.get(path[0])
        if _fi is not None and scores[_fi] < scores[g_idx] - _S1_EPS:
            _log("MAIN/greedy", None, None, "value_gate_defer", governed=False)
            return None
    if opaque_live or modeled_live:
        # 手札のカードを使い切る前にターンを畳まない。初手が非終端の最良列を採る。
        # 非終端の初手が無い（＝モデル化できる行動が攻撃/終了しか無い）なら
        # グリーディへ委譲し、残りのカードを既存ロジックに使わせる
        if not npath:
            _log("MAIN/greedy", None, None, "hold_defer", governed=False)
            return None
        path, best_v = npath, best_nv
    if not path:
        return None
    if _s1_on("G3"):
        path = _pl_normalize(path)
    _plan["seq"] = list(path)
    _plan["i"] = 0
    _plan["label"] = _pl_label(path)
    _plan["pred"] = _pl_pred(st0, path, ctx)
    p = _plan["pred"]
    _plan["goal"] = f"grass{p[0]}/act{p[1]}/atk{p[2]}/ko{int(p[3])}"
    first = path[0]
    idx = a2i.get(first)
    if idx is None:
        _plan["seq"] = None
        return None
    _plan["i"] = 1
    _pl_hint(first)
    _log(f"MAIN/{first[0]}", first[3] if first[3] else first[1], True, note,
         {"override": idx != g_idx, "value": round(best_v, 1),
          "nodes": nodes, "ms": round(el * 1000, 2), "seq_len": len(path)})
    _pl_finish_if_terminal(first, st0, ctx)
    return idx


def _pl_hint(a) -> None:
    """対象が後続文脈で決まる行動のヒントを立てる（じゅくせいの貼り先/にげる先/
    サーチ先/ボスの呼び出し先）。"""
    global _plan_attach_hint, _plan_switch_hint, _plan_search_hint, _plan_boss_hint
    if a[0] == "RIPEN":
        _plan_attach_hint = a[2]
    elif a[0] == "RET":
        _plan_switch_hint = a[2]
    elif a[0] == "PLAY":
        # [F1/R2-1] 内定したサーチ先/ボスの対象を後続の選択文脈へ渡す
        if a[1] == Boss_Orders:
            _plan_boss_hint = int(a[2] or 0)
        elif a[2]:
            _plan_search_hint = int(a[2])


def _pl_finish_if_terminal(a, st0, ctx) -> None:
    """終端行動なら「予測 vs 実際」を突き合わせて達成率の1行を書く。

    みどりのまい(TEAL)はドローを伴う＝**未知情報が発生する**ので、ここでプランを
    無効化して次の決定で再列挙させる（§1「未知情報が発生した時点で再列挙」）。
    引いた札が基本草だった場合に、古い列のままターンを畳んでしまうのを防ぐ。
    """
    if a[0] == "TEAL":
        _plan["seq"] = None
        _plan["redraw"] = True
        return
    if a[0] not in ("ATK", "END") or _plan["pred"] is None:
        return
    actual = _pl_pred(st0, (a,), ctx)
    _plan_log({"turn": _plan["turn"], "plan": _plan["label"],
               "goal": _plan["goal"], "achieved": bool(actual == _plan["pred"]),
               "event": "goal_result",
               "note": f"pred={_plan['pred']} act={actual}"})
    _plan["seq"] = None


_plan_attach_hint = 0
_plan_switch_hint = 0
_plan_search_hint = 0
_plan_boss_hint = 0


# ===========================================================================
# [F1] プラン実行フレーム（R1 プラン継続の規律 ＋ R2 情報獲得）
#   要件: docs/プラン実行フレーム要件.md §1・§2。土台は v10（詰み算術＋防御判定）と
#   case4 列挙器。本ブロックは「いつ再計画するか」「いつ乗り換えるか」
#   「山札開示・相手の公開行動から何を憶えるか」だけを担当する。
#
# 【正準トークン】scripts/ptcg_plan_tokens.py が正。ここは提出物の自己完結性の
#   ため同じ表を複製する（scripts/test_plan_tokens_sync.py が一致を固定）。
# ===========================================================================
F1_CANON = {"ATT": "ATTACH", "EVO": "EVOLVE", "TEAL": "ABILITY",
            "RIPEN": "ABILITY", "RET": "RETREAT", "ATK": "ATTACK",
            "END": "END", "PLAY": "PLAY", "PICK": "SELECT"}
F1_ABILITY_CARD = {"TEAL": 96, "RIPEN": 150}

# 乗り換えマージン（§1-2）。挑戦プランが現行プラン評価を |現行|×margin 上回った
# ときだけ乗り換える。確定リーサルはマージン無しで即乗換（例外）。
# §6-5「初期値に過剰最適化しない・本較正は採用後」に従い環境変数で3点スモーク可能
_F1_MARGIN = float(os.environ.get("PTCG_F1_MARGIN", "0.10"))
# 部品スイッチ（LOO用）。既定は全ON。PTCG_F1_OFF="R1C,R2S" 等で個別に切る
_F1_OFF = {t.strip().upper() for t in
           (os.environ.get("PTCG_F1_OFF") or "").split(",") if t.strip()}


def _f1_on(part: str) -> bool:
    return part.upper() not in _F1_OFF


# 試合内で持ち回る情報（R2）とプラン継続状態（R1）
_f1 = {
    "turn": -1,            # 層1: 直近に見た state.turn
    "seen_search": False,  # 層2(b): この決定で select.deck を経由した
    "seen_look": False,    # 層2(c): state.looking を経由した
    "opp_hand": {},        # R2-3(a): 相手手札の**既知部分集合** cardId -> 枚数
    "deck_top": [],        # R2-3(b): 暗号マニアで自分が積んだ山上（先頭=次に引く）
    "prize_locked": set(),  # R2-2: 山にもトラッシュにも場にも無い＝サイド落ち確定
    "shield": {},          # §1-2-4: 継続効果の自前タイマー serial -> 残りターン
    "commit": None,        # R1: ターン跨ぎコミット（2手詰み）
    "replan_reason": "",   # 直近の再計画理由（ログ用）
    "no_info_switch": 0,   # 無情報なのに乗り換えた回数（機構ゲート＝0であること）
    "info_switch": 0,
    "keep_by_margin": 0,   # マージンで現行プランを維持した回数
    "lethal_override": 0,  # 確定リーサルによる即時乗換
}


def _f1_reset_game() -> None:
    _f1.update({"turn": -1, "seen_search": False, "seen_look": False,
                "gen": 0, "plan_cache": None, "had_info": True,
                "opp_hand": {}, "deck_top": [], "prize_locked": set(),
                "shield": {}, "commit": None, "replan_reason": "",
                "no_info_switch": 0, "info_switch": 0, "keep_by_margin": 0,
                "lethal_override": 0})


def _f1_note_logs(logs, my_index) -> dict:
    """1決定ぶんの obs.logs（差分配布・実測0〜14件）から新情報の有無を判定する。

    戻り値 {"turn_start","draw","coin","shuffle","opp_public"}。
    DRAW_REVERSE / MOVE_CARD_REVERSE は**取り消し**なので新情報に数えない
    （数えると初手ドローのロールバックで毎回再計画してしまう）。
    """
    ev = {"turn_start": False, "draw": 0, "coin": False, "shuffle": False}
    for lg in logs or []:
        t = lg.type
        if t == LogType.TURN_START:
            ev["turn_start"] = True
        elif t == LogType.DRAW:
            if lg.playerIndex == my_index:
                ev["draw"] += 1
        elif t == LogType.DRAW_REVERSE:
            if lg.playerIndex == my_index:
                ev["draw"] -= 1
        elif t == LogType.COIN:
            ev["coin"] = True
        elif t == LogType.SHUFFLE:
            ev["shuffle"] = True
    return ev


def _f1_track_opponent(logs, my_index) -> None:
    """[R2-3a] 相手手札の既知部分集合を公開情報だけで更新する。

    **エンジンが我々のobsに入れてくれた情報しか使わない**（実測で確認済み）:
      - 相手の hand 配列は常に None（中身は取得不可）
      - 相手の DRAW ログは我々に1件も届かない（山からのドローは不可視）
      - 届くのは相手の**公開行動**だけ: DECK→HAND（サーチ＝現実でも公開）/
        LOOKING→HAND / DISCARD→HAND / HAND→各所（使用・トラッシュ）
    つまり再構成できるのは対面の人間が見えている情報と同じ範囲に限られる。
    """
    if not _f1_on("R2H"):
        return
    kh = _f1["opp_hand"]
    for lg in logs or []:
        if lg.type == LogType.SHUFFLE:
            # 山に戻して切る効果（ジャッジ/スタンプ/リーリエ）＝既知集合は無効化
            if kh:
                kh.clear()
            continue
        if lg.type != LogType.MOVE_CARD or lg.playerIndex == my_index:
            continue
        cid = int(getattr(lg, "cardId", 0) or 0)
        if not cid:
            continue          # 伏せられた移動（＝我々には見えない）は数えない
        fr, to = lg.fromArea, lg.toArea
        if to == AreaType.HAND:
            kh[cid] = kh.get(cid, 0) + 1
        elif fr == AreaType.HAND:
            n = kh.get(cid, 0) - 1
            if n > 0:
                kh[cid] = n
            else:
                kh.pop(cid, None)


def _f1_tick_shield(turn: int) -> None:
    """[§1-2-4] 継続効果（Splashing Dodge等）の自前タイマー。

    失効はログに出ないため、成立ターンから1自ターン経過で落とす。
    """
    for k in list(_f1["shield"]):
        if _f1["shield"][k] <= turn:
            del _f1["shield"][k]


def _f1_commit_alive(opp_serials) -> bool:
    """ターン跨ぎコミットの対象がまだ場に居るか（serial追随込み）。"""
    c = _f1["commit"]
    return bool(c) and c.get("target") in opp_serials


def _f1_commit_declare(target_serial: int, target_id: int, attacker_serial: int,
                       attack_id: int, value: float, turn_no: int,
                       confidence: float) -> None:
    """[R1] ターン跨ぎプランを宣言してコミットに載せる（同一対象は再宣言しない）。"""
    if not _f1_on("R1C"):
        return
    c = _f1.get("commit")
    if c and c["target"] == target_serial:
        return                      # 同じ目標の宣言し直しは数えない
    if c:
        _f1_commit_done("replaced", turn_no)
    _f1["commit"] = {"target": int(target_serial), "target_id": int(target_id),
                     "attacker": int(attacker_serial), "attack": int(attack_id),
                     # [R2-3a] 相手の見えている札で「壊れやすさ」を割り引いた評価。
                     # ベンチ配置等の行動は一切変えない（案5の脅威ケアとは別物）
                     "value": float(value) * float(confidence),
                     "turn": int(turn_no), "conf": float(confidence)}
    _f1["declared"] = _f1.get("declared", 0) + 1
    _plan_log_write({"game": _plan_game_id, "turn": int(turn_no) * 2,
                     "decision": None, "plan": "commit", "goal": "serial:%d" % target_serial,
                     "requires": ["boss", "attack:%d" % attack_id],
                     "action_kind": None, "action": int(target_id),
                     "consistent": True, "relevant": False, "note": "commit_declare",
                     "commit_value": round(float(value) * float(confidence), 1),
                     "commit_conf": round(float(confidence), 3)})


def _f1_commit_done(outcome: str, turn_no: int) -> None:
    """[R1] コミットの決着を1行記録して落とす。完遂率の分子/分母はこの行で集計する。"""
    c = _f1.get("commit")
    if not c:
        return
    _f1["commit"] = None
    _f1[outcome] = _f1.get(outcome, 0) + 1
    _plan_log_write({"game": _plan_game_id, "turn": int(turn_no) * 2,
                     "decision": None, "plan": "commit",
                     "goal": "serial:%d" % c["target"], "requires": [],
                     "action_kind": None, "action": int(c["target_id"]),
                     "achieved": bool(outcome == "executed"),
                     "consistent": bool(outcome == "executed"), "relevant": False,
                     "note": "commit_" + outcome,
                     # 機構ゲート「無情報時のプラン乗り換え回数=0」の証跡。
                     # had_info は層1(ターン境界)/層2(DRAW・サーチ開示・7枚公開・
                     # コイン)のいずれかが立っていたかで、決定ごとに更新される
                     "had_info": bool(_f1.get("had_info", True)),
                     "turns_held": int(turn_no) - int(c["turn"])})


def _f1_plan_confidence(known_hand: dict) -> float:
    """[R2-3a の用途・ユーザー確定] 相手手札の既知集合から**プランの確度**を出す。

    「見えている札があるからベンチ配置を変える」（案5でゲートFAILした脅威ケア）は
    やらない。使うのは「宣言したターン跨ぎプランが相手の見えている札で壊される
    確率」だけ＝プラン選択の確度項。
    """
    if not known_hand:
        return 1.0
    conf = 1.0
    if known_hand.get(Boss_Orders):
        # 相手のボスが見えている＝こちらの準備中アタッカーが引きずり出されうる。
        # 2手がかりのプランは1手で完結するプランより壊れやすい、という重みだけ
        conf *= 0.75
    return conf





# ===========================================================================
# [Step1] 層2: 証明付き介入と乖離KPI（要件書 改訂版F1' §2・§5）
#
# 設計3原則のうち最重要:「**乖離ゼロが既定。上書きは正しさを算術で証明できた時だけ**」
# 根拠(実測): F1初版(v11)はライブ370決定中44回上書きし、**証明付き介入は0件**、
# うち1回（価値-20のEND強制）が敗着になった。よって本構成では、
# プランナーが基礎（グリーディ）と違う手を返せるのは次の2チャネルだけに限定する:
#   1. lethal   … 公開情報の算術で取り切りを証明できた手（案1コア型・v10のplan_k）
#   2. tiebreak … 基礎スコアが最高値と ±ε 内の選択肢間での選び直し
#                 （同点間の選択は §2-1-2 の定義上そもそも乖離ではない）
# それ以外は**必ず基礎へ委譲**する。タグの付かない乖離が1件でも出たらバグ。
#
# ε は「帯を跨がない値」に固定する。既存スコア表の帯は 100/50 刻みで刻まれて
# いる箇所があるため（攻撃 850/840/830/800/700/650/640/620/610…）、
# 帯内の微差だけを同点とみなす 5 を既定にする。
# ===========================================================================
_S1_EPS = int(os.environ.get("PTCG_S1_EPS", "5"))
_S1_OFF = {t.strip().upper() for t in
           (os.environ.get("PTCG_S1_OFF") or "").split(",") if t.strip()}


def _s1_on(part: str) -> bool:
    return part.upper() not in _S1_OFF


# 乖離KPI（§5の一次指標）。決定種別×証明タグで数える。
# 監査基底は「対v8」「対v10」を分けるが、本エージェントの基底は v10 なので
# ここで数えるのは **対v10（＝自分の基礎層）** の乖離＝実装が生む乖離そのもの。
_s1_kpi = {"decisions": 0, "base_same": 0, "diverge": 0, "untagged": 0,
           "by_tag": {}, "by_ctx": {}}
_S1_LOG = os.environ.get("PTCG_S1_LOG")
_s1_fh = None


def _s1_record(ctx_name: str, tag: str, base_idx, final_idx, extra=None) -> None:
    """1決定ぶんの乖離台帳。tag=None は「基礎と同じ手」を意味する。"""
    _s1_kpi["decisions"] += 1
    same = (base_idx == final_idx)
    if same:
        _s1_kpi["base_same"] += 1
    else:
        _s1_kpi["diverge"] += 1
        k = tag or "UNTAGGED"
        _s1_kpi["by_tag"][k] = _s1_kpi["by_tag"].get(k, 0) + 1
        _s1_kpi["by_ctx"][ctx_name] = _s1_kpi["by_ctx"].get(ctx_name, 0) + 1
        if not tag:
            _s1_kpi["untagged"] += 1
    if not _S1_LOG or same:
        return
    global _s1_fh
    try:
        if _s1_fh is None:
            _s1_fh = open(_S1_LOG, "a", encoding="utf-8", buffering=1)
        rec = {"game": _plan_game_id, "ctx": ctx_name, "tag": tag,
               "base": base_idx, "final": final_idx}
        if extra:
            rec.update(extra)
        _s1_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _s1_dump() -> None:
    """プロセス終了時にKPIを1行落とす（シャード単位で集計器が拾う）。"""
    if not _S1_LOG or not _s1_kpi["decisions"]:
        return
    try:
        with open(_S1_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "kpi_summary", **_s1_kpi},
                               ensure_ascii=False) + "\n")
    except Exception:
        pass


_atexit.register(_s1_dump)


def _s1_gate(final_idx, scores, lethal_idx):
    """[§2-1] プランナーの選択を2チャネルへ閉じ込める。

    戻り値 (採用する option index, 証明タグ)。委譲する場合は (None, None)。
      - 基礎の最高スコアと同じ手 → タグ不要（乖離ではない）
      - lethal_idx と一致       → "lethal"（詰み証明つき）
      - 基礎スコアが最高値と±ε → "tiebreak"
      - それ以外                → 委譲（Noneを返す＝基礎が決める）
    """
    if final_idx is None or not scores:
        return (None, None)
    base_idx = max(range(len(scores)), key=lambda i: scores[i])
    if final_idx == base_idx:
        return (final_idx, None)
    if not _s1_on("L2"):
        return (None, None)
    if lethal_idx is not None and final_idx == lethal_idx:
        return (final_idx, "lethal")
    if abs(scores[final_idx] - scores[base_idx]) <= _S1_EPS:
        return (final_idx, "tiebreak")
    return (None, None)


def agent(obs_dict: dict) -> list[int]:
    """メインのエージェント関数。

    戻り値は obs.select.option のインデックス列
    （minCount〜maxCount 個・重複なし・各要素 0 <= i < len(option)）。
    """
    obs = to_observation_class(obs_dict)
    if obs.select == None:
        return my_deck

    global pre_turn_log
    global current_turn_log

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    # [PLAN] 試合IDとターン変化の検出（プランログの識別子・達成判定の起点）
    global _plan_game_id, _plan_game_seq, _plan_decision, _plan_last_turn
    turn_changed = (int(state.turn) != _plan_last_turn)
    if state.turn == 0 and _plan_last_turn != 0:
        _plan_game_seq += 1
        # ハーネス（eval_rulebase_pool.py --plan-log-dir）が試合ごとに立てるIDを
        # 使う。games_*.jsonl の勝敗索引と同じキーになり、analyze_plan_quality.py で
        # 「プラン→勝敗」を結合できる（無ければ自前の連番にフォールバック）
        _plan_game_id = (os.environ.get("PTCG_PLAN_GAME")
                         or "%s-%d" % (_PLAN_INST, _plan_game_seq))
        _plan_decision = 0
        plan_declared.clear()
        plan_k.reset()
    _plan_last_turn = int(state.turn)

    global _plan_game, _plan_attach_hint, _plan_switch_hint
    global _plan_search_hint, _plan_boss_hint
    if state.turn == 0:
        prize.clear()
        pre_turn_log.clear()
        current_turn_log.clear()
        # [F1] 列挙器（案4系）の試合リセット
        _plan_game = os.environ.get("PTCG_PLAN_GAME", "")
        _plan.update({"turn": -1, "seq": None, "i": 0, "label": "", "goal": "",
                      "pred": None, "decision": 0, "replans": 0})
        _plan_attach_hint = 0
        _plan_switch_hint = 0
        _plan_search_hint = 0
        _plan_boss_hint = 0
        _f1_reset_game()
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []
            elif log.type == LogType.RESULT and _PLAN_LOG_PATH:
                # 勝敗（プラン起因敗北率の分母）。フィールド名はエンジン依存のため全て記録
                _plan_log_write({"game": _plan_game_id, "turn": int(state.turn),
                                 "decision": _plan_decision, "plan": None, "goal": "",
                                 "requires": [], "action_kind": "LOG/RESULT",
                                 "action": int(getattr(log, "result", -1) or -1),
                                 "consistent": True, "relevant": False, "note": "result",
                                 "my_index": int(my_index),
                                 "log_player": int(getattr(log, "playerIndex", -1) or -1),
                                 "log_value": int(getattr(log, "value", -1) or -1)})

    # ---- [F1/R1] 新情報イベントの検出（層1=ターン境界 / 層2=ターン内4条件） ----
    _f1_ev = _f1_note_logs(obs.logs, my_index)
    _f1_track_opponent(obs.logs, my_index)          # [R2-3a] 公開情報のみ
    if _f1_ev["shuffle"]:
        _f1["deck_top"] = []                        # [R2-3b] 山順記憶はシャッフルで失効
    if _f1_ev["draw"] > 0 and _f1["deck_top"]:
        del _f1["deck_top"][:_f1_ev["draw"]]        # 引いた分だけ既知の山上を消費
    _f1_new_turn = (int(state.turn) != _f1["turn"])
    if _f1_new_turn:
        _f1["turn"] = int(state.turn)
        _f1_tick_shield(int(state.turn))
    # 層2: この決定までに新情報が出たか（DRAW / サーチ開示 / 7枚公開 / コイン）
    _f1_info = bool(_f1_ev["draw"] > 0 or _f1_ev["coin"]
                    or select.deck != None or state.looking)
    # 層1（ターン境界）も「新情報あり」に含める: 相手ターンの全イベントが
    # 自ターン最初のobsに1チャンクで届く（実測）ため、ここは必ず再計画してよい
    _f1["had_info"] = bool(_f1_info or _f1_new_turn)
    # [F1/R1] **情報世代**。§1-1「手貼り・じゅくせいチャージ・にげる・進化の実行後は
    # 再計画しない（新情報を生まない）」を*構成上*保証するための鍵。
    # 世代が変わらない限り compute_plan() は前回の結論をそのまま返すので、
    # 「無情報時のプラン乗り換え回数=0」は実装の性質として成立する（§5の機構ゲート）
    if _f1["had_info"]:
        _f1["gen"] = _f1.get("gen", 0) + 1

    pre_ko = False
    no_item = False
    # [PLAN/A2] ワザ効果シールド成立の検出。カードデータの静的走査では取れない
    # （効果の主体はワザ側）ため、相手の前の番のATTACKログから復元する:
    #   - コイン不要のシールド（Archaludon 1212 等）はログ即成立
    #   - コイン条件つき（Splashing Dodge 244/1266 等）は直後のCOIN(head)で確定
    #     （§0の実証手順・42/42で一致）
    # 案1は 244/1266 の2件決め打ちだったのを SHIELD_ATTACKS（39件）へ一般化した。
    shield_map: dict = {}          # serial(-1=相手バトル場) -> (kind, amount, text, aid)
    _shield_wait = None            # コイン待ちの (serial, rule)

    def _shield_put(key: int, rule: tuple, aid: int) -> None:
        """同一個体に複数のシールドが乗る番は**強い方**を残す。

        1個体1エントリで上書きすると、後から来た弱いシールド（軽減30）が
        先に成立した無効を消してしまう。dudunsparce は Dunsparce65(atk75) と
        ホップのボクレー878(atk1266) を両方積むため、この取り違えが実際に起きる。
        """
        new = (rule[0], rule[1], rule[3], aid)
        cur = shield_map.get(key)
        if cur is not None:
            if cur[0] == "prevent" and new[0] != "prevent":
                return                      # 無効 > 軽減
            if cur[0] == new[0] == "less" and cur[1] >= new[1]:
                return                      # 軽減同士は大きい方
        shield_map[key] = new

    for log in pre_turn_log:
        if log.type == LogType.ATTACK:
            if log.attackId == 323:  # むずむずかふん（グッズロック）
                no_item = True
            _shield_wait = None
            _rule = (SHIELD_ATTACKS.get(int(log.attackId or 0))
                     if log.playerIndex != my_index else None)
            if (_rule is not None and not _v10("A2")
                    and int(log.attackId or 0) not in DODGE_ATTACKS):
                # A2をLOOで切ったときは案1と**完全に同じ2件だけ**を追跡する。
                # ここで追跡だけ広げて後段で弾く実装にすると、非DODGEのシールドが
                # 同一キーのDODGEエントリを上書きして「案1の再現」でなくなる
                # （実測: 対dudunsparce で詰み宣言が+17%・ボス実行-40%・勝率-8pt）
                _rule = None
            if _rule is not None:
                _s = int(getattr(log, "serial", 0) or 0)
                if not _s:
                    _s = int(getattr(log, "serialActive", 0) or 0)
                _s = _s or -1        # serial不明のときは相手バトル場とみなす
                battle_stats["shield_attacks_seen"] += 1
                if _rule[2]:
                    _shield_wait = (_s, _rule)          # コイン待ち
                else:
                    _shield_put(_s, _rule, int(log.attackId or 0))
                    battle_stats["shield_up"] += 1
                    battle_stats["shield_serial_known"] += 1 if _s > 0 else 0
        elif log.type == LogType.COIN:
            if _shield_wait is not None:
                if getattr(log, "head", False):
                    _s, _rule = _shield_wait
                    _shield_put(_s, _rule, int(log.attackId or 0))
                    battle_stats["shield_up"] += 1
                    battle_stats["shield_serial_known"] += 1 if _s > 0 else 0
                _shield_wait = None
        elif log.type == LogType.MOVE_CARD:
            if (log.playerIndex == my_index
                and (log.fromArea == AreaType.BENCH or log.fromArea == AreaType.ACTIVE)
                and log.toArea == AreaType.DISCARD):
                pre_ko = True

    # ---- 山札/サイドの内容推定（v4と同じ差分方式） ----
    if select.deck != None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
        prize.clear()
        for id in card_counts:
            for _ in range(card_counts[id]):
                prize.append(id)

    set_card_counts(obs, my_index)
    for id in prize:
        card_counts[id] -= 1
    deck_counts = card_counts

    # ---- [F1/R2-2] サイド落ちの即時確定 ----
    # サーチ時の select.deck は山札**全量のmultiset**を開示する（実測10/10で
    # len == deckCount）。開示直後は prize が厳密に確定しているので、
    # 「山にもトラッシュにも場にも手札にも無い＝サイド落ち」を集合で持ち、
    # そのカードを必要とするプラン線を候補から落とす材料にする
    if select.deck != None and _f1_on("R2P"):
        _f1["prize_locked"] = {int(c) for c in prize}

    prize_diff = len(my_state.prize) - len(op_state.prize)
    my_prize_left = len(my_state.prize)

    # ---- 盤面の把握 ----
    global bench_attacker

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    own_mons = [(p, True) for p in my_state.active if p != None]
    own_mons += [(p, False) for p in my_state.bench]
    opp_mons = [(p, True) for p in op_state.active if p != None]
    opp_mons += [(p, False) for p in op_state.bench]

    active_id = 0
    for card in my_state.active:
        if card == None:
            continue
        active_id = card.id
    for p, _ in own_mons:
        field_counts[p.id] += 1
    for card in my_state.discard:
        discard_counts[card.id] += 1

    # 進化可能性（appearThisTurn でも活力の森下なら進化できるので分けて数える）
    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id
    forest_up = (stadium_id == Vitality_Forest)

    def can_evolve_now(base_id: int) -> bool:
        """base_id が今すぐ進化できる個体を場に持つか（活力の森込み）。"""
        for p, _ in own_mons:
            if p.id != base_id:
                continue
            if not p.appearThisTurn:
                return True
            if forest_up and card_table[p.id].energyType == 1:  # GRASS
                return True
        return False

    # 「手札に進化先 + 場に進化元」の成立数
    hand_ids = [c.id for c in my_state.hand]
    hand_n = len(hand_ids)
    hand_grass = sum(1 for i in hand_ids if i == Basic_Grass)

    # メガニウム（おいしげる）と打点計算
    # 【エンジン実測】おいしげるは energies 配列自体を倍化表現する
    # （基本草1枚→GRASSエントリ2個）。len(energies) がコスト充足・打点・
    # にげる全てに使える正の値。energyCards は実カード枚数のまま。
    meganium_up = field_counts[Meganium] >= 1
    grass_mult = 2 if meganium_up else 1

    def grass_entries(p) -> int:
        """energies中のGRASSエントリ数（おいしげる倍化込み=みつあめの打点単位）。"""
        if not isinstance(p, Pokemon):
            return 0
        n = 0
        for e in p.energies:
            try:
                if int(e) == 1:  # EnergyType.GRASS
                    n += 1
            except (TypeError, ValueError):
                pass
        return n

    def provided_count(p) -> int:
        """供給エネ個数（倍化込み）。無色コスト充足に使う。"""
        if not isinstance(p, Pokemon):
            return 0
        return len(p.energies)

    grass_provided = sum(grass_entries(p) for p, _ in own_mons)
    syrup_damage = 30 + 30 * grass_provided

    def opp_energy_count(p: Pokemon) -> int:
        return len(p.energies)

    # 攻撃準備状態
    def hydrapple_ready(p) -> bool:
        return (isinstance(p, Pokemon) and p.id == Hydrapple_ex
                and provided_count(p) >= 2)

    def ogerpon_ready(p) -> bool:
        # まんようしぐれ=草草草（おいしげる下は基本草2枚で充足）
        return (isinstance(p, Pokemon) and p.id == Ogerpon_ex
                and grass_entries(p) >= 3)

    bench_attacker = any((hydrapple_ready(p) or ogerpon_ready(p))
                         for p in my_state.bench)
    active_ready = any(hydrapple_ready(p) or ogerpon_ready(p)
                       for p in my_state.active if p != None)

    my_turn_no = (state.turn + 1) // 2

    # 相手の弱点（草弱点なら実効打点2倍）・ex完封壁（要素A）
    def effective_damage(base: int, target: Pokemon, attacker_is_ex: bool = True) -> int:
        if base <= 0:
            return 0
        if _o("A") and attacker_is_ex and target.id in EX_IMMUNE_IDS:
            return 0
        data = card_table[target.id]
        if data.weakness == 1:  # GRASS 弱点
            return base * 2
        return base

    opp_active_mon = op_state.active[0] if (op_state.active and op_state.active[0] != None) else None
    opp_active_immune = (_o("A") and opp_active_mon != None
                         and opp_active_mon.id in EX_IMMUNE_IDS)

    # ---- 要素N: 相手バトル場の次ターン打点推定（基礎damage・コスト充足ワザのみ） ----
    def _cost_ok(cost, energies) -> bool:
        if len(energies) < len(cost):
            return False
        need = defaultdict(int)
        for t in cost:
            if t != 0:
                need[t] += 1
        have = defaultdict(int)
        for e in energies:
            try:
                have[int(e)] += 1
            except (TypeError, ValueError):
                pass
        return all(have[t] >= n for t, n in need.items())

    opp_base_dmg = 0
    if _o("N") and opp_active_mon != None:
        _oc = card_table.get(opp_active_mon.id)
        if _oc is not None:
            _en = list(opp_active_mon.energies)
            for _aid in (_oc.attacks or []):
                _a = attack_table.get(_aid)
                if _a is not None and _cost_ok(list(_a.energies), _en):
                    opp_base_dmg = max(opp_base_dmg, int(_a.damage or 0))

    def next_turn_doomed(p) -> bool:
        """自分のバトル場ポケモンが相手の次の一撃で落ちる見込みか（下振れ近似・弱点込み）。"""
        if not _o("N") or opp_base_dmg <= 0 or not isinstance(p, Pokemon):
            return False
        d = opp_base_dmg
        if (card_table[p.id].weakness
                and opp_active_mon != None
                and card_table[p.id].weakness == card_table[opp_active_mon.id].energyType):
            d *= 2
        return d >= p.hp

    # =======================================================================
    # [PLAN] 案1: 2手詰みプランナー（取り切りプラン）
    #   公開情報のみの決定論算術。相手ターンのロールアウトも応手模擬も行わない
    #   （§4-3 探索境界）。「今ターン倒し切れるか」「今ターン準備すれば次ターン
    #   ボスで引きずり出して倒し切れるか」の2種類だけを算術で判定する。
    # =======================================================================
    opp_cards = ([op_state.active[0]]
                 if (op_state.active and op_state.active[0] != None) else [])
    opp_cards += [p for p in op_state.bench if p != None]
    boss_in_hand = sum(1 for i in hand_ids if i == Boss_Orders)

    def _shield_of(p):
        """[A2-a] p にかかっているワザ効果シールド (kind, amount, text, aid) / 無ければ None。

        serial一致が本筋。ATTACKログにserialが載らないエンジン版のために
        -1（＝相手バトル場を対象）のフォールバックも見る。
        A2をLOOで切ったときは案1と同じ「Splashing Dodge 2件だけ」に縮退する
        （LOOの差分が汎化分だけになるようにするため）。
        """
        if not shield_map:
            return None
        r = shield_map.get(int(getattr(p, "serial", 0) or 0))
        if r is None and -1 in shield_map and opp_active_mon != None and (
                getattr(p, "serial", 0) == getattr(opp_active_mon, "serial", 0)):
            r = shield_map[-1]
        return r

    def _defense_eval(damage: int, target, target_is_bench: bool, attacker_cd):
        """(軽減後ダメージ, 確定KOできるか)。

        走査対象: 対象の特性 / 付いているどうぐ / 場のスタジアム /
        （ベンチ狙撃時のみ）相手の他個体のベンチ保護特性。
        kaihara lib/threat_model.py:apply_defense の移植＋スタジアム・味方保護・
        「ダメカンを置かせない」文の除外を追加。
        """
        if damage <= 0:
            return 0, False
        can_ko = True
        tcd = card_table.get(target.id)
        # [A2-a] ワザ効果シールド（相手が前の番に張った無効/軽減）を最初に適用する。
        # 無効は「確定0ダメ」＝can_ko=False、軽減は素点から差し引く。
        _sh = _shield_of(target)
        if _sh is not None:
            if _sh[0] == "prevent":
                # 「N以下のダメージのみ無効」(Metapod349/Roggenrola860) の上限判定と、
                # 「たねポケモンのワザから」等の攻撃側限定句は既存の解釈器で判定する
                if ((not _sh[1] or damage <= _sh[1])
                        and _prevent_applies(_sh[2], 0, damage, target_is_bench,
                                             attacker_cd, tcd, "self")):
                    battle_stats["shield_prevent_applied"] += 1
                    return 0, False
            else:
                battle_stats["shield_less_applied"] += 1
                damage -= _sh[1]
                if damage <= 0:
                    return 0, False
        srcs = [(target.id, "self")]
        for tool in (getattr(target, "tools", None) or []):
            srcs.append((tool.id, "self"))
        if stadium_id:
            srcs.append((stadium_id, "stadium"))
        if target_is_bench:
            for q in opp_cards:
                if q is not target:
                    srcs.append((q.id, "ally"))
        for cid, src in srcs:
            for rule in _defense_rules(cid):
                if src != "self" and "this Pok" in rule[-1]:
                    continue          # 他個体/スタジアムの「このポケモン」は保有者自身のこと
                if rule[0] == "prevent":
                    if _prevent_applies(rule[2], rule[1], damage, target_is_bench,
                                        attacker_cd, tcd, src):
                        battle_stats["def_prevent_%d" % cid] += 1
                        return 0, False
                elif rule[0] == "less":
                    if _less_applies(rule[2], rule[3], attacker_cd, tcd):
                        battle_stats["def_less_%d" % cid] += 1
                        damage -= rule[1]
                elif rule[0] == "noko":
                    battle_stats["def_noko_%d" % cid] += 1
                    if rule[1]:
                        if target.hp >= target.maxHp:
                            can_ko = False   # 満HP限定（ピカチュウex210/サバイバルギプス）
                    else:
                        can_ko = False       # コイン系（メガハワルチャex886）は非確定
        if damage <= 0:
            return 0, False
        return damage, can_ko

    def _atk_dmg(aid: int, attacker, target, grass_field: int,
                 bench_n: int, entries: int = -1) -> int:
        """自分のワザの基礎打点（可変打点はエンジン実測式）。

        195 みつあめ  = 30 + 30×自場の草エネ entries（おいしげる倍化込み）
        120 まんよう  = 30 + 30×(自分の攻撃個体 + 相手バトル場のエネ数)
                        ※ボスで呼んだ対象はバトル場に来るので対象自身のエネを数える
        115 Do the Wave = 20×自ベンチ数 / 183 クルーエルアロー = 100（ベンチにも届く）
        """
        a = attack_table.get(aid)
        if a is None:
            return 0
        if aid == ATK_SYRUP_STORM:
            return 30 + 30 * grass_field
        if aid == ATK_MYRIAD_LEAF:
            own = provided_count(attacker) if entries < 0 else entries
            return 30 + 30 * (own + len(target.energies))
        if aid == ATK_DO_THE_WAVE:
            return 20 * bench_n
        if aid == ATK_CRUEL_ARROW:
            return 100
        return int(a.damage or 0)

    def _wr_dmg(dmg: int, attacker_id: int, target, bench_snipe: bool) -> int:
        """弱点×2 / 抵抗-30（攻撃側のタイプで判定）。ベンチ狙撃には適用しない。"""
        if dmg <= 0:
            return 0
        if bench_snipe:
            return dmg
        acd = card_table.get(attacker_id)
        tcd = card_table.get(target.id)
        if acd is None or tcd is None:
            return dmg
        et = int(acd.energyType)
        if tcd.weakness is not None and int(tcd.weakness) == et:
            dmg *= 2
        if tcd.resistance is not None and int(tcd.resistance) == et:
            dmg -= 30
        return max(0, dmg)

    def _usable_attacks(p, extra: int = 0) -> list:
        cd = card_table.get(p.id)
        if cd is None:
            return []
        ens = list(p.energies) + [1] * extra
        out = []
        for aid in (cd.attacks or []):
            a = attack_table.get(aid)
            if a is not None and _cost_ok(list(a.energies), ens):
                out.append(aid)
        return out

    # =======================================================================
    # [A2-b] 0ダメ検知の攻撃選択への一般化
    #   案1は防御判定（can_ko=False）を「詰み判定」にしか使っていなかったため、
    #   詰みが正しく否定された後に**代わりの打点へ切り替える機構が無く**、
    #   0ダメのワザを撃ち続ける（本番v8 ③クラスタ: Syrup Storm 15連打・-84.9pt /
    #   リプレイ plan1_bc_mega_kangaskhan_second: 全25決定でプラン不成立のまま敗北）。
    #   ここで「実際に通る打点」を全ワザについて算出し、
    #     (a) 確定0ダメのワザは空振り帯へ沈める
    #     (b) 主軸（ex/特性持ちルート）が構造的に0ダメの番は、通るワザ
    #         （非ex・非特性ルート＝ソーラービーム/つきとばす/Do the Wave）を昇格
    #   の2点だけを行う。壁カードのIDを増やす方式（要素A・非採用）ではなく、
    #   カードテキスト＋ワザ効果シールドから導く汎用判定である点が本質。
    # =======================================================================
    def _atk_effective(aid: int, attacker, target, bench_snipe: bool = False) -> int:
        """このワザが target に実際に通す打点（弱点/抵抗＋防御テキスト＋シールド後）。"""
        if attacker is None or target is None:
            return 0
        raw = _atk_dmg(aid, attacker, target, grass_provided, len(my_state.bench))
        if raw <= 0:
            return 0
        dmg = _wr_dmg(raw, attacker.id, target, bench_snipe)
        dmg, _ko = _defense_eval(dmg, target, bench_snipe, card_table.get(attacker.id))
        return dmg

    def _route_zero(attacker_id: int, target, base: int = 400) -> bool:
        """attacker_id のカードは target に何を撃っても0か（構造的無効の判定）。

        打点の大小ではなく「無効化文がこの攻撃側に適用されるか」を見るため、
        十分大きな仮の素点で評価する（軽減 -30 等では 0 にならない）。
        """
        if target is None:
            return False
        d = _wr_dmg(base, attacker_id, target, False)
        d, _ko = _defense_eval(d, target, False, card_table.get(attacker_id))
        return d <= 0

    # 主軸ルート（カミツオロチex/オーガポンex＝ex かつ特性持ち）が相手バトル場に
    # 構造的に通らない番か。いしずえのめん117（特性持ちのワザを無効）・
    # イワパレス345（exのワザを無効）などをIDの列挙なしで拾う
    main_route_zero = bool(
        _v10("A2") and opp_active_mon != None
        and _route_zero(Hydrapple_ex, opp_active_mon)
        and _route_zero(Ogerpon_ex, opp_active_mon))

    def _breaker_ready() -> bool:
        """ベンチに「今すぐ打点が通る個体」が居るか（＝主軸切替の受け皿）。"""
        for p in my_state.bench:
            if p == None:
                continue
            for _aid3 in _usable_attacks(p):
                if _atk_effective(_aid3, p, opp_active_mon) > 0:
                    return True
        return False

    # 主軸が塞がっている番の内訳（切替の受け皿があるか）。無ければ「壁を見抜いても
    # 打つ手が無い」＝A2-cのエネ再配分が必要、という診断になる
    if main_route_zero and context == SelectContext.MAIN:
        battle_stats["a2_main_blocked_dec"] += 1
        if not _breaker_ready():
            battle_stats["a2_blocked_no_breaker"] += 1

    _PLAN_K_FIELDS = ("kind", "target_serial", "target_pos", "target_id",
                      "attacker_serial", "attacker_id", "attack_id", "needs_boss",
                      "needs_retreat", "need_cost", "damage", "requires", "turn_no")

    def _plan_k_snapshot():
        return {f: getattr(plan_k, f) for f in _PLAN_K_FIELDS}

    def _plan_k_restore(snap):
        for f, v in snap.items():
            setattr(plan_k, f, v)

    def compute_plan():
        """[F1/R1] 新情報が出た世代でだけ計算し、それ以外は前回の結論を再利用する。

        §1-1「手貼り・じゅくせいチャージ・にげる・進化の実行後は再計画しない
        （新情報を生まない）」を**構成上**保証するラッパ。世代が同じ間は
        前回の plan_k をそのまま復元するので、無情報での乗り換えは起こり得ない。
        """
        if _f1_on("R1F"):
            _cache = _f1.get("plan_cache")
            if _cache is not None and _cache[0] == _f1.get("gen", 0):
                _plan_k_restore(_cache[1])
                return
        _compute_plan_raw()
        _f1["plan_cache"] = (_f1.get("gen", 0), _plan_k_snapshot())

    def _compute_plan_raw():
        """1手詰み（今ターンKO）→ 無ければ2手詰み（準備→次ターン ボス+KO）。"""
        plan_k.reset()
        # [F1/R1] コミット対象が場から消えた/期限切れなら中断（浮気ではなく失効）。
        # serial追随: 相手の進化でserialが変わった場合もここで拾って落とす
        _cm0 = _f1.get("commit")
        if _cm0:
            _alive = {int(getattr(q, "serial", 0) or 0) for q in opp_cards}
            if _cm0["target"] not in _alive:
                _f1_commit_done("target_gone", my_turn_no)
            elif my_turn_no - _cm0["turn"] > 2:
                _f1_commit_done("expired", my_turn_no)
        if not opp_cards:
            return
        me = None
        for p in my_state.active:
            if p != None:
                me = p
        my_bench_n = len(my_state.bench)

        # --- 今ターン打点を出せる個体（バトル場＋にげて出せるベンチ） ---
        cands = []            # (attacker, 自場の草entries, ベンチ由来か)
        if me != None:
            cands.append((me, grass_provided, False))
            rc = int(card_table[me.id].retreatCost or 0)
            if can_switch and provided_count(me) >= rc:
                # にげるコストは実カード単位で捨てる（おいしげる下は1枚で2個分）
                lost = (-(-rc // grass_mult) * grass_mult) if rc > 0 else 0
                for p in my_state.bench:
                    if p != None:
                        cands.append((p, max(0, grass_provided - lost), True))

        best = None
        for pos, target in enumerate(opp_cards):
            is_bench = pos > 0
            # シールド中の対象は _defense_eval が 0ダメ/can_ko=False を返すので
            # ここでの明示スキップは不要（案1の _dodging を A2 で統合した）
            for attacker, gfield, from_bench in cands:
                acd = card_table.get(attacker.id)
                for aid in _usable_attacks(attacker):
                    snipe = (aid == ATK_CRUEL_ARROW)
                    if is_bench and not snipe and boss_in_hand < 1:
                        continue          # ベンチにはボスかクルーエルアローでしか届かない
                    bench_hit = is_bench and snipe
                    raw = _atk_dmg(aid, attacker, target, gfield, my_bench_n)
                    dmg = _wr_dmg(raw, attacker.id, target, bench_hit)
                    dmg, can_ko = _defense_eval(dmg, target, bench_hit, acd)
                    if not can_ko or dmg < target.hp:
                        continue
                    needs_boss = is_bench and not snipe
                    pc = prize_count(target, True)
                    sc = pc * 1000 + pokemon_score(target, True)
                    if my_prize_left <= pc:
                        sc += 100000      # 取り切り（この1体で勝ち）
                    if not needs_boss:
                        sc += 300         # ボス温存を優先
                    if not from_bench:
                        sc += 200         # にげる（エネ損失）を避ける
                    # [F1/R1] 乗り換えマージン: ターン跨ぎコミットの対象を狙う手には
                    # |現行プラン評価|×margin の優位を与える。挑戦プランはこれを
                    # 超えないと乗り換えられない＝「僅差なら現行維持」(§1-2-1)。
                    # 取り切り(+100000)は桁が違うので自動的に例外として即乗換になる
                    # （§1-2-2「確定リーサルはマージンなしで即乗り換え」）
                    _cm = _f1.get("commit")
                    if (_cm and _f1_on("R1C")
                            and int(getattr(target, "serial", 0) or 0) == _cm["target"]):
                        sc += int(abs(_cm["value"]) * _F1_MARGIN) + 1
                    if best is None or sc > best[0]:
                        best = (sc, target, pos, attacker, aid, needs_boss, from_bench, dmg)
        if best is not None:
            _sc, target, pos, attacker, aid, needs_boss, from_bench, dmg = best
            # [F1/R1] コミットの決着: 対象が一致すれば「完遂」、別対象を選んだなら
            # 「乗り換え」。完遂率（機構ゲート 21%→60%）の母数と分子はここで確定する
            _cm = _f1.get("commit")
            if _cm:
                _tser = int(getattr(target, "serial", 0) or 0)
                if _tser == _cm["target"]:
                    _f1_commit_done("executed", my_turn_no)
                elif my_prize_left <= prize_count(target, True):
                    _f1["lethal_override"] += 1
                    _f1_commit_done("lethal_override", my_turn_no)
                elif my_turn_no == _cm["turn"] and not needs_boss:
                    # [F1/R1] **宣言ターン内は解決しない**。2手詰みは「今準備して
                    # 次ターン取る」宣言なので、同じ番に別対象の1手詰みが見つかっても
                    # それは浮気ではない（準備が実って前倒しになっただけ）。
                    # ただしボスを使う手は資源を食い潰すので中断扱いにする
                    pass
                elif not _f1.get("had_info", True):
                    # [F1/R1] 新情報が無い番は乗り換えない（§1-1の規律を構成で保証）。
                    # 機構ゲート「無情報時のプラン乗り換え回数=0」はここで担保される
                    _f1["no_info_keep"] = _f1.get("no_info_keep", 0) + 1
                else:
                    _f1["info_switch"] = _f1.get("info_switch", 0) + 1
                    _f1_commit_done("switched", my_turn_no)
            a = attack_table.get(aid)
            plan_k.kind = "one_step_kill"
            plan_k.target_serial = int(getattr(target, "serial", 0) or 0)
            plan_k.target_pos = pos
            plan_k.target_id = int(target.id)
            plan_k.attacker_serial = int(getattr(attacker, "serial", 0) or 0)
            plan_k.attacker_id = int(attacker.id)
            plan_k.attack_id = int(aid)
            plan_k.needs_boss = bool(needs_boss)
            plan_k.needs_retreat = bool(from_bench)
            plan_k.need_cost = 0
            plan_k.damage = int(dmg)
            plan_k.turn_no = my_turn_no
            req = ["attack:%d" % aid]
            if needs_boss:
                req.insert(0, "boss")
            if from_bench:
                req.insert(0, "retreat")
            plan_k.requires = req
            _declare(target)
            return

        # --- 2手詰み: 今ターン準備（エネ/進化）→ 次ターン ボス+KO ---
        # [F1] R1コミット規律付きで復活（ユーザー確定 2026-08-07）。
        # 宣言したら _f1["commit"] に載せ、翌ターン以降は乗換マージンで守る。
        if not PLAN_TWO_STEP:
            return
        if boss_in_hand < 1 or len(opp_cards) < 2:
            return
        # 今ターン中に場へ増やせる草の枚数（手貼り1＋みどりのまい＋じゅくせいチャージ）
        gain = min(hand_grass, 1 + field_counts[Ogerpon_ex] + field_counts[Hydrapple_ex])
        grass_cards = grass_provided // grass_mult if grass_mult else grass_provided
        # 次ターンおいしげるが立つか（=草エネ1枚が2個分になり打点がほぼ倍）
        meg_next = meganium_up or (
            (field_counts[Bayleef] >= 1 and hand_ids.count(Meganium) >= 1)
            or (forest_up and field_counts[Chikorita] >= 1
                and hand_ids.count(Bayleef) >= 1 and hand_ids.count(Meganium) >= 1))
        mult_next = 2 if meg_next else 1
        field_next = (grass_cards + gain) * mult_next

        futures = []          # (個体, 次ターンのカードID, 自身のentries, 必要な進化)
        for p, _is_active in own_mons:
            cards_on = (grass_entries(p) // grass_mult) if grass_mult else grass_entries(p)
            on_next = (cards_on + gain) * mult_next
            futures.append((p, int(p.id), on_next, None))
            if p.id == Dipplin and hand_ids.count(Hydrapple_ex) >= 1:
                futures.append((p, Hydrapple_ex, on_next, "evolve:hydrapple"))
            elif p.id == Bayleef and hand_ids.count(Meganium) >= 1:
                futures.append((p, Meganium, on_next, "evolve:meganium"))

        best2 = None
        for pos, target in enumerate(opp_cards):
            if pos == 0:
                continue          # ボスで呼ぶプラン＝ベンチ対象のみ
            for p, fid, entries, req_evo in futures:
                cd = card_table.get(fid)
                if cd is None:
                    continue
                for aid in (cd.attacks or []):
                    a = attack_table.get(aid)
                    if a is None or aid == ATK_CRUEL_ARROW:
                        continue
                    if not _cost_ok(list(a.energies), [1] * entries):
                        continue
                    raw = _atk_dmg(aid, p, target, field_next, len(my_state.bench), entries)
                    dmg = _wr_dmg(raw, fid, target, False)
                    dmg, can_ko = _defense_eval(dmg, target, False, card_table.get(fid))
                    if not can_ko or dmg < target.hp:
                        continue
                    pc = prize_count(target, True)
                    sc = pc * 1000 + pokemon_score(target, True)
                    if my_prize_left <= pc:
                        sc += 100000
                    if req_evo is None:
                        sc += 200
                    if best2 is None or sc > best2[0]:
                        best2 = (sc, target, pos, p, fid, aid, req_evo, entries, dmg)
        if best2 is None:
            return
        _sc, target, pos, p, fid, aid, req_evo, entries, dmg = best2
        a = attack_table.get(aid)
        plan_k.kind = "two_step_kill"
        plan_k.target_serial = int(getattr(target, "serial", 0) or 0)
        plan_k.target_pos = pos
        plan_k.target_id = int(target.id)
        plan_k.attacker_serial = int(getattr(p, "serial", 0) or 0)
        plan_k.attacker_id = int(fid)
        plan_k.attack_id = int(aid)
        plan_k.needs_boss = True
        plan_k.needs_retreat = False
        plan_k.need_cost = max(0, len(a.energies) - provided_count(p))
        plan_k.damage = int(dmg)
        plan_k.turn_no = my_turn_no
        req = ["boss", "attack:%d" % aid]
        if gain > 0:
            req.append("energy:%d" % gain)
        if req_evo:
            req.append(req_evo)
        plan_k.requires = req
        _declare(target)
        # [F1/R1] ターン跨ぎコミットに載せる。以後この目標は、挑戦プランが
        # |評価|×margin を超えるまで（＝僅差では）乗り換えられない
        _f1_commit_declare(plan_k.target_serial, plan_k.target_id,
                           plan_k.attacker_serial, plan_k.attack_id,
                           float(_sc), my_turn_no,
                           _f1_plan_confidence(_f1["opp_hand"]))

    def _declare(target) -> None:
        """達成率の追跡登録（宣言ターンから2自ターン以内のKOを達成とみなす）。

        宣言そのものは別行にしない（analyze_plan_quality.py は plan 非nullの行を
        すべて「決定」として数えるため、宣言行を足すと遵守率の分母が歪む）。
        宣言内容は各MAIN決定行の plan/goal/requires にそのまま載っている。
        """
        s = int(getattr(target, "serial", 0) or 0)
        if not s or s in plan_declared:
            return
        plan_declared[s] = {"kind": plan_k.kind, "turn": my_turn_no,
                            "id": int(target.id), "game": _plan_game_id,
                            "hp": int(target.hp), "damage": plan_k.damage}

    # [PLAN] 宣言済みゴールの達成/期限切れ判定（自ターンが変わった時に1回）。
    # 出力行は decision/action_kind を null にして「決定ではない」ことを明示する
    # （共通集計スクリプトの規約: achieved フィールドが達成率の母数）
    if _PLAN_LOG_PATH and turn_changed and plan_declared:
        _alive = {int(getattr(q, "serial", 0) or 0) for q in opp_cards}
        for _s in list(plan_declared.keys()):
            _d = plan_declared[_s]
            _done = _s not in _alive
            if _done or my_turn_no - _d["turn"] > 2:
                _plan_log_write({"game": _plan_game_id, "turn": int(state.turn),
                                 "decision": None, "plan": _d["kind"],
                                 "goal": "serial:%d" % _s, "requires": [],
                                 "action_kind": None, "action": _d["id"],
                                 "achieved": bool(_done), "consistent": bool(_done),
                                 "relevant": False,
                                 "note": "achieved" if _done else "expired",
                                 "turns_taken": my_turn_no - _d["turn"],
                                 "target_hp": _d["hp"], "plan_damage": _d["damage"]})
                del plan_declared[_s]

    # ---- 攻撃計画 ----
    global can_switch, can_attack, can_main_attack

    def main_option_proc():
        """攻撃対象・ボスの指令の呼び出し対象の計画。

        みつあめストームはバトル場にしか届かないため、
        plan_a.attack = KOできる相手（0=バトル場, i+1=ベンチi）を立て、
        ベンチ対象なら呼び出し札の使用価値を引き上げる。
        """
        global can_switch, can_attack, can_main_attack
        can_switch = False
        can_attack = False
        can_main_attack = False
        for o in select.option:
            if o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == ATK_SYRUP_STORM:
                    can_main_attack = True

        plan_a.attack = -1
        best = 0
        cards = [op_state.active[0]] if op_state.active and op_state.active[0] != None else []
        cards += list(op_state.bench)
        if not cards:
            return
        remain_prize = len(my_state.prize)
        _me_now = (my_state.active[0]
                   if (my_state.active and my_state.active[0] != None) else None)
        for i, p in enumerate(cards):
            if not can_main_attack:
                dmg = 0
            elif _v10("A2") and _me_now != None:
                # [A2-b] legacy のボス呼び出し先評価も防御適用後の実効打点で見る。
                # ここが素点のままだと「シールド/無効の相手を偽リーサルと誤認して
                # ボスを切り、0ダメで殴る」という基線割れが残る（要件§10-2 A2）
                dmg = _atk_effective(ATK_SYRUP_STORM, _me_now, p, False)
            else:
                dmg = effective_damage(syrup_damage, p)
            if dmg <= 0:
                continue
            if p.hp <= dmg:
                score = 10000 + pokemon_score(p, True)
                if remain_prize <= prize_count(p, True):
                    score = 50000  # 取り切り
            else:
                score = int(pokemon_score(p, True) * min(1.0, dmg / max(1, p.hp))) - 500
            if score > best:
                best = score
                plan_a.attack = i

        # [PLAN] 詰みプランがあれば呼び出し対象をプランで上書きする。
        #   - 1手詰み: ボスが要るならその対象、要らないなら 0（バトル場を殴る）
        #   - 2手詰み: 今ターンはボスを使わない（0 = 呼び出しプラン無し）
        # みつあめ専用だった従来のKO算術を全アタッカーへ広げたのはここ
        # （legacy側の「KO不成立でも部分打点で呼ぶ」挙動はそのまま温存し、
        #  プランが立った時だけ上書きする＝KOゲートは維持）。
        compute_plan()
        plan_a.legacy_attack = plan_a.attack      # [A3] 上書き前の legacy 値を保存
        if plan_k.kind == "one_step_kill":
            if plan_k.needs_boss:
                plan_a.attack = plan_k.target_pos
            elif not _v10("A3") or plan_k.target_pos == 0:
                # バトル場を殴って詰む番: ボスで対象を引っ込めると詰みが壊れる
                plan_a.attack = 0
            # [A3] ベンチ狙撃（クルーエルアロー）で詰む番はボスがプランを壊さない。
            # legacy の呼び出し先評価をそのまま残す
        elif plan_k.kind == "two_step_kill":
            plan_a.attack = 0

    # ---- 手札スコア（サーチ選択・捨て札選択の共通評価） ----
    can_ev_applin = can_evolve_now(Applin)
    can_ev_dipplin = can_evolve_now(Dipplin)
    can_ev_chikorita = can_evolve_now(Chikorita)
    can_ev_bayleef = can_evolve_now(Bayleef)

    hydrapple_targets = field_counts[Hydrapple_ex]
    line_basics = field_counts[Applin] + field_counts[Dipplin] + field_counts[Hydrapple_ex]
    meg_basics = field_counts[Chikorita] + field_counts[Bayleef] + field_counts[Meganium]

    support_count = 0
    no_draw = (my_state.deckCount <= 8)

    def hand_score(id: int, ignore_count: bool):
        score = 0
        if id == Applin:
            # カミツオロチexライン: 2ライン目まで展開したい（主砲2枚・中継2枚）
            if line_basics >= 2:
                score = 800
            else:
                score = 18000
        elif id == Dipplin:
            # 「場or手札にカジッチュ」があれば森ターンの連続進化パーツとして先読み確保
            if hydrapple_targets == 0 and (can_ev_applin
                    or field_counts[Applin] + hand_counts[Applin] >= 1):
                score = 21000
            elif can_ev_applin:
                score = 12000
            else:
                score = 3000
        elif id == Hydrapple_ex:
            if hydrapple_targets >= 2:
                score = UNNECESSARY
            elif can_ev_dipplin:
                score = 33000
            elif field_counts[Dipplin] + hand_counts[Dipplin] >= 1:
                score = 30000  # 森ターンの連続進化で即着地できる
            else:
                score = 4000
        elif id == Chikorita:
            if _o("I"):
                # メガニウムライン1本制限（おいしげる非重複・ユーザーレビュー）
                if meganium_up or meg_basics >= 1:
                    score = 500
                else:
                    score = 17000
            elif meg_basics >= 2 or meganium_up:
                score = 600
            else:
                score = 17000
        elif id == Bayleef:
            if meganium_up:
                score = 1500
            elif can_ev_chikorita or field_counts[Chikorita] + hand_counts[Chikorita] >= 1:
                score = 20000
            else:
                score = 2500
        elif id == Meganium:
            if meganium_up:
                score = 1200  # 2体目: おいしげるは重複しないが壁/ソーラービーム
            elif can_ev_bayleef:
                score = 34000  # おいしげる成立は打点の生命線
            elif (field_counts[Bayleef] + hand_counts[Bayleef]
                  + field_counts[Chikorita] + hand_counts[Chikorita] >= 1):
                score = 31000  # 森ターンの連続進化で即着地できる
            else:
                score = 5000
        elif id == Ogerpon_ex:
            # みどりのまい機体: 2体まで積極確保、3体目は状況次第
            if field_counts[Ogerpon_ex] == 0:
                score = 22000
            elif field_counts[Ogerpon_ex] == 1:
                score = 16000
            elif field_counts[Ogerpon_ex] == 2:
                score = 2000
            else:
                score = 100
        elif id == Celebi:
            # 初動サーチ要員。序盤のみ価値
            if field_counts[Celebi] == 0 and my_turn_no <= 2:
                score = 15000
            else:
                score = 50
        elif id == Fezandipiti_ex:
            if pre_ko:
                score = 50000
            elif prize_diff <= -2:
                score = 5
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
            else:
                score = 40
        elif id == Meowth_ex:
            if support_count > hand_counts[Boss_Orders]:
                score = 5
            elif state.supporterPlayed:
                score = 40
            else:
                score = 30000
        elif id == Basic_Grass:
            # エネは常に価値がある（場の草エネ数=打点）。加速の弾が切れている時ほど高評価
            if hand_grass == 0:
                score = 14000
            elif hand_grass <= 2:
                score = 9000
            else:
                score = 4000
        elif id == Bug_Catching_Set:
            score = 100  # PLAY側で評価。手札保持価値は低め
        elif id == Ultra_Ball:
            score = 70
        elif id == Terastal_Orb:
            if field_counts[Ogerpon_ex] >= 2 or deck_counts[Ogerpon_ex] == 0:
                score = 10
            else:
                score = 90
        elif id == Poke_Pad:
            score = 80
        elif id == Night_Stretcher:
            best = 0
            for i in discard_counts:
                if discard_counts[i] >= 1:
                    ct = card_table[i].cardType
                    if ct == CardType.POKEMON or ct == CardType.BASIC_ENERGY:
                        best = max(best, hand_score(i, ignore_count))
            score = min(best, 20000) // 200
        elif id == Unfair_Stamp:
            score = 120
        elif id == Watchtower:
            score = 130
        elif id == Boss_Orders:
            # [A3] hand_score は「今切るか」ではなく**手札に持つ価値**であり、
            # DISCARD（-hand_score）・TO_DECK・ハイパーボールのコスト選択にも効く。
            # 案1はプランがボスを要求しない番に一律 400 まで落としていたため、
            # 詰みが立った番にボスが捨て札へ流れ、以後のボス実行そのものが
            # 消えていた（リプレイ18本で実行6回・archaludon -2.24pt）。
            # 「今切らない」制御は PLAY 側（boss_play_blocked）だけで行い、
            # 保持価値は legacy の呼び出し先評価に戻す。
            _boss_atk = plan_a.legacy_attack if _v10("A3") else plan_a.attack
            if plan_k.kind == "one_step_kill" and plan_k.needs_boss:
                score = PLAN_BOSS_HAND   # [PLAN] plan_close帯: 取り切りのボスは最優先
            elif plan_k.kind == "two_step_kill" and not _v10("A3"):
                score = 400              # [PLAN] 次ターンの詰みに使うので今は温存
            elif _boss_atk > 0:
                score = 60000
            elif (_o("P") and my_prize_left <= 2
                  and any(len(p.energies) == 0 for p in op_state.bench)):
                # 要素P-1 攻撃的クロージングボス: 残り2枚以下ならリーリエ(45000)より
                # 優先でエネ0の相手を縛る（Coronel実測: 残2枚で使用率3.3倍・変換41%容認）
                score = 46000
            elif (_o("M") and my_prize_left <= 2
                  and any(len(p.energies) == 0 for p in op_state.bench)):
                # 要素M ロックボス: 残り2枚以下・KOプラン無しでも、エネ0の相手を
                # 縛って時間を稼ぐ（Lillie 45000がある番はそちらが優先される控えめ設定）
                score = 22000
            else:
                score = 400
        elif id == Lillie_Determination:
            if not ignore_count or support_count == 0:
                score = 45000
        elif id == Judge:
            if not ignore_count or support_count == 0:
                if (_o("P") and len(op_state.prize) <= 2
                        and getattr(op_state, "handCount", 5) >= 4):
                    # 要素P-2: 相手がクロージング圏＋手札豊富なら4枚に流して妨害
                    score = 21000
                elif prize_diff >= 2:
                    score = 20000
                else:
                    score = 3000
        elif id == Ciphermaniac:
            # 暗号マニアの解読: 山札から2枚選んで山上へ（次の2ドローを確定）。
            # 要素R: 進化ラインが欠けている番は本家ヒカリと同条件・同優先度で
            # 「ラインの欠けピースを山上に積む」修復札として使う
            if not ignore_count or support_count == 0:
                if _o("R"):
                    missing_line = ((deck_counts[Meganium] >= 1 and not meganium_up
                                     and field_counts[Bayleef] + hand_counts[Bayleef] == 0)
                                    or (deck_counts[Hydrapple_ex] >= 1 and hydrapple_targets == 0
                                        and field_counts[Dipplin] + hand_counts[Dipplin] == 0))
                    score = 46000 if missing_line else 2500
                else:
                    score = 2500
        elif id == Lana_Aid:
            if not ignore_count or support_count == 0:
                targets = 0
                for i in discard_counts:
                    if discard_counts[i] >= 1:
                        ct = card_table[i].cardType
                        if ct == CardType.BASIC_ENERGY:
                            targets += discard_counts[i]
                        elif ct == CardType.POKEMON and not card_table[i].ex:
                            targets += discard_counts[i]
                if targets >= 3 and my_turn_no >= 4:
                    score = 21000
                else:
                    score = 200
        elif id == Vitality_Forest:
            # ときをめぐる/サーチでの確保価値。場に無く手札にも無ければ生命線
            if not forest_up and hand_counts[Vitality_Forest] == 0:
                score = 25000
            else:
                score = 150

        if not ignore_count and hand_counts[id] > 0:
            if id == Basic_Grass:
                score -= 200  # 2枚目以降のエネはわずかに減点（サーチ枠を空ける）
            else:
                score -= 100000
        return score

    # ---- エネルギー装着先スコア ----
    def attach_score(attach_id: int, pokemon: Pokemon, active: bool) -> int:
        """基本草の付け先（手貼り/じゅくせいチャージ共通）。

        方針: 場の草エネ総数=打点なので「毎ターン必ずどこかへ貼る」。
        付け先は 主砲(カミツオロチex) > オーガポンex > メガニウム >
        カミッチュ(進化先が主砲) > その他。倒されそうな個体・セレビィには貼らない。
        """
        if card_table[attach_id].cardType == CardType.TOOL:
            return 60000 + (1000 if active else 0)
        # [PLAN] plan_close帯: プランのアタッカーがワザコスト未充足なら最優先で埋める
        # （要素Cの主砲33000/オーガポン30000より上。充足済みなら発火しない）
        if (plan_k.kind and plan_k.need_cost > 0 and plan_k.attacker_serial
                and int(getattr(pokemon, "serial", 0) or 0) == plan_k.attacker_serial):
            return PLAN_ATTACH
        # [A2-c] 主軸が構造的に0ダメの番だけ、**打点が実際に通るルート**へエネを回す。
        # 実測（対kangaskhan 40戦）: 主軸が塞がれた決定1,083回のうち849回(78%)は
        # ベンチに「今打点が通る個体」が1体も居らず、0ダメ検知が空回りしていた。
        # 平常時の貼り先序列（要素C・+3.02pt検証済み）には一切触れず、
        # 壁が立っている番の未充足アタッカーだけを 要素Cの主砲33000 の上へ出す。
        # 安全弁: 主砲が自分のワザコストをまだ満たしていない番は回さない（壁は
        # いずれ退く／みつあめ打点は場全体の草を数えるので、主砲を飢えさせるのが
        # 最大の副作用）。主砲が1体でも起動済みなら余剰を受け皿へ回す
        if (_v10("A2C") and main_route_zero and opp_active_mon != None
                and (active_ready or bench_attacker)
                and not _route_zero(pokemon.id, opp_active_mon)):
            _need = None
            _cd = card_table.get(pokemon.id)
            for _aid4 in ((_cd.attacks if _cd is not None else None) or []):
                _a4 = attack_table.get(_aid4)
                if _a4 is None:
                    continue
                if _atk_effective(_aid4, pokemon, opp_active_mon) < 50:
                    continue        # 通っても微打点のワザにエネを積まない
                _c = len(_a4.energies)
                if _need is None or _c < _need:
                    _need = _c
            if _need is not None and provided_count(pokemon) < _need:
                battle_stats["a2c_attach_redirect"] += 1
                return PLAN_ATTACH - 500      # 33500: 要素Cの主砲33000より上
        pid = pokemon.id
        pv = provided_count(pokemon)
        if _o("C"):
            # 要素C: コスト充足優先＋過積載回避。
            # 攻撃コスト（みつあめ2/まんよう草3/ソーラービーム4）を満たすまでは
            # 最優先で埋め、充足後は「積むほど減点」で場全体へ分散する。
            # 全スコアをリーリエ(10500)より上に保ち「貼ってから撃つ」順序は維持。
            need = {Hydrapple_ex: 2, Ogerpon_ex: 3, Meganium: 4, Dipplin: 1}.get(pid)
            if pid == Celebi:
                if _o("K"):
                    # 序盤バトル場のセレビィには最優先で付け「ときをめぐる」を撃つ。
                    # それ以外では付けない（ユーザーレビュー）
                    if active and my_turn_no <= 2 and pv == 0:
                        return 35000
                    return 11000
                return 11200 if (my_turn_no <= 1 and pv == 0) else 11050
            if need is not None and pv < need:
                score = 33000 if pid == Hydrapple_ex else 30000 if pid == Ogerpon_ex else 24000
                if opp_active_immune and pid == Meganium:
                    score = 31000
                return score
            # 要素N: 次の一撃で落ちるバトル場ポケモンへの銀行貼りは最下位へ
            # （コスト充足貼りは上で通している=撃ってから死ぬ分は損でない）
            if active and next_turn_doomed(pokemon):
                return 11010
            # コスト充足済み or コスト不要: 分散バンク（少ないほど高評価）
            score = 14000 - min(pv, 5) * 600
            if pid == Ogerpon_ex:
                score += 400   # tera=ベンチ被弾なしのバンク
            elif pid == Hydrapple_ex and active:
                score -= 800   # バトル場の主砲への過積載は最も危険
            elif pid in (Applin, Chikorita):
                score -= 1500  # 低HPたねは狙撃で消えやすい
            return max(score, 11100)
        if pid == Hydrapple_ex:
            score = 30000
            if pv < 2:
                score += 3000  # みつあめストーム起動を最優先
        elif pid == Ogerpon_ex:
            score = 26000
            if grass_entries(pokemon) < 3:
                score += 1000  # まんようしぐれ圏へ
        elif pid == Meganium:
            # 完封壁対面では非exのソーラービーム(草草無無140)が唯一級の打点
            if opp_active_immune and pv < 4:
                score = 28000
            else:
                score = 20000  # ソーラービーム140の予備砲
        elif pid == Dipplin:
            score = 18000  # 進化すれば主砲のエネになる
        elif pid == Applin:
            score = 12000
        elif pid == Bayleef:
            # 完封壁対面では非exのつきとばす(草無50+強制入替)で壁をどかす
            if opp_active_immune and pv < 2:
                score = 27000
            else:
                score = 11000
        elif pid == Chikorita:
            score = 11000
        elif pid == Meowth_ex or pid == Fezandipiti_ex:
            # 無色ワザ持ち。縛られ時の脱出/クルーエルアロー用は控えめに許可
            score = 8000
        elif pid == Celebi:
            if _o("K") and active and my_turn_no <= 2 and pv == 0:
                score = 25000
            else:
                score = 4000 if my_turn_no <= 1 and pv == 0 else 1000
        else:
            score = 2000
        return score

    # ---- 特性スコア ----
    def ability_score(card_id: int) -> int:
        if card_id == Ogerpon_ex:
            # みどりのまい: ドローが付くので毎ターン全機使う。手貼り判断より先。
            # ドローは強制のためLO安全弁（山残3以下は使わない）
            if my_state.deckCount <= 3:
                return -1
            hyd_need = max((2 - provided_count(p) for p, _ in own_mons
                            if isinstance(p, Pokemon) and p.id == Hydrapple_ex),
                           default=0)
            if _o("Q2") and 1 <= hand_grass <= 2 and hyd_need >= hand_grass:
                # 要素Q2: 手持ちの草を全て主砲に回さないと起動しない番は道を譲る
                return 32500
            if _o("Q") and hand_grass == 1 and hyd_need >= 1:
                # 要素Q(採用済み): 最後の1枚の草は主砲カミツオロチの起動へ
                # （じゅくせい43000/コスト充足手貼り33000より下げて道を譲る）
                return 32500
            return 47000 if hand_grass >= 1 else -1
        if card_id == Hydrapple_ex:
            # じゅくせいチャージ: 毎ターン使う（エネ加速+回復30・ドロー無し=LO無関係）
            if hand_grass < 1:
                return -1
            if _o("H") and any(dmg_counters(p) >= 1 for p, _ in own_mons):
                return 48000  # 被弾個体がいる番は みどりのまい(47000)より先に回復
            return 43000
        if card_id == Fezandipiti_ex:
            if my_state.deckCount <= 3:
                return -1
            if pre_ko and stamp_pending:
                # スタンプ(29000)を先に切ってから3ドロー（引いた札を山に流さない）
                return 28000
            return 49000 if pre_ko else -1
        if card_id == Meowth_ex:
            return 42000  # おくのてキャッチ（出た時のみ提示される想定）
        if no_draw:
            return -1
        return 20000

    global use_support
    # [A3] 「このターンはボスを切らない」判定。詰みプランがボスで壊れる番だけ真。
    #   - one_step_kill でバトル場を殴って詰む番: ボスで対象が引っ込むと詰みが消える
    #   - two_step_kill: 次ターンのために温存（既定OFFなので通常は発火しない）
    # 案1は「プランがボスを要求しない番」を一律に抑止していた（プランが立つ番の
    # ボスが広く死ぬ）。ここを最小範囲に絞るのが A3。
    boss_play_blocked = False
    if context == SelectContext.MAIN:
        main_option_proc()
        boss_play_blocked = (
            plan_k.kind == "two_step_kill"
            or (plan_k.kind == "one_step_kill" and not plan_k.needs_boss
                and (plan_k.target_pos == 0 or not _v10("A3"))))
        use_support = 0
        if not state.supporterPlayed:
            support_score = 0
            for o in select.option:
                if o.type == OptionType.PLAY:
                    card = get_card(obs, AreaType.HAND, o.index, state.yourIndex)
                    if card.id == Boss_Orders and boss_play_blocked:
                        # [A3] 切らないと決めたボスは use_support の競争から外す。
                        # 外さないと hand_score 60000 で最優先サポートに選ばれ、
                        # PLAY側で -1 になって**その番のサポートが1枚も出ない**
                        continue
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        score = hand_score(card.id, True)
                        if support_score < score:
                            support_score = score
                            use_support = card.id

    # 要素U: みつあめで相手バトル場を今KOできる番か（サーチ札温存の判定。
    # can_main_attack/plan はMAINで更新され、PLAY選択肢はMAINにしか出ない）
    ko_now = (can_main_attack and opp_active_mon != None
              and effective_damage(syrup_damage, opp_active_mon) >= opp_active_mon.hp)

    hand_scores = []
    negative_hand_count = 0
    for card in my_state.hand:
        score = hand_score(card.id, False)
        hand_scores.append(score)
        if score < 0:
            negative_hand_count += 1
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    # アンフェアスタンプをこの番に切る予定か（レビュー確定4件の順序制御の要）。
    # スタンプは自分の手札も山に流すため、(a)手札→盤面の変換(ベンチ出し/進化/
    # コスト充足貼り/ボス)はスタンプより先、(b)純ドロー(さかてにとる)や
    # 手札に戻す系(スイレン)・山上細工(暗号マニア)はスタンプ後/中止、の順序に揃える
    stamp_pending = (hand_counts[Unfair_Stamp] >= 1 and pre_ko
                     and not no_item and not no_draw
                     and (prize_diff >= 1 or negative_hand_count >= 2 or hand_n <= 4
                          or (_o("P") and len(op_state.prize) <= 2)))

    effect_card_id = 0 if select.effect == None else select.effect.id
    context_card_id = 0 if select.contextCard == None else select.contextCard.id

    # ---- スタジアム設置スコア ----
    # 活力の森: 「出した番の進化」を解禁してから進化させる順序が肝。
    # 場に無く、今ターン進化させたい草がいる（or 手札に進化ラインがある）なら
    # たね出し(50000台)より先に張る。
    fresh_evolvable = False
    for p, _ in own_mons:
        if p.appearThisTurn and card_table[p.id].energyType == 1:
            nid = {Applin: Dipplin, Dipplin: Hydrapple_ex,
                   Chikorita: Bayleef, Bayleef: Meganium}.get(p.id)
            if nid and (hand_counts[nid] >= 1):
                fresh_evolvable = True
    hand_has_chain = ((hand_counts[Applin] >= 1 and hand_counts[Dipplin] >= 1)
                      or (hand_counts[Chikorita] >= 1 and hand_counts[Bayleef] >= 1)
                      or (hand_counts[Dipplin] >= 1 and hand_counts[Hydrapple_ex] >= 1)
                      or (hand_counts[Bayleef] >= 1 and hand_counts[Meganium] >= 1))
    # 要素J用の厳密判定: 「この番、森を張れば実際に進化まで繋がるか」
    #   a) 出したばかりの草の進化先が手札にある（fresh_evolvable）
    #   b) 手札に「たね+その進化先」のペアがあり、ベンチに置く枠もある
    #      （ベイリーフ+メガニウム等の中間ペアは進化元が場に居なければ繋がらないので数えない）
    chain_strict = (fresh_evolvable
                    or (len(my_state.bench) < 5
                        and ((hand_counts[Applin] >= 1 and hand_counts[Dipplin] >= 1)
                             or (hand_counts[Chikorita] >= 1 and hand_counts[Bayleef] >= 1
                                 and not (_o("I") and (meganium_up or meg_basics >= 1))))))
    if forest_up:
        forest_play_score = -1
    elif chain_strict if _o("J") else (fresh_evolvable or hand_has_chain):
        forest_play_score = 56000  # たね出しより先に張って同一ターン進化を通す
    elif _o("J"):
        # 進化に繋がらない番は温存（相手に上書きされて1枚損するだけ=ユーザーレビュー）
        forest_play_score = -1
    elif stadium_id != 0:
        forest_play_score = 41000  # 相手スタジアム剥がし
    elif deck_counts[Vitality_Forest] + hand_counts[Vitality_Forest] >= 2:
        forest_play_score = 6000   # replace可能なら軽く置く
    else:
        forest_play_score = 2000

    scores = []
    _setup_dup = defaultdict(int)  # 要素I: 初期ベンチの同名重複制御
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            if context == SelectContext.IS_FIRST:
                # 既定=先攻（ドラパルト要素Gの実測+1.40ptに倣う）。
                # 要素S: 後攻を選ぶ（後攻T1の ときをめぐる 価値を測る）
                score = -1 if _o("S") else 1
            else:
                score = 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card != None:
                energy_count = 0
                hp = 0
                if isinstance(card, Pokemon):
                    energy_count = len(card.energies)
                    hp = card.hp
                if (context == SelectContext.SWITCH
                        or context == SelectContext.TO_ACTIVE
                        or context == SelectContext.SETUP_ACTIVE_POKEMON):
                    if o.playerIndex == my_index:
                        if (_plan_switch_hint and card.serial == _plan_switch_hint
                                and context != SelectContext.SETUP_ACTIVE_POKEMON):
                            # [F1] プランが指定した交代先（にげるの後続文脈）
                            scores.append(100000)
                            continue
                        if context == SelectContext.SETUP_ACTIVE_POKEMON:
                            # 初手バトル場: 非ex優先（序盤の1枚献上プラン）。
                            # セレビィ（T1ときをめぐる・逃1）> チコリータ > カジッチュ
                            if card.id == Celebi:
                                score += 30000
                            elif card.id == Chikorita:
                                score += 14000
                            elif card.id == Applin:
                                score += 9000
                            elif card.id == Ogerpon_ex:
                                score += 8000   # exは2枚献上リスク・エンジン喪失
                            elif card.id == Meowth_ex or card.id == Fezandipiti_ex:
                                score += 2000
                            else:
                                score += 5000
                        else:
                            # 交代/きぜつ後: 準備済みアタッカー最優先
                            # （相手バトル場が完封壁ならexは打点0なので降格）
                            if hydrapple_ready(card):
                                score += 7000 if opp_active_immune else 50000
                            elif ogerpon_ready(card):
                                score += 6000 if opp_active_immune else 40000
                            elif _o("T"):
                                # 要素T 犠打前出し: 準備済みが居ないターンは
                                # 1プライズ・低エネの盾を前に出し、エンジンを晒さない
                                # （Coronel実測: カミッチュ/カジッチュ前出し143場面）
                                pv_t = prize_count(card, False)
                                score += 15000 - pv_t * 4000 - len(card.energies) * 700
                                if card.id == Dipplin:
                                    # 盾進化: 前で耐えて次ターンHP330のカミツオロチへ
                                    score += 5000
                                elif card.id == Meganium:
                                    score -= 20000  # おいしげるは死守
                                elif card.id == Celebi and my_turn_no <= 2:
                                    score += 3000   # 序盤はときをめぐる要員
                                score -= card_table[card.id].retreatCost * 300
                                scores.append(score)
                                continue
                            elif card.id == Hydrapple_ex:
                                score += 20000
                            elif card.id == Ogerpon_ex:
                                score += 15000
                            elif card.id == Celebi and my_turn_no <= 2:
                                score += 12000
                            elif card.id == Meganium:
                                # 完封壁が前なら非exのソーラービーム(140)要員として前へ
                                if opp_active_immune and provided_count(card) >= 4:
                                    score += 18000
                                else:
                                    score -= 8000   # おいしげるはベンチで守る
                            elif card.id == Bayleef:
                                if opp_active_immune and provided_count(card) >= 2:
                                    score += 9500   # 非exのつきとばすで壁をどかす
                                else:
                                    score += 6000   # つきとばす繋ぎ
                            else:
                                score += 1000
                            score -= card_table[card.id].retreatCost * 500
                    else:
                        # 相手側（ボスの指令の対象）
                        if _plan_boss_hint and _plan_boss_hint == o.index + 1:
                            # [F1/R2-1] 列挙器が列の中で内定した呼び出し先
                            score += 200000
                        elif plan_a.attack == o.index + 1:
                            score += 100000
                        elif ((_o("M") or _o("P")) and plan_a.attack <= 0
                              and my_prize_left <= 2):
                            # 要素M ロックボス対象: エネ0・にげる重い・低HPを優先して縛る
                            # （既定の「高エネ高HP優先」はKO狙い用でロックとは真逆）
                            score += (20000 - energy_count * 1500
                                      + card_table[card.id].retreatCost * 800
                                      - hp // 10)
                            scores.append(score)
                            continue
                        else:
                            score += pokemon_score(card, False) // 10
                    score += energy_count * 800
                    score += hp
                elif context == SelectContext.SETUP_BENCH_POKEMON:
                    # 初期ベンチ: 進化元とセレビィ/オーガポンを展開。
                    # ニャースex(おくのてキャッチが消える)/キチキギスexは出さない
                    if card.id in (Applin, Chikorita, Celebi, Ogerpon_ex):
                        score = 1000 + hand_score(card.id, True) // 10
                        if _o("I") and card.id == Chikorita:
                            _setup_dup[Chikorita] += 1
                            # 場（初手バトル場含む）+この選択で1体まで
                            if _setup_dup[Chikorita] >= 2 or field_counts[Chikorita] >= 1:
                                score = -1
                    else:
                        score = -1
                elif context == SelectContext.TO_BENCH or context == SelectContext.TO_HAND:
                    score = hand_score(card.id, False)
                    if (_plan_search_hint and card.id == _plan_search_hint
                            and context == SelectContext.TO_HAND):
                        # [F1/R2-1] プランが「何を取るか」を内定済み＝列の一部。
                        # ここで別の札を取ると、以後の列（進化/貼り）が成立しない
                        score += 100000
                        battle_stats["f1_search_pick_planned"] += 1
                    hand_counts[card.id] += 1
                elif (context == SelectContext.TO_DECK
                      and effect_card_id == Ciphermaniac):
                    # 暗号マニアの解読: 山上に積む2枚 = 次に引きたい札。
                    # hand_counts の逐次加算で同一IDの2枚積みを自動減点（TO_HANDと同機構）。
                    # ※effectゲート必須: 他効果のTO_DECK(手札を山へ戻す系)は「欲しい」の
                    #   逆方向なので、既定スコア0のまま触らない
                    score = hand_score(card.id, False)
                    hand_counts[card.id] += 1
                elif context == SelectContext.ATTACH_TO:
                    # 「どのカードを付けるか」の選択（選択肢=手札側のカード。
                    # v4のアカマツ実測と同じ向き）。うちの装着カードは基本草のみ
                    score = 100 if card.id == Basic_Grass else 10
                elif context == SelectContext.DISCARD:
                    hand_counts[card.id] -= 1
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        support_count -= 1
                    score = -hand_score(card.id, False)
                elif context == SelectContext.ATTACH_FROM:
                    score = attach_score(context_card_id if context_card_id else Basic_Grass,
                                         card, o.area == AreaType.ACTIVE)
                    # じゅくせいチャージ: ダメージを負った個体への回復シナジー
                    if (effect_card_id == Hydrapple_ex and isinstance(card, Pokemon)
                            and dmg_counters(card) >= 1):
                        score += 2500
                    if (_plan_attach_hint and isinstance(card, Pokemon)
                            and card.serial == _plan_attach_hint):
                        # [F1] プランが指定した貼り先（じゅくせいチャージの後続文脈）
                        score += 100000
                elif context in (SelectContext.DAMAGE, SelectContext.EFFECT_TARGET,
                                 SelectContext.DAMAGE_COUNTER,
                                 SelectContext.DAMAGE_COUNTER_ANY):
                    # クルーエルアロー等の対象: KOできる相手 > 高価値
                    if (o.playerIndex != my_index and hp > 0
                            and plan_k.target_serial
                            and int(getattr(card, "serial", 0) or 0) == plan_k.target_serial):
                        score = PLAN_TARGET_PICK  # [PLAN] 詰みプランの対象を最優先
                    elif o.playerIndex != my_index and hp > 0:
                        if hp <= 100:
                            score = 100000 + pokemon_score(card, False)
                        else:
                            score = pokemon_score(card, False)
                    elif hp > 0:
                        score = 10  # 自分側が対象の効果（想定外）は最小限
        elif o.type == OptionType.ENERGY_CARD or o.type == OptionType.ENERGY:
            if o.playerIndex != state.yourIndex:
                if o.area == AreaType.BENCH:
                    score = 20
                else:
                    score = 10
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card != None and card_table[card.id].cardType == CardType.SPECIAL_ENERGY:
                    score += 1
            else:
                # 自分のエネ選択（にげる支払い等）: count最大を選ぶと
                # 捨てるカード枚数が最少（おいしげる下 count=2 が1個で2個分）
                score = 10 + int(getattr(o, "count", 1) or 1)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]
            if card.id == Applin or card.id == Chikorita:
                score = 51000 if card_score > 5000 else 2000
                if _o("I") and card.id == Chikorita and card_score <= 500:
                    score = -1  # 2体目のチコリータは出さない（PLAY経路の漏れ対策）
                if _o("E") and my_turn_no >= 2 and score > 5000:
                    # 進化まで持っていけない番は手札で温存（狙撃の的にしない）
                    next_id = Dipplin if card.id == Applin else Bayleef
                    can_chain = ((forest_up or hand_counts[Vitality_Forest] >= 1)
                                 and hand_counts[next_id] >= 1)
                    starving = (len(my_state.bench) <= 1 or len(own_mons) <= 2)
                    if not can_chain and not starving:
                        score = 800
            elif card.id == Celebi:
                score = 49000 if card_score > 5000 else -1
            elif card.id == Ogerpon_ex:
                if card_score > 5000:
                    score = 48000
                elif card_score >= 1000:
                    # 要素L: ベンチ最終枠は3体目以降のオーガポンで埋めず、
                    # キチキギス/ニャースを出す猶予として温存（ユーザーレビュー）
                    if _o("L") and len(my_state.bench) >= 4:
                        score = -1
                    else:
                        score = 3000
                else:
                    score = -1
            elif card.id == Fezandipiti_ex:
                if _o("F") or _o("L"):
                    # 味方きぜつの返し（さかてにとる即発動）だけベンチへ。
                    # 温存中は2枚献上リスクもベンチ枠消費も発生しない
                    score = 30000 if card_score >= 50000 else -1
                else:
                    score = 30000 if card_score > 0 else -1
            elif card.id == Meowth_ex:
                # おくのてキャッチ: サポート未使用の番に出して価値最大化
                if state.supporterPlayed:
                    score = -1
                elif stadium_id == Watchtower:
                    score = -1  # 監視塔下は無色特性が死ぬ（自他問わず）ので出さない
                elif stamp_pending:
                    # スタンプ前に出すとフェッチ札が流れる。手札ごと山へ戻し、
                    # 引き直し後（stamp_pending解除後）の再入で47000に戻る
                    score = -1
                elif support_count == 0:
                    score = 47000
                elif support_count == hand_counts[Boss_Orders] and plan_a.attack > 0:
                    score = 47000
                else:
                    score = -1
            elif card.id == Vitality_Forest:
                score = forest_play_score
            elif card.id == Boss_Orders:
                if boss_play_blocked:
                    # [PLAN/A3] 詰みプランをボスが壊す番だけ切らない。
                    # （素の実装は「手札の唯一のサポート＝ボス」だと hand_score 400 でも
                    #  use_support に選ばれて発動し、確定KO対象を自分で引っ込めていた）
                    score = -1
                else:
                    score = 35000 if card.id == use_support else -1
            elif card.id == Lillie_Determination:
                # 手貼り(ATTACH>=11000)・グッズ・展開を全て使い切ってから撃つ
                # （手札のエネ/進化パーツを山に戻さないための順序制約）
                score = 10500 if card.id == use_support else -1
            elif card.id == Judge:
                score = 10400 if card.id == use_support else -1
            elif card.id == Lana_Aid:
                # スタンプ予定の番は回収札が即シャッフルされるので使わない（右辺の右で抑止）
                score = 35000 if (card.id == use_support and not stamp_pending) else -1
            elif card.id == Ciphermaniac:
                # 山に積みたい高価値ターゲットが2枚以上ある時だけ use_support 経由で使う。
                # スタンプ予定の番（山ごとシャッフルされ細工が無効）と
                # 序盤T2まで（ときをめぐるの山シャッフルと衝突）は使わない
                if card.id == use_support and not stamp_pending and my_turn_no >= 3:
                    stack_targets = 0
                    for tid in (Hydrapple_ex, Meganium, Dipplin, Bayleef, Ogerpon_ex,
                                Applin, Chikorita, Celebi, Vitality_Forest, Basic_Grass):
                        if deck_counts[tid] >= 1 and hand_score(tid, True) >= 9000:
                            stack_targets += min(deck_counts[tid], 2)
                    score = 34000 if stack_targets >= 2 else -1
                else:
                    score = -1
            elif card.id == Watchtower:
                # 相手スタジアムの上書き（要素Jで森の剥がし用途は廃止済みのため代替）。
                # 要素W: 相手盤面に無色×特性持ちがいればスタジアム空きでも予防設置
                # （ガルーラRun Errand/ノココッチRun Away Draw等のドローエンジンを停止。
                #  自軍ニャースexは監視塔下で出さないゲート済み）
                if stadium_id != 0 and stadium_id not in (Vitality_Forest, Watchtower):
                    score = 20000
                elif (_o("W") and stadium_id == 0
                      and any(card_table[p.id].energyType == 0
                              and getattr(card_table[p.id], "skills", None)
                              for p, _ in opp_mons)):
                    score = 40000
                else:
                    score = -1
            elif no_item:
                score = -1
            elif no_draw and card.id in (Ultra_Ball, Bug_Catching_Set,
                                         Terastal_Orb, Poke_Pad, Unfair_Stamp):
                score = -1
            elif (_o("U") and ko_now
                  and card.id in (Ultra_Ball, Poke_Pad, Night_Stretcher, Terastal_Orb)):
                # 要素U: KOが確定している番は任意サーチ札を温存（Coronelの攻撃即断傾向）
                score = -1
            elif card.id == Bug_Catching_Set:
                # 山上7枚から草ポケ+基本草2枚: 序盤の最強展開札
                if deck_counts[Basic_Grass] + sum(deck_counts[i] for i in GRASS_MONS) > 0:
                    score = 46000
                else:
                    score = -1
            elif card.id == Ultra_Ball:
                if _o("G"):
                    # 山に高価値ターゲットが居るなら手札コスト2を払っても使う
                    best_t = 0
                    for tid in (Hydrapple_ex, Meganium, Dipplin, Bayleef,
                                Ogerpon_ex, Applin, Chikorita, Celebi,
                                Fezandipiti_ex, Meowth_ex):
                        if deck_counts[tid] >= 1:
                            best_t = max(best_t, hand_score(tid, True))
                    if best_t >= 20000 and hand_n >= 3:
                        score = 44000
                    elif negative_hand_count >= 2:
                        score = 44000
                    else:
                        score = -1
                elif negative_hand_count >= 2:
                    score = 44000
                else:
                    score = -1
            elif card.id == Terastal_Orb:
                if field_counts[Ogerpon_ex] < 2 and deck_counts[Ogerpon_ex] >= 1:
                    score = 43000
                else:
                    score = -1
            elif card.id == Poke_Pad:
                pad_best = max(hand_score(Applin, True), hand_score(Dipplin, True),
                               hand_score(Chikorita, True), hand_score(Bayleef, True),
                               hand_score(Meganium, True), hand_score(Celebi, True))
                score = 45000 if pad_best >= 15000 else -1
            elif card.id == Night_Stretcher:
                score = 42000 if card_score >= 60 else -1
            elif card.id == Unfair_Stamp:
                # ACE SPEC: pre_koの番のみ。両者の手札が山に戻るため、
                # 自分の手札が弱い・枚数が少ない・サイドレースで負けている時に切る。
                # スコア29000 = 手札→盤面の変換(森56000/たね51000/みどりのまい47000/
                # じゅくせい43000/ボス・スイレン35000/キチキギスベンチ30000/コスト充足
                # 貼り30000+)を全て済ませた後、リーリエ10500や銀行貼り(≤14000)の前。
                # さかてにとる(スタンプ予定時28000)とニャース展開はスタンプ後に回る
                # （レビュー確定4件: 45000ではボス/フェッチ/3ドローを山に流していた）
                if stamp_pending:
                    score = 29000
                else:
                    score = -1
            else:
                score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, o.area, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            evo = get_card(obs, o.area, o.index, my_index)
            score = 70000
            if evo != None:
                if evo.id == Meganium and meganium_up:
                    score = 2000  # 2体目のおいしげるは重複しない
                elif evo.id == Hydrapple_ex and hydrapple_targets >= 2:
                    score = -1
            score += len(pokemon.energies) if pokemon != None else 0
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            score = ability_score(card.id) if card != None else -1
        elif o.type == OptionType.RETREAT:
            if plan_k.kind == "one_step_kill":
                # [PLAN] plan_close帯: 詰みのアタッカーがベンチに居る番だけ前に出す。
                # 逆に「今の前で詰む」番のにげるは禁止（にげるコストで草エネが減り
                # 打点が落ちる＝確定KOを自分で壊す。要素Bの主砲昇格より詰みが優先）
                scores.append(PLAN_RETREAT if plan_k.needs_retreat else -1)
                continue
            if _v10("A2") and main_route_zero:
                # [A2-b] 主軸が構造的に通らない番は「実際に打点が通る個体」を前に出す。
                # 要素A（EX_IMMUNE_IDS決め打ち・非採用）の一般化版で、判定は
                # 壁の種類ではなく交代先の実効打点。これが無いと 0ダメ検知が
                # 「撃たない」だけで終わり、代替ルートに到達できない
                active_mon = (my_state.active[0]
                              if (my_state.active and my_state.active[0] != None) else None)
                active_eff = 0
                if active_mon != None:
                    for _aid2 in _usable_attacks(active_mon):
                        active_eff = max(active_eff,
                                         _atk_effective(_aid2, active_mon, opp_active_mon))
                if active_eff <= 0:
                    breaker_ready = any(
                        p != None
                        and any(_atk_effective(_aid2, p, opp_active_mon) > 0
                                for _aid2 in _usable_attacks(p))
                        for p in my_state.bench)
                    if breaker_ready:
                        battle_stats["a2_retreat_to_breaker"] += 1
                        scores.append(11000)
                        continue
            if _o("A") and opp_active_immune:
                # 要素A: 壁に打点0のexが前に居座り続けるのを防ぐ。
                # ベンチに壁割り（エネ付きベイリーフ/ソーラービーム圏メガニウム）か
                # 呼び出しプランがあるなら前を空ける
                active_mon = my_state.active[0] if (my_state.active and my_state.active[0] != None) else None
                active_is_blocked = (active_mon != None and active_mon.id in EX_ATTACKERS)
                breaker_ready = any(
                    (p.id == Bayleef and provided_count(p) >= 2)
                    or (p.id == Meganium and provided_count(p) >= 4)
                    for p in my_state.bench)
                if active_is_blocked and breaker_ready:
                    score = 11000
                    scores.append(score)
                    continue
            if _o("B"):
                # 要素B: 期待打点比較で主砲を前に出す。
                # みつあめは場全体参照なので、ベンチのカミツオロチexが準備済みなら
                # 交代後も syrup_damage がそのまま出る。
                active_mon = my_state.active[0] if (my_state.active and my_state.active[0] != None) else None
                active_dmg = 0
                if active_mon != None and opp_active_mon != None:
                    if hydrapple_ready(active_mon):
                        active_dmg = effective_damage(syrup_damage, opp_active_mon)
                    elif ogerpon_ready(active_mon):
                        active_dmg = effective_damage(
                            30 + 30 * (provided_count(active_mon)
                                       + opp_energy_count(opp_active_mon)),
                            opp_active_mon)
                bench_syrup = 0
                if any(hydrapple_ready(p) for p in my_state.bench) and opp_active_mon != None:
                    bench_syrup = effective_damage(syrup_damage, opp_active_mon)
                if bench_syrup > active_dmg + 60:
                    score = 12000  # 主砲昇格（リーリエ10500より先・攻撃より先）
                elif bench_attacker and not active_ready:
                    score = 9000
                else:
                    score = -1
            elif bench_attacker and not active_ready and not no_draw:
                score = 9000
            else:
                score = -1
        elif o.type == OptionType.ATTACK:
            # [PLAN] plan_close帯: 詰みプランのワザは他の全ワザより先
            # （バトル場が対象＝ボス解決済み or 元から前、もしくはベンチ狙撃）
            if (plan_k.kind == "one_step_kill" and not plan_k.needs_retreat
                    and o.attackId == plan_k.attack_id
                    and (plan_k.target_pos == 0
                         or plan_k.attack_id == ATK_CRUEL_ARROW)):
                scores.append(PLAN_ATTACK)
                continue
            # ---- [A2-b] 実効打点による0ダメ検知と主軸切替 ----
            # 素点0のユーティリティワザ（ときをめぐる/なきごえ/しっぽをまく）と、
            # ダメージ以外の効果が本体のワザ（つきとばす=強制入替）は対象外。
            _a2_eff = None      # 防御適用後の実効打点（A2有効時のみ・下のKO判定で再利用）
            if _v10("A2") and opp_active_mon != None and o.attackId != ATK_PUSH_DOWN:
                _me_act = (my_state.active[0]
                           if (my_state.active and my_state.active[0] != None) else None)
                _aid = int(o.attackId or 0)
                _snipe = (_aid == ATK_CRUEL_ARROW)
                _raw = (_atk_dmg(_aid, _me_act, opp_active_mon, grass_provided,
                                 len(my_state.bench)) if _me_act != None else 0)
                if _me_act != None and _raw > 0 and not _snipe:
                    _eff = _atk_effective(_aid, _me_act, opp_active_mon)
                    _a2_eff = _eff
                    if _eff <= 0:
                        # 確定0ダメ: 空振り帯へ沈める（END=0より上・他の通る手より下）。
                        # 本番v8の -84.9pt（0ダメ15連打）を機械的に止める本体
                        battle_stats["a2_zero_damage_sunk"] += 1
                        scores.append(50)
                        continue
                    if main_route_zero:
                        # 主軸（ex/特性ルート）が構造的に0の番に**実際に通る**ワザ。
                        # 非ex/非特性ルートへの主軸切替はここで起きる
                        battle_stats["a2_route_switch"] += 1
                        scores.append(830 if opp_active_mon.hp <= _eff else 640)
                        continue
            # 攻撃は全ての展開・特性の後（PLAY/ABILITY はすべて900以上）
            if o.attackId == ATK_SYRUP_STORM:
                target = opp_active_mon
                dmg = effective_damage(syrup_damage, target) if target != None else syrup_damage
                if _a2_eff is not None:
                    dmg = _a2_eff      # [A2-b] 軽減込みの実効打点で偽リーサルを潰す
                if _o("A") and target != None and dmg <= 0:
                    score = 60  # 完封壁: 空振り。非exルートがあればそちらを使う
                elif target != None and target.hp <= dmg:
                    score = 850
                else:
                    score = 800
            elif o.attackId == ATK_MYRIAD_LEAF:
                target = opp_active_mon
                me = my_state.active[0] if my_state.active else None
                dmg = 30 + 30 * ((provided_count(me) if me != None else 0)
                                 + (opp_energy_count(target) if target != None else 0))
                if target != None:
                    dmg = effective_damage(dmg, target)
                if _a2_eff is not None:
                    dmg = _a2_eff
                if _o("A") and target != None and dmg <= 0:
                    score = 55
                elif target != None and target.hp <= dmg:
                    score = 840
                else:
                    score = 700
            elif o.attackId == ATK_CRUEL_ARROW:
                # ベンチ100狙撃: KOできる対象がいれば高評価（キチキギスexもexなので壁は対象外）
                best = 0
                _arrow_me = (my_state.active[0]
                             if (my_state.active and my_state.active[0] != None) else None)
                for p, _is_act in opp_mons:
                    if _v10("A2") and _arrow_me != None:
                        # [A2-b] 狙撃先にもシールド/防御テキストを適用。
                        # ベンチ狙撃は弱点/抵抗を適用しない（_wr_dmg の bench_snipe）
                        _ad = _atk_effective(ATK_CRUEL_ARROW, _arrow_me, p, not _is_act)
                        if _ad <= 0 or p.hp > _ad:
                            continue
                    else:
                        # A2 OFF時は案1と完全に同じ式に戻す（アブレーションの忠実性）。
                        # ※案1の `p.hp <= 100` は素点固定で、effective_damage が返す
                        #   弱点2倍を使わない。ここを取り違えると A2 OFF アームが
                        #   案1の再現でなくなる（実際に対dudunsparce で -11pt の
                        #   差を生み、"コアが再現しない" という誤結論を招いた）
                        if effective_damage(100, p) <= 0 or p.hp > 100:
                            continue
                    best = max(best, 300 + prize_count(p, False) * 100)
                score = 500 + best
            elif o.attackId == ATK_TRAVERSE_TIME:
                # ときをめぐる: 序盤の設営。中盤以降は打点優先
                score = 750 if my_turn_no <= 2 else 300
            elif o.attackId == ATK_PUSH_DOWN:
                # 非ex。相手バトル場が完封壁なら強制入替でどかす価値が跳ね上がる。
                # [A2-b] 判定を EX_IMMUNE_IDS 決め打ち（要素A・非採用）から
                # 実効打点ベースの main_route_zero へ一般化。無効化は「ダメージ」に
                # かかりダメージ以外の効果（強制入替）は通るため、0ダメでも価値がある
                score = 620 if (opp_active_immune or main_route_zero) else 400
            elif o.attackId == ATK_SOLAR_BEAM:
                # メガニウム=非exなので完封壁にも通る
                target = opp_active_mon
                dmg = effective_damage(140, target, attacker_is_ex=False) if target != None else 140
                if _a2_eff is not None:
                    dmg = _a2_eff
                if opp_active_immune:
                    score = 830 if (target != None and target.hp <= dmg) else 640
                else:
                    score = 650 if (target != None and target.hp <= dmg) else 350
            elif o.attackId == ATK_DO_THE_WAVE:
                # カミッチュ非ex(ベンチ×20): 完封壁対面の代替打点（本家エネループと同役割）。
                # ベンチ0体は打点0なので沈める
                if len(my_state.bench) == 0:
                    score = 100
                else:
                    score = 610 if opp_active_immune else 380
            elif o.attackId == ATK_SEED_BOMB:
                score = 250
            elif o.attackId == ATK_GROWL:
                # 打点0のデバフ。既定250とのタイでSeed Bomb(30)より先に選ばれないよう降格
                score = 240
            elif o.attackId == ATK_SOLAR_CUTTER:
                score = 360
            elif o.attackId == ATK_TUCK_TAIL:
                score = 200
            else:
                score = 250

        scores.append(score)

    # ---- [F1] 列挙器プランナーの裁定（MAINのみ・担当できない決定は既存スコア表） ----
    plan_idx = None
    if context == SelectContext.MAIN:
        try:
            plan_idx = _plan_arbitrate(obs, select, my_state, op_state, my_index,
                                       scores, own_mons, opp_mons, state.turn,
                                       my_turn_no, my_state.deckCount <= 3,
                                       deck_counts, discard_counts, _f1["had_info"])
        except Exception:
            # プランナーの不具合で対戦を落とさない（本番の頑健性優先）。
            # PTCG_PLAN_STRICT=1 のときだけ再送出して開発時に検出する
            if os.environ.get("PTCG_PLAN_STRICT"):
                raise
            plan_idx = None

        # ---- [Step1/§2-1] 層2ゲート: 証明できた介入だけを通す ----
        # 詰み証明の口は v10 の plan_k（案1コア）。プランナーが選んだ手が
        # 「plan_kが証明したワザ」と一致するときだけ lethal タグで通す
        _lethal_idx = None
        if plan_k.kind == "one_step_kill" and not plan_k.needs_retreat:
            # 変数名に注意: `_o` はモジュール直下の要素スイッチ関数。ここで
            # ループ変数に使うと agent() 内で関数が潰れる（実測でクラッシュ）
            for _i, _opt in enumerate(select.option):
                if (_opt.type == OptionType.ATTACK
                        and int(_opt.attackId or 0) == plan_k.attack_id
                        and (plan_k.target_pos == 0
                             or plan_k.attack_id == ATK_CRUEL_ARROW)):
                    _lethal_idx = _i
                    break
        plan_idx, _s1_tag = _s1_gate(plan_idx, scores, _lethal_idx)
        if scores:
            _b = max(range(len(scores)), key=lambda i: scores[i])
            _s1_record("MAIN", _s1_tag, _b,
                       plan_idx if plan_idx is not None else _b,
                       {"turn": int(state.turn),
                        "base_score": int(scores[_b]),
                        "final_score": (int(scores[plan_idx])
                                        if plan_idx is not None else int(scores[_b])),
                        "opt_type": (int(select.option[plan_idx].type)
                                     if plan_idx is not None else None)})

    output = []
    if plan_idx is not None:
        output = [plan_idx]
    elif len(scores) >= 1:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            if (sorted_scores[i][1] >= 0
                or select.minCount > i
                or (context != SelectContext.TO_BENCH
                    and context != SelectContext.SETUP_BENCH_POKEMON)):
                output.append(sorted_scores[i][0])

    # ---- 統計（方針再現ルーブリック測定用） ----
    if context == SelectContext.MAIN:
        for idx in output:
            o = select.option[idx]
            if o.type == OptionType.ATTACK:
                if o.attackId == ATK_SYRUP_STORM:
                    battle_stats["syrup_storms"] += 1
                    battle_stats["syrup_damage_total"] += syrup_damage
                    if meganium_up:
                        battle_stats["syrup_with_meganium"] += 1
                elif o.attackId == ATK_TRAVERSE_TIME:
                    battle_stats["traverse_uses"] += 1
            elif o.type == OptionType.ABILITY:
                c = get_card(obs, o.area, o.index, my_index)
                if c != None and c.id == Ogerpon_ex:
                    battle_stats["teal_dance_uses"] += 1
                elif c != None and c.id == Hydrapple_ex:
                    battle_stats["ripening_uses"] += 1

    # ---- [PLAN] プランログ（§3スキーマ・PTCG_PLAN_LOG 指定時のみ・MAINの決定を1行） ----
    if _PLAN_LOG_PATH and context == SelectContext.MAIN:
        for idx in output:
            o = select.option[idx]
            kind = "OTHER"
            act = 0
            relevant = False
            consistent = True
            note = "neutral"
            if o.type == OptionType.PLAY:
                kind = "PLAY"
                c = get_card(obs, AreaType.HAND, o.index, my_index)
                act = int(c.id) if c != None else 0
                if act == Boss_Orders and plan_k.kind:
                    relevant = True
                    consistent = (plan_k.kind == "one_step_kill" and plan_k.needs_boss)
                    note = "boss_play"
            elif o.type == OptionType.ATTACK:
                kind = "ATTACK"
                act = int(o.attackId or 0)
                if plan_k.kind == "one_step_kill":
                    relevant = True
                    consistent = (act == plan_k.attack_id and not plan_k.needs_retreat)
                    note = "attack_plan"
                else:
                    note = "attack_free"
            elif o.type == OptionType.ATTACH:
                kind = "ATTACH"
                c = get_card(obs, o.area, o.index, my_index)
                p = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
                act = int(c.id) if c != None else 0
                if plan_k.kind and plan_k.need_cost > 0 and plan_k.attacker_serial:
                    relevant = True
                    consistent = (p != None
                                  and int(getattr(p, "serial", 0) or 0)
                                  == plan_k.attacker_serial)
                    note = "attach_plan"
            elif o.type == OptionType.RETREAT:
                kind = "RETREAT"
                if plan_k.kind == "one_step_kill":
                    relevant = True
                    consistent = bool(plan_k.needs_retreat)
                    note = "retreat_plan"
            elif o.type == OptionType.ABILITY:
                kind = "ABILITY"
                c = get_card(obs, o.area, o.index, my_index)
                act = int(c.id) if c != None else 0
            elif o.type == OptionType.EVOLVE:
                kind = "EVOLVE"
                c = get_card(obs, o.area, o.index, my_index)
                act = int(c.id) if c != None else 0
                if plan_k.kind == "two_step_kill":
                    for _r in plan_k.requires:
                        if _r.startswith("evolve:"):
                            relevant = True
                            consistent = (act in (Hydrapple_ex, Meganium))
                            note = "evolve_plan"
            _plan_decision += 1
            _plan_log_write({"game": _plan_game_id, "turn": int(state.turn),
                             "src": "kill", "canon": F1_CANON.get(kind, kind),
                             "decision": _plan_decision, "plan": plan_k.kind,
                             "goal": plan_k.goal(), "requires": list(plan_k.requires),
                             "action_kind": "MAIN/" + kind, "action": act,
                             "consistent": bool(consistent), "relevant": bool(relevant),
                             "note": note, "my_turn_no": my_turn_no,
                             "prize_diff": int(prize_diff),
                             "plan_damage": plan_k.damage,
                             "plan_target": plan_k.target_id})

    _debug_dump(obs, scores, output)
    return output
