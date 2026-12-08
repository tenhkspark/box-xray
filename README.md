# box-xray

[![ci](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml)

宣伝の数字を算術に翻訳し、自分のハードに何が載るかを出す道具。モデルカード、README、ブログ記事、PR、
スクリーンショットを読み、ひとつの問いに答えます。

> **その数字は、何に使えるのか。この箱には何が載るのか。**

モデルの良し悪しは判定しません。その主張が検証可能かどうか、検証可能なら算術と合うかどうか、
そして自分のメモリと帯域で動くのかどうかを判定します。

[English](README.en.md) | [中文](README.zh.md) | [한국어](README.ko.md)

## 道具一覧

| 道具 | 答える問い | 使い方 |
|---|---|---|
| `boxxray.py` | ハードから逆引き。載るか、上限は何tok/sか、候補を並べる | `python3 boxxray.py fit --hw gb10 --model <repo>` |
| `adopt.py` | 採用判断。重みの出所（公式そのまま／公式から再量子化／改変）・導入ブロッカー・戻しやすさ・性能の見通しを1画面 | `python3 adopt.py <URL> --model <repo> --nodes 4` |
| `analyze.py` | 入口。モデル名かURLを渡すと3行で返す（`--llm` は既定オフ） | `python3 analyze.py <repo or URL>` |
| `model_xray.py` | 自分のハードに載るか、どの文脈までか、上限は何tok/sか | `python3 model_xray.py <repo> --bits fp8 --hw gb10` |
| `bench_ledger.py` | そのベンチ表は比べられるのか | `python3 bench_ledger.py --compare "<repo>" --digest` |
| `spot_check.py` | 記事・PR・投稿・画像の主張を判定する | `python3 spot_check.py --url <URL>` |
| `measured.py` | 実測 tok/s の台帳。載せていないレシピにも測った値で比べる | `python3 measured.py add --model <repo> -t 71.3 --hw gb10 --nodes 4` |

## ハードから逆引き（boxxray）

「この箱には何が載るのか」を先に出す入口です。数字は config から導出し、品質は判定しません。

```
$ python3 boxxray.py fit --hw gb10 --model Qwen/Qwen4-35B-A3B --ctx 32768
DGX Spark (GB10)（帯域 273 GB/s・メモリ 128 GB）で Qwen/Qwen4-35B-A3B:
  bf16: 常駐 120.0GB・KV 0.7GB@32,768・上限 35 tok/s・載らない
  fp8: 常駐 60.0GB・KV 0.3GB@32,768・上限 70 tok/s・載る
  nvfp4: 常駐 30.0GB・KV 0.2GB@32,768・上限 139 tok/s・載る
  → この箱なら fp8（載る中で最も高精度）
```

- `fit` — 各精度が載るか（bf16 → fp8 → nvfp4 の順で、載る中で最も高精度を選ぶ）
- `rate` — 文脈Nでの上限 tok/s（帯域 × 効率 ÷ 1トークンで読む量）
- `shortlist` — 候補（HF trending か手元のリスト）から、載るものだけを上から並べる
- `claim` — 主張を検算する（`spot_check.py` に委譲）
- `adopt` — 採用判断カード。**重みの出所**（公式そのまま／公式から再量子化／改変）・導入ブロッカー・戻しやすさ・性能の見通し

量子化の300件は4段（bf16/fp8/nvfp4/q4）に潰して扱います。残りはメタデータの違いで、
載るか・何tok/sかの判断には効きません。MLA（DeepSeek系）のKVは式の外なので「不明」と書き、実測を求めます。

## オフロードと実測（measured・adopt）

- **オフロードを読む**: 本文に memory saver／UVM／`--cpu-offload-gb`／NVMe退避 があれば、RAMを超えても「載らない」と言いません。
  `■ 載る（オフロード前提）: 要 561GB / 物理RAM 464GB。はみ出し 97GB はページ退避に置き、必要なページだけ読む`
- **はみ出しの代償**: 統合メモリ（GB10等）は帯域が同じなので追加0。ホストRAMはPCIe（54GB/s相当）、NVMeは7GB/sとして上限に足します。
- **実測の台帳（measured.py）**: レシピに数値が無くても、同じモデル・同じ台数・同じHWの実測があれば比較に使います。台帳は `~/.cache/box-xray/measured.json`（`BOXXRAY_MEASURED` で差し替え）。
  `python3 measured.py add --model <repo> -t 71.32 --hw gb10 --nodes 4 --source "README single-stream"`
- **乖離の読み下ろし**: 実測が上限を上回る時、その差を出しうる仕組み（投機的デコード／並列合算／KV量子化）を差の大きさから絞り、本文に明記があるかを出します。数字だけ載せて仕組みを書いていない投稿は `本文に明記なし（この式では説明できない）` になります。
- **PDFの限界**: 2段組みは読み順が混ざり、表のセルと数値の対応は本文抽出では保てません。上付き（10^3）は `103` に落ちることがあり、その場合は `（10の累乗の崩れの可能性）` と注記して自動判定しません。主要な表は手で検算し、「表N・条件」を明記してください。
- **要約行**: カードの末尾に `■ 要約: 判定｜重み GB/台｜オフロード｜上限 tok/s｜実測（倍率・仕組み・明記）`。

## 判定の読み方

`spot_check` は主張ごとに「読者が何に使えるか」を返します。

- **単体:信頼** — その値は算術と矛盾しない（文脈がconfig内、KV容量の計算が合う）。ただし「否定できない」までで、実測の裏付けではない
- **比較:不可** — 値は正しいかもしれないが、モデル比較の根拠にはならない（条件未記載、独自指標）
- **再現:未実施** — 測定値。書かれた条件で測り直さないと決められない
- **不可** — 算術が否定する

```
【結論】単体で信頼できる 6件 / 比較に使えない 0件 / 再現しないと決められない 73件（不成立 0）
```

「判定不能」は答えではない、というのがこの分割の趣旨です。内訳（なぜ決められないか: 守備範囲外／モデル不明／文脈が未記載 など）も件数つきで表示します。ベンチ表は条件が書かれていないから嘘なのではなく、
**順位の根拠として使えない**だけです。

## 判定できること／できないこと

| 主張 | 突き合わせる先 | 限界 |
|---|---|---|
| 倍率（x/倍） | 帯域の上限（roofline） | **decodeのみ**。prefill・TTFTは範囲外 |
| 文脈（k/M） | `max_position_embeddings` | rope拡張・ホスト版は超えうる |
| tok/s | ハードの帯域上限 | **並列（B32、×8、同時接続）は別の量** |
| ベンチ % | 条件（shot/tool/thinking）が書かれているか | 無ければ比較不可 |
| 容量 | KVプール × 実測KV/token | プールがrank単位かどうか |
| 差分 | `A → B (+x%)` の算術 | 差分だけの表 |

### 合計・投機・改変重みの扱い

- **合計は単流ではない**: `@96u`、`126 streams`、`aggregate`、`/u`、`×8` を含む tok/s は同時実行の合計として扱い、単流の帯域上限と比べない。
- **投機の内訳が無い値は比較不可**: `drafter`／`DSpark`／`DFlash`／`MTP`／`speculative` を含む数値で、倍率・受入率が書かれていなければ「内訳が書かれていない」と返す。本文の別の箇所にだけ記載がある場合も「この数値が投機込みか不明」とする。
- **重みの出所を先に出す**: 採用カードの1行目が「公式そのまま／公式から再量子化（誰が）／改変」。計測の重みが公式と違い、その旨が主張の近くに無い数値は、既定構成の実績として使えない。
- **表のセルも読む**: 列見出しが `tok/s` の列だけを対象に、行ラベルを文脈にして読む。帯域上限は本文の台数（`4× DGX Spark` など）で掛ける。

不明は不明のまま返します。推測で埋めることはしません。とくに tok/s は**理論上限**（帯域100%・単流）で、実測はメモリ帯域を使い切れないため、ふつう60〜75%に収まります。

## トイモデル

**トイモデル**とは形だけの模型です（次元が極小、重みは未学習）。その `tok/s` は「モデルが小さい」ことを
示すだけで、「システムが速い」ことは示しません。文書に `toy`、`init-toy`、`C_1=4, C_2=4`、`d=64` が
出てきたら警告を出し、その数字を性能の主張として読みません。

```
⚠ トイモデル（学習していない小さな模型）の数字です。性能の主張として使えません
```

## 使い方

インストール不要。標準ライブラリのみ、Python 3.9以上。

```bash
git clone <this repo> box-xray
cd box-xray
python3 analyze.py Qwen/Qwen4-35B-A3B --bits fp8
python3 spot_check.py --text "8.3x faster at 32k context, kv cache 1/8" \
    --model google/gemma-4-26B-A4B-it
```

終了コード: `0` 正常、`2` 取得不可、その他はエラー。

## AIエージェントに任せる場合

インストール不要・標準ライブラリのみなので、エージェントに渡す指示は短くて済みます。契約は [`AGENTS.md`](AGENTS.md) に全部書いてあります（境界・終了コード・やってはいけないこと）。

```
このリポジトリの AGENTS.md を読み、そこに書かれた境界を守って box-xray を使うこと。
セットアップは不要（Python 3.9+、標準ライブラリのみ）。動作確認は `bash tests/run_all.sh` で 全件PASS（件数は実行時に表示）。
```

## 出力の言語

`--lang ja|en|zh|ko` で切り替えます。指定が無ければ環境変数 `CLAIM_XRAY_LANG`（旧名のまま互換）、それも無ければ `LANG` から推定します（指定も手掛かりも無ければ日本語）。判定ラベル・理由・警告・ヘルプがすべて切り替わり、**4言語は必ず揃えます**（キーの欠け・zh/koへのかな混入・未翻訳は `tests/test_i18n_complete.py` が落とし、`check.sh` は全CLIを4言語で走らせて確認します）。

## 通信とプライバシー

- 取得は**渡したURLだけ**（http(s)のみ）。バックグラウンド取得はしません。リダイレクトは追うので、
  信頼できるURLだけ渡してください。
- 使う先: `huggingface.co`（カード・config・ファイルサイズ）、`github.com` / `raw.githubusercontent.com`
  （README・PR）、`publish.twitter.com`（X投稿のoEmbed）、および渡した任意の公開ページ。
- キャッシュ: カード本文は `~/.cache/box-xray/bench-ledger/`、校正値は
  `~/.config/box-xray/calib.json`。どちらも削除して構いません。
- ローカルLLMモード（`--llm`、**既定オフ**）は、取得した本文を
  `http://127.0.0.1:4000/v1/chat/completions` に送ります。自分のホストの外には出ませんが、
  貼り付けた本文はそのモデルに渡ります。未公開の資料には使わないでください。

## テスト

```bash
bash tests/run_all.sh          # 拒否・誤検出・陽性の回帰テスト
```

テストはこのプロジェクトの本体です。実コーパス（複数の公開リポジトリ、MiaAI-Labの66レシピ、
Google / NVIDIA / Qwen / DeepSeek / GLM の公式カード）で見つかった誤検出の型は、
すべてここに回帰テストとして固定されています。

`tests/fixtures/` は公開モデルカード（2026-12-07取得）:
- `google__gemma-4-26B-A4B-it.md` — huggingface.co/google/gemma-4-26B-A4B-it
- `Qwen__Qwen4-35B-A3B.md` — huggingface.co/Qwen/Qwen4-35B-A3B
- `Qwen__Qwen3-32B.md` — huggingface.co/Qwen/Qwen3-32B

## 設計の原則

- LLM（`--llm`、任意）は**拾い出ししかしません**。判定はしません。原文に逐語一致しない候補は捨てます。
- 値は文書全体ではなく、**その値が載っていたセル**と突き合わせます。
- 「書かれていない」と「読めなかった」を区別して、どちらかを明示します。

## Credits and provenance

- **Contributor**: [tenhkspark](https://github.com/tenhkspark)
- **参照リポジトリ**: DeepSeek V4.1 Flash の推論エンジン版
  [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) を参照リポジトリとして使い、
  ここで「不可」が出るたびにこの道具のバグとみなして直し、回帰テストで固定しました。
- **作るのに使ったAI**: DeepSeek V4.1 Flash 1017（実装・掃引の本体）、Grok 4.7（公開前レビュー）、
  Gemini Neon（公開前レビュー）。指摘と採否の判断は [`REVIEW.md`](REVIEW.md) に記録しています。

## ライセンス

MIT。`LICENSE` を見てください。