# AGENTS.md — box-xray を導入・実行するAIエージェント向け

このファイルは人間ではなくAIエージェントのために書かれています。契約です。何を実行し、何をしてはいけないか、
そして「本物の失敗」と「想定内の失敗」の見分け方。

[English](AGENTS.en.md) | [中文](AGENTS.zh.md) | [한국어](AGENTS.ko.md)

## この道具は何か

芯は1つ（`model_xray.py`）、入口は2つ。

- **`boxxray.py`** は「この箱で何が動くか」に答えます。精度ごとに載るか、文脈Nでの帯域上限、候補の一覧。
  数字はモデルconfigと固定のハード表から導出し、**品質は判定しません**。
- **`spot_check.py` / `analyze.py` / `bench_ledger.py`** は「その数字を何に使えるか」に答えます。主張ごとに
  単体で信頼 / 比較に使えない / 再現しないと決められない / 矛盾。

モデルの良し悪しは判定しません。

## 数字の作法（守ること）

- オフロードの記述（memory saver／UVM／`--cpu-offload-gb`／NVMe退避）があれば、RAMを超えても「載らない」と書かない。`載る（オフロード前提）`＋はみ出しの行き先を書く。
- エージェント（`--agent`）は**読むだけ**。逐語quoteの無い項目は捨て、判定は機械の算術だけが行う。quoteが本文に無い/値がquoteの外/単位が数値の隣に無い場合は使わない。
- 実測は**出所**を書く: ページ本文か台帳（`measured.py`）か。台帳は**同じモデル・同じ台数・同じHW**の記録だけ使う。
- 実測が上限を超えたら、**差を出しうる仕組み**（投機的デコード／並列合算／KV量子化）と、**本文に明記があるか**（仕組みの語・受理率の指標・数値の有無）を必ず添える。明記が無ければ「この式では説明できない」と書く。
- 重みの数は**出所**を書く（configの積み上げか、配布ファイルの実寸か、HFメタデータか）。混合精度（fp4専門家＋fp8注意）は1つのbitsで表せないので、実ファイルの平均バイト幅を使う。

## セットアップ

不要です。virtualenvもpipも作りません。

- Python 3.9以上、標準ライブラリのみ。
- 確認: `python3 -c "import ast; ast.parse(open('spot_check.py').read())"` → `bash tests/run_all.sh`。
  期待する結果は 全件PASS（件数は実行時に表示）。それ以外は壊れたチェックアウトです。止めて報告してください。

## よく頼まれるコマンド

```bash
python3 analyze.py <hf-repo-or-url>            # 3行の要約
python3 spot_check.py --text "<claim text>"    # 手元の本文の主張を判定
python3 spot_check.py --url <public-url>       # 公開ページを取得して判定
python3 model_xray.py <hf-repo> --bits fp8     # 指定GPUで載るか、どの文脈までか、上限は何tok/sか
python3 bench_ledger.py --card <hf-repo> --digest
python3 boxxray.py fit --hw <hw> --model <hf-repo> [--ctx 32768]      # 載るか、上限はいくつか
python3 boxxray.py rate --hw <hw> --model <hf-repo> --bits fp8 --ctx 32768
python3 boxxray.py shortlist --hw <hw> --ctx 32768 --top 5 [--trending 30]
python3 boxxray.py claim <url>                                        # spot_check --url と同じ
python3 adopt.py <url> --model <hf-repo> --nodes 4   # 採用判断カード（1画面）
```

採用カードの1行目は**重みの出所**（公式そのまま／公式から再量子化（誰が）／改変）。合計（`@96u`・`streams`）、投機（`drafter`・`DSpark`・`MTP`）、改変重みでの計測は、単流の上限と混ぜずに「比較に使えない／不明」として返します。表のセル（列見出し `tok/s`）も読み、上限は本文の台数で掛けます。

`--hw` のキーは `model_xray.py` のハード表から（例: `gb10`、`rtx5090`、`rtx5080`、`m4max`、`m3ultra`）。
`boxxray fit` は載る中で最も高精度を選び、`shortlist` は載る候補だけを上限の順に並べます（品質の順位ではありません）。

出力の言語は `--lang ja|en|zh|ko`。指定が無ければ `CLAIM_XRAY_LANG`、次に `LANG`、手掛かりが無ければ日本語。

## 言語（飛ばさないこと）

公開物は必ず4言語そろえます: 日本語 `README.md`、英語 `README.en.md`、中国語 `README.zh.md`、
韓国語 `README.ko.md`。`AGENTS` と `REVIEW` も同じく4言語です。ユーザーに見えるCLIの文字列はすべて
`i18n.t()` を通し、`i18n.json` に `en` / `zh` / `ko` の対訳を持たせます。

- キーが欠けると日本語に静かに落ちます。漢字は中国語と重なるので「翻訳済み」に見えます。
  `tests/test_i18n_complete.py` がキー集合・空値・zh/koへのかな・未翻訳を強制します。
- `check.sh` は5つのCLI（`analyze`、`model_xray`、`bench_ledger`、`spot_check`、`boxxray`）を
- リリース前に `python3 i18n_accept.py` を回します（実在12ソース × 4言語。ネットワークを使うので `tests/run_all.sh` には入れません）。
  `en` / `zh` / `ko` で走らせ、かなが出たら失敗させます。

## 境界（越えないこと）

- **ネットワーク**: 取得はユーザーが渡したURLかリポジトリだけ。バックグラウンド取得・テレメトリ・
  アップロードを足さない。名指しされた以外のホストを取りに行かない。
- **`--llm` は既定オフで、ユーザーが頼むまでオフのまま**。オンにすると取得した本文を
  `http://127.0.0.1:4000/v1/chat/completions`（ユーザーが動かすモデル）へ送ります。未公開の資料・
  非公開リポジトリ・資格情報・個人データでは絶対に有効にしない。
- **`i18n.json` のプレースホルダを変えない**。`{v1}`、`{v2}` … はどんな編集でも残す。足したり
  名前を変えたりすると `.format()` が実行時に壊れる。
- **引用列を翻訳しない**。引用は原文のまま。
- **`i18n.t()` の外にユーザー可視の文字列を足さない**。生の日本語は3言語で未翻訳の行になり、
  かなのゲートはそのコマンドが出力した時にしか捕まえられない。
- **判定を「通す」ために規則を書き換えない**。おかしいと思ったら `--json` か `--tsv` で再現して報告する。
  直すのはテストで固定する場所。

## 終了コード

| コード | 意味 | どうするか |
|---|---|---|
| 0 | 判定した | 出力を読む |
| 2 | 取得不可（ゲート付きカード、Xの本文が取れない、404） | 本文をユーザーに頼み、`--text` で渡す |
| その他 | 道具のエラー | traceback を報告する。ループで再試行しない |

## 結果の場所

- 人間向け: stdout（言語切替）
- 機械向け: `--tsv <path>`（列: verdict, kind, value, quote, offset, reason, usage）
- モデル適合の経路は `model_xray.py` の `--json`

## 終わった後の答え方

何を確かめたか、判定ごとの件数、そして「矛盾」になった1〜2件と、それを否定した算術を示す。
形容詞を足さない。数字が答えです。