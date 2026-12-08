# AGENTS.md — for the AI agent installing or running box-xray

This file is written for an AI agent, not for a human. It is the contract: what to run, what not to do,
and how to tell a real failure from an expected one.

[日本語](AGENTS.md) | [中文](AGENTS.zh.md) | [한국어](AGENTS.ko.md)

## What this tool is

Two entry points over one core (`model_xray.py`).

- **`boxxray.py`** answers "what runs on this box": which precisions fit, the bandwidth ceiling at a given
  context, and a ranked shortlist of candidates. Numbers are derived from the model config and a fixed
  hardware table; quality is never judged.
- **`spot_check.py` / `analyze.py` / `bench_ledger.py`** answer "what may I do with this number": per claim,
  single-value reliable / not comparable / not reproduced / contradicted.

It does not judge whether a model is good.

## Rules for numbers (keep these)

- If the text mentions offload (memory saver, UVM, `--cpu-offload-gb`, an NVMe spill), never write "does not fit" for an over-RAM model. Write `fits (with offload)` plus where the excess lives.
- The agent (`--agent`) only **reads**. Drop any field without a verbatim quote; only the machine's arithmetic judges. Reject quotes absent from the text, values outside their quote, or units not adjacent to the number.
- Always name the **source** of a measurement: the page text or the ledger (`measured.py`). Use ledger rows only when the model, node count and hardware match.
- If a measurement beats the ceiling, always add the **mechanisms** that could produce the gap (speculative decoding, parallel aggregation, a quantised KV cache) and whether the **text documents** them (the words, the acceptance metric, and any numbers). With no documentation, say "the formula cannot explain it".
- Name the **source** of a weight count (config arithmetic, the actual files, or HF metadata). Mixed precision (fp4 experts plus fp8 attention) cannot be expressed by one `bits` value; use the real bytes per parameter.

## Setup

None. Do not create a virtualenv, do not pip install anything.

- Python 3.9 or newer, standard library only.
- Verify: `python3 -c "import ast; ast.parse(open('spot_check.py').read())"` then `bash tests/run_all.sh`.
  Expected result: all tests passing (the count is printed). Anything else is a broken checkout; stop and report.

## Commands the user will ask for

```bash
python3 analyze.py <hf-repo-or-url>            # three-line summary
python3 spot_check.py --text "<claim text>"    # judge claims in text you already have
python3 spot_check.py --url <public-url>       # fetch and judge a public page
python3 model_xray.py <hf-repo> --bits fp8     # fit on a given GPU, at what context, what speed ceiling
python3 bench_ledger.py --card <hf-repo> --digest
python3 boxxray.py fit --hw <hw> --model <hf-repo> [--ctx 32768]      # does it fit, at what ceiling
python3 boxxray.py rate --hw <hw> --model <hf-repo> --bits fp8 --ctx 32768
python3 boxxray.py shortlist --hw <hw> --ctx 32768 --top 5 [--trending 30]
python3 boxxray.py claim <url>                                        # same as spot_check --url
python3 adopt.py <url> --model <hf-repo> --nodes 4   # adoption decision card (one screen)
```

The first line of the adoption card is the **weight provenance** (official checkpoint / re-quantized from it, by whom / modified). Aggregates (`@96u`, `streams`), speculation (`drafter`, `DSpark`, `MTP`) and numbers measured on modified weights are reported as "not usable for comparison" or "unknown" rather than mixed with the single-stream ceiling. Tok/s cells inside tables (header says `tok/s`) are read too, and the ceiling is multiplied by the node count stated in the text.

`--hw` keys come from the hardware table in `model_xray.py` (e.g. `gb10`, `rtx5090`, `rtx5080`,
`m4max`, `m3ultra`). `boxxray fit` picks the highest precision that fits; `shortlist` prints only
candidates that fit, sorted by ceiling, and never a quality ranking.

Add `--lang ja|en|zh|ko` when the user wants the output in a specific language. With no flag,
`CLAIM_XRAY_LANG` is used, then `LANG`; with no hint at all the output is Japanese.

## Languages (do not skip this)

Every published artifact ships in four languages, always: Japanese (`README.md`), English
(`README.en.md`), Chinese (`README.zh.md`), Korean (`README.ko.md`); `AGENTS` and `REVIEW` likewise come
in four files each. Every user-visible CLI string goes through `i18n.t()` and carries `en` / `zh` / `ko`
entries in `i18n.json`.

- A missing key silently falls back to Japanese, which can look translated because Japanese shares
  kanji with Chinese. `tests/test_i18n_complete.py` enforces the key sets, non-empty values, no kana in
  zh/ko, and no kana-bearing key left identical.
- `check.sh` runs every CLI (`analyze`, `model_xray`, `bench_ledger`, `spot_check`, `boxxray`) in
- Before a release, run `python3 i18n_accept.py` (12 real sources × 4 languages). It uses the network, so it is not part of `tests/run_all.sh`.
  `en` / `zh` / `ko` and fails if any kana appears.

## Boundaries (do not cross these)

- **Network**: only the URL or repository the user passed is fetched. Do not add background fetching,
  telemetry, or uploads. Do not fetch from hosts other than the one the user named.
- **`--llm` is off by default and must stay off unless the user asks.** When on, it sends the fetched text
  to `http://127.0.0.1:4000/v1/chat/completions` — a model the user runs. Never enable it on unpublished
  material, private repositories, credentials, or personal data.
- **Do not edit `i18n.json` values' placeholders.** `{v1}`, `{v2}`, … must survive any edit; adding or
  renaming one breaks `.format()` at run time.
- **Do not translate the quote column.** Quotes are verbatim source text, in whatever language the source used.
- **Do not add a user-visible string outside `i18n.t()`.** A raw Japanese literal becomes an untranslated
  line in three languages, and the kana gate only catches it if some command prints it.
- **Do not "fix" a verdict by editing the rules to make a claim pass.** If a result looks wrong,
  reproduce it with `--json` or `--tsv` and report it; the test suite is the place to pin a fix.

## Exit codes

| code | meaning | what to do |
|---|---|---|
| 0 | judged | read the output |
| 2 | source unavailable (gated card, X post body not fetchable, 404) | ask the user for the text and use `--text` |
| other | tool error | report the traceback; do not retry in a loop |

## Where the results are

- Human-readable: stdout (localized).
- Machine-readable: `--tsv <path>` (columns: verdict, kind, value, quote, offset, reason, usage).
- `--json` for the model-fit path (`model_xray.py`).

## How to answer the user afterwards

State what was checked, the counts per verdict, and the one or two claims that came out as
*contradicted* with the arithmetic that refuted them. Do not add adjectives; the numbers are the answer.
