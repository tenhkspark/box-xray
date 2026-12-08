# box-xray

[![ci](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml)

Turn advertising numbers into arithmetic. It reads a model card, a README, a blog post, a PR or a
screenshot and answers one question.

> **What can this number actually be used for? What fits on this box?**

It does not judge whether a model is good. It judges whether a claim is checkable, and when it is,
whether the arithmetic holds.

[日本語](README.md) | [中文](README.zh.md) | [한국어](README.ko.md)

## Hardware first (boxxray)

Start from your box, not from the marketing. Numbers are derived from the config; quality is not judged.

```
$ python3 boxxray.py fit --hw gb10 --model Qwen/Qwen4-35B-A3B --ctx 32768
DGX Spark (GB10) (273 GB/s, 128 GB), Qwen/Qwen4-35B-A3B:
  bf16: resident 120.0GB, KV 0.7GB@32,768, ceiling 35 tok/s, does not fit
  fp8: resident 60.0GB, KV 0.3GB@32,768, ceiling 70 tok/s, fits
  nvfp4: resident 30.0GB, KV 0.2GB@32,768, ceiling 139 tok/s, fits
  -> on this box: fp8 (highest precision that fits)
```

- `fit` - which precisions fit (bf16 -> fp8 -> nvfp4; picks the highest that fits)
- `rate` - ceiling tok/s at context N (bandwidth x efficiency / bytes read per token)
- `shortlist` - rank the candidates that fit (HF trending or your own list)
- `claim` - check a claim (delegates to `spot_check.py`)
- `adopt` - the adoption card: **where the weights come from** (the official checkpoint, re-quantized from it, or modified), blockers, reversibility, the performance outlook

The 300 quantizations collapse to four byte-widths (bf16/fp8/nvfp4/q4). MLA (DeepSeek family) KV is
outside the formula, so it is reported as unknown and measurement is required.

## The tools

| Tool | Question it answers | Command |
|---|---|---|
| `analyze.py` | Entry point: model name or URL in, three lines out (`--llm` off by default) | `python3 analyze.py <repo or URL>` |
| `model_xray.py` | Does it fit on *my* hardware, at what context, how fast at best | `python3 model_xray.py <repo> --bits fp8 --hw gb10` |
| `bench_ledger.py` | Are these benchmark columns comparable at all | `python3 bench_ledger.py --compare "<repo>" --digest` |
| `spot_check.py` | Judge the claims in a page, a PR, a post or an image | `python3 spot_check.py --url <URL>` |
| `measured.py` | A ledger of measured tok/s, so recipes without numbers can be compared | `python3 measured.py add --model <repo> -t 71.3 --hw gb10 --nodes 4` |

## Offload and measurements (measured, adopt)

- **Reading offload**: if the text mentions a memory saver, UVM, `--cpu-offload-gb` or an NVMe spill, an over-RAM model is not "does not fit":
  `■ Fits (with offload): needs 561GB vs 464GB of physical RAM; the 97GB excess lives in paged memory and only the touched pages are read`
- **What the excess costs**: on unified memory (GB10 and friends) the bandwidth is the same, so nothing is added; host RAM over PCIe counts as 54GB/s and NVMe as 7GB/s in the ceiling.
- **A ledger of measurements** (`measured.py`): even a recipe with no numbers can be compared if the same model, node count and hardware has been measured. The ledger lives at `~/.cache/box-xray/measured.json` (`BOXXRAY_MEASURED` overrides it).
- **Reading the gap**: when a measurement beats the ceiling, the tool names the mechanisms that could produce the gap (speculative decoding, parallel aggregation, a quantised KV cache), filtered by the size of the gap, and reports whether the text documents them. A number posted without its mechanism ends up as `no mechanism is documented (the formula cannot explain it)`.
## Agent assist (optional; local server by default)

Only the *reading* of numbers is assisted; **the verdict comes from the machine's arithmetic alone**.

- The division is fixed: the agent returns a condition card (hardware, model, precision, context, batch, baseline, speculation breakdown) and claims **with verbatim quotes**. No inference, unit conversion or quality judgement.
- A quote that is not a substring of the text is dropped, and a number must appear inside its quote (its unit must sit next to it). Dropped items are counted in the output.
- `--agent auto` (default): used only when the local board at `127.0.0.1:4000` answers. `--agent off` is pure machine.
- A second read of the same text hits a cache (`~/.cache/box-xray/agent-cache.json`; override with `BOXXRAY_AGENT_CACHE` / `BOXXRAY_AGENT_MODEL`). `--verbose` dumps the condition card and the dropped items.
- `--history posts.jsonl`: counts the numerator and denominator of numeric posts that omit verification conditions, from posts you supply yourself. Nothing is scraped; no account scores or judgement words are printed.

- `bench_ledger.py` uses the same condition card (the agent reads table captions and headers; the machine compares).
- **Cut-off posts**: when X truncates the text, the tool prints "the text is cut off" and does not judge numbers beyond the cutoff.
- **Duplicate numbers**: if the same number is captured twice, only the one with the more specific unit (e.g., tok/s) is kept.
- **Metadata**: model sizes (35B, 0.6B) and memory figures (32GB) are counted on a separate "metadata (not judged)" line and are never used in the speed verdict.
- **No OCR**: when given an image and no OCR is available, it prints "pass the text with --text" and exits without judging (no traceback).
- **PDF limits**: two-column layouts mix the reading order, and table cells lose their pairing with numbers in text extraction. Superscripts (10^3) can flatten to `103`; those are annotated (`likely a flattened power of ten`) and never judged automatically. Verify the main tables by hand and cite the table and conditions.
- **One-line summary** at the end: `■ Summary: verdict | weights GB/node | offload | ceiling tok/s | measurement (ratio, mechanism, documented)`.

## How to read a verdict

`spot_check` reports, for every claim, what a reader may do with it.

- **single-value reliable** — does not contradict the arithmetic (context within config, KV capacity maths holds); it is not a measured fact
- **Not comparable** — may be true, but is not grounds for comparing models
  (conditions unstated, proprietary metric)
- **Not reproduced** — a measured value; only re-running it under the stated conditions decides
- **不可 / contradicted** — arithmetic rules it out

```
[Conclusion] Single-value reliable 6 / not comparable 0 / undecided without reproduction 73 (contradicted 0)
```

The point of the split is that "cannot judge" is not an answer. It also prints why, with counts (out of scope / model unidentified / context not stated). A benchmark table is not a lie
because its conditions are missing — it is simply not usable as evidence for a ranking.

## What it can and cannot judge

| Claim | Compared against | Limit |
|---|---|---|
| speed-up (x) | bandwidth roofline | **decode only**; prefill/TTFT out of scope |
| context (k/M) | `max_position_embeddings` | rope extension / hosted variants can exceed it |
| tok/s | hardware bandwidth ceiling | **batched (B32, ×8, concurrent) is a different quantity** |
| benchmark % | are conditions (shots/tool/thinking) stated | if not: not comparable |
| capacity | KV pool × measured KV per token | whether the pool is per-rank |
| deltas | `A → B (+x%)` arithmetic | tables with deltas only |

### Aggregates, speculation, and modified weights

- **An aggregate is not a single stream**: a tok/s figure marked `@96u`, `126 streams`, `aggregate`, `/u` or `x8` is a concurrent total; the tool never compares it with the single-stream bandwidth ceiling.
- **No speculation breakdown, no comparison**: a figure in text that mentions `drafter`/`DSpark`/`DFlash`/`MTP`/`speculative` without a multiplier or acceptance rate is reported as "no breakdown given". If such a mention appears only elsewhere in the text, the verdict is "unclear whether this number includes speculation".
- **Weight provenance comes first**: the first line of the adoption card says whether the weights are the official checkpoint, re-quantized from it (and by whom), or modified. A number measured on weights that differ from the official release, with no such note near the claim, cannot stand as a default-configuration result.
- **Table cells are read too**: only columns whose header says `tok/s`, with the row label as context. The bandwidth ceiling is multiplied by the node count stated in the text (`4x DGX Spark`, etc.).

Unknown stays unknown. The tool never fills a gap with a guess. In particular, every tok/s figure is a **theoretical ceiling** (100% of bandwidth, single stream); real runs land at 60-75%.

## Toy models

A **toy model** is a shape-only model: tiny dimensions, untrained weights. Its `tok/s` says
"the model is small", not "the system is fast". If a document mentions `toy`, `init-toy`, `C_1=4, C_2=4`, or `d=64`,
the tool prints a warning and refuses to read those numbers as performance.

```
⚠ toy model numbers (a small, untrained model); not usable as a performance claim
```

## Install

None. Standard library only, Python 3.9+.

```bash
git clone <this repo> box-xray
cd box-xray
python3 analyze.py Qwen/Qwen4-35B-A3B --bits fp8
python3 spot_check.py --text "8.3x faster at 32k context, kv cache 1/8" \
    --model google/gemma-4-26B-A4B-it
```

Exit codes: `0` ok, `2` source unavailable, other = error.

## If an AI agent sets this up

No installation and no dependencies, so the instruction can be short. The full contract — boundaries,
exit codes, what not to do — is in [`AGENTS.md`](AGENTS.en.md).

```
Read AGENTS.en.md in this repository and use box-xray within the boundaries written there.
No setup is needed (Python 3.9+, standard library only). Verify with `bash tests/run_all.sh` (all tests pass; the count is printed).
```

## Output language

`--lang ja|en|zh|ko`, or `CLAIM_XRAY_LANG`, or inferred from `LANG` (no hint at all → Japanese, the original language). Verdict labels, reasons, warnings and help are all switched; all four languages are always kept in sync (missing keys, kana in zh/ko, and untranslated entries fail `tests/test_i18n_complete.py`, and `check.sh` verifies every CLI in all four languages).

## Network and privacy

- Fetching happens **only for the URL or repository you pass** (`http(s)` only). Nothing is fetched
  in the background. Redirects are followed, so pass URLs you trust.
- Sources: `huggingface.co` (cards, configs, file sizes), `github.com` / `raw.githubusercontent.com`
  (READMEs, PR pages), `publish.twitter.com` (oEmbed for X posts), and any other public page you pass.
- Caches: card text under `~/.cache/box-xray/bench-ledger/`, calibration values under
  `~/.config/box-xray/calib.json`. Delete either at any time.
- The local-LLM mode (`--llm`, **off by default**) sends the fetched text to
  `http://127.0.0.1:4000/v1/chat/completions`, i.e. to a model *you* run. It never leaves your host,
  but it does send text you pasted — do not use `--llm` on unpublished material.

## Full sweep

The full sweep enumerates text models and recipes from six sources (NVIDIA, DeepSeek, Qwen, GLM, MiaAI, Niko1221) on GitHub/HuggingFace and runs `spot_check` on each item. The list is in `../fullsweep/manifest.json`, per-item outputs in `../fullsweep/out/`, and the review notes in `../fullsweep/review.md`. Excluded categories (diffusion, audio, etc.) and their counts are recorded in the manifest, never silently dropped.

## Tests

```bash
bash tests/run_all.sh          # refusal / false-positive / positive regression tests
```

The tests are the point of the project: every false positive found on a real corpus (public repositories: MiaAI-Lab's 66 recipes and the official Google / NVIDIA / Qwen / DeepSeek / GLM
cards) has a regression test here.

Fixtures under `tests/fixtures/` are public model cards, fetched 2026-12-07:
- `google__gemma-4-26B-A4B-it.md` — huggingface.co/google/gemma-4-26B-A4B-it
- `Qwen__Qwen4-35B-A3B.md` — huggingface.co/Qwen/Qwen4-35B-A3B
- `Qwen__Qwen3-32B.md` — huggingface.co/Qwen/Qwen3-32B

## Design rules

- The LLM, if enabled (`--llm`), only *extracts*. It never judges. A candidate whose quote is not a
  verbatim substring of the source is discarded.
- A claim's value is verified against the **cell it came from**, not the document.
- The tool distinguishes "the source did not say" from "we could not read it", and says which.

## Credits and provenance

- **Contributor**: [tenhkspark](https://github.com/tenhkspark)
- **Control corpus (known-good)**: the DeepSeek V4.1 Flash inference-engine release
  [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) was used as the
  reference repository: every "contradicted" verdict it produced was treated as a bug in this tool,
  fixed, and pinned with a regression test.
- **AI tools used**: DeepSeek V4.1 Flash 1017 (implementation and sweeps), Grok 4.7 (pre-release
  review), Gemini Neon (pre-release review); findings and adopt/reject decisions are in
  [`REVIEW.en.md`](REVIEW.en.md).

## License

MIT. See `LICENSE`.