# box-xray

[![ci](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml)

把宣传里的数字翻译成算术。它读取模型卡、README、博客文章、PR 或截图，只回答一个问题。

> **这个数字，到底能用来做什么？这台机器能装下什么？**

它不判断模型好不好，只判断这个说法能不能验证；能验证时，再核对算术是否成立。

[日本語](README.md) | [English](README.en.md) | [한국어](README.ko.md)

## 从硬件出发（boxxray）

先问你的机器，而不是先看宣传。数字由 config 推导；不判定质量。

```
$ python3 boxxray.py fit --hw gb10 --model Qwen/Qwen4-35B-A3B --ctx 32768
DGX Spark (GB10)（带宽 273 GB/s，内存 128 GB），Qwen/Qwen4-35B-A3B：
  bf16：常驻 120.0GB，KV 0.7GB@32,768，上限 35 tok/s，装不下
  fp8：常驻 60.0GB，KV 0.3GB@32,768，上限 70 tok/s，能装下
  nvfp4：常驻 30.0GB，KV 0.2GB@32,768，上限 139 tok/s，能装下
  → 这台机器选 fp8（能装下的最高精度）
```

- `fit` — 各精度能否装下（bf16 → fp8 → nvfp4，取能装下的最高精度）
- `rate` — 上下文 N 时的上限 tok/s（带宽 × 效率 ÷ 每 token 读取量）
- `shortlist` — 把能装下的候选从上往下排列（HF trending 或手头列表）
- `claim` — 核对主张（交给 `spot_check.py`）
- `adopt` — 采用判断卡：**权重来源**（官方原样／由官方再量化／修改版）、导入阻碍、回退难度、性能预期

300 种量化收敛为四种字节宽度（bf16/fp8/nvfp4/q4）。MLA（DeepSeek 系）的 KV 不在公式内，
输出为「不明」，需要实测。

## 工具一览

| 工具 | 回答的问题 | 用法 |
|---|---|---|
| `analyze.py` | 入口：给模型名或 URL，三行出结论（`--llm` 默认关闭） | `python3 analyze.py <repo or URL>` |
| `model_xray.py` | 能不能装进我的硬件、支持多长上下文、上限多少 tok/s | `python3 model_xray.py <repo> --bits fp8 --hw gb10` |
| `bench_ledger.py` | 这张基准表到底能不能比 | `python3 bench_ledger.py --compare "<repo>" --digest` |
| `spot_check.py` | 判定文章、PR、帖子、图片里的说法 | `python3 spot_check.py --url <URL>` |
| `measured.py` | 实测 tok/s 的台帐，让没有写数值的配方也能比较 | `python3 measured.py add --model <repo> -t 71.3 --hw gb10 --nodes 4` |

## 卸载与实测（measured、adopt）

- **读取卸载**：正文提到 memory saver、UVM、`--cpu-offload-gb` 或 NVMe 换出时，超过内存的模型不再判为「装不下」：
  `■ 可以载入（以卸载为前提）：需要 561GB / 物理内存 464GB。超出 97GB 放在页面换出，只读取用到的页`
- **超出的代价**：统一内存（GB10 等）带宽相同，不计额外；主机 RAM 走 PCIe 按 54GB/s、NVMe 按 7GB/s 计入上限。
- **实测台帐**（`measured.py`）：即使配方没写数值，只要同一模型、同一台数、同一硬件有实测，就能比较。台帐在 `~/.cache/box-xray/measured.json`（`BOXXRAY_MEASURED` 可替换）。
- **解读差距**：实测超过上限时，按差距大小筛出可能造成它的机制（投机解码、并行合计、KV 量化），并报告正文是否有明确记载。只写数字不写机制的帖子会得到 `正文无记载（本式无法解释）`。
## 代理协助（可选，默认本地服务）

只让 AI 协助“读取数字”，**判定仅由机械的算术**给出。

- 分工固定：代理只返回条件卡（硬件、模型、精度、上下文、批大小、基线、投机明细）和主张，且**必须带逐字引用**。不做推断、单位换算或好坏判断。
- 引用不是正文子串就丢弃；数值必须出现在引用内（单位要紧挨数值）。丢弃条数会显示在输出里。
- `--agent auto`（默认）：仅当 `127.0.0.1:4000` 的本地服务响应时使用。`--agent off` 为纯程序判定。
- 同一正文第二次读取会命中缓存（`~/.cache/box-xray/agent-cache.json`，可用 `BOXXRAY_AGENT_CACHE` / `BOXXRAY_AGENT_MODEL` 替换）。`--verbose` 显示条件卡与丢弃理由。
- `--history posts.jsonl`：从你自备的历史帖子（一行一条）统计“数值帖子中未写验证条件”的分子与分母。不内置抓取；不输出账号评分或评价词。

- `bench_ledger.py` 也使用同一条件卡（代理读取表头与表注，比较判定由机械完成）。
- **被截断的帖子**：当 X 截断正文时，会在正文上方标出「注：正文在 X 的显示上限处被截断」，截断之后的数值不参与判定。
- **同一数值重复**：同一数值被提取两次时，只保留单位更具体的一条（如 tok/s）。
- **元数据**：模型大小（35B、0.6B）与内存（32GB）只计入「元数据（不参与判定）」这一行，不用于速度判定。
- **无 OCR 环境**：传入图片也不会抛出异常，而是提示「请用 --text 传入正文」后退出（不做判定）。
- **PDF 的局限**：分栏会打乱阅读顺序，表格单元格与数值的对应在正文提取中无法保持。上标（10^3）可能变成 `103`，此时会标注「可能是 10 的幂被压平」并不做自动判定。主要表格请手算复核，并注明「表N·条件」。
- **摘要行**：卡片末尾输出 `■ 摘要：判定｜权重 GB/台｜卸载｜上限 tok/s｜实测（倍率、机制、记载）`。

## 怎么读判定

`spot_check` 对每条说法给出「读者能拿它做什么」。

- **单值可信** — 与算术不矛盾（上下文在配置范围内、KV 容量计算成立），但并不等于实测事实
- **不可比较** — 数值可能没错，但不能作为模型比较的依据（条件未写明、自有指标）
- **未复现** — 测量值；不在写明条件下重测就无法判断
- **不可 / 不成立** — 算术否定它

```
【结论】单值可信 6 件 / 不可用于比较 0 件 / 未复现无法判断 73 件（矛盾 0）
```


### 合计、投机与修改版权重

- **合计不是单流**: 带 `@96u`、`126 streams`、`aggregate`、`/u`、`×8` 的 tok/s 视为并发合计，不与单流的带宽上限比较。
- **没有投机明细就不能比较**: 正文提到 `drafter`／`DSpark`／`DFlash`／`MTP`／`speculative` 的数值，若没写倍率与接受率，就返回「未写明明细」。若该提法只出现在正文别处，则返回「无法确定该数值是否包含投机」。
- **先给出权重来源**: 采用卡第一行是「官方原样／由官方再量化（谁做的）／修改版」。在官方之外的权重上测得、且主张附近没有说明的数值，不能当作默认配置的实测结果。
- **表内单元格也会读取**: 只读列标题为 `tok/s` 的列，以行标签为上下文。带宽上限按正文中的台数（`4× DGX Spark` 等）相乘。

区分的要点是：「无法判断」不是答案。还会按原因给出件数（超出适用范围／模型不明／未写明上下文）。基准表不是因为没写条件就是假的，它只是**不能当作排名的证据**。

## 能判断什么、不能判断什么

| 说法 | 对照对象 | 边界 |
|---|---|---|
| 倍数（x/倍） | 带宽上限（roofline） | **只算 decode**；prefill、TTFT 不在范围内 |
| 上下文（k/M） | `max_position_embeddings` | rope 扩展、托管版本可能超出 |
| tok/s | 硬件带宽上限 | **并行（B32、×8、并发）是另一个量** |
| 基准 % | 是否写明条件（shot/tool/thinking） | 没写：不可比较 |
| 容量 | KV 池 × 实测 KV/token | 池是否按 rank 计 |
| 差值 | `A → B (+x%)` 的算术 | 只有差值的表 |

不知道就返回不知道，绝不用猜测填补。尤其 tok/s 都是**理论上限**（带宽 100%、单流），实测通常只有 60〜75%。

## 玩具模型

**玩具模型**只有形状（维度极小、权重未训练）。它的 `tok/s` 只说明「模型很小」，不说明「系统很快」。
文中出现 `toy`、`init-toy`、`C_1=4, C_2=4`、`d=64` 时，工具会警告，并不把这些数字当作性能主张。

```
⚠ 这是玩具模型（未训练的小模型）的数字，不能作为性能主张使用
```

## 用法

无需安装。只用标准库，Python 3.9 以上。

```bash
git clone <this repo> box-xray
cd box-xray
python3 analyze.py Qwen/Qwen4-35B-A3B --bits fp8
python3 spot_check.py --text "8.3x faster at 32k context, kv cache 1/8" \
    --model google/gemma-4-26B-A4B-it
```

退出码：`0` 正常，`2` 取不到源，其他为错误。

## 交给 AI 代理使用时

无需安装、只用标准库，提示词可以很短。完整的约定（边界、退出码、禁止事项）写在 [`AGENTS.md`](AGENTS.zh.md)。

```
阅读本仓库的 AGENTS.zh.md，并在其写明的边界内使用 box-xray。
无需安装（Python 3.9+，仅标准库）。用 `bash tests/run_all.sh` 验证（全部通过，件数在运行时显示）。
```

## 输出语言

用 `--lang ja|en|zh|ko` 切换，也可以用环境变量 `CLAIM_XRAY_LANG`，或从 `LANG` 推断（完全没有线索时用日语，即原文语言）。判定标签、理由、警告与帮助全部切换；四种语言始终保持齐全（缺键、zh/ko 混入假名及未翻译项会被 `tests/test_i18n_complete.py` 拦截，`check.sh` 会在四种语言下运行全部 CLI 进行验证）。

## 网络与隐私

- 只抓取**你传入的 URL**（仅 http(s)），没有后台抓取。会跟随重定向，所以只传可信的 URL。
- 使用的站点：`huggingface.co`（模型卡、config、文件大小）、`github.com` / `raw.githubusercontent.com`
  （README、PR）、`publish.twitter.com`（X 帖子的 oEmbed），以及你传入的任意公开页面。
- 缓存：模型卡正文在 `~/.cache/box-xray/bench-ledger/`，校准值在
  `~/.config/box-xray/calib.json`。随时可删。
- 本地 LLM 模式（`--llm`，**默认关闭**）会把抓到的正文发到
  `http://127.0.0.1:4000/v1/chat/completions`，即你自己运行的模型。它不会离开你的主机，
  但会把你粘贴的内容交给该模型——未公开资料请勿使用。

## 全量扫描（full sweep）

从六个来源（NVIDIA、DeepSeek、Qwen、GLM、MiaAI、Niko1221）的 GitHub/HuggingFace 列出文本模型与配方，逐条运行 `spot_check`。清单在 `../fullsweep/manifest.json`，逐条输出在 `../fullsweep/out/`，审查记录在 `../fullsweep/review.md`。被排除的类别（扩散、音频等）及数量也记入 manifest，不会静默丢弃。

## 测试

```bash
bash tests/run_all.sh          # 拒判 / 误判 / 阳性 回归测试
```

测试就是这个项目的本体。在真实语料（多个公开仓库、MiaAI-Lab 的 66 个配方、Google / NVIDIA / Qwen /
DeepSeek / GLM 的官方模型卡）上发现的每一类误判，都在这里有回归测试。

`tests/fixtures/` 是公开模型卡（2026-12-07 取得）：
- `google__gemma-4-26B-A4B-it.md` — huggingface.co/google/gemma-4-26B-A4B-it
- `Qwen__Qwen4-35B-A3B.md` — huggingface.co/Qwen/Qwen4-35B-A3B
- `Qwen__Qwen3-32B.md` — huggingface.co/Qwen/Qwen3-32B

## 设计原则

- LLM（`--llm`，可选）**只做抽取**，不做判定。与原文不能逐字对上的候选一律丢弃。
- 数值与**它所在的那个单元格**核对，而不是整篇文档。
- 区分「原文没写」和「我们没读到」，并说明是哪一个。

## Credits and provenance

- **Contributor**: [tenhkspark](https://github.com/tenhkspark)
- **已知正确的对照**：DeepSeek V4.1 Flash 推理引擎版本
  [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) 作为参照仓库；
  它每出现一次「不可」，就当作本工具的 bug 修掉，并加上回归测试。
- **制作所用的 AI**：DeepSeek V4.1 Flash 1017（实现与扫描的主体）、Grok 4.7（发布前评审）、
  Gemini Neon（发布前评审）；意见与采纳/不采纳的判断记录在 [`REVIEW.zh.md`](REVIEW.zh.md)。

## 许可

MIT，见 `LICENSE`。