# AGENTS.md — 供安装或运行 box-xray 的 AI 代理阅读

本文件写给 AI 代理，而不是人类。它是契约：运行什么、不能做什么，以及如何区分真正的失败与预期内的失败。

[日本語](AGENTS.md) | [English](AGENTS.en.md) | [한국어](AGENTS.ko.md)

## 这是什么工具

一个内核（`model_xray.py`），两个入口。

- **`boxxray.py`** 回答「这台机器上能跑什么」：各精度是否装得下、给定上下文下的带宽上限、候选清单。
  数字由模型 config 与固定的硬件表推导；**不判定质量**。
- **`spot_check.py` / `analyze.py` / `bench_ledger.py`** 回答「这个数字能用来做什么」：按主张给出
  单值可信 / 不可用于比较 / 未复现无法判断 / 矛盾。

不判定模型好坏。

## 数值规范（必须遵守）

- 代理（`--agent`）只**读取**。没有逐字引用的字段一律丢弃，判定只由机械算术给出。正文里没有的引用、数值在引用之外、单位不紧邻数值，都不能使用。
- 正文提到卸载（memory saver、UVM、`--cpu-offload-gb`、NVMe 换出）时，超过内存的模型不要写「装不下」，写 `可以载入（以卸载为前提）` 以及超出部分放在哪里。
- 实测必须写**来源**：正文还是台帐（`measured.py`）。台帐只用**同一模型、同一台数、同一硬件**的记录。
- 实测超过上限时，必须给出**可能造成差距的机制**（投机解码、并行合计、KV 量化）以及**正文是否有记载**（机制的词、接受率指标、有无数值）。没有记载就写「本式无法解释」。
- 权重数量必须写**来源**（config 推算、实际文件、HF 元数据）。混合精度（fp4 专家＋fp8 注意力）无法用单一 bits 表示，要用实际文件的平均字节宽度。

## 安装

不需要。不要建 virtualenv，不要 pip install。

- Python 3.9 以上，仅标准库。
- 验证：`python3 -c "import ast; ast.parse(open('spot_check.py').read())"`，然后 `bash tests/run_all.sh`。
  期望结果为 全部通过（件数在运行时显示）。其他结果都说明检出已损坏；停下并报告。

## 用户会要求的命令

```bash
python3 analyze.py <hf-repo-or-url>            # 三行摘要
python3 spot_check.py --text "<claim text>"    # 判定手头文本中的主张
python3 spot_check.py --url <public-url>       # 抓取公开页面并判定
python3 model_xray.py <hf-repo> --bits fp8     # 在指定 GPU 上能否装下、上下文多长、上限多少 tok/s
python3 bench_ledger.py --card <hf-repo> --digest
python3 boxxray.py fit --hw <hw> --model <hf-repo> [--ctx 32768]      # 能否装下、上限多少
python3 boxxray.py rate --hw <hw> --model <hf-repo> --bits fp8 --ctx 32768
python3 boxxray.py shortlist --hw <hw> --ctx 32768 --top 5 [--trending 30]
python3 boxxray.py claim <url>                                        # 等同 spot_check --url
python3 adopt.py <url> --model <hf-repo> --nodes 4   # 采用判断卡片（一屏）
```

采用卡第一行是**权重来源**（官方原样／由官方再量化（谁做的）／修改版）。合计（`@96u`、`streams`）、投机（`drafter`、`DSpark`、`MTP`）以及用修改版权重测得的值，不与单流上限混在一起，而是作为「不可用于比较／不明」返回。表内单元格（列标题 `tok/s`）也会读取，上限按正文中的台数相乘。

`--hw` 的键来自 `model_xray.py` 的硬件表（例如 `gb10`、`rtx5090`、`rtx5080`、`m4max`、`m3ultra`）。
`boxxray fit` 选取能装下的最高精度；`shortlist` 只列出能装下的候选，按上限排序，绝不是质量排名。

需要指定语言时加 `--lang ja|en|zh|ko`。未指定时使用 `CLAIM_XRAY_LANG`，其次 `LANG`；毫无线索时为日语。

## 语言（不要跳过）

所有公开物一律四种语言：日语 `README.md`、英语 `README.en.md`、中文 `README.zh.md`、韩语
`README.ko.md`；`AGENTS` 与 `REVIEW` 同样各四份。所有用户可见的 CLI 字符串都经 `i18n.t()`，
并在 `i18n.json` 中带有 `en` / `zh` / `ko` 对译。

- 缺键会静默回落到日语。日语与中文共用汉字，看起来像已翻译。
  `tests/test_i18n_complete.py` 强制键集合、非空值、zh/ko 不含假名、含假名的键不得保持原文。
- `check.sh` 会把五个 CLI（`analyze`、`model_xray`、`bench_ledger`、`spot_check`、`boxxray`）
- 发布前运行 `python3 i18n_accept.py`（12 个实源 × 4 语言）。它使用网络，因此不放进 `tests/run_all.sh`。
  分别在 en/zh/ko 下跑一遍，出现假名即失败。

## 边界（不得越过）

- **网络**：只抓取用户给出的 URL 或仓库。不要添加后台抓取、遥测或上传。不要访问用户未指定的主机。
- **`--llm` 默认关闭，除非用户要求，必须保持关闭**。开启时会把抓到的正文发往
  `http://127.0.0.1:4000/v1/chat/completions`（用户自己运行的模型）。未公开材料、私有仓库、
  凭据、个人数据绝不开启。
- **不要改动 `i18n.json` 的占位符**。`{v1}`、`{v2}` 等必须在任何编辑后保留；增删或改名会在运行时
  破坏 `.format()`。
- **不要翻译引用列**。引用是原文，保持原样。
- **不要在 `i18n.t()` 之外添加用户可见字符串**。硬编码的日语会在三种语言里变成未翻译的行，
  而假名门禁只有在该命令真的输出它时才能抓到。
- **不要为了让某条主张通过而改写判定规则**。结果可疑时用 `--json` 或 `--tsv` 复现并报告；
  修复应固化为测试。

## 退出码

| 代码 | 含义 | 该怎么做 |
|---|---|---|
| 0 | 已判定 | 读输出 |
| 2 | 来源不可用（受限卡片、X 正文无法获取、404） | 向用户索取正文，用 `--text` 传入 |
| 其他 | 工具错误 | 报告 traceback；不要循环重试 |

## 结果在哪里

- 人读：stdout（按语言切换）
- 机读：`--tsv <path>`（列：verdict、kind、value、quote、offset、reason、usage）
- 模型适配路径用 `model_xray.py` 的 `--json`

## 之后如何回答用户

说明检查了什么、各判定的件数，以及 1〜2 条被判为「矛盾」的主张和否定它的算术。
不要加形容词；数字就是答案。