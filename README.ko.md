# box-xray

[![ci](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/tenhkspark/box-xray/actions/workflows/ci.yml)

선전 문구의 숫자를 산술로 번역합니다. 모델 카드, README, 블로그 글, PR, 스크린샷을 읽고
한 가지 질문에 답합니다.

> **이 숫자는 실제로 무엇에 쓸 수 있는가. 이 장비에는 무엇이 올라가는가.**

모델의 좋고 나쁨을 판정하지 않습니다. 그 주장이 검증 가능한지, 가능하다면 산술과 맞는지를 판정합니다.

[日本語](README.md) | [English](README.en.md) | [中文](README.zh.md)

## 하드웨어에서 시작(boxxray)

광고가 아니라 내 장비에서 시작합니다. 숫자는 config에서 유도하고, 품질은 판정하지 않습니다.

```
$ python3 boxxray.py fit --hw gb10 --model Qwen/Qwen4-35B-A3B --ctx 32768
DGX Spark (GB10)(대역폭 273 GB/s, 메모리 128 GB), Qwen/Qwen4-35B-A3B:
  bf16: 상주 120.0GB, KV 0.7GB@32,768, 상한 35 tok/s, 적재 불가
  fp8: 상주 60.0GB, KV 0.3GB@32,768, 상한 70 tok/s, 적재 가능
  nvfp4: 상주 30.0GB, KV 0.2GB@32,768, 상한 139 tok/s, 적재 가능
  -> 이 장비라면 fp8(적재 가능한 최고 정밀도)
```

- `fit` — 각 정밀도 적재 여부(bf16 -> fp8 -> nvfp4, 적재 가능한 최고 정밀도 선택)
- `rate` — 문맥 N에서의 상한 tok/s(대역폭 x 효율 / 토큰당 읽기량)
- `shortlist` — 적재 가능한 후보를 위에서부터 나열(HF trending 또는 수동 목록)
- `claim` — 주장 검산(`spot_check.py`에 위임)
- `adopt` — 채택 판단 카드: **가중치 출처**(공식 그대로/공식에서 재양자화/변형), 도입 장애물, 되돌리기 난이도, 성능 전망

300가지 양자화는 네 가지 바이트 폭(bf16/fp8/nvfp4/q4)으로 수렴합니다. MLA(DeepSeek 계열)의 KV는
식의 밖이라 「불명」으로 출력하고 실측을 요구합니다.

## 도구 목록

| 도구 | 답하는 질문 | 사용법 |
|---|---|---|
| `analyze.py` | 입구. 모델 이름이나 URL을 주면 세 줄로 답함 (`--llm` 기본 꺼짐) | `python3 analyze.py <repo or URL>` |
| `model_xray.py` | 내 하드웨어에 올라가는가, 어느 문맥까지, 상한은 몇 tok/s인가 | `python3 model_xray.py <repo> --bits fp8 --hw gb10` |
| `bench_ledger.py` | 이 벤치 표를 비교에 쓸 수 있는가 | `python3 bench_ledger.py --compare "<repo>" --digest` |
| `spot_check.py` | 글·PR·게시물·이미지의 주장을 판정 | `python3 spot_check.py --url <URL>` |
| `measured.py` | 실측 tok/s 대장. 수치를 안 적은 레시피도 비교 가능 | `python3 measured.py add --model <repo> -t 71.3 --hw gb10 --nodes 4` |

## 오프로드와 실측(measured, adopt)

- **오프로드 읽기**: 본문에 memory saver, UVM, `--cpu-offload-gb`, NVMe 스필가 있으면 RAM을 넘는 모델을 "적재 불가"로 말하지 않습니다:
  `■ 적재 가능(오프로드 전제): 필요 561GB / 물리 RAM 464GB. 초과 97GB는 페이지 퇴피에 두고 필요한 페이지만 읽음`
- **초과의 대가**: 통합 메모리(GB10 등)는 대역폭이 같아 추가 0. 호스트 RAM은 PCIe 54GB/s, NVMe는 7GB/s로 상한에 더합니다.
- **실측 대장**(`measured.py`): 수치가 없는 레시피도 같은 모델·같은 대수·같은 하드웨어의 실측이 있으면 비교합니다. 대장은 `~/.cache/box-xray/measured.json`(`BOXXRAY_MEASURED`로 교체).
- **격차 해석**: 실측이 상한을 넘으면 그 격차를 낼 수 있는 메커니즘(추측 디코딩·병렬 합산·KV 양자화)를 격차 크기로 걸러 제시하고, 본문에 명시가 있는지 보고합니다. 수치만 있고 기구가 없는 글은 `본문 명시 없음(이 식으로는 설명 불가)`이 됩니다.
## 에이전트 보조(선택, 기본은 로컬 서버)

숫자의 **읽기**만 AI가 돕고, **판정은 기계의 산술만** 합니다.

- 분담 고정: 에이전트는 조건 카드(하드웨어·모델·정밀도·문맥·배치·기준·추측 내역)와 주장을 **원문 그대로 인용과 함께** 돌려줄 뿐. 추론·단위 변환·품질 판단은 하지 않습니다.
- 인용이 본문의 부분 문자열이 아니면 버리고, 수치는 인용 안에 있어야 하며 단위는 수치 옆에 있어야 합니다. 버린 건수는 출력에 나옵니다.
- `--agent auto`(기본): `127.0.0.1:4000` 로컬 보드가 응답할 때만 사용. `--agent off`는 순수 기계.
- 같은 본문의 두 번째 읽기는 캐시를 씁니다(`~/.cache/box-xray/agent-cache.json`, `BOXXRAY_AGENT_CACHE`/`BOXXRAY_AGENT_MODEL`로 교체). `--verbose`는 조건 카드와 버린 이유를 보여줍니다.
- `--history posts.jsonl`: 직접 준비한 과거 게시물(한 줄 한 건)에서 수치 게시물 중 검증 조건 미기재의 분자·분모를 셉니다. 수집은 내장하지 않으며(스크레이핑 없음), 계정 점수나 평가어는 출력하지 않습니다.

- `bench_ledger.py`도 같은 조건 카드를 씁니다(에이전트가 표 머리글·캡션을 읽고, 비교 판정은 기계).
- **잘린 게시물**: X가 본문을 자를 때는 「본문이 X 표시 한도에서 잘렸습니다」를 표시하고, 잘린 뒤의 수치는 판정에 포함하지 않습니다.
- **같은 수치 중복**: 같은 수치가 두 번 잡히면 단위가 더 구체적인 쪽(tok/s 등)만 남깁니다.
- **메타 정보**: 모델 크기(35B, 0.6B)와 메모리(32GB)는 「메타 정보(판정 제외)」 별도 줄에 집계할 뿐, 속도 판정에는 쓰지 않습니다.
- **OCR 없는 환경**: 이미지를 전달해도 예외를 발생시키지 않고 「--text로 본문을 넘겨 주세요」를 표시하고 종료합니다(판정 없음).
- **PDF 한계**: 2단 구성은 읽기 순서가 섞이고, 표 셀과 수치의 대응은 본문 추출로 유지되지 않습니다. 위첨자(10^3)는 `103`으로 떨어질 수 있으며, 그때는 주석을 달고 자동 판정하지 않습니다. 주요 표는 직접 검산하고 「표N·조건」을 명시하세요.
- **요약 줄**: 카드 끝에 `■ 요약: 판정｜가중치 GB/대｜오프로드｜상한 tok/s｜실측(배율, 기구, 명시)`.

## 판정 읽는 법

`spot_check` 는 주장마다 "독자가 이 값을 무엇에 쓸 수 있는지"를 돌려줍니다.

- **단일 값 신뢰** — 산술과 모순되지 않음(문맥이 config 안, KV 용량 계산 성립). 실측 사실은 아님
- **비교 불가** — 값은 맞을 수 있지만 모델 비교의 근거는 아님 (조건 미기재, 독자 지표)
- **재현 미실시** — 측정값. 적힌 조건에서 다시 측정해야 결정됨
- **不可 / 불가** — 산술이 부정함

```
【결론】단일값 신뢰 6건 / 비교에 쓸 수 없음 0건 / 재현 없이는 판단 불가 73건(모순 0)
```


### 합계·추측·변형 가중치

- **합계는 단일 스트림이 아니다**: `@96u`, `126 streams`, `aggregate`, `/u`, `×8`이 붙은 tok/s는 동시 실행 합계로 다루고, 단일 스트림 대역폭 상한과 비교하지 않는다.
- **추측 내역이 없으면 비교 불가**: `drafter`/`DSpark`/`DFlash`/`MTP`/`speculative`가 나오는 수치에 배율·수용률이 없으면 「내역이 없음」으로 반환한다. 본문 다른 곳에만 적혀 있으면 「이 수치가 추측 디코딩을 포함하는지 불명」으로 한다.
- **가중치 출처를 먼저 낸다**: 채택 카드 첫 줄이 「공식 그대로/공식에서 재양자화(누가)/변형」이다. 공식과 다른 가중치로 측정했고 그 사실이 주장 근처에 없으면, 기본 구성의 실적으로 쓸 수 없다.
- **표 셀도 읽는다**: 열 제목이 `tok/s`인 열만, 행 라벨을 문맥으로 읽는다. 대역폭 상한은 본문의 대수(`4× DGX Spark` 등)로 곱한다.

이 구분의 요점은 "판정 불가"가 답이 아니라는 것입니다. 왜 그런지(적용 범위 밖/모델 불명/문맥 미기재)도 건수와 함께 표시합니다. 벤치 표는 조건이 없어서 거짓이 아니라,
**순위의 근거로 쓸 수 없을 뿐**입니다.

## 판정할 수 있는 것 / 없는 것

| 주장 | 맞대는 대상 | 한계 |
|---|---|---|
| 배율 (x/배) | 대역폭 상한 (roofline) | **decode만**. prefill·TTFT는 범위 밖 |
| 문맥 (k/M) | `max_position_embeddings` | rope 확장·호스팅 버전은 넘을 수 있음 |
| tok/s | 하드웨어 대역폭 상한 | **병렬(B32, ×8, 동시 접속)은 다른 양** |
| 벤치 % | 조건(shot/tool/thinking)이 적혀 있는가 | 없으면 비교 불가 |
| 용량 | KV 풀 × 실측 KV/token | 풀이 rank 단위인가 |
| 차이 | `A → B (+x%)` 산술 | 차이만 있는 표 |

모르는 것은 모른다고 돌려줍니다. 추측으로 채우지 않습니다. 특히 tok/s는 **이론 상한**(대역폭 100%·단일 스트림)이며, 실측은 보통 60~75%에 머뭅니다.

## 토이 모델

**토이 모델**은 모양만 있는 모델입니다(차원이 극소, 가중치는 미학습). 그 `tok/s` 는 "모델이 작다"는
뜻일 뿐 "시스템이 빠르다"는 뜻이 아닙니다. 문서에 `toy`, `init-toy`, `C_1=4, C_2=4`, `d=64` 가 나오면
경고를 내고 그 숫자를 성능 주장으로 읽지 않습니다.

```
⚠ 토이 모델(학습하지 않은 작은 모델)의 숫자입니다. 성능 주장으로 쓸 수 없습니다
```

## 사용법

설치 불필요. 표준 라이브러리만, Python 3.9 이상.

```bash
git clone <this repo> box-xray
cd box-xray
python3 analyze.py Qwen/Qwen4-35B-A3B --bits fp8
python3 spot_check.py --text "8.3x faster at 32k context, kv cache 1/8" \
    --model google/gemma-4-26B-A4B-it
```

종료 코드: `0` 정상, `2` 소스 취득 불가, 그 외 오류.

## AI 에이전트에게 맡길 때

설치도 의존성도 없으므로 지시문은 짧아도 됩니다. 경계·종료 코드·하면 안 되는 일은 [`AGENTS.md`](AGENTS.ko.md) 에 모두 적혀 있습니다.

```
이 저장소의 AGENTS.ko.md 를 읽고, 거기 적힌 경계 안에서 box-xray 를 사용할 것.
설치는 불필요(Python 3.9+, 표준 라이브러리만). `bash tests/run_all.sh` 로 확인(전부 통과, 건수는 실행 시 표시).
```

## 출력 언어

`--lang ja|en|zh|ko` 로 전환합니다. 지정이 없으면 환경변수 `CLAIM_XRAY_LANG`, 그것도 없으면 `LANG` 에서 추정합니다(단서가 전혀 없으면 일본어, 즉 원문 언어). 판정 라벨·이유·경고·도움말이 모두 전환되며, 4개 언어는 반드시 맞춥니다(키 누락·zh/ko 가나 혼입·미번역은 `tests/test_i18n_complete.py`가 걸러내고, `check.sh`는 모든 CLI를 4개 언어로 실행해 확인합니다).

## 네트워크와 프라이버시

- 가져오기는 **넘긴 URL만** (http(s) 한정). 백그라운드 수집은 없습니다. 리다이렉트는 따라가므로
  신뢰하는 URL만 넘기세요.
- 사용하는 곳: `huggingface.co`(카드·config·파일 크기), `github.com` / `raw.githubusercontent.com`
  (README·PR), `publish.twitter.com`(X 게시물 oEmbed), 그리고 넘긴 임의의 공개 페이지.
- 캐시: 카드 본문은 `~/.cache/box-xray/bench-ledger/`, 보정값은
  `~/.config/box-xray/calib.json`. 언제든 지워도 됩니다.
- 로컬 LLM 모드(`--llm`, **기본 꺼짐**)는 가져온 본문을
  `http://127.0.0.1:4000/v1/chat/completions` 로 보냅니다. 내 호스트 밖으로 나가지는 않지만,
  붙여 넣은 본문은 그 모델에 전달됩니다. 미공개 자료에는 쓰지 마세요.

## 전체 스윕(full sweep)

6개 배포처(NVIDIA, DeepSeek, Qwen, GLM, MiaAI, Niko1221)의 GitHub/HuggingFace에서 텍스트 모델과 레시피를 나열하고, 항목마다 `spot_check`를 실행합니다. 목록은 `../fullsweep/manifest.json`, 항목별 출력은 `../fullsweep/out/`, 확인 메모는 `../fullsweep/review.md`에 남깁니다. 제외한 분류(확산·오디오 등)와 건수도 manifest에 기록해 기록 없이 누락하지 않습니다.

## 테스트

```bash
bash tests/run_all.sh          # 거부·오판·양성 회귀 테스트
```

테스트가 이 프로젝트의 본체입니다. 실제 코퍼스(여러 공개 저장소, MiaAI-Lab의 66개 레시피,
Google / NVIDIA / Qwen / DeepSeek / GLM 공식 카드)에서 나온 오판 유형은 모두 여기에 회귀 테스트로
고정되어 있습니다.

`tests/fixtures/` 는 공개 모델 카드(2026-12-07 취득):
- `google__gemma-4-26B-A4B-it.md` — huggingface.co/google/gemma-4-26B-A4B-it
- `Qwen__Qwen4-35B-A3B.md` — huggingface.co/Qwen/Qwen4-35B-A3B
- `Qwen__Qwen3-32B.md` — huggingface.co/Qwen/Qwen3-32B

## 설계 원칙

- LLM(`--llm`, 선택)은 **추출만** 합니다. 판정하지 않습니다. 원문에 축자로 일치하지 않는 후보는 버립니다.
- 값은 문서 전체가 아니라 **그 값이 있던 셀**과 맞댑니다.
- "원문에 없다"와 "우리가 못 읽었다"를 구분해 어느 쪽인지 밝힙니다.

## Credits and provenance

- **Contributor**: [tenhkspark](https://github.com/tenhkspark)
- **알려진 올바른 기준**: DeepSeek V4.1 Flash 추론 엔진 버전
  [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) 를 참조 저장소로 삼아,
  여기서 "불가"가 나올 때마다 이 도구의 버그로 보고 고쳐 회귀 테스트로 고정했습니다.
- **만드는 데 쓴 AI**: DeepSeek V4.1 Flash 1017(구현·스윕의 주체), Grok 4.7(공개 전 리뷰),
  Gemini Neon(공개 전 리뷰). 지적과 채택/기각 판단은 [`REVIEW.ko.md`](REVIEW.ko.md) 에 기록했습니다.

## 라이선스

MIT. `LICENSE` 참조.