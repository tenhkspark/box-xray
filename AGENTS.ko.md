# AGENTS.md — box-xray를 설치하거나 실행하는 AI 에이전트용

이 파일은 사람이 아니라 AI 에이전트를 위해 쓰였습니다. 계약입니다: 무엇을 실행하고, 무엇을 해서는 안 되며,
진짜 실패와 예상된 실패를 어떻게 구분하는가.

[日本語](AGENTS.md) | [English](AGENTS.en.md) | [中文](AGENTS.zh.md)

## 이 도구는 무엇인가

코어는 하나(`model_xray.py`), 입구는 둘입니다.

- **`boxxray.py`** 는 "이 장비에서 무엇이 도는가"에 답합니다. 정밀도별 적재 여부, 문맥 N에서의 대역폭 상한,
  후보 목록. 숫자는 모델 config와 고정 하드웨어 표에서 유도하며 **품질은 판정하지 않습니다**.
- **`spot_check.py` / `analyze.py` / `bench_ledger.py`** 는 "이 숫자를 무엇에 쓸 수 있는가"에 답합니다.
  주장마다 단일값 신뢰 / 비교에 쓸 수 없음 / 재현 없이는 판단 불가 / 모순.

모델의 좋고 나쁨은 판정하지 않습니다.

## 수치 규칙 (반드시 지킬 것)

- 에이전트(`--agent`)는 **읽기만** 합니다. 원문 그대로의 인용이 없는 항목은 버리고, 판정은 기계의 산술만 합니다. 본문에 없는 인용·인용 밖의 수치·수치 옆이 아닌 단위는 쓰지 않습니다.
- 본문에 오프로드(memory saver, UVM, `--cpu-offload-gb`, NVMe 스필)가 있으면 RAM을 넘는 모델에 "적재 불가"라고 쓰지 않습니다. `적재 가능(오프로드 전제)`와 초과분이 어디에 있는지 씁니다.
- 실측은 **출처**를 씁니다: 본문인지 대장(`measured.py`)인지. 대장은 **같은 모델·같은 대수·같은 하드웨어** 기록만 사용합니다.
- 실측이 상한을 넘으면 **격차를 낼 수 있는 메커니즘**(추측 디코딩·병렬 합산·KV 양자화)와 **본문 명시 여부**(기구의 단어·수용률 지표·수치 유무)를 반드시 붙입니다. 명시가 없으면 "이 식으로는 설명 불가"라고 씁니다.
- 가중치 수의 **출처**를 씁니다(config 계산, 실제 파일, HF 메타데이터). 혼합 정밀도(fp4 전문가＋fp8 어텐션)는 하나의 bits로 표현할 수 없으므로 실제 파일의 평균 바이트 폭을 씁니다.

## 설치

필요 없습니다. virtualenv도 pip도 만들지 않습니다.

- Python 3.9 이상, 표준 라이브러리만.
- 확인: `python3 -c "import ast; ast.parse(open('spot_check.py').read())"` → `bash tests/run_all.sh`.
  기대 결과는 전부 통과(건수는 실행 시 표시). 그 밖의 값은 손상된 체크아웃입니다. 멈추고 보고하십시오.

## 사용자가 요청할 명령

```bash
python3 analyze.py <hf-repo-or-url>            # 세 줄 요약
python3 spot_check.py --text "<claim text>"    # 손에 있는 본문의 주장 판정
python3 spot_check.py --url <public-url>       # 공개 페이지를 받아 판정
python3 model_xray.py <hf-repo> --bits fp8     # 지정 GPU에 적재되는가, 문맥은 얼마나, 상한은 몇 tok/s인가
python3 bench_ledger.py --card <hf-repo> --digest
python3 boxxray.py fit --hw <hw> --model <hf-repo> [--ctx 32768]      # 적재 여부와 상한
python3 boxxray.py rate --hw <hw> --model <hf-repo> --bits fp8 --ctx 32768
python3 boxxray.py shortlist --hw <hw> --ctx 32768 --top 5 [--trending 30]
python3 boxxray.py claim <url>                                        # spot_check --url 과 같음
python3 adopt.py <url> --model <hf-repo> --nodes 4   # 채택 판단 카드(한 화면)
```

채택 카드 첫 줄은 **가중치 출처**(공식 그대로/공식에서 재양자화(누가)/변형)입니다. 합계(`@96u`, `streams`), 추측(`drafter`, `DSpark`, `MTP`), 변형 가중치로 측정한 값은 단일 스트림 상한과 섞지 않고 「비교에 쓸 수 없음/불명」으로 반환합니다. 표 셀(열 제목 `tok/s`)도 읽고, 상한은 본문의 대수로 곱합니다.

`--hw` 키는 `model_xray.py` 의 하드웨어 표에서 옵니다(예: `gb10`, `rtx5090`, `rtx5080`, `m4max`, `m3ultra`).
`boxxray fit` 은 적재되는 것 중 가장 높은 정밀도를 고르고, `shortlist` 는 적재되는 후보만 상한 순으로
나열합니다(품질 순위가 아닙니다).

출력 언어는 `--lang ja|en|zh|ko`. 지정이 없으면 `CLAIM_XRAY_LANG`, 다음 `LANG`, 단서가 없으면 일본어입니다.

## 언어 (건너뛰지 말 것)

공개물은 항상 네 언어입니다: 일본어 `README.md`, 영어 `README.en.md`, 중국어 `README.zh.md`,
한국어 `README.ko.md`. `AGENTS` 와 `REVIEW` 도 각각 네 벌입니다. 사용자에게 보이는 CLI 문자열은 모두
`i18n.t()` 를 거치고 `i18n.json` 에 `en` / `zh` / `ko` 대역을 가집니다.

- 키가 없으면 조용히 일본어로 떨어집니다. 한자는 중국어와 겹쳐 "번역됨"처럼 보입니다.
  `tests/test_i18n_complete.py` 가 키 집합, 빈 값, zh/ko의 가나, 가나가 있는 키의 미번역을 강제합니다.
- `check.sh` 는 다섯 CLI(`analyze`, `model_xray`, `bench_ledger`, `spot_check`, `boxxray`)를
- 공개 전에 `python3 i18n_accept.py` 를 실행합니다(실제 12소스 × 4언어). 네트워크를 쓰므로 `tests/run_all.sh` 에 넣지 않습니다.
  en/zh/ko로 각각 실행해 가나가 나오면 실패시킵니다.

## 경계 (넘지 말 것)

- **네트워크**: 사용자가 준 URL이나 저장소만 받습니다. 백그라운드 수집, 텔레메트리, 업로드를 더하지 않습니다.
  지목되지 않은 호스트를 가져오지 않습니다.
- **`--llm` 은 기본 꺼짐이며 사용자가 요청하기 전에는 꺼진 채로 둡니다.** 켜면 받은 본문을
  `http://127.0.0.1:4000/v1/chat/completions`(사용자가 돌리는 모델)로 보냅니다. 미공개 자료, 비공개
  저장소, 자격 증명, 개인 데이터에서는 절대 켜지 않습니다.
- **`i18n.json` 의 자리표시자를 바꾸지 않습니다.** `{v1}`, `{v2}` … 는 어떤 편집에서도 남겨야 합니다.
  더하거나 이름을 바꾸면 실행 시 `.format()` 이 깨집니다.
- **인용 열을 번역하지 않습니다.** 인용은 원문 그대로입니다.
- **`i18n.t()` 밖에 사용자 가시 문자열을 더하지 않습니다.** 하드코딩된 일본어는 세 언어에서 미번역 줄이 되고,
  가나 게이트는 그 명령이 실제로 출력할 때만 잡습니다.
- **판정을 "통과"시키려고 규칙을 고치지 않습니다.** 이상하면 `--json` 이나 `--tsv` 로 재현해 보고하고,
  고치는 일은 테스트로 고정합니다.

## 종료 코드

| 코드 | 의미 | 어떻게 할 것 |
|---|---|---|
| 0 | 판정함 | 출력을 읽는다 |
| 2 | 가져올 수 없음(게이트 카드, X 본문 불가, 404) | 사용자에게 본문을 요청해 `--text` 로 넘긴다 |
| 그 밖 | 도구 오류 | traceback을 보고한다. 루프로 재시도하지 않는다 |

## 결과가 있는 곳

- 사람용: stdout(언어 전환)
- 기계용: `--tsv <path>`(열: verdict, kind, value, quote, offset, reason, usage)
- 모델 적합 경로는 `model_xray.py` 의 `--json`

## 끝난 뒤 사용자에게 답하는 법

무엇을 확인했는지, 판정별 건수, 그리고 "모순"이 된 1〜2건과 그것을 부정한 산술을 보입니다.
형용사를 더하지 않습니다. 숫자가 답입니다.