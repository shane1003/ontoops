# 내부-6 RAGAS 충실도: 논문용 서술 (6차 기준)

- 기준 실행: 6차(develop `1482407`, 2026-12-02)의 IPB r0와 sen r0, 두 실행의 Term·Predicate·Triple 요소 전체 8,692개
- 수치 출처: `internal/6_ragas_faithfulness/metrics_r6.json` (계산 스크립트 `internal/6_ragas_faithfulness/ragas_faithfulness.py --round 6`), 판정 기록 `runs/internal/6_ragas_faithfulness/r6/judgments.jsonl`, 토큰은 `runs/internal/6_ragas_faithfulness/r6/run.log`
- 판정 모델: Claude Sonnet 5.5 (주). 보조 판정 모델은 쓰지 않았다.
- 표기: 점수의 평균은 소수 셋째 자리로, 요소의 비율(1.0 비율, 0.0 비율, 라벨 포함 비율)은 퍼센트 한 자리로 쓴다. 판정은 한 번만 수행했으므로 표준편차는 없다.

## 1. 한 문단 요약 (초록·서론용)

6차 IPB r0와 sen r0의 온톨로지 요소 8,692개를 ragas 0.4.4의 `Faithfulness`로 판정하여, 각 요소가 출처 문단에 근거하는 정도를 측정하였다. 판정 모델은 Claude Sonnet 5.5이다. IPB r0에서 평균 점수는 Term 0.947, Triple 0.920, Predicate 0.823이었고, 출처 문단이 하나의 주장도 지지하지 않은 요소(0점)는 Term 1.4%, Triple 3.2%, Predicate 9.2%였다. 즉 문서에서 뽑은 용어와 트리플은 대부분 출처 문단에 근거하며, 근거가 가장 약한 부분은 속성의 정의 문장이다. 판정 기록을 읽은 범위에서 Predicate 0점은 정의가 문단의 내용보다 의미를 더하거나 일반화한 경우가 많았고, Term 0점은 대부분 라벨의 표기(복수형, 관사 생략, 대소문자)가 문단의 표기와 다른 경우였다.

## 2. 실험 설정

**질문.** 온톨로지의 Term, Predicate, Triple은 출처 문단이 실제로 말하는 내용인가.

**주장.** Term, Predicate, Triple이 원문 문단에 근거한다 (RAGAS Faithfulness).

**대상과 실행.** 대상은 6차 IPB r0(`e8c6266d-…`)와 sen r0(`bb9ac645-…`)의 `onto_entity`(Term: 클래스와 개체), `onto_property`(Predicate: Object 속성과 Datatype 속성, 그리고 그 정의), `triple_product`(Triple) 전체이며, 표본을 뽑지 않았다. `subclass_of` 엣지는 출처 문단이 없으므로 대상에서 뺐다. 두 실행은 6차 공통 조건에서 생성되었다. 코드는 develop `1482407`(choose_name의 대표 이름 기준 "가장 흔하고 완전하며 관례적인 형태", fuse 보강, 답 문자열의 NUL 처리), 이미지는 `ontoagent:exp-1482407`과 `cq-generation:exp-1482407`, 생성 모델은 gemma-4-31B-it(temperature 0, 동시성 64)이다. 판정은 ragas 0.4.4의 `ragas.metrics.collections.Faithfulness`를 Claude Sonnet 5.5(`claude-sonnet-5-5`, thinking 끔, `max_tokens` 4096)로 실행하였고, 요소 32개를 동시에 판정하였다. 8,692개 요소가 모두 판정되었고, 실패는 0건, 주장이 하나도 나오지 않은 요소도 0개였다.

**비교 방법.** 스크립트는 요소마다 정해진 틀로 답 문장을 만들고, 출처 사슬(`*_source` → `triple_product` → `paragraph`)로 도달한 문단을 context로 준다. 답 문장의 틀은 다음과 같다.
- Term: `The document mentions "{pref}".`이며, 대체 라벨이 있으면 `The document also refers to "{pref}" as "A", "B".`를 덧붙인다. 클래스인지 개체인지에 관한 주장은 문단이 말하는 내용이 아니므로 넣지 않는다.
- Predicate: `In the document, {definition}.`이며, 정의의 "the subject"와 "the object"를 그 정의를 만든 출처 트리플의 주어와 목적어로 바꾼다. 그 트리플의 문단은 context에 반드시 포함한다.
- Triple: `{subject} {predicate} {object} ({annotation})`이며, context는 그 트리플이 나온 문단 하나이다.

context는 요소당 출처 문단 최대 5개이고, 출처 문단이 5개를 넘으면 시드 0으로 5개를 뽑는다. 이렇게 문단을 뽑은 요소는 IPB r0의 Term 44개와 Predicate 46개, sen r0의 Term 2개와 Predicate 1개이다. 판정은 ragas `Faithfulness`의 두 단계를 차례로 부른다. 먼저 답 문장을 혼자 읽히는 주장으로 나누고(`_create_statements`), 다음으로 각 주장이 context에서 직접 추론되는지를 1 또는 0으로 판정한다(`_create_verdicts`). 점수 계산은 `_compute_score`를 쓴다. 이 순서는 `Faithfulness.ascore`와 같으며, 주장과 판정 사유를 남기기 위해 단계를 나누어 호출하였다.

**지표.**
- *요소 점수.* 지지된 주장 수 / 주장 수이며, 0에서 1 사이의 값이다.
- *평균 점수.* 단위(Term, Predicate, Triple)별 요소 점수의 평균이다.
- *1.0 비율, 0.0 비율.* 모든 주장이 지지된 요소의 비율과, 하나의 주장도 지지되지 않은 요소의 비율이다.
- *라벨 포함 비율 (결정적 기준).* 모델 없이, 정규화한 Term 라벨이 context 문단에 단어 단위로 나타나는 Term의 비율이다. 스크립트 docstring은 이 값을 결정적 하한이라고 부른다. 라벨이 문단에 있으면 "문서가 이 용어를 언급한다"는 주장은 지지되어야 하기 때문이다.

## 3. 결과

### 표 1. 단위별 충실도 (Claude Sonnet 5.5 판정)

| 문서 | 단위 | 요소 | 주장 | 평균 점수 | 1.0 비율 | 0.0 비율 |
|---|---|---|---|---|---|---|
| IPB r0 | Term | 2,160 | 3,166 | 0.947 | 90.7% | 1.4% |
| IPB r0 | Predicate | 502 | 1,016 | **0.823** | 73.3% | 9.2% |
| IPB r0 | Triple | 5,832 | 12,727 | 0.920 | 86.3% | 3.2% |
| sen r0 | Term | 54 | 70 | 0.926 | 88.9% | 3.7% |
| sen r0 | Predicate | 33 | 66 | 0.944 | 90.9% | 3.0% |
| sen r0 | Triple | 111 | 210 | 0.937 | 89.2% | 1.8% |

요소는 판정한 요소의 수이고, 주장은 ragas가 답 문장을 나눈 주장의 합계이다. 평균 점수는 요소마다 (지지된 주장 수 / 주장 수)를 구하여 평균한 값이다. 0.0 비율에 해당하는 요소는 IPB r0의 Term 31개, Predicate 46개, Triple 184개와 sen r0의 Term 2개, Predicate 1개, Triple 2개이다.

### 표 2. 묶음별 충실도 (요소 수 / 평균 점수)

| 묶음 | IPB r0 | sen r0 |
|---|---|---|
| Term 클래스 | 1,801 / 0.947 | 40 / 0.900 |
| Term 개체 | 359 / 0.948 | 14 / 1.000 |
| Predicate Object 속성 | 195 / 0.815 | 9 / 0.907 |
| Predicate Datatype 속성 | 307 / 0.828 | 24 / 0.958 |
| Triple 술어가 be로 시작 | 1,482 / 0.909 | 57 / 0.959 |
| Triple 그 밖의 술어 | 4,350 / 0.924 | 54 / 0.914 |
| Term 라벨 포함 비율 (결정적 기준) | 93.4% | 94.4% |

각 칸은 그 묶음의 요소 수와 평균 점수이다. Triple은 술어 라벨의 첫 단어가 `be`인지로 나누었다. 마지막 행은 모델을 쓰지 않고 계산한 라벨 포함 비율이다.

### 표 3. 판정 토큰과 비용

| 판정한 요소 | 입력 토큰 | 출력 토큰 | 비용 (USD) |
|---|---|---|---|
| 8,692 | 23,272,001 | 2,543,481 | 71.98 |

토큰은 `run.log` 마지막 줄의 누적 usage 값이며, 캐시 토큰은 0이었다. 비용은 다음 단가(입력 100만 토큰당 2달러, 출력 100만 토큰당 10달러)로 계산하였다. 계산식은 23.272 × 2 + 2.543 × 10 = 71.98달러이다. 로그의 진행 기록에 따르면 8,600개를 판정한 시점까지 843초가 걸렸다.

### 3.1 Term과 Triple은 대부분 출처 문단에 근거하고, Predicate가 가장 약하다

IPB r0에서 Term의 90.7%와 Triple의 86.3%는 모든 주장이 출처 문단으로 지지되었고, 0점은 각각 1.4%와 3.2%였다(표 1). 반면 Predicate는 평균 0.823, 1.0 비율 73.3%로 세 단위 중 가장 낮았고, 0점의 비율(9.2%)은 Term의 약 6배였다. Object 속성(0.815)과 Datatype 속성(0.828) 사이의 차이는 크지 않았다(표 2). Predicate의 답 문장은 추출 단계의 결과가 아니라 개념화 단계에서 생성한 정의 문장이므로, 문단이 말하지 않은 내용이 들어갈 여지가 가장 크다. Triple을 술어로 나누면 `be`로 시작하는 트리플(0.909)이 그 밖의 트리플(0.924)보다 약간 낮았다.

sen r0는 Term 0.926, Predicate 0.944, Triple 0.937로 세 단위가 비슷하였다. 다만 요소가 54개, 33개, 111개뿐이어서 Term 하나가 0점이 되면 Term 평균이 약 0.019 바뀐다. 그러므로 sen r0에서 단위 사이의 작은 차이와, IPB r0와의 순서 차이는 해석하지 않는다.

### 3.2 Term 점수는 결정적 기준과 대체로 일치하며, 0점은 주로 표기 차이에서 나온다

정규화한 라벨이 context에 나타나는 Term은 IPB r0에서 2,018개(93.4%), sen r0에서 51개(94.4%)였다(표 2). 판정 기록과 이 기준을 요소별로 맞추어 보면, IPB r0의 Term 0점 31개 중 28개, sen r0의 Term 0점 2개 중 2개는 라벨이 context에 나타나지 않는 요소였다. 반대로 라벨이 context에 있는 IPB r0의 Term 2,018개 중에서는 1,862개가 1.0, 153개가 부분 점수, 3개가 0점이었다. 따라서 Term의 0점은 대부분 결정적 기준으로도 찾을 수 있는 경우이다.

다만 이 기준은 판정 결과에 대한 엄밀한 하한은 아니다. IPB r0에서 1.0 비율(90.7%)은 라벨 포함 비율(93.4%)보다 낮았고, 라벨이 context에 없는데도 1.0을 받은 Term이 97개 있었다. 1.0 비율이 낮아진 원인은 주로 부분 점수이며, 그 원인에 대해 확인한 내용은 4절에 적었다.

Term 0점 33개(IPB r0 31개, sen r0 2개)는 판정 기록의 라벨과 판정 사유를 모두 읽고 다음과 같이 분류하였다.

| 유형 | 수 | 예 (라벨) |
|---|---|---|
| 라벨은 복수형이고 문단에는 단수형만 있음 | 10 | `timelines`, `functions`, `strategies`, `goals` |
| 라벨에서 관사나 단어가 빠져 문단의 표기와 다름 | 11 | `Conducting area defense`(문단: "Conducting an area defense"), `To create event template`, `where unit will be assigned` |
| 대소문자만 다름 | 2 | `PEOPLE`, `ADDITIONAL CONSIDERATIONS FOR URBAN ENVIRONMENTS` |
| 그 밖의 경우 | 10 | 문단에 없는 조합(`transportation tunnels`, `Regular French forces`, sen의 `Right to Change Beneficiary`), 일반어(`you`, `one`), 잘못 만들어진 라벨(`Determining what is be needed`) |

수는 위 33개를 이 문서를 쓰면서 직접 분류한 결과이다.

앞의 세 유형(23개)에서는 판정 사유가 "정확한 표기가 문단에 없다"는 이유로 0점을 주었고, 같은 내용은 문단에 있었다. 이 경우의 0점은 내용이 근거 없이 만들어졌다는 뜻이 아니라, 라벨을 정규화하는 과정에서 원문의 표기와 달라졌고 판정 모델이 원문 표기를 요구하였다는 뜻이다.

### 3.3 Predicate와 Triple의 0점 사례

Predicate 0점은 IPB r0의 46개 중 20개와 sen r0의 1개를, Triple 0점은 IPB r0의 184개 중 20개와 sen r0의 2개를 판정 기록에서 읽었다(IPB r0의 사례는 무작위로 뽑았다). 아래 유형은 이 범위에서 관찰한 것이며, 유형별 비율은 세지 않았다.

Predicate에서 관찰한 유형은 다음과 같다.
- 정의가 문단의 내용보다 의미를 더하거나 일반화하였다. 예를 들어 `add`의 정의를 대입한 답 문장은 "FM 3-0 increases the difficulty or intricacy of Conduct security cooperation"이었으나, 문단은 FM 3-0이 이 과업을 추가했다고만 말한다. "develops a detailed scheme", "conducts a systematic investigation", "is represented visually"처럼 정의의 동사 풀이가 문단보다 구체적인 사례도 있었다.
- 문단이 가능성이나 예시로 말한 내용을 정의가 사실로 진술하였다. 예를 들어 `occupy`와 `fortify`의 답 문장("He takes possession of Kraal village")은 문단에서 적이 택할 수 있는 행동 방안 중 하나로만 제시되었고, "COA starts with movement to contact"도 문단에서는 "may begin as"라는 예시였다.
- 출처 트리플을 대입한 결과 주어와 목적어의 관계가 문단과 달라졌다. 예를 들어 `follow`의 답 문장은 순서를 반대로 진술하였고, "commander specifies … relative aspects of the OE"는 문단에서 지휘관이 참모의 도움을 받는 쪽이었다. 주어가 `it`이나 `He` 같은 대명사인 경우도 있었다.

Triple에서 관찰한 유형은 다음과 같다.
- 나열된 항목 하나를 `be`로 연결하였다. 예를 들어 "primary threat activity U.S. forces have to counter be money"에 대해, 판정 사유는 문단이 세 가지 활동을 나열하고 money는 그중 한 항목의 일부라고 설명하였다. 이 문단에서 나온 0점 트리플은 모두 5개이고, 그중 4개가 읽은 사례에 포함되었다.
- 괄호 안의 주석(annotation)이 문장 조각이었다. `(will)`, `(from)`, `(should be)`, `(null)`, `(to)` 같은 주석이 하나의 주장으로 나뉘었고, 문단에 그런 진술이 없으므로 0점이 되었다.
- 원형 동사 `be`가 들어간 답 문장이 규범적 진술로 읽혔다. 예를 들어 "streets be adjusted (…)"에 대해 판정 사유는 문단이 역사적 서술일 뿐 권고가 아니라고 설명하였고, sen의 "premium amount and payment mode be shown in the Schedule of Benefits"도 의무를 진술한 것으로 읽혀 0점이 되었다.
- 관계의 방향이나 내용이 문단과 달랐다. "development of the civil considerations data file … augment regional … repositories"는 문단에서 방향이 반대였고, 문단이 질문으로 제시한 내용("Is the irregular threat required to follow …?")을 사실로 진술한 트리플도 있었다.

이 중 앞의 두 Triple 유형과 Predicate의 대명사 사례는 출처 문단의 내용이 틀린 것이 아니라 답 문장의 형식 때문에 0점이 된 경우이다. 따라서 0.0 비율은 근거 없는 내용의 비율을 그대로 나타내지 않으며, 형식 때문에 생긴 0점이 섞여 있다.

## 4. 한계

- 대상은 IPB r0와 sen r0 두 실행뿐이다. 다른 문서(ADRP, ADP, equi)와 다른 실행(r1, r2)은 판정하지 않았으므로, 실행 사이의 차이는 이 결과로 알 수 없다. 판정도 한 번만 수행하였다.
- 판정 모델이 닫힌 API이므로 같은 판정을 결정적으로 다시 얻을 수 없다. 대신 모든 요소의 주장, 판정, 판정 사유를 `judgments.jsonl`에 남겼다.
- Term의 답 문장은 "문서가 이 용어를 언급한다"뿐이므로, Term 점수는 사실상 라벨이 문단에 나타나는지만 본다. 3.2에서 본 것처럼 판정 모델은 원문과 같은 표기를 요구하므로, 정규화된 라벨은 내용이 맞아도 0점이 될 수 있다.
- ragas의 주장 분해는 질문 문장을 함께 받는다. 부분 점수를 받은 Term 중 6개(IPB r0와 sen r0의 대체 라벨이 없는 부분 점수 156개 중 무작위)를 읽었을 때, 5개에서 "답이 이 용어가 무엇을 가리키는지 말하지 않는다"는 주장이 추가로 생성되어 0으로 판정되었다. 이것은 Term 질문("what does it denote?")에서 생긴 주장으로 보이며, Term의 평균과 1.0 비율을 낮추었을 수 있다. 6개만 읽었으므로 이 현상이 부분 점수 전체에서 차지하는 비율은 확인하지 않았다.
- 0점 유형은 Term에서는 0점 전부를, Predicate와 Triple에서는 IPB r0 0점의 일부(각 20개)와 sen r0 0점 전부를 읽은 결과이며, Predicate와 Triple의 유형별 비율은 세지 않았다.
- context는 요소당 최대 5개 문단으로 제한되므로, 출처 문단이 5개보다 많은 요소(IPB r0 Term 44개, Predicate 46개 등)는 뽑히지 않은 문단에 근거가 있어도 지지되지 않을 수 있다.
- 비용은 위 단가로 계산한 값이며, 이 문서를 쓰면서 단가를 따로 확인하지 않았다.
- 6차 서빙에서는 비ASCII 문자의 이스케이프가 깨지는 출력이 있었고, fuse가 이를 단위 실패로 처리하였다(15개 실행 합계 155건). 판정 대상 실행의 단위 실패는 IPB r0 11건(cq-generate 1, triple-map 3, concept-support 2, concept-lexicon 5), sen r0 2건(cq-generate 1, triple-map 1)이다(`internal/3_lossless/metrics_r6.json`). 실패한 단위의 결과는 온톨로지에 들어가지 않으므로 이 실험의 분모에도 들어가지 않는다. 그러므로 충실도는 생성된 요소가 근거를 갖는지만 보며, 실패로 빠진 내용은 이 실험에서 측정되지 않는다. 깨진 문자가 판정에 들어갔는지 확인하기 위해 8,692개 답 문장에서 `\x7f`와 `\x00`을 찾았고, 해당하는 답 문장은 없었다. 두 실행의 `paragraph` 덤프에서도 제어 문자는 발견되지 않았다.
