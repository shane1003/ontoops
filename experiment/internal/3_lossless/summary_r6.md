| 단계 | 항등식 | 종류 | 통과 | 실패한 실행 |
|---|---|---|---|---|
| paragraph-extract | 응답 paragraphs = paragraph 행 | cross | 15/15 | – |
| cq-generate | 응답 drafts = 첫 초안 행 | cross | 15/15 | – |
| cq-generate | 문단 = 초안 문단 + 실패 + 초안 0개 문단 | cross | 15/15 | – |
| cq-refine | 응답 checks = accept + reject + note (응답) | struct | 15/15 | – |
| cq-refine | 응답 checks = cq_review 행 | cross | 15/15 | – |
| cq-refine | 응답 accept/reject/note = 행 action별 | cross | 15/15 | – |
| cq-refine | 응답 children = 하위 초안 행 | cross | 15/15 | – |
| cq-refine | rejected = 하위 CQ가 있는 rejected + dropped | cross | 15/15 | – |
| cq-refine | 하위 초안의 부모는 모두 reject 검토 | cross | 15/15 | – |
| cq-refine | check_composite_question 검사 수 = check_ill_posed 검사 수 − check_ill_posed reject | cross | 15/15 | – |
| cq-refine | check_composite_answer 검사 수 = check_composite_question 검사 수 − check_composite_question reject | cross | 15/15 | – |
| cq-refine | check_ill_posed 검사 수 = 전체 초안 | cross | 15/15 | – |
| cq-promote | cq_product = 전체 초안 − 거절된 초안 | cross | 15/15 | – |
| triple-map | 응답 triples = triple_draft 행 | cross | 15/15 | – |
| triple-map | 문단 = 트리플 문단 + unmapped만 있는 문단 + 실패 + 빈 문단 | cross | 15/15 | – |
| triple-review | triple_draft = accept + reject (행) + 실패 (응답) | cross | 15/15 | – |
| triple-review | 응답 accept/reject = 행 | cross | 15/15 | – |
| triple-promote | triple_product = accept 검토 | cross | 15/15 | – |
| triple-promote | 응답 triples = triple_product 행 | cross | 15/15 | – |
| concept-support | 응답 triples = 지지된 트리플(concept_triple_source의 triple) | cross | 15/15 | – |
| concept-support | triple_product = 지지된 트리플 + 지지 없음 | struct | 15/15 | – |
| concept-support | concept_selection(source) 행 = 응답 calls (실패한 CQ는 빈 행) | cross | 15/15 | – |
| concept-verify | concept_selection(concept) 행 = 응답 calls (실패한 CQ는 빈 행) | cross | 15/15 | – |
| concept-lexicon | 응답 calls = 지지된 트리플이 나온 문단 | cross | 15/15 | – |
| concept-lexicon | 지지된 트리플 문단 = 단어가 나온 문단 + 실패 + 빈 결과 | cross | 15/15 | – |
| concept-kind | 응답 labeled = concept_triple_kind 행 | cross | 15/15 | – |
| concept-kind | labeled = intensional + extensional + other | struct | 15/15 | – |
| concept-kind | 응답 종류별 = 행 종류별 | cross | 15/15 | – |
| concept-prefer | 응답 concept_triples = concept_triple 행 | cross | 15/15 | – |
| concept-prefer | 출처 링크의 concept triple은 모두 concept_triple에 있음 | cross | 15/15 | – |
| concept-cluster | 응답 terms/predicates = 클러스터 행 | cross | 15/15 | – |
| concept-cluster | 응답 gray_pairs = concept_gray_pair 행 | cross | 15/15 | – |
| concept-classify | term 클러스터 = class + individual + value (행) | cross | 15/15 | – |
| concept-classify | 응답 종류별 = 행 종류별 | cross | 15/15 | – |
| tbox-draft | class + individual 클러스터 = onto_entity_draft | cross | 15/15 | – |
| tbox-draft | concept_triple = asserts 엣지 + 값 주어 트리플 | cross | 15/15 | – |
| tbox-draft | 응답 entities/properties/edges = 초안 행 | cross | 15/15 | – |
| tbox-promote | onto_entity_draft = onto_entity | cross | 15/15 | – |
| tbox-promote | onto_property_draft = onto_property | cross | 15/15 | – |
| tbox-promote | onto_edge_draft = onto_edge | cross | 15/15 | – |
| tbox-promote | 응답 = 스냅샷 행 | cross | 15/15 | – |

- **문단 = 초안 문단 + 실패 + 초안 0개 문단**
  - IPB-r0: 초안 0개로 끝난 문단 17
  - IPB-r1: 초안 0개로 끝난 문단 15
  - IPB-r2: 초안 0개로 끝난 문단 20
  - ADRP-r0: 초안 0개로 끝난 문단 7
  - ADRP-r1: 초안 0개로 끝난 문단 8
  - ADRP-r2: 초안 0개로 끝난 문단 7
  - ADP-r0: 초안 0개로 끝난 문단 2
  - ADP-r1: 초안 0개로 끝난 문단 2
  - ADP-r2: 초안 0개로 끝난 문단 2
  - sen-r0: 초안 0개로 끝난 문단 3
  - sen-r1: 초안 0개로 끝난 문단 3
  - sen-r2: 초안 0개로 끝난 문단 3
  - equi-r0: 초안 0개로 끝난 문단 0
  - equi-r1: 초안 0개로 끝난 문단 0
  - equi-r2: 초안 0개로 끝난 문단 0
- **rejected = 하위 CQ가 있는 rejected + dropped**
  - IPB-r0: 하위 CQ가 있는 거절 129, 하위 CQ 수 212
  - IPB-r1: 하위 CQ가 있는 거절 121, 하위 CQ 수 196
  - IPB-r2: 하위 CQ가 있는 거절 128, 하위 CQ 수 208
  - ADRP-r0: 하위 CQ가 있는 거절 58, 하위 CQ 수 93
  - ADRP-r1: 하위 CQ가 있는 거절 56, 하위 CQ 수 91
  - ADRP-r2: 하위 CQ가 있는 거절 57, 하위 CQ 수 91
  - ADP-r0: 하위 CQ가 있는 거절 96, 하위 CQ 수 158
  - ADP-r1: 하위 CQ가 있는 거절 94, 하위 CQ 수 154
  - ADP-r2: 하위 CQ가 있는 거절 95, 하위 CQ 수 157
  - sen-r0: 하위 CQ가 있는 거절 3, 하위 CQ 수 4
  - sen-r1: 하위 CQ가 있는 거절 3, 하위 CQ 수 4
  - sen-r2: 하위 CQ가 있는 거절 3, 하위 CQ 수 4
  - equi-r0: 하위 CQ가 있는 거절 0, 하위 CQ 수 0
  - equi-r1: 하위 CQ가 있는 거절 0, 하위 CQ 수 0
  - equi-r2: 하위 CQ가 있는 거절 0, 하위 CQ 수 0
- **문단 = 트리플 문단 + unmapped만 있는 문단 + 실패 + 빈 문단**
  - IPB-r0: unmapped만 10, 둘 다 없음 0, unmapped 구간 1048
  - IPB-r1: unmapped만 8, 둘 다 없음 0, unmapped 구간 1030
  - IPB-r2: unmapped만 13, 둘 다 없음 0, unmapped 구간 1057
  - ADRP-r0: unmapped만 6, 둘 다 없음 0, unmapped 구간 441
  - ADRP-r1: unmapped만 7, 둘 다 없음 0, unmapped 구간 443
  - ADRP-r2: unmapped만 6, 둘 다 없음 0, unmapped 구간 444
  - ADP-r0: unmapped만 3, 둘 다 없음 0, unmapped 구간 598
  - ADP-r1: unmapped만 3, 둘 다 없음 0, unmapped 구간 599
  - ADP-r2: unmapped만 3, 둘 다 없음 0, unmapped 구간 608
  - sen-r0: unmapped만 7, 둘 다 없음 0, unmapped 구간 87
  - sen-r1: unmapped만 7, 둘 다 없음 0, unmapped 구간 86
  - sen-r2: unmapped만 7, 둘 다 없음 0, unmapped 구간 89
  - equi-r0: unmapped만 2, 둘 다 없음 0, unmapped 구간 121
  - equi-r1: unmapped만 2, 둘 다 없음 0, unmapped 구간 124
  - equi-r2: unmapped만 2, 둘 다 없음 0, unmapped 구간 121
- **triple_product = 지지된 트리플 + 지지 없음**
  - IPB-r0: 지지 없음으로 개념 단계에 안 간 트리플 1721
  - IPB-r1: 지지 없음으로 개념 단계에 안 간 트리플 1721
  - IPB-r2: 지지 없음으로 개념 단계에 안 간 트리플 1695
  - ADRP-r0: 지지 없음으로 개념 단계에 안 간 트리플 842
  - ADRP-r1: 지지 없음으로 개념 단계에 안 간 트리플 810
  - ADRP-r2: 지지 없음으로 개념 단계에 안 간 트리플 842
  - ADP-r0: 지지 없음으로 개념 단계에 안 간 트리플 1085
  - ADP-r1: 지지 없음으로 개념 단계에 안 간 트리플 1101
  - ADP-r2: 지지 없음으로 개념 단계에 안 간 트리플 1104
  - sen-r0: 지지 없음으로 개념 단계에 안 간 트리플 26
  - sen-r1: 지지 없음으로 개념 단계에 안 간 트리플 27
  - sen-r2: 지지 없음으로 개념 단계에 안 간 트리플 26
  - equi-r0: 지지 없음으로 개념 단계에 안 간 트리플 34
  - equi-r1: 지지 없음으로 개념 단계에 안 간 트리플 36
  - equi-r2: 지지 없음으로 개념 단계에 안 간 트리플 32
- **concept_selection(source) 행 = 응답 calls (실패한 CQ는 빈 행)**
  - IPB-r0: 판정 실패로 빈 행이 된 CQ 2
  - IPB-r1: 판정 실패로 빈 행이 된 CQ 1
  - IPB-r2: 판정 실패로 빈 행이 된 CQ 2
  - ADRP-r0: 판정 실패로 빈 행이 된 CQ 1
  - ADRP-r2: 판정 실패로 빈 행이 된 CQ 1
  - ADP-r0: 판정 실패로 빈 행이 된 CQ 1
- **지지된 트리플 문단 = 단어가 나온 문단 + 실패 + 빈 결과**
  - IPB-r0: 단어 추출 실패로 어휘에서 빠진 문단 5
  - IPB-r1: 단어 추출 실패로 어휘에서 빠진 문단 5
  - IPB-r2: 단어 추출 실패로 어휘에서 빠진 문단 8
  - ADRP-r0: 단어 추출 실패로 어휘에서 빠진 문단 16
  - ADRP-r1: 단어 추출 실패로 어휘에서 빠진 문단 21
  - ADRP-r2: 단어 추출 실패로 어휘에서 빠진 문단 17
  - ADP-r0: 단어 추출 실패로 어휘에서 빠진 문단 9
  - ADP-r1: 단어 추출 실패로 어휘에서 빠진 문단 19
  - ADP-r2: 단어 추출 실패로 어휘에서 빠진 문단 12
  - equi-r0: 단어 추출 실패로 어휘에서 빠진 문단 1
  - equi-r2: 단어 추출 실패로 어휘에서 빠진 문단 2
- **출처 링크의 concept triple은 모두 concept_triple에 있음**
  - IPB-r0: 출처 4111개가 이름 통일 후 4061개로 합쳐짐
  - IPB-r1: 출처 4108개가 이름 통일 후 4057개로 합쳐짐
  - IPB-r2: 출처 4159개가 이름 통일 후 4103개로 합쳐짐
  - ADRP-r0: 출처 1880개가 이름 통일 후 1855개로 합쳐짐
  - ADRP-r1: 출처 1895개가 이름 통일 후 1873개로 합쳐짐
  - ADRP-r2: 출처 1887개가 이름 통일 후 1862개로 합쳐짐
  - ADP-r0: 출처 2413개가 이름 통일 후 2383개로 합쳐짐
  - ADP-r1: 출처 2415개가 이름 통일 후 2384개로 합쳐짐
  - ADP-r2: 출처 2396개가 이름 통일 후 2366개로 합쳐짐
  - sen-r0: 출처 85개가 이름 통일 후 83개로 합쳐짐
  - sen-r1: 출처 84개가 이름 통일 후 82개로 합쳐짐
  - sen-r2: 출처 85개가 이름 통일 후 83개로 합쳐짐
  - equi-r0: 출처 104개가 이름 통일 후 100개로 합쳐짐
  - equi-r1: 출처 103개가 이름 통일 후 99개로 합쳐짐
  - equi-r2: 출처 106개가 이름 통일 후 102개로 합쳐짐
- **concept_triple = asserts 엣지 + 값 주어 트리플**
  - IPB-r0: subclass_of 엣지 219개는 kind 쌍에서 따로 나옴
  - IPB-r1: subclass_of 엣지 215개는 kind 쌍에서 따로 나옴
  - IPB-r2: subclass_of 엣지 217개는 kind 쌍에서 따로 나옴
  - ADRP-r0: subclass_of 엣지 95개는 kind 쌍에서 따로 나옴
  - ADRP-r1: subclass_of 엣지 98개는 kind 쌍에서 따로 나옴
  - ADRP-r2: subclass_of 엣지 98개는 kind 쌍에서 따로 나옴
  - ADP-r0: subclass_of 엣지 165개는 kind 쌍에서 따로 나옴
  - ADP-r1: subclass_of 엣지 162개는 kind 쌍에서 따로 나옴
  - ADP-r2: subclass_of 엣지 159개는 kind 쌍에서 따로 나옴
  - sen-r0: subclass_of 엣지 1개는 kind 쌍에서 따로 나옴
  - sen-r1: subclass_of 엣지 0개는 kind 쌍에서 따로 나옴
  - sen-r2: subclass_of 엣지 1개는 kind 쌍에서 따로 나옴
  - equi-r0: subclass_of 엣지 2개는 kind 쌍에서 따로 나옴
  - equi-r1: subclass_of 엣지 2개는 kind 쌍에서 따로 나옴
  - equi-r2: subclass_of 엣지 2개는 kind 쌍에서 따로 나옴
- **단위 실패**
  - IPB-r0: {'cq-generate': {'failed': 1, 'units': 753}, 'triple-map': {'failed': 3, 'units': 753}, 'concept-support': {'failed': 2, 'units': 3253}, 'concept-lexicon': {'failed': 5, 'units': 702}}
  - IPB-r1: {'cq-generate': {'failed': 1, 'units': 730}, 'triple-map': {'failed': 3, 'units': 730}, 'concept-support': {'failed': 1, 'units': 3232}, 'concept-lexicon': {'failed': 5, 'units': 680}, 'concept-verify': {'failed': 1, 'units': 3166}}
  - IPB-r2: {'triple-map': {'failed': 3, 'units': 767}, 'concept-support': {'failed': 2, 'units': 3289}, 'concept-lexicon': {'failed': 8, 'units': 716}}
  - ADRP-r0: {'triple-map': {'failed': 1, 'units': 333}, 'triple-review': {'failed': 1, 'units': 2803}, 'concept-support': {'failed': 1, 'units': 1579}, 'concept-lexicon': {'failed': 16, 'units': 311}, 'concept-verify': {'failed': 1, 'units': 1550}}
  - ADRP-r1: {'triple-map': {'failed': 1, 'units': 335}, 'triple-review': {'failed': 1, 'units': 2799}, 'concept-lexicon': {'failed': 21, 'units': 314}}
  - ADRP-r2: {'concept-support': {'failed': 1, 'units': 1594}, 'concept-lexicon': {'failed': 17, 'units': 313}, 'concept-verify': {'failed': 1, 'units': 1564}}
  - ADP-r0: {'triple-map': {'failed': 2, 'units': 457}, 'concept-support': {'failed': 1, 'units': 2284}, 'concept-lexicon': {'failed': 9, 'units': 434}}
  - ADP-r1: {'triple-map': {'failed': 2, 'units': 457}, 'concept-lexicon': {'failed': 19, 'units': 434}, 'concept-verify': {'failed': 1, 'units': 2241}}
  - ADP-r2: {'cq-generate': {'failed': 1, 'units': 457}, 'triple-map': {'failed': 2, 'units': 457}, 'concept-lexicon': {'failed': 12, 'units': 433}}
  - sen-r0: {'cq-generate': {'failed': 1, 'units': 71}, 'triple-map': {'failed': 1, 'units': 71}}
  - sen-r1: {'cq-generate': {'failed': 1, 'units': 71}, 'triple-map': {'failed': 1, 'units': 71}}
  - sen-r2: {'cq-generate': {'failed': 1, 'units': 71}, 'triple-map': {'failed': 1, 'units': 71}}
  - equi-r0: {'concept-lexicon': {'failed': 1, 'units': 52}}
  - equi-r1: {}
  - equi-r2: {'concept-lexicon': {'failed': 2, 'units': 52}}
- **concept_selection(concept) 행 = 응답 calls (실패한 CQ는 빈 행)**
  - IPB-r1: 판정 실패로 빈 행이 된 CQ 1
  - ADRP-r0: 판정 실패로 빈 행이 된 CQ 1
  - ADRP-r2: 판정 실패로 빈 행이 된 CQ 1
  - ADP-r1: 판정 실패로 빈 행이 된 CQ 1
- **triple_draft = accept + reject (행) + 실패 (응답)**
  - ADRP-r0: 검토 실패로 최종 트리플에서 빠진 초안 1
  - ADRP-r1: 검토 실패로 최종 트리플에서 빠진 초안 1
