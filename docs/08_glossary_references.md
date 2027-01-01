# 용어 사전과 참고 문헌

> 본문에 나오는 용어의 뜻, 각 방법의 원 논문 목록과 본문 위치, 참고 자료를 찾을 수 있다.

[← 이전: 방법론 계보: 이 과제의 방법은 어디쯤인가](07_lineage.md) · [README](../README.md)

## 목차

- [용어 사전](#용어-사전)
- [관련 논문](#관련-논문)
- [참고 자료](#참고-자료)

## 용어 사전

| 용어 | 뜻 |
|---|---|
| 정보 추출 (Information Extraction) | 정리되지 않은 글에서 정해진 형태의 정보를 뽑는 일 |
| 정규표현식 (Regular Expression) | 글자의 모양을 적는 짧은 언어 |
| 캡처 그룹 | `(...)`로 묶어 찾은 부분을 나중에 꺼내 쓰는 것 |
| 역참조 | 앞에서 캡처한 것과 같은 글자를 다시 요구하는 것 (`(?P=sep)`) |
| 전방·후방 탐색 | `(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)`: 글자를 먹지 않고 앞뒤 조건만 확인 |
| 정규화 (Normalization) | 같은 정보를 하나의 표준 모양으로 바꾸는 것 |
| 정밀도 (Precision) | 찾은 것 중 맞은 비율 |
| 재현율 (Recall) | 찾아야 할 것 중 찾은 비율 |
| F1 | 정밀도와 재현율의 조화평균 |
| 감성 사전 (Sentiment Lexicon) | 단어마다 긍정·부정 점수를 적은 표 |
| 부정어 (Negator) | 뜻을 뒤집는 말 (않다, 없다, 안, 못) |
| 강조어 (Intensifier) | 강도를 키우는 말 (정말, 매우) |
| 약화어 (Diminisher) | 강도를 줄이는 말 (조금, 좀) |
| 범위 (Scope) | 부정어·강조어가 영향을 주는 단어의 범위 |
| 형태소 | 뜻을 가진 가장 작은 말 조각 |
| 어절 | 띄어쓰기로 나뉜 한 덩어리 |
| 표제어 (Lemma) | 사전에 올라가는 기본 모양 (좋았다 → 좋다) |
| 도메인 (Domain) | 글의 분야 (영화 리뷰, 쇼핑 리뷰 ...) |
| Aspect | 감성의 대상 (음식, 가격, 배송 ...) |
| TF-IDF | 단어(글자 조각)가 이 글에서 얼마나 특별하게 많이 나왔나를 나타낸 숫자 |
| 회귀 테스트 | 고친 뒤에도 예전에 되던 것이 그대로 되는지 확인하는 테스트 |
| Luhn 검사 | 카드번호가 진짜 모양인지 확인하는 계산 |
| 유한 오토마타 (Finite Automaton) | 상태 개수가 정해진 기계. 글자를 하나 읽을 때마다 다음 상태로 옮겨 간다. 정규식과 알아보는 모양이 같다 |
| 되돌아가기 (Backtracking) | 한 갈래가 실패하면 갈림길로 돌아가 다른 갈래를 시도하는 방식. 파이썬 `re`가 쓴다 |
| 탐욕적 / 게으른 매칭 | `*`, `+`가 최대한 많이 먹는 것 / `*?`, `+?`가 최대한 적게 먹는 것 |
| 검증 숫자 (Check Digit) | 번호 끝에 붙여 옮겨 적기 실수를 계산으로 잡게 하는 숫자 |
| 부호 뒤집기 / 옮기기 (Switch / Shift Negation) | 부정어를 만나면 점수에 -1을 곱하는 방식 / 반대쪽으로 정해진 만큼만 옮기는 방식 |

## 관련 논문

이 저장소가 쓰는 방법의 원전 목록이다. 인용문과 풀이는 본문에서 그 방법을 설명하는 곳("이 방법은 어디서 왔나" 칸)에 있고, 이 표의 마지막 칸이 그 위치다. 원문(PDF, 스캔본, 저장소 설명 파일)을 직접 내려받아 텍스트를 뽑은 뒤, 본문의 인용문이 원문에 있는지 확인했다(줄바꿈 하이픈과 스캔 인식 오타만 정리했고, 정리한 곳은 따로 적었다). 따옴표 안은 원문이고, 괄호 안은 위치다. → 뒤는 쉬운 말 풀이와 이 저장소 결과와의 연결이다. 정규식 엔진과 검증 숫자의 원리는 [01번 문서](01_regex_extraction.md#정규식-엔진은-글자를-어떻게-따라가나)와 [05번 문서](05_bonus.md#검증-숫자체크섬-숫자-하나로-오타를-잡는-원리)에서 숫자로 설명한다. 신경망·사전 학습 모델 쪽 논문은 [방법론 계보](07_lineage.md#방법론-계보-이-과제의-방법은-어디쯤인가)에서 인용했다.

| 방법 | 코드 | 원전 | 원문 확인 | 본문 위치 |
|---|---|---|---|---|
| 정규식 = 유한 오토마타 | `src/extractor.py`의 정규식 전부 | Kleene 1951 | 확인 (RAND 메모 스캔본) | [정규표현식](01_regex_extraction.md#이-방법은-어디서-왔나-kleene-1951) |
| 정규식 검색 알고리즘 | 파이썬 `re` (비교 대상) | Thompson 1968 | 확인 (학회지 스캔본) | [정보 추출기](01_regex_extraction.md#이-방법은-어디서-왔나-thompson-1968) |
| 리뷰 감성 사전, 대상별 의견 요약 | `src/sentiment.py`, `src/aspect.py` | Hu & Liu 2004 | 확인 | [감성 사전](02_sentiment_rules.md#이-방법은-어디서-왔나-hu--liu-2004), [복합·중립 출력](02_sentiment_rules.md#이-방법은-어디서-왔나-hu--liu-2004의-문장-판정) |
| 사람이 고른 단어 목록 vs 기계 학습 | 보너스 2 (`src/evaluation/evaluate_bonus.py`) | Pang, Lee & Vaithyanathan 2002 | 확인 | [보너스 2](05_bonus.md#이-비교는-어디서-왔나-pang-lee--vaithyanathan-2002), [부정어](02_sentiment_rules.md#이-방법은-어디서-왔나-pang-lee--vaithyanathan-2002의-부정어-표시) |
| TF-IDF의 IDF (드문 말에 큰 가중치) | 보너스 2 `TfidfVectorizer` (`src/evaluation/evaluate_bonus.py`) | Spärck Jones 1972 | 확인 (2004년 재수록본) | [TF-IDF + 로지스틱 회귀](05_bonus.md#이-방법은-어디서-왔나-spärck-jones-1972) |
| 로지스틱 회귀 (점수 → 확률) | 보너스 2 `LogisticRegression` | Cox 1958 | 원문 확인 못 함 (유료 학술지). [scikit-learn 문서](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)로 동작만 확인 | [TF-IDF + 로지스틱 회귀](05_bonus.md#tf-idf--로지스틱-회귀-보너스-2-글자-조각마다-가중치를-곱해-더하고-확률로-바꾼다) |
| 사전 + 부정어·강조어·`but` 규칙 | `SentimentAnalyzer.apply_rules()`, VADER 비교 | Hutto & Gilbert 2014 | 확인 | [부정어, 강조어](02_sentiment_rules.md#이-방법은-어디서-왔나-hutto--gilbert-2014) |
| 부정어를 뒤집기 vs 옮기기 | `SentimentAnalyzer.apply_rules()` | Taboada 외 2011 | 확인 | [부정어, 강조어](02_sentiment_rules.md#이-방법은-어디서-왔나-taboada-외-2011) |
| 대상별 감성 과제 정의 | `src/aspect.py` | Pontiki 외 2014 | 확인 | [보너스 3](05_bonus.md#이-과제는-어디서-왔나-pontiki-외-2014) |
| KNU 한국어 감성사전 | `load_knu()` | 박상민 외 2018 | 확인 (초록) | [감성 사전](02_sentiment_rules.md#이-사전은-어디서-왔나-박상민-외-2018) |
| KoNLPy (Komoran 호출) | `KomoranTokenizer` (`src/sentiment.py`) | 박은정·조성준 2014 | 확인 (KoNLPy 논문. Komoran 자체 논문은 확인 못 함) | [감성 분석](02_sentiment_rules.md#이-도구는-어디서-왔나-박은정조성준-2014-konlpy) |
| NSMC 데이터 | `src/data_prep.py` | Lucy Park (논문 아님, 저장소 설명) | 확인 | [데이터 구성](../README.md#데이터는-어디서-왔나-nsmc-lucy-park) |
| 카드번호 검증 숫자 | `privacy.luhn_ok()` | Luhn 1960 (미국 특허) | 확인 (특허 스캔본) | [보너스 1](05_bonus.md#이-검사는-어디서-왔나-luhn-1960) |

## 참고 자료

- 과제 명세: Codyssey 과제 원문 (저장소에 올리지 않음)
- NSMC: Lucy Park, [github.com/e9t/nsmc](https://github.com/e9t/nsmc) (CC0 1.0)
- KNU 한국어 감성사전: 군산대학교 Data Intelligence Lab, [github.com/park1200656/KnuSentiLex](https://github.com/park1200656/KnuSentiLex) (라이선스 표시 없음, 재배포하지 않음)
- KoNLPy: [konlpy.org](https://konlpy.org) (Komoran 형태소 분석기 포함)
- jdk4py (pip로 설치하는 Java 런타임): [github.com/activeviam/jdk4py](https://github.com/activeviam/jdk4py)
- 예시용 도메인: [RFC 2606](https://www.rfc-editor.org/rfc/rfc2606)
- Python `re` 문서: [docs.python.org/3/library/re.html](https://docs.python.org/3/library/re.html)
- 논문과 특허 (원문 확인 여부는 [관련 논문](#관련-논문) 절, 인용은 본문에서 각 방법을 설명하는 곳)
  - S. C. Kleene, "Representation of Events in Nerve Nets and Finite Automata," RAND RM-704, 1951 (*Automata Studies*, 1956에 다시 실림)
  - K. Thompson, "Regular expression search algorithm," Communications of the ACM 11(6), 1968
  - M. Hu, B. Liu, "Mining and Summarizing Customer Reviews," KDD 2004
  - B. Pang, L. Lee, S. Vaithyanathan, "Thumbs up? Sentiment Classification using Machine Learning Techniques," EMNLP 2002
  - C. J. Hutto, E. Gilbert, "VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text," ICWSM 2014
  - M. Taboada 외, "Lexicon-Based Methods for Sentiment Analysis," Computational Linguistics 37(2), 2011
  - M. Pontiki 외, "SemEval-2014 Task 4: Aspect Based Sentiment Analysis," SemEval 2014
  - 박상민 외, "Bi-LSTM 기반의 한국어 감성사전 구축 방안," 지능정보연구 24(4), 2018 (KNU 한국어 감성사전)
  - 박은정, 조성준, "KoNLPy: 쉽고 간결한 한국어 정보처리 파이썬 패키지," 제26회 한글 및 한국어 정보처리 학술대회 논문집, 2014
  - H. P. Luhn, "Computer for Verifying Numbers," US Patent 2,950,048, 1960
  - K. Spärck Jones, "A statistical interpretation of term specificity and its application in retrieval," Journal of Documentation 28(1), 1972
  - D. R. Cox, "The regression analysis of binary sequences," Journal of the Royal Statistical Society B 20(2), 1958 (원문 확인 못 함)
- 방법론 계보에서 인용한 논문과 저장소 (원문 확인 위치는 [방법론 계보](07_lineage.md#방법론-계보-이-과제의-방법은-어디쯤인가) 절)
  - R. Socher 외, "Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank," EMNLP 2013 ([PDF](https://aclanthology.org/D13-1170.pdf))
  - Y. Kim, "Convolutional Neural Networks for Sentence Classification," EMNLP 2014 ([PDF](https://aclanthology.org/D14-1181.pdf))
  - J. Devlin 외, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL 2019 ([PDF](https://aclanthology.org/N19-1423.pdf))
  - R. Grishman, B. Sundheim, "Message Understanding Conference - 6: A Brief History," COLING 1996 ([PDF](https://aclanthology.org/C96-1079.pdf))
  - E. F. Tjong Kim Sang, F. De Meulder, "Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition," CoNLL 2003 ([PDF](https://aclanthology.org/W03-0419.pdf))
  - A. McCallum, W. Li, "Early Results for Named Entity Recognition with Conditional Random Fields, Feature Induction and Web-Enhanced Lexicons," CoNLL 2003 ([PDF](https://aclanthology.org/W03-0430.pdf))
  - Z. Huang, W. Xu, K. Yu, "Bidirectional LSTM-CRF Models for Sequence Tagging," arXiv:1508.01991, 2015 ([arXiv](https://arxiv.org/abs/1508.01991))
  - G. Lample 외, "Neural Architectures for Named Entity Recognition," NAACL 2016 ([PDF](https://aclanthology.org/N16-1030.pdf))
  - 한국어 사전 학습 모델 공식 저장소(NSMC 점수 표): [KoBERT](https://github.com/SKTBrain/KoBERT), [KoELECTRA](https://github.com/monologg/KoELECTRA), [KcBERT](https://github.com/Beomi/KcBERT), [KcELECTRA](https://github.com/Beomi/KcELECTRA)

---

[← 이전: 방법론 계보: 이 과제의 방법은 어디쯤인가](07_lineage.md) · [README](../README.md)
