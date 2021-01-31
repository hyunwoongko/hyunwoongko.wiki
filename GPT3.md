# GPT3 : Language Models are Few-Shot Learners
![image](https://media.github.kakaocorp.com/user/5579/files/00852a80-540c-11eb-972a-e5241b103c2a)
- 이젠 더 이상 데이터셋도 필요 없다. 
- 입력문(Prompt)만 잘 디자인 하면 된다??
<br><br>

## 2. Approach
- GPT2의 Pretraining 방법론과 전반적으로 동일하며, GPT3는 모델의 사이즈와 데이터의 사이즈, 다양성, 학습의 길이를 키운 것임.
- in-context learning 같은 기법들도 역시 GPT2와 유사함 (입력 데이터를 보고 인퍼런스 중에 패턴을 파악하는 것)
- 따라서 이 논문에서는 시스템 적으로 GPT2와 다른 부분들에 대해서 살펴볼 것임.

![image](https://media.github.kakaocorp.com/user/5579/files/44baff80-53f9-11eb-9ee1-0fca2335ce03)

- Fine-tuning : 
모델의 파라미터를 태스크에 맞게 미세조정하는 방법으로, 보통 수천개 이상의 라벨링 데이터가 필요함. 이 방법은 성능 향상에 도움이 되지만 매 태스크마다 라벨링 된 데이터가 지나치게 많이 필요하다는 단점이 있음.
<br>

- Few-shot : 
적은 수의 example을 task description과 함께 제공함. 가중치 업데이트가 일어나지 않으며, K(10 ~ 100)개의 예제를 context(=2048)에 함께 입력해주는 방법. 일반적으로 few-shot의 성능은 fine-tuning을 따라가지 못함.

  - input : "영어를 한국어로 번역해라: apple => 사과, juice => 쥬스, person=>"
  - output : "사람"
<br>

- One-shot : 
하나의 example을 task description과 함께 제공함. Few-shot의 특별한 케이스임.

  - input : "영어를 한국어로 번역해라: apple => 사과, person =>"
  - output : "사람"
<br>

- Zero-shot : 
Task description만 제공하는 방식으로 굉장히 편리할 뿐만 아니라 잠재적으로 강건함. 적은 수의 task-specific한 데이터에 편재할 수 있는 좋지 못한 분포에 대한 문제를 피 할수도 있을 것. 그러나 포맷을 정확히 알려주지 않기 때문에 굉장히 어려운 과제이며, 사람도 이렇게 예시 없이 지시사항만 보고 문제를 푸는데에는 어려움을 겪을 수 있다.

  - input : "영어를 한국어로 번역해라: person =>"
  - output : "사람"
<br><br>

### 2.1. Model and Architectures
- GPT2와 동일한 구조를 사용하였음. (modified initialization, pre-norm, reversible tokenization 등...)
![](https://miro.medium.com/max/1900/0*w5asBwYu7Vl-gYEZ)
- 예외적으로 dense and locally badned sparse attention pattern을 사용하였음. 이 것은 Spare Transformer와 유사함. (위 그림 참조)
![image](https://media.github.kakaocorp.com/user/5579/files/e6454f80-53ff-11eb-84dc-0b4324628cf2)
- 모델 크기와 ML의 퍼포먼스 사이의 의존성을 확인하기 위해 크기가 다른 8개의 모델을 사용하였고, 최대 175B의 파라미터 모델을 실험함.
- 이전 연구에서 말했던 것 처럼 Training Data가 충분히 주어졌을 때, LM의 validation loss의 스케일은 네트워크 크기의 [smooth power law](https://arxiv.org/abs/2001.08361)에 따름.
- GPU에 모델을 올리기 위해 Model Parallism을 수행했으며, 추가로 이전 연구에 의하면 validation loss는 세세한 파리미터 세팅(d_model, d_ffn)의 메세한 변화에 민감하지 않다고 알려져있음.
<br><br>

### 2.2. Training Dataset
- Common Crawl 데이터(45TB)를 다운로드 받아서 필터링을 수행하였음. 필터링은 High-Quility Corpora와의 Similarity를 계산하여 비슷한 Similarity를 갖는 데이터만 추출하여 Deduplication을 진행하였음. (570GB)
- 추가로 여기에 High-Quility Corpora를 추가하여 데이터의 양과 다양성을 향상시켰음. 여기에는 WebText datset과 Books1, Books2 데이터셋, 그리고 영어 위키피디아가 포함됨.
![image](https://media.github.kakaocorp.com/user/5579/files/f0b41900-5400-11eb-8775-3b9c80a924c8)
- 한 가지 특이한 것은 모든 데이터를 균등하게 샘플링하지 않음. 위 표를 보면, 300B의 토큰을 학습하는 동안 Common Crawl 데이터는 0.44번 등장하고, WebText나 Wikipedia같은 고품질의 데이터는 2.9번, 3.4번 등장함. 이는 고품질 데이터에 한하여 약간의 오버피팅을 허용하는 장치임.
<br><br>

### 2.3. Training Process
![image](https://media.github.kakaocorp.com/user/5579/files/759f3280-5401-11eb-98b8-44dd6332c25f)
- 위 그림은 각 모델을 학습하는데 필요한 Compuation Power를 의미함. 표를 보면 알 수 있듯이 GPT3 3B 모델은 RoBERTa large (355M) 모델보다 10배 가까이 큰데 비슷한 양의 자원을 사용하도록 최적화 된 것을 알 수 있음. (자세한 내용은 Appendix D를 참고)
- 일반적으로 larger model은 larger batch size와 small learning rate를 사용하는데, GPT3는 [gradient noise scaling](https://torch-foresight.readthedocs.io/en/latest/modules/gns.html)을 사용하여 batch size를 선정하였음. 
<br><br>

### 2.4 Evaluation
- 각 태스크의 training set에서 무작위로 K개의 예제를 추출하여 few-shot learning의 example로 이용. LAMBADA나 Storycloze의 경우는 사용 가능한 training set이 없기 때문에 dev set에서 예제를 도출함. 
- K값은 0에서 n_ctx=2048의 최대치의 범위 내에서 선정될 수 있으며, 일반적으로 10 ~ 100개의 예제가 적합함. K가 높을수록 좋겠지만 그렇다고 항상 좋은 것은 아니기 때문에, K값 몇개를 실험하여 최상의 K값을 선정함.
- 또한 일부 태스크에서는 자연어 프롬프트(description)을 입력으로 함께 사용함.
- 이진 분류 태스크에서는 0, 1 대신 True, False 등의 출력을 사용.
- 일부는 test set이 커서 서버에 올릴 수가 없으므로 dev set으로 평가를 진행하였음.
<br><br>

## 3. Results
![image](https://media.github.kakaocorp.com/user/5579/files/68d00e00-5404-11eb-9fa2-cde0c5785173)
- 위 그림은 8개 모델과 추가적으로 extra-small 사이즈인 6개 모델에 대한 training curves를 나타낸 것임. 
- 이전 연구에서 보고 된 것처럼 LM의 performance는 power law를 따르는데, 그러나 모델 크기를 극도로 더 키우면 power law를 약간 벗어난다. 
- 그리고나서 수 많은 데이터셋에 대해 성능을 측정하는데, 데이터셋들을 9개의 그룹으로 쪼개서 실험을 진행했다.
<br>

### 3.1. LM, Cloze, Completion Tasks
![image](https://media.github.kakaocorp.com/user/5579/files/50adbe00-5407-11eb-9a6e-25461d5f5b92)
#### 3.1.1. LM 
Penn Tree Back (PTB) 데이터에 대해 LM 성능을 측정해봄. 기존 SoTA 모델에 대비하여 PPL을 15점 이상 낮추었음 (35.8 → 20.5)
<br>

#### 3.1.2 LAMBADA

![image](https://media.github.kakaocorp.com/user/5579/files/615e3400-5407-11eb-9796-52ec49877ddd)

LAMBADA는 문장 마지막에 올 단어를 예측하는 태스크로, Long Dependency가 유지되어야 하기 때문에 상당히 어려운 태스크임. "Alice was ~ " 부터는 example이고, "George bought ~ "로 시작하는 문장의 끝 단어를 맞추는 태스크임. 

![image](https://media.github.kakaocorp.com/user/5579/files/024cef00-5408-11eb-8a83-0339cc8f6732)

최근 사이즈만 키운 LM들은 LAMBADA와 같은 난이도 높은 태스크에 대해서는 미미한 성능 향상만 가져왔고, "하드웨어 크기와 데이터 크기만 늘리는게 길이 아니다."라는 논쟁을 불러왔는데, GPT3는 이런 태스크에서도 압도적인 성능차이를 보여줬으며, Zero-shot에서는 8%, Few-shot에서는 무려 18%나 정확도를 상승시킴.
<br>

#### 3.1.3. HellaSwag
![image](https://media.github.kakaocorp.com/user/5579/files/31fbf700-5408-11eb-8934-78836b835c3c)
HellaSwag은 짧은 글이나 지시사항을 끝맺음 하기 좋은 문장을 고르는 classification 태스크임. 성능이 나쁘지는 않았는데(78 ~ 79), 현재 SoTA인 ALUM (multi-task learning → fine-tuning) (85.6)에는 미치지 못했음.
<br>

#### 3.1.4 StoryCloze
![image](https://media.github.kakaocorp.com/user/5579/files/d4b47580-5408-11eb-8176-2ce78a13910b)

다섯 문장의 스토리에 대한 끝맺음 문장으로 적절한 것을 고르는 StoryCloze 태스크인 StoryCloze에서도 꽤 좋은 성능을 얻었음. BERT 기반의 fine-tuning SoTA에 비해 4%정도 낮긴 했지만, 기존 Zero-shot 성능은 10% 가까이 뛰어넘었다.
<br><br>

### 3.2. Closed Book QA
![image](https://media.github.kakaocorp.com/user/5579/files/f95d1d00-5409-11eb-84c4-cf3b7e866aff)

#### 3.2.1. Trivia QA
![image](https://media.github.kakaocorp.com/user/5579/files/645a2400-5409-11eb-82f2-a6240e06e86c)

SQuAD style의 Extractive QA 태스크임. 아래 그래프를 보면 알 수 있듯이 Few-shot 성능이 Fine-tuned SoTA (RAG)보다 더 좋은 성능을 보였음. 

![image](https://media.github.kakaocorp.com/user/5579/files/9075a500-5409-11eb-9269-adbc11fb22c9)
<br>

#### 3.2.2. Web Questions
![image](https://media.github.kakaocorp.com/user/5579/files/42ae6c00-540c-11eb-890f-d564676e9b26)

Web Questions는 Opendomain QA 태스크인데, 입력으로 단순히 질문만 주어지면 모델이 적절한 텍스트를 리트리벌해서 QA를 진행하는 태스크임. GPT3는 이 문제를 Closed-book 문제(리트리벌 없이 대답)로 풀었음. 실제로 Closed-book으로 풀어도 Open-book 급의 성능을 보여주는 것으로 보아, GPT3가 이러한 Knowledge들을 잘 배웠음을 알 수있음.

특이한 부분은 zero-shot, one-shot에 비해 few-shot의 성능이 많이 개선되었으며, 동일한 Closed-Book 세팅으로 문제를 푼 T5-11B에 비해 더 좋은 성적을 보였음. 그러나 T5가 QA-specific pretraining(SSM)을 진행한 경우 T5가 더 좋은 성적을 거두었으며, 당연히 이 문제를 Open-book으로 푼 RAG는 가장 좋은 성능을 보였음. 
<br>

#### 3.2.3. Natural Questions
자연 질문에서는 좋은 성능을 보이지는 못했음. 마찬가지로 zero-shot, one-shot과 비교하여 few-shot을 했을 때, 성능이 많이 개선되었음. 그러나 Natural Questions 데이터셋은 Wikipeida 중에서도 GPT3의 한계를 실험할 수 있는 수준의 fine-grained한 정보를 요구하기 때문에 성능이 떨어지는 것을 알 수 있음. 
<br><Br>

### 3.3. Translation
![image](https://media.github.kakaocorp.com/user/5579/files/f31c7000-540c-11eb-9219-a0ad88f06bc2)

GPT2의 경우는 용량 문제르 영어 전용 데이터를 사용하기 위해 언어 필터링을 사용했었는데, GPT2도 프랑스-영어 간의 번역을 아무렇지 않게 수행했음. 

GPT3로 넘어오면서 용량을 훨씬 늘렸기 때문에 다른 언어를 더 많이 표현할 수 있음. 학습데이터의 93%는 영어지만 나머지 7%는 외국어로 만들어진 데이터임. 여기에서는 번역 성능을 실험하기 위해 독일어와 루마니아어를 실험함.

![image](https://media.github.kakaocorp.com/user/5579/files/09c4c600-5411-11eb-8ce5-463079258fea)

위 그래프를 보면 알 수 있듯이 타겟 언어가 영어인 경우에는 GPT3의 few-shot 번역 성능이 SoTA를 넘었음. 그러나 타겟언어가 영어가 아닌 경우에는 그정도는 아니지만 그래도 준수한 번역 성능을 보여줬음. 아마 영어 학습용으로 만들어진 GPT2의 BPE 토크나이저를 그대로 사용해서 그럴 수도 있음.
<br><br>

### 3.4. Winograd-style Tasks
![image](https://media.github.kakaocorp.com/user/5579/files/f49c6700-5411-11eb-9b01-54f95857fe72)

Winograd Schemas Challenge는 의미상 모호한 대명사가, 실제로 인간에게는 모호하지 않는 경우 (분명한 대상을 알 수 있는 경우) 이 대명사가 어떤 단어를 참조하는지 맞추는 고전적인 NLP 태스크임. (Coreference Resolution)

![image](https://media.github.kakaocorp.com/user/5579/files/21e91500-5412-11eb-8d92-330a8fcdaf7a)

최근 Winograd에서 fine-tune 기반 모델들이 좋은 성능을 거두었으나 더 어려운 버전의 데이터에서는 성능이 많이 모자랐음. GPT3의 few-shot의 경우 RoBERTa large의 finetune 성능과 유사한 성능을 보여줬고, finetune SoTA에는 약간 못 미치는 성능을 보여줌.
<br><br>

### 3.5. Common Sense Reasoning
![image](https://media.github.kakaocorp.com/user/5579/files/409bdb80-5413-11eb-98e4-1c6c4295a637)

Common Sense Reasoning은 상식을 묻는 태스크들임. 

![image](https://media.github.kakaocorp.com/user/5579/files/0bdc5400-5414-11eb-844c-cc1f4d9dafb9)

가장 먼저 물리학이 어떻게 작동하는지 묻는 Physical QA에서는 zero, one, few-shot에서 모두 SoTA 이상의 성능을 보였는데, zero-shot에서도 SoTA 성능을 능가한 것은 조금 의아함. 학습 데이터에 PIQA 데이터가 포함되는 문제 (Data Contamination Issue)가 있을 수도 있음. (이는 Section 4에서 알아봄)
<br>

ARC는 학생 수준의 객관식(4지선다) 과학 문제로 구성된 태스크임. zero, one, few-shot에서 51 ~ 53%의 성능을 달성했는데, 이는 UnifiedQA에 fine tuning된 RoBERTa의 성능(55.9%)에 거의 흡사함. Easy 버전 데이터의 경우 68 ~ 71%의 성능을 보여주는데 Easy버전이나 Challenge 버전이나 둘 다 현재 SoTA에는 한참 못 미침.
<br>

OpenBookQA의 경우도 현재 SoTA보다 한참 못미치는 성적을 보여주었음. 그러나 차이점은 PIQA나 ARC는 zero, one, few-shot 간의 성능 차이가 적었는데, OpenBookQA에서는 few-shot을 수행하면 성능이 상당히 많이 개선되었음. 이를 통해 GPT3가 OpenBookQA에서는 in-context learning (입력 콘텍스트를 보고 학습)을 한다는 것을 알 수 있음.
<br><br>

### 3.6. Reading Comprehension
![image](https://media.github.kakaocorp.com/user/5579/files/69bd6b80-5415-11eb-98ac-f55ef1719d1b)

다음으로 MRC 과제들을 수행함. 

![image](https://media.github.kakaocorp.com/user/5579/files/c28d0400-5415-11eb-96bb-f0e61035da6a)

가장 먼저 CoQA (Conversational Question Answering, 계속 대화로 이어지는 QA문제)에서는 상당히 좋은 점수를 보여줬으나, SQuAD style의 MRC 태스크 (SQuAD, QuAC)에서는 별로 좋지 못한 모습을 보여줌.

![image](https://media.github.kakaocorp.com/user/5579/files/7c847000-5416-11eb-9935-6bffb0bc84ed)

심지어 숫자 이해 및 어려운 문제들이 많은 DROP 태스크에서는 20 ~ 30점대의 저조한 성능을 보였음. 고등학교 영어 시험 객관식 데이터인 RACE의 경우에도 성능이 많이 저조하였음. 결과적으로 MRC와 같이 이해 능력이 중요한 태스크에서는 여전히 좋지 못한 성능을 보여줬음.
<br><br>

### 3.7. Super GLUE
![image](https://media.github.kakaocorp.com/user/5579/files/29f78380-5417-11eb-879e-3a87a9f4c863)

BERT나 RoBERTa같은 NLU 모델들의 성능을 비교하기 위한 벤치마크 세트인 Super GLUE에서는 다음과 같은 성능을 보였음.

WSC와 MultiRC를 제외한 모든 태스크에서 각각 테스트 샘플마다 새로운 example을 샘플링해서 사용했으며, 나머지 태스크들에서는 모든 테스트 세트에 동일한 examples을 사용하였음. 먼저 COPA와 ReCORD에서 SoTA급의 성능을 보여주었음. WSC는 Winograd에서 강했던 것 처럼 여전히 좋은 성능을 보여주며, BoolQ, MultiRC, RTE에서는 fine-tuned BERT급의 나름 합리적인 성능을 보여줌. 그러나 CB나 WiC에서는 좋지 못한 성능을 보였음.

뒤쪽에서 NLI에 대해서 이야기 할 때 다시 언급될 문제지만, GPT3는 두개의 문장을 비교하는 것과 같은 태스크에서 굉장히 약한 모습을 보인다는 것을 알 수 있음 (e.g. WiC, CB, RTE) 그러나 이런 약점이 있음에도 불구하고, GPT3는 8개 태스크 중 4개의 태스크에서 BERT-large에 비해 좋은 성능을 보여줬고, 그 중 2개의 태스크에서는 T5 11B 모델보다도 좋은 성능을 보여줬음.

![image](https://media.github.kakaocorp.com/user/5579/files/3f6cad80-5417-11eb-8001-2b130aa0987f)

또한 Super GLEU의 경우 위 그림 처럼 모델 크기가 커지면 커질수록 점점 더 나은 성능을 보여주는 것으로 관찰되었음. 또한 examples의 수 (K)는 32개까지 늘려가며 실험해봤는데 BERT-large의 성능을 넘어서기 위해서는 8개 미만의 예제가 필요한 것으로 나타났음.
<br><br>

### 3.8. NLI
앞서 실험했던 Super GLEU에 이미 NLI 데이터(RTE)가 포함되어있지만 추가로 최근에 만들어진 어려운 NLI 데이터셋인 ANLI (Adversarial NLI)에 대해서 성능을 실험해봤음. 성능을 보면 거의 찍는 수준의 성능이 나오는 것을 알 수 있음 (3개 레이블에 대해 33%)

![image](https://media.github.kakaocorp.com/user/5579/files/56ac9a80-5419-11eb-9aa1-1a9b3a939723)

이러한 사실은 NLI 태스크 자체가 Language Model에게는 굉장히 어려운 태스크라는 것을 알게 해주며, LM의 NLI 태스크에 대한 성능이 아직은 걸음마 수준인 것을 알 수 있음.
<br><br>

### 3.9 Synthetic and Qulitative Tasks
GPT3가 가진 능력을 평가하는 또 한가지 방법은 간단한 즉석 추론을 시켜보는 것임. 이를 통해 모델이 즉석으로 in-context learning을 수행하여 새로운 패턴을 이해하는지 확인해볼 수 있음.

#### 3.9.1. Arithmetic
![image](https://media.github.kakaocorp.com/user/5579/files/6bd5f900-541a-11eb-9368-e6dab981bef3)

2 ~ 5 자리 수의 덧셈/뺄셈, 두 자리수의 곱셈, 한 자리수의 복합 연산 태스크에 대해 GPT3가 이런 연산을 즉석에서 수행할 수 있는지 확인해봄. few-shot 세팅에서 175B 모델의 경우 두자리수의 덧셈(100%), 뺄셈(98.9%) 영역을 완벽하게 수행하는 모습을 보여주었음. 그러나 4자리 수 이상의 계산 성능은 매우 떨어졌고, 복합 연산에서는 21% 정도의 성능을 보이는 것으로 보면 하나의 계산을 넘어가는 경우 Robustness가 많이 떨어지는 것으로 보임. 

모델 크기별로 비교해보면 작은 모델의 경우 어느 연산도 제대로 수행할 수 없었지만 큰 모델의 경우는13B 이상의 모델들은 어느정도 연산을 수행 하는 것을 보여줬고 175B이 가장 연산을 잘 수행했음.
<br>

#### 3.9.2. Word Scrambling and Manipulation Tasks
GPT3의 기호 조작 능력을 평가하기 위해서 5가지 간단한 태스크를 실험해봄.
- CL (Cycle letters in word) : 순서가 뒤죽박죽인 단어를 우너래대로 맞추기 (e.g. plepa → apple)
- A1 (Anagram, 처음/마지막 제외) : 처음과 마지막 글자를 제외하고 가운데 글자들을 랜덤하게 바꿨을 때 복원하기 (aekve → apple)
- A2 (Anagram, 처음/마지막 두개씩 제외) : 처음과 마지막에서 단어 두개씩을 제외하고 가운데 글자를 복원하기 (apxle → apple)
- R1 (Random insertion in word) : 각 글자 사이에 랜덤한 마침표나 띄어쓰기가 들어간 것을 복원 (a!p.p l e% → apple)
- R2 (Reversed word) : 거꾸로 쓴 글자의 원래 글자 맞추기 (elppa → apple)

![image](https://media.github.kakaocorp.com/user/5579/files/92486400-541b-11eb-91dd-9bede646c115)

4글자 초과, 15글자 미만의 가장 자주 사용하는 단어 만개를 이용해 위의 태스크들에 대해 각각 10,000개의 예제를 생성하고, few-shot / one-shot 셋팅으로 결과를 측정해 보았다. zero-shot으로는 거의 아예 문제를 풀 수 없었고, few-shot을 하게 되면 그나마 성능 향상이 있었다. 

![image](https://media.github.kakaocorp.com/user/5579/files/e3f0ee80-541b-11eb-99a6-fd6bf91322ef)

이러한 태스크들은 단어를 글자 단위로 조작하는 능력을 요구하는데, GPT3는 BPE 인코딩을 사용하고 있고, 따라서 LM 관점에서 이러한 태스크를 성공하기 위해서는 BPE 토큰뿐만 아니라 캐릭터 레벨의 이해가 필요하기 때문에 이 태스크는 어려운 태스크이다. 이 태스크들은 non-trivial 한 패턴 매칭과 계산을 요구하는 것으로 보인다. (개인적으로는 BPE가 아니라 캐릭터 토큰을 썼으면 훨씬 잘 할 것 같다.)
<br>

#### 3.9.3. SAT analogy
일반적인 NLP 태스크 외에 다른 작업에서 GPT3를 확인하기 위해 374개의 "SAT 유추" 문제를 수집했음. 이 태스크는 주어진 단어와 관련있는 프레이즈를 고르는 문제인데, 예시를 들자면 “audacious is to boldness as (a) sanctimonious is to hypocrisy, (b) anonymous is to identity, (c) remorseful is to misdeed, (d) deleterious is to result, (e) impressionable is to temptation”와 같이 (a), (b), (c), (d), (e)에서 주어진 단어와 가장 관련있는 것을 고르는 것임.

![image](https://media.github.kakaocorp.com/user/5579/files/9923a680-541c-11eb-8b4e-842e1d4252d9)

결과를 보면 GPT3는 zero, one, few-shot 세팅에서 53.7%, 59.1%, 65.2%의 성능을 거뒀는데, 대학생들의 평균이 57%였던 것에 비하면 GPT3는 나름 단어들 사이의 관계를 잘 배워냈다고 할 수 있다.
<br>

#### 3.9.4 News Article Generation
GPT3의 뉴스 생성 능력을 능력을 정량적으로 평가해 봄. 각기 다른 사이즈의 GPT-3 모델이 생성한 200 단어 미만의 짧은 뉴스가 "사람이 생성한 것인지, 기계가 생성한 것인지" 사람이 평가해보는 세팅에서 가장 큰 모델은 175B모델의 경우 평균 52%의 정확도를 보였다. 기계가 생성한 글을 기계가 생성했다고 판별하기 어려운 수준.

![image](https://media.github.kakaocorp.com/user/5579/files/059ea580-541d-11eb-8606-d6dbd1266346)

더 긴 기사를 생성했을 때 가짜 뉴스를 생성할 수 있는 다른 대조 모델은 '기계가 생성했다'라고 판별할 수 있는 정확도가 88%까지 높아졌던 반면, GPT-3 최고 모델은 52% 정확도에 머물렀다. 500 단어 정도의 긴 기사까지도, GPT-3은 사람이 기계가 쓴 것인지 판별해내기 어려운 퀄리티의 글을 써낸 것.

- GPT3가 쓴 가장 사람다웠던 기사
![image](https://media.github.kakaocorp.com/user/5579/files/10593a80-541d-11eb-9927-60fcfca3960b)

- GPT3가 쓴 가장 기계다웠던 기사
![image](https://media.github.kakaocorp.com/user/5579/files/1c44fc80-541d-11eb-88b6-1ebe14b0e5c7)

#### 3.9.6 Correcting English Grammar
- input = "Poor English Input: `<sentence`>\n Good English Output: `<sentence>`" 

이런 식으로 "나쁜 문장 \n 좋은 문장"을 예시로 주고 나쁜 문장을 인풋을 주었을 때 모델이 문법을 얼마나 잘 교정하는지 시험함 

![image](https://media.github.kakaocorp.com/user/5579/files/9bd2cb80-541d-11eb-9bcf-f2f71149c120)

성능 평가 면에서 "나쁨"과 "좋음"은 상황에 따라 논쟁의 여지가 있기 때문에 정성적 평가만 한 것으로 보이며, 또한 여기서 모델은 문법을 조정할 뿐만 아니라 저렴한 (cheap) 단어도 역시 제거하였음.


## 4. Measuring and Preventing Memorization Of Benchmarks
​
- GPT-3 Pre-traing 과정에서 Benchmark Task/Test Dataset 이 Memorization 될 가능성
  - 수많은 데이터로 사전 학습하기 때문에 학습 데이터 안에 벤치마크 데이터가 들어있을 수도 있음
- Benchmark 데이터에 대해서 Clean 데이터 셋을 구성하여 비교함
  - 사전 학습 데이터와 13-gram 이상 겹치는 Benchmark 데이터를 제거
​
![image](https://media.github.kakaocorp.com/user/5579/files/952ae900-640a-11eb-9a1e-60b31b4949b5)

- x 축: Test 데이터가 얼마나 Clean 한지 측정
- y 축: 모든 Test 데이터로 평가 했을때 대비, Clean 데이터로만 평가했을때의 성능 차이
- 대부분의 Benchmark 데이터셋에 대해서 성능에 크게 영향을 미치지는 않음
- 성능 변화가 있는 Benchmark
  - Reading Comprehension(QuAC, SQuAD2, DROP)
    - 중복 데이터가 너무 많아서 성능 차이를 평가하기 어려움
    - Manaual 검사를 했는데 소스 데이터는 학습 데이터에 포함되었지만, q/a 쌓은 포함되지 않았으므로 모델이 특정 질문에 대한 답을 기억한 것은 아님
  - German translation
    - 중복된 데이터 25% 중에 NMT 훈련 데이터와 유사항 Pair 는 없었음.(단순히 뉴스에서 다루는 사건 snippets 만 일치)
  - Reversed Words and Anagrams
    - 2-grams 으로 필터링
    - 단순 Palindromes, trivial unscramblings 을 중복으로 제거하였고, 적은 양이지만 Task 의 난이도를 어렵게 함.(쉬운걸 제거해서 그런듯)
  - PIQA
    - 학습 데이터를 만든 후에 릴리즈된 Test Data
    - 25x 작은 모델(much less capacity to memorize)에서도 비슷하게 감소하였으므로, 통계적인 편향일 수 있다는 가설(증명할 수는 없음)
  - Winograd
    - 132개의 Winograd 스키마가 중복 (Manual inspection of the overlapping data point showed that 132 Winograd schemas were in fact present in our training set, though presented in a different format than we present the task to the model.)
- Memorization 에 대한 결론
  - Clean 데이터가 오리지날 테스트 셋과 동일한 분포로 추출되었는지 확신할 수 없으며, 쉬운 데이터만이 남겨질 수도 있음
  - 다양한 벤치마크에서 주목할만한 성능 변화가 없었다는 점은 학습된 모델이 벤치마크 데이터를 Memorizing 한 결과는 아니었을 것임(Which are unlikely to be memorizing)
​
## 5. Limitation

![image](https://media.github.kakaocorp.com/user/5579/files/1cc42800-640a-11eb-9984-53d90ee03d19)

![image](https://media.github.kakaocorp.com/user/5579/files/35344280-640a-11eb-8f76-031be238ff46)


## Related Work
​
- Parameter/Computation 을 늘리는데 초점을 맞춘 연구들
  - **(트랜스포머) 모델의 크기를 늘림: Parameter+Computation 모두 늘림**
  - 모델 Capacity 만 늘림: Parameter 만 늘림(모델의 Capacity 증가)
  - Computation 만 늘림
- Autoregressive lanugae model 을 확장하는 연구들
- 가능한 작은 모델(Time/Space)로 언어 모델의 강력한 성능을 보존하기 위한 연구들
- Fine-tuning 언어 모델이 인간에 가까운 성능을 보임에 따라 더 어려운 데이터셋을 구성하기 위한 연구
- inner-loop-outer-loop 구조를 갖는 Language Model Metalearning
- 방식은 다르지만 Few-shot 러닝에 대한 연구가 있었음
- 자연어로 과제를 제시하는 연구들도 있었음(T5)
- Generality 와 Transfer Learning 능력을 향상시키기 위한 연구들
- 지난 2년간 알고리즘적인 혁신은 어마어마했는데 이 연구의 초점은
  - Autoregressive Lanauge Model
  - In-context learning 성능
​
## Conclusion
​
- 175B Parameter Language Model
- Fine-tuning 없이도 많은 NLP Task, Benchmark 에서 기존 모델과 근접한 성능을 보임
- General 한 언어 시스템을 구축에 매우 큰 언어 모델은 중요한 요소임










