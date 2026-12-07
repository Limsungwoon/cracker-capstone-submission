# BCL256 · CSWinUNETR Stripe → 7×7 Square Window Attention 실험

## 이번 실험에서 실제 바뀌는 것

**바뀌는 부분은 Attention 토큰을 묶는 공간적 범위(window geometry)뿐**입니다.

- 원본의 CSWinBlock: 채널/헤드 2분기. 한 분기는 `(H, stripe_width)`, 다른 분기는 `(stripe_width, W)`인 cross-shaped stripe를 본다.
- 변경 CSWinBlock: 기존 2분기와 모든 Q/K/V·Multiscale K/V·LePE·Projection은 그대로 두고, **각 분기가 `(7,7)` 정사각형 영역**을 본다.
- 같은 Stage의 블록 2개는 비이동 / 이동으로 번갈아 실행: **Window shift = 3픽셀**(7//2). 기존의 wrap 방지 + padding-key 마스크 로직을 그대로 사용한다.
- 최종 4단계는 **기존 Global Attention 그대로** 유지한다.
- Decoder / SDSConv / Patch Embedding / MLP / Loss / 입력 전처리 / 학습 데이터 분할도 변경하지 않는다.
- **추가 파라미터 수 0개**. 28,397,947 파라미터(2-logit 원본 네트워크 포함), `state_dict` 이름과 텐서 shape 동일.

**중요**: 이는 *Swin-style shifted square-window geometry* 실험이다. 정식 Swin의 상대 위치 편향(relative position bias), 단일-분기 W-MSA까지 전환한 것은 아니다. 그런 변경은 동시에 여러 변수를 바꾸므로 이번 통제 비교의 취지와 다르다.

## 원본 vs Square의 Attn 윈도우

| Stage | 256 입력 시 Attention 특징 크기 | 원본 CSWin | 변경 Window | shifted block |
|---|---:|---|---|---|
| 1 | 128×128 | 128×1, 1×128 | 7×7 | 3px씩 x/y |
| 2 | 64×64 | 64×2, 2×64 | 7×7 | 3px씩 x/y |
| 3 | 32×32 (35까지 pad) | 35×7, 7×35 | 7×7 | 3px씩 x/y |
| 4 | 16×16 (21까지 pad) | Global | **Global 그대로** | Shift 없음 |

원본과 Square는 window의 가로·세로 비율뿐 아니라 `window당 토큰 수/범위`도 달라진다. 따라서 차이는 창 형태 + 토큰 집합의 효과이고, 순수한 '형태만'의 독립 효과로 과도하게 주장하지 않는다.

## 실험 방법

권장 **빠른 실험**: 예전 CSWinUNETR 원본 Best(`epoch39`)에서 **SQUARE_W7만 독립적으로** Fine-tuning. 과거 E0-FT 또한 같은 원본 Best에서 동일한 학습 레시피로 Fine-tuning했으므로, 과거 E0 Validation 결과와 비교한다.

| 항목 | Square 실험 |
|---|---|
| 데이터 | BCL256 고정 Train 8,789 / Val 1,099 (Test는 학습 단계 미사용) |
| 입력 | RGB 256×256, ImageNet mean/std |
| 초기 체크포인트 | `02_models/bcl256/paper_3models_imagenet_transfer_20261111/cswinunetr/best.pth` |
| Optimizer | Adam, 새 optimizer 상태, LR `1e-5`, weight decay 0 |
| Loss | BCEWithLogitsLoss + sample-wise Soft Dice (기존 E0와 동일) |
| Batch | 4, accumulation 1, AMP OFF (FP32), augmentation NONE |
| Epoch | 최대 150; Validation global micro Dice 최고, patience 10 |
| Seed | 42 |
| 지표 | Precision, Recall, IoU, Dice, TP/FP/FN/TN, GT 두께별 ±1px Skeleton Recall, hard clDice |
| 선택 | **Validation**에서만 Best checkpoint 선택 |

## Google Colab에서 실행

1. `BCL256_CSWinUNETR_SquareWindow7_Colab.ipynb`를 Drive에서 열고 Colab으로 실행한다.
2. **런타임 → 런타임 유형 변경 → L4 GPU**(가능하다면, 없으면 T4/A100 중 하나).
3. 첫 셀부터 순서대로 실행한다. 먼저 MONAI 설치, Drive 마운트, 데이터 존재 검증.
4. **Smoke test**가 실제 MONAI 환경, 원본 체크포인트 엄격 로드, 256×256 유한 출력 여부를 검사한다.
5. `SQUARE_W7` 실험을 실행한다. 결과는 Drive에 매 Epoch 저장되고, 같은 셀을 재실행하면 체크포인트에서 이어서 학습한다.
6. 완료 후 Validation 비교 CSV 및 그래프를 읽는다. 최종 구조/Threshold를 확정한 뒤에만 **선택적 Test 평가 셀**을 실행한다.

## 이전 E0와 비교 시 유의사항

기본 실행은 **기존 E0-FT Validation을 역사적 대조군으로 재사용**한다. 이전 Gate ON/OFF 평가에서 생성한 `summary_metrics.csv`의 `E0_FT` 행을 자동으로 읽는다. 해당 파일이 없다면 Square 결과만 생성한다.

E0와 새로운 Square의 차이는 `original best`에서 출발한 구조와 학습 경로의 조합으로, **즉시 구조만 바뀐 직후의 직접 효과**와 **추가 학습 후의 효과**를 구별해야 한다. Square 모델은 window 변경 직후 output이 원본과 같지 않을 수 있으며, 기존 Stripe 가중치를 엄격히 로드해도 정사각형 윈도우용으로 재적응할 시간이 필요하다.

더 엄격한 동시 재현성을 원하면 노트북의 **선택적 Stripe Control 재학습 셀**을 실행한다. 이 경우 `--variant stripe --run-name cswinunetr_stripe_control_retrain_20261119`로 별도 저장되며 기존 E0 파일을 덮어쓰지 않는다. 학습 Seed 2~3개 반복도 추천된다. 원본 Stripe 및 Square가 동일한 파라미터 수라도 attention FLOPs와 학습 시간은 다를 수 있다.

## 생성 파일

- 코드(Drive): `MyDrive/capstone/04_code/bcl256/CSWinUNETR_SquareWindow7_20261119/`
- Best 모델: `MyDrive/capstone/02_models/bcl256/cswinunetr_square_w7_from_originalbest_20261119/SQUARE/best.pth`
- 중단 후 재개용: 위 폴더의 `last_checkpoint.pth`
- 결과: `MyDrive/capstone/03_results/bcl256/cswinunetr_square_w7_from_originalbest_20261119/SQUARE/`
- 주요 결과: `best_validation_summary.json`, `best_validation_metrics.csv`, `train_history.csv`, `square_vs_previous_E0_validation.csv`, `square_vs_previous_E0_delta.json`, `attention_shape_and_forward_audit.json`
- 선택적 최종 Test: `one_time_final_test_summary.json`, `one_time_final_test_metrics.csv`

## 오류 점검

- **ModuleNotFoundError: monai**: 첫 번째 `pip install` 셀 실행 후 런타임 재시작이 필요할 수 있다.
- **CUDA missing**: GPU 런타임 선택.
- **Source checkpoint missing**: 기본 `SOURCE_BEST` 경로를 확인. 이전 E0/E1에서 사용한 원본 Best여야 한다.
- **Source SHA/Repo commit mismatch**: Drive 원본 소스가 바뀐 경우. 임의 새 repo로 교체하지 말고 기존 실험에서 사용한 commit을 복구.
- **Config mismatch on resume**: 같은 `run-name`의 기존 실험과 lr/파일 내용 등이 달라지면 차단한다. 새 이름의 실험을 시작하거나 원래 코드/설정을 사용.
- **OOM**: GPU 종류 확인; AMP를 켜면 기존 FP32 E0와 완전히 같지 않으니 먼저 배치4/FP32에서 시도. 필요시 배치2+accumulate2를 쓰되 비교 조건 변경을 기록.
- **Colab disconnect**: 같은 노트북의 학습 셀 재실행. 매 epoch optimizer·scaler·RNG 저장.

## 검증 상태

실행 패키지의 Python 문법 검사, Attention 블록 전후방 계산, 기존/새 모델 `state_dict` 이름·shape 동일성, 작은 입력에서 모델 전체 출력 검사를 통과했다. **Colab의 실제 MONAI + GPU + 256×256 원본 데이터 + 8,789장 학습은 이 작성 환경에서 실행하지 않았고**, Smoke Test 셀을 반드시 먼저 실행해야 한다.
