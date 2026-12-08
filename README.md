# Thin Crack Segmentation | 팀 크래커

데이터분석캡스톤디자인 프로젝트의 최종 평가 코드와 사용설명서입니다. BCL256 공통 테스트 1,098장에서 세 모델의 전체 마스크 분할과 얇은 균열 중심선 검출을 비교했습니다.

| 최종 모델 | 전체 Dice | 2 px 이하 Skeleton Recall | 평가 코드 |
| --- | ---: | ---: | --- |
| CSWinUNETR Square W7 | 75.44% | 81.12% | [CSWin](code/cswin/) |
| Geometry-Aware ConvNeXt + Haar Wavelet | 75.56% | 81.01% | [ConvNeXt](code/convnext/) |
| Swin-T UPerNet Hi-res Decoder | 79.60% | 74.72% | [Swin](code/swin/) |

## 입력과 평가

BridgeCrack_256의 RGB 256×256 영상을 사용합니다. 전처리 정답 마스크에서 값 255는 균열이고 0은 배경입니다. 최종 평가의 판정 임곗값은 0.5입니다. 전체 Dice는 픽셀 집계로 산출하고, 두께별 Skeleton Recall은 정답 중심선에서 ±1 px 이웃 안의 예측 검출 비율로 계산합니다. 다운로드 링크와 전처리 절차는 [데이터 사용설명서](dataset/README.md)를 참고하세요.

## 제출된 예측 결과를 확인하는 방법

제출 ZIP을 풀고 ZIP의 루트에서 다음 명령을 실행합니다. ZIP에는 세 모델의 저장된 예측, 집계 CSV, 테스트 예시 및 시연 영상이 있습니다.

```bash
python verify_results.py
python -m pip install pillow numpy
python inspect_sample.py --id c326 --output c326_comparison.png
```

첫 명령은 모델별 1,098장 예측 마스크의 무결성과 집계 지표를 확인합니다. 두 번째 Python 명령은 원본, 정답, 세 모델의 예측 비교 그림을 출력합니다. 예시는 `c326`, `c3295`, `c2715` 중에서 고를 수 있습니다. 그림에서 초록은 맞힌 균열, 주황은 배경 오검출, 빨강은 균열 누락입니다. 검산과 예시 비교는 Python에서 가중치나 GPU 없이 실행됩니다.

## 모델별 소스

- [CSWin 최종 평가](code/cswin/evaluate_square_final.py), [Colab 노트북](code/cswin/BCL256_SquareW7_Final_Test_Colab.ipynb), [학습 소스](code/cswin/training/). 새 추론에는 원래 `cswinunetr` 패키지와 [Square W7 26 epoch 가중치](https://drive.google.com/file/d/1hN_AuE2v5hvsgv7PJ1Uz0-fwJf1X0S3d/view)가 필요합니다.
- [ConvNeXt 최종 평가](code/convnext/evaluate_wavelet_final.py). 새 추론에는 원 실행 노트북의 설정·모델 로더와 Haar Wavelet 9 epoch 가중치가 필요합니다.
- [Swin 최종 평가](code/swin/evaluate_hires_final.py). 새 추론에는 원래 실험 패키지와 `best_val.pt` (72 epoch 표기: 1,000 iteration을 1단위로 환산한 값이며, 데이터셋 전체 순회 횟수는 아님)가 필요합니다.

새 추론에는 데이터와 모델별 원래 실행 환경이 필요합니다. ConvNeXt와 Swin의 최종 평가 가중치는 확인 가능한 보관 자료에서 원본을 찾지 못했습니다.
