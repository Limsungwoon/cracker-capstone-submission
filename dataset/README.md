# BCL 데이터와 전처리

| 항목 | 링크 |
| --- | --- |
| 원본 BCL 11,000장과 라벨 | [Harvard Dataverse Bridge Crack Library](https://doi.org/10.7910/DVN/RURXSH) |
| 팀 전처리 BCL256 ZIP, 약 287 MB | [BridgeCrack_256.zip](https://drive.google.com/file/d/1fosiYYeQ7ug7uzBUnJyV-a43zI5oPO7W/view) |
| 팀 전처리 BCL256 폴더 | [Train, Validation, Test 및 Metadata](https://drive.google.com/drive/folders/1ScuT7GViWWKV8ibeLzEiTpUwfQCHjtj7) |
| 원본 데이터 논문 | [Ye et al., Journal of Structural Engineering, 2021](https://doi.org/10.1061/%28ASCE%29ST.1943-541X.0003140) |

전처리 ZIP의 SHA-256은 `3da4520e20dd9c40ed4d46415998839ce35144528164157574a870302898dd18`입니다.

- 기존 256×256 RGB JPG 바이트를 보존하고 원본 마스크의 값(0=균열, 255=배경)을 반전했습니다. 전처리 마스크에서 255가 균열입니다.
- 동일한 이미지에 서로 다른 라벨이 부여된 7쌍(14장)을 제외하고 10,986장으로 층화 분할했습니다. 학습 8,789장, 검증 1,099장, 테스트 1,098장입니다.
- `metadata/`에 팀 원본 분할 계획, 이미지와 마스크의 원본·변환 경로, 유사 이미지 그룹 및 제외 목록을 넣었습니다.
- `sample/test/{img,lbl}/`는 실제 테스트 영상 c326, c3295, c2715의 이미지와 전처리 정답 마스크입니다. RGB 이미지는 원본 바이트를 보존한 팀 전처리 사본입니다.
- 전체 데이터는 링크에서 내려받습니다. 팀 Drive 파일의 접근 권한은 수강 담당자 계정으로 확인해야 합니다. 원본 이용 조건은 Dataverse에서 확인할 수 있습니다.

## 원본에서 분할 재구성

ZIP 루트에서 Pillow를 설치한 뒤 아래 명령을 실행합니다. 분할 목록에 기록된 원본 경로만 사용하고, 사진의 바이트를 복사하며 라벨만 반전합니다. 압축 바이트는 팀 ZIP과 다를 수 있으며, 대상 이미지와 마스크 픽셀은 같은 형식으로 재구성됩니다.

```bash
python -m pip install pillow
python dataset/prepare_bcl256.py "Bridge Crack Library.zip" prepared
```
