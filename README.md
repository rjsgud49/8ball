# pool-vision — 8볼 당구 비전 어시스턴트 (오프라인/연습용)

화면이나 스크린샷에서 8볼 테이블을 인식하고 최선의 샷을 계산해 오버레이로 그려주는 OpenCV 학습 프로젝트.
**온라인 대전 게임에서 쓰면 이용약관 위반입니다.** 저장된 스크린샷, 녹화본, 직접 만든 시뮬레이터로만 테스트하세요.

진행 상황: **1단계 (capture + table + debug_view)** 완료.

## 설치
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
```
> `opencv-python-headless`가 같이 깔려 있으면 `cv2.imshow` 창이 안 뜹니다 (`The function is not implemented`).
> 이럴 땐 `pip uninstall -y opencv-python-headless opencv-python; pip install opencv-python`.

## 실행 (1단계)
`samples/`에 테이블 스크린샷(png/jpg)을 넣고:
```powershell
python src/debug_view.py                      # samples/ 하나씩 보기: 아무 키 = 다음, m = 천 마스크, q/Esc = 종료
python src/debug_view.py --save out --no-gui  # 창 없이 out/*_debug.png 로 저장
python src/debug_view.py --source screen      # 실시간 화면 (첫 실행 때 영역을 드래그해서 선택, config에 저장)
python src/capture.py --source screen --reselect  # 캡처 영역 다시 선택
python src/table.py                           # 포켓 좌표만 출력
python -m pytest                              # 합성 이미지 단위 테스트
```
확인할 것: 초록 사각형이 쿠션 안쪽 경계에 맞는지, 빨간 원 0~5가 포켓 구멍 중심에 있는지.

## 튜닝 (`config.yaml`)
| 증상 | 조정 |
|---|---|
| NO TABLE / 사각형이 엉뚱함 | `m` 키로 마스크 확인 → 천이 흰색으로 꽉 차도록 `cloth_hsv_lower/upper` 조정 (초록 천이면 H 약 40~85) |
| 마스크에 구멍/잡티 | `morph_kernel` 키우기 |
| 사각형이 쿠션 위까지 잡힘 | `inset_ratio` 를 0.01~0.03 정도로 |
| 포켓 원이 구멍 중심보다 안쪽 | `pocket_offset.corner` / `side` 를 + 로 (긴 변 대비 비율, 0.01 ≈ 1%) |
| 메뉴 화면에서 오검출 | `min_area_ratio` 키우기 |

## 구조
```
src/config.py      config.yaml 로드
src/capture.py     mss 화면 캡처 / samples 파일 공급, FPS, 영역 선택 (DPI aware)
src/table.py       천 HSV 마스크 → 볼록 껍질 → 가장 긴 변 4개 교점 = 코너 → 포켓 6개
src/debug_view.py  검출 결과 시각화
tests/             pytest
```
