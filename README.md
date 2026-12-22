# pool-vision — 8볼 당구 비전 어시스턴트 (오프라인/연습용)

화면이나 스크린샷에서 8볼 테이블을 인식해 공 위치/번호를 찾고, 넣을 수 있는 최선의 샷(목적구 → 포켓)을 계산해
투명 오버레이로 경로를 그려주는 OpenCV 학습 프로젝트.

> **온라인 대전 게임에서 쓰면 이용약관 위반입니다.** 저장된 스크린샷, 녹화본, 포함된 시뮬레이터로만 테스트하세요.

## 설치 (Windows 11, Python 3.11+)
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt                          # 비전/오버레이
pip install -r requirements-3d.txt                       # 3D 당구 + exe 빌드 (선택, 같은 .venv 에)
```
`python -m pytest` = 전체 테스트 (requirements-3d.txt 를 안 깔았으면 3D 테스트는 건너뜀).
> `opencv-python-headless`가 같이 깔려 있으면 cv2 창이 안 뜹니다 (`The function is not implemented`).
> `pip uninstall -y opencv-python-headless opencv-python; pip install opencv-python`
> 창 없이도 `--save out --no-gui` 로 결과 이미지를 저장해서 볼 수 있습니다.

## 바로 해보기
```powershell
python -m pytest                              # 단위/회귀 테스트 (기하, planner, 검출 정확도, 물리)

# 1) 샘플 이미지로 검출 + 샷 계산
python src/main.py --source samples/          # cv2 창: 아무 키 = 다음, m = 천 마스크, l = 라벨, g = 그룹 전환, q = 종료
python src/main.py --source samples/ --save out --no-gui   # out/*_debug.png 로 저장

# 2) 실시간 오버레이 (게임 대신 테스트용 테이블 창 사용)
python sim/viewer.py --set-region             # 테이블 창 표시 + 그 위치를 config 캡처 영역으로 저장 (←/→ 샘플 넘기기)
python sim/viewer.py --set-region --play      #   또는: 1순위 샷을 계속 자동으로 치는 시뮬레이터 화면
python src/main.py                            # 다른 터미널에서: 오버레이 실행

# 3) 정확도 / 성공률 측정
python sim/evaluate.py vision                 # samples/*.json 정답 대비 검출·분류 정확도
python sim/evaluate.py shots --n 200          # 무작위 배치 → 비전 → planner → 물리 시뮬로 1순위 샷 성공률
python sim/evaluate.py shots --n 200 --truth  # 비전 대신 정답 좌표 (planner+물리만)
python sim/physics.py [seed]                  # 샷 하나 시뮬 → out/sim_0_plan.png, sim_1_result.png
python sim/make_samples.py --n 8              # samples/ 다시 생성 (이미지 + 정답 json)
```
실행하면 컨트롤 패널 창이 같이 뜸: 상태(테이블/공 수/FPS), 추천 샷, 내 공 그룹, 오버레이/디버그/뱅크샷/공 굵기 띠 켜기, 테이블 다시 찾기. 창을 닫으면 종료.
오버레이 단축키(전역): **F8** 표시 on/off · **F9** 내 그룹 solid → stripe → any · **F10** 디버그(공 라벨/포켓/FPS) · **Esc** 종료

실제 화면: `python src/main.py` 만 실행 (`capture.region: null`). 모니터 전체를 캡처하고 전체 화면 오버레이를 띄움.
테이블은 루프에서 계속 찾음: config 천 색 → 안 보이면 화면에서 가장 많은 선명한 색상의 큰 사각형을 천으로 보고 색을 자동 설정.
게임을 나중에 켜거나 창을 옮겨도 따라감. 엉뚱한 곳을 잡으면 `--reselect` 로 영역을 드래그해서 고정 (`region` 을 `null` 로 되돌리면 다시 자동).

## 학습 / 스핀 시뮬레이터
- **내 샷 학습** (`src/shotlog.py`): 오버레이를 켜고 치면 샷마다 `out/shot_log.jsonl` 에 기록 (치기 전/후 공, 1순위 추천, 결과).
  HUD 의 주황 테두리로 내 차례만, 추천대로 친 샷만 모아 (포켓 종류 × 뱅크 × 커트 15°) 별 성공률을 planner 점수에 반영. `python src/shotlog.py` 로 통계.
- **내 그룹 자동 인식** (`src/hud.py`): 테이블 위 공 아이콘 줄(bloob.io)에서 내 쪽 남은 공이 솔리드인지 스트라이프인지.
- **스핀 물리** (`sim/spin.py`): 미끄럼→구름, 밀어/끌어/옆회전, 스로우, 쿠션 반발·마찰, 포켓 모서리(조). 화면 픽셀 좌표 그대로, 실제 공 규격으로 스케일.
  `tests/test_spin_reference.py` 가 교과서 공식과 비교: 미끄럼 거리·시간, 구름 정지 거리, 자연 구름 당점(2/5 r), 정면 충돌 속도 전달, 30° 규칙(이상 조건에서 오차 0.3° 이내), 쿠션 반발 속도비.
- **AI 대전** (`sim/match.py`): 스핀 시뮬 위에서 나 vs AI 로컬 8볼. `python sim/match.py --level easy|normal|hard`.
  마우스 조준·클릭으로 치기, 휠/1~0 파워, W/S 밀어/끌어, A/D 옆회전, R 새 게임. 간이 8볼 규칙(파울 → 공 프리, 8번 일찍 넣으면 패배).
- **3D 당구** (`sim/pool3d.py`): 오픈소스 [pooltool](https://github.com/ekiefl/pooltool) (Apache 2.0) 8볼 + 한글 + AI 상대 + 1:1 네트워크 대전.
  `.venv\Scripts\pip install -r requirements-3d.txt` →
  `.venv\Scripts\python sim/pool3d.py` (전체화면, 게임 안 메뉴: AI 대전 · 친구와 대전(방 만들기 / 방 목록에서 참가) · 같은 PC 2인, 오른쪽 위 닉네임 = 계정(로그인/가입/닉네임), 아래 = 룰 · 설정 · 종료. `--windowed` = 창 모드). 게임 끝나면 R = 다시 하기, Esc = 메뉴. 게임 중 Esc = 설정창(감도 · 소리 · 화면).
  AI(`sim/pool3d_ai.py`)는 후보 샷을 pooltool 물리+규칙으로 미리 쳐 보고 고르며, 실제 결과를 난이도별로 `out/pool3d_ai_<조준 오차>.json` 에 쌓아 학습.
  네트워크(`sim/pool3d_net.py`)는 샷마다 큐 값 + 공 위치 전송. 조준하는 동안엔 큐 움직임도 초당 20번 보내 상대 화면에 바로 보임(`sim/pool3d_live.py`). 중계 서버가 있으면 방 목록에서 만나고 (포트포워딩 불필요),
  없으면 방장 PC 로 직접 TCP 50555 (같은 공유기 / 포트포워딩). 한글은 `sim/pool3d_ko.py`.
  **중계 서버** (`sim/pool3d_relay.py`, 표준 라이브러리만): 인터넷에서 닿는 서버(작은 VPS 하나면 충분, 한 판 몇 MB)에서
  `python sim/pool3d_relay.py` (TCP 50556 열기) → 게임 폴더(exe 옆 또는 프로젝트 폴더)의 `relay.txt` 에 `서버주소` 또는 `서버주소:포트`
  (환경변수 `POOL3D_RELAY` 도 됨). 방을 만들 때 그 방의 룰을 정하고 (메인 메뉴의 룰과 별개), "닉네임의 방" 으로 목록에 보이고 (같은 서버를 쓰는 누구에게나) 상대는 눌러서 참가. 서버에 못 닿으면 IP 직접 접속.
  게임과 서버는 같은 버전으로 (예전 서버는 방 목록을 모름).
  리눅스에서 계속 켜 두기: systemd 서비스로 `ExecStart=/usr/bin/python3 /opt/pool3d/pool3d_relay.py`, `Restart=always`.
  Python 없는 윈도우 PC용 exe: `pyinstaller --onefile --name pool3d-relay --distpath dist3d/relay --workpath build3d/relay --specpath build3d/relay sim/pool3d_relay.py`
  → `dist3d/relay/pool3d-relay.exe` 하나만 옮겨 실행 (`--port N` 으로 포트 변경, 방화벽에서 TCP 50556 인바운드 허용).
  EXE: `.venv\Scripts\python -m PyInstaller --noconfirm --name pool3d --windowed --icon ../asset/icon.ico --add-data ../asset/icon.ico:asset --distpath dist3d --workpath build3d --specpath build3d --paths . --collect-all pooltool --collect-all panda3d --collect-all direct --collect-all simplepbr --collect-all gltf --collect-all numba --collect-all llvmlite --hidden-import sim.pool3d_ko --hidden-import sim.pool3d_ai --hidden-import sim.pool3d_net --hidden-import sim.pool3d_auth --hidden-import sim.pool3d_menu sim/pool3d.py` → `dist3d/pool3d/` (약 460MB, zip 약 200MB). 배포할 땐 `firebase_api_key.txt`, `relay.txt` 를 exe 옆에.
  빌드 뒤 zip 전에 `dist3d/pool3d/pool3d.exe --warmup` 한 번 (물리 코드 컴파일 약 1분 → exe 폴더에 캐시, 안 하면 받은 사람이 첫 판에 1분 기다림).
  **자동 업데이트** (`sim/pool3d_update.py`, exe 만): 켤 때 GitHub 최신 릴리스를 확인해 새 버전이면 메인 메뉴에 버튼. 릴리스할 땐 `VERSION` 을 태그와 같게 올리고 빌드,
  에셋 이름은 `pool3d-win64.zip` (안에 `pool3d/` 폴더 하나, `out/` 빼고). `relay.txt` 도 zip 의 것으로 바뀌므로 서버 주소를 바꾸면 새 릴리스로 전달됨.
  AMD 그래픽에서 simplepbr(GLSL 3.30)이 죽어서 GLSL 1.20 전용 셰이더(`sim/pool3d_look.py`)로 그림. 셰이더를 못 쓰는 PC 에서는 저절로 기본 화면.
- **시뮬 추천** (`sim/search.py`): 공이 멈추면 별도 프로세스에서 상위 샷 × 파워 3 × 당점 3 을 시뮬 → 들어가고 다음 샷이 가장 쉬운 조합을
  오버레이에 하늘색 점선(큐볼이 멈출 자리 + 당점/파워)으로. 3~8초 걸림.
- **자가 학습** (`sim/selfplay.py`): 무작위 배치에서 실수 섞어 연속으로 쳐서 런아웃 길이로 planner 설정을 좌표 탐색.
  `python sim/selfplay.py --tune --apply` (검증 배치에서 나아질 때만 config.yaml 반영).

## YOLO 검출기 (6단계, 선택)
Hough(2단계) 결과로 자동 라벨링 → YOLOv8n 학습 → ONNX → `balls.py` 에서 같은 인터페이스로 사용.
```powershell
python yolo/make_dataset.py                    # 합성 이미지 400장 + Hough 자동 라벨 → yolo/data/ (테이블 영역만 크롭)
python yolo/make_dataset.py --images shots/    # 내 스크린샷도 자동 라벨링해서 추가 (Hough 가 잘 맞는지 먼저 확인)
python yolo/train.py                           # 학습 + ONNX 변환 → models/balls.onnx (CUDA 있으면 GPU)
python sim/evaluate.py vision --detector yolo  # Hough 와 같은 기준으로 비교
```
`config.yaml` 의 `balls.detector: yolo` 로 바꾸면 main/debug_view/evaluate 전부 YOLO 사용.
클래스 = 공 번호 0~15 라서 분류까지 모델이 함. 위치는 YOLO 박스 중심에 Hough 와 같은 서브픽셀 보정을 적용.

| 합성 40장 기준 | Hough (기본) | YOLOv8n (25 epoch, CPU 학습 약 1시간) |
|---|---|---|
| recall / precision | 99% / 100% | 97% / 100% |
| 번호 / solid·stripe | 100% / 100% | 95% / 97% |
| 처리 시간 (프레임당) | ~20ms | ~27ms |
| 1순위 샷 성공률 (시뮬 200회) | 94% | 95% |

YOLO 가 놓치는 공은 거의 전부 랙(공끼리 붙은 배치)입니다. 합성 화면에선 Hough 가 더 정확하고 빨라서 기본값은 Hough.
YOLO 는 실제 게임처럼 조명/그림자/공 모양이 복잡해 Hough 가 흔들리는 화면에서 쓸 대안이고,
그 경우 `--images` 로 실제 스크린샷을 넣고 라벨을 확인한 뒤 다시 학습하세요 (`yolo.rack_ratio`, `epochs` 를 늘리면 랙 성능도 오름).
중단된 학습은 `python yolo/train.py --resume` 으로 이어서 할 수 있습니다.

## 측정 결과 (합성 샘플, 이 PC)
| 항목 | 값 |
|---|---|
| 공 검출 recall / precision | 100% / 100% (samples 10장, 추가 40장) |
| 번호 / solid·stripe 분류 | 100% / 100% |
| 공 중심 오차 | 평균 0.15px (서브픽셀 보정 후) |
| 1순위 샷 성공률 (물리 시뮬, 비전 포함) | 약 94% (정답 좌표 사용 시 97%) |
| 처리 시간 | 프레임당 25~30ms, 화면 모드 23~28fps (1280×720) |

합성 이미지 기준이라 실제 게임 화면에선 아래 튜닝이 필요합니다.

## 튜닝 (`config.yaml`, 모든 값이 여기 있음)
순서대로: 테이블 → 공 검출 → 분류 → 샷.

| 증상 | 조정 |
|---|---|
| NO TABLE / 사각형이 엉뚱함 | `m` 키로 마스크 확인 → 천만 흰색이 되도록 `table.cloth_hsv_lower/upper` (초록 천이면 H 약 40~85) |
| 사각형이 쿠션 바깥까지 잡힘 | `cloth_hsv_lower` 의 V(밝기) 하한을 올려 어두운 쿠션 제외, 안 되면 `inset_ratio` 0.01~0.03 |
| 포켓 원이 구멍 중심에서 벗어남 | `pocket_offset.corner/side` (긴 변 대비, + = 바깥) |
| 공을 못 찾음 | `balls.radius_ratio` 범위가 실제 공 크기를 포함하는지 (디버그 이미지에서 공 반지름 ÷ 테이블 긴 변), `hough_param2` 낮추기 |
| 공 아닌 것을 공으로 | `hough_param2` 올리기, `min_diff` 올리기 |
| solid/stripe 가 뒤바뀜 | `stripe_white_ratio` (solid 는 보통 0.2 이하, stripe 0.3 이상) |
| 번호가 틀림 | `balls.palette` 를 게임 공 색(BGR)으로 |
| 큐볼/8번 오인 | `cue_white_ratio`, `eight_black_ratio`, `white_*`, `black_v_max` |
| 샷 선택이 마음에 안 듦 | `planner.w_*` 가중치, `max_cut_angle`, 포켓 진입각 `*_free_angle / *_max_angle` |
| 추천 파워가 안 맞음 | `planner.full_power_distance_ratio` (파워 100% 로 굴러가는 거리 ÷ 긴 변), `power_margin` |

## 구조
```
src/config.py      config.yaml 로드
src/capture.py     mss 화면 캡처(백그라운드 스레드) / 파일 공급, FPS, 영역 선택, DPI 인식
src/table.py       천 HSV 마스크 → 볼록 껍질 → 가장 긴 변 4개 교점 = 코너 → 포켓 6개 + 입구 방향
src/balls.py       천과의 Lab 색차 이미지 → HoughCircles → 서브픽셀 원 맞춤 → 흰/검정 비율 + 색상각으로 분류, 스무딩
src/geometry.py    고스트볼, 커트각, 경로 충돌, 포켓 진입각 (순수 함수)
src/planner.py     (목적구 × 포켓) 후보 → 제외 조건 → 점수 → 상위 3개 + 파워
src/pipeline.py    프레임 1장: table → balls → planner
src/overlay.py     PyQt6 투명/클릭 통과/항상 위 오버레이, 전역 단축키
src/debug_view.py  cv2 시각화 (파일 모드)
src/main.py        실행 진입점 (--source screen | 폴더)
sim/render.py      탑뷰 테이블 렌더러 (정답 좌표가 있는 이미지)
sim/physics.py     pymunk 물리: 탄성 충돌, 쿠션, 구름 감속, 포켓
sim/viewer.py      게임 대신 오버레이를 시험할 테이블 창
sim/evaluate.py    검출 정확도 / 샷 성공률 측정
src/yolo.py        YOLOv8 ONNX 추론 (테이블 크롭 → 박스 → NMS)
yolo/              데이터셋 자동 생성 / 학습 / ONNX 변환
```

## 알려진 한계
- 오버레이는 항상 화면 캡처에서 제외됩니다 (Windows 10 2004+). 제외하지 않으면 같은 프로세스의 GDI 캡처가 오버레이 갱신과 엉켜 멈추는 것을 확인했습니다. 그래서 녹화 프로그램에도 오버레이가 안 보입니다.
- 배율이 서로 다른 모니터에 걸친 캡처 영역은 오버레이 위치가 어긋날 수 있습니다 (주 모니터 배율 기준).
- 물리 시뮬은 스핀/스로우/공 마찰이 없는 이상화 모델입니다. 성공률은 기하 계산 검증용이지 실제 게임 확률이 아닙니다.
- YOLO 라벨은 Hough 결과라서 Hough 가 틀리는 화면에선 YOLO 도 그 오류를 배웁니다. 실제 게임용으로 쓰려면 라벨을 눈으로 확인/수정하세요.
