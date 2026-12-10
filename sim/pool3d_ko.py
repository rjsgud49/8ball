"""pooltool 한글 패치: 폰트를 맑은 고딕으로, 화면에 그려지는 글자만 번역 (설정값 등 내부 값은 그대로).
sim/pool3d.py 가 기본으로 켬 (--english 로 끔). 번역이 없는 문자열은 영어 그대로 나옴."""
from __future__ import annotations

import re
from pathlib import Path

FONT = Path("C:/Windows/Fonts/malgun.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/malgunbd.ttf")

KO = {
    # 메뉴
    "Main Menu": "메인 메뉴", "New Game": "새 게임", "Settings": "설정", "Quit": "종료", "Play": "플레이",
    "Start Game": "게임 시작", "Game Options": "게임 옵션", "Graphics": "그래픽", "Audio": "오디오",
    "Gameplay": "게임플레이", "System": "시스템", "Back": "뒤로",
    "Play some pool. Shortcut: n": "당구 치기. 단축키: n",
    "View and edit available settings.": "설정 보기/변경.",
    "Closes pooltool. Shortcut: esc": "게임 종료. 단축키: esc",
    "Enter the game with the currently selected settings": "지금 설정으로 게임 시작",
    "Choose the type of pool game to play.": "게임 종류를 고르세요.",
    "Select the table you wish to play on.": "칠 테이블을 고르세요.",
    "Whether to enforce game rules or allow free play.": "게임 규칙 적용 여부 (끄면 자유 연습).",
    "The scenery the table is rendered in. A new game's balls fall with its gravity.":
        "테이블 배경. 새 게임의 공은 그 장소의 중력을 따름.",
    "Whether to render the room or not, in the room scene.": "방 배경 그리기.",
    "Whether to render the floor or not, in the room scene.": "바닥 그리기.",
    "Whether to render the table or not.": "테이블 그리기.",
    "The volume of the sound effects, from 0 to 1.": "효과음 크기 (0~1).",
    "Enter to confirm. Esc to cancel.": "Enter = 확인, Esc = 취소",
    # 설정 이름
    "3D Physics": "3D 물리", "Advanced Shader": "고급 셰이더", "Cue Collision": "큐 충돌",
    "Debug Visualizations": "디버그 표시", "Enforce Rules": "규칙 적용", "Environment Shadows": "그림자",
    "Floor": "바닥", "Frame Rate": "프레임 제한", "Game Type": "게임 종류", "HUD Elements": "HUD 표시",
    "Inactive Frame Rate": "비활성 프레임", "Lighting": "조명", "Maximum Lights": "최대 조명 수",
    "Physically-Based Rendering": "PBR 렌더링", "Room": "방", "Scene": "배경", "Sound Effects": "효과음",
    "Table": "테이블", "Volume": "음량", "Moon": "달",
    "Eight Ball": "8볼", "Nine Ball": "9볼", "Three Cushion": "3쿠션", "Snooker": "스누커",
    "Sandbox": "자유 연습", "Sum to Three": "합 3",
    # HUD / 안내
    "Press 'h' to toggle help": "'h' = 도움말", "BALL IN HAND": "공 프리", "Points\n": "점수\n",
    "Calculating shot...": "샷 계산 중...", "Turn": "차례", "Group undecided": "그룹 미정 (처음 넣는 공으로 정해짐)", "Compiling simulation code...": "물리 코드 준비 중...",
    "Click to continue...": "일시정지 (다른 창을 눌러서) - 게임 화면을 클릭하면 계속", "Calling shot not required for this shot.": "이번 샷은 콜샷 필요 없음.",
    "Invalid position! Balls cannot overlap.": "놓을 수 없는 자리! (다른 공과 겹침, 테이블 밖, 또는 헤드라인 앞)",
    "No balls are available to move.": "옮길 수 있는 공이 없음.",
    "Release key with moused hovered over desired save slot": "원하는 저장 칸 위에서 키를 떼세요",
    'Shot must be called. Hold "c" to call your shot.': '콜샷 필요: "c" 를 누른 채 공과 포켓 지정.',
    "AI thinking...": "AI 생각 중...",
    "R = play again   Esc = menu": "R = 다시 하기   Esc = 메뉴",
    "Waiting for opponent...": "상대 차례: 기다리는 중...",
    "Opponent disconnected. Esc = menu": "상대 연결이 끊어졌습니다. Esc = 메뉴",
    # 도움말 (h)
    "Exit": "나가기", "Leave - [escape]": "나가기 - [esc]",
    "Camera controls": "카메라", "Rotate - [mouse]": "회전 - [마우스]", "Pan - [hold v + mouse]": "이동 - [v 누른 채 마우스]",
    "Zoom - [hold left-click + mouse]": "확대 - [왼쪽 클릭 누른 채 마우스]",
    "Aim controls": "조준", "Enter aim mode - [a]": "조준 모드 - [a]",
    "Apply english - [hold e + mouse]": "당점 - [e 누른 채 마우스]",
    "Elevate cue - [hold b + mouse]": "큐 세우기 - [b 누른 채 마우스]",
    "Adjust power - [hold x + mouse]": "파워 - [x 누른 채 마우스]",
    "Precise aiming - [hold f + mouse]": "정밀 조준 - [f 누른 채 마우스]",
    "Raise head - [hold t + mouse]": "고개 들기 - [t 누른 채 마우스]",
    "Shot controls": "샷", "Stroke - [hold s] (move mouse down then up)": "스트로크 - [s 누른 채] (마우스 아래 → 위)",
    "Take next shot - [a]": "다음 샷 - [a]", "Undo shot - [z]": "샷 취소 - [z]", "Replay shot - [r]": "다시 보기 - [r]",
    "Pause shot - [space]": "일시정지 - [space]", "Rewind - [hold left-arrow] (must be paused)": "되감기 - [← 누른 채] (일시정지 중)",
    "Fast forward - [hold right-arrow] (must be paused)": "빨리감기 - [→ 누른 채] (일시정지 중)",
    "Slow down - [down-arrow]": "느리게 - [↓]", "Speed up - [up-arrow]": "빠르게 - [↑]",
    "Situational controls (not always active)": "상황별 (항상은 아님)",
    "Call shot - [hold c] (mouse, click to confirm ball, mouse, click to confirm pocket)":
        "콜샷 - [c 누른 채] (마우스 → 클릭으로 공, 마우스 → 클릭으로 포켓)",
    "Move ball - [hold g] (mouse, click confirm ball, mouse, click to confirm move":
        "공 옮기기 - [g 누른 채] (마우스 → 클릭으로 공, 마우스 → 클릭으로 자리)",
    "Cue different ball - [hold q] (mouse, click to confirm)": "다른 공 치기 - [q 누른 채] (마우스 → 클릭)",
    # 8볼 반칙 사유
    "Illegal break: no ball pocketed and fewer than 4 balls to a rail": "브레이크 반칙: 넣은 공 없고 쿠션에 닿은 공 4개 미만",
    "Cue ball scratched!": "스크래치!", "No ball contacted": "아무 공도 못 맞힘",
    "First contact wasn't made with target balls": "내 공을 먼저 맞히지 못함",
    "Object ball behind the head string after a break foul": "브레이크 반칙 뒤 헤드 스트링 안쪽 공을 맞힘",
    "Cushion not contacted after first contact": "맞힌 뒤 쿠션에 닿은 공 없음",
    "Ball driven off the table": "공이 테이블 밖으로 나감", "Shot not called, but it was required!": "콜샷을 안 함!",
    "8-ball sunk illegally (out of turn, wrong pocket or on a foul)!": "8번을 잘못 넣음 (순서/포켓/반칙)!",
    "8-ball driven off the table!": "8번이 테이블 밖으로 나감!", "Three consecutive fouls!": "연속 반칙 3번!",
}
GROUPS = {"solids": "솔리드(1~7)", "stripes": "스트라이프(9~15)", "undecided": "미정", "eight": "8번"}
PATTERNS = [  # (정규식, 바꿀 형식) — 게임 로그의 f-string 메시지
    (r"Game over! (.+) wins!", "게임 끝! {0} 승리!"),
    (r"Game over! Tie game!", "게임 끝! 무승부!"),
    (r"(.+) is up! Aiming at: (\w+)", "{0} 차례! 노릴 공: {1}"),
    (r"Ball\(s\) potted: (.+)", "들어간 공: {0}"),
    (r"Ball\(s\) off the table: (.+)", "밖으로 나간 공: {0}"),
    (r"Illegal shot! (.+)", "반칙! {0}"),
    (r"(.+)\. Re-rack, (.+) breaks\.", "{0}. 다시 랙, {1} 브레이크."),
    (r"Warning: (.+) is on two fouls\. A third loses the game\.", "경고: {0} 반칙 2번. 한 번 더 하면 패배."),
    (r"(.+) called the (\w+) in the '(\w+)' pocket", "{0}: {1}번 → '{2}' 포켓 콜"),
    (r"Now cueing the (\w+) ball", "이제 {0} 공을 침"),
    (r"Frame (\d+)", "프레임 {0}"),
    (r"My balls: (\w+)", "내 공: {0}"),
    (r"(.+) balls: (\w+)", "{0} 공: {1}"),
    (r"Hint: ball in hand", "공 프리: g 누른 채 마우스로 흰 공 옮기고 클릭 (원하면)"),
    (r"Hint: ball behind line", "공 프리 (헤드라인 뒤쪽만, 너머에 있는 공을 먼저 맞혀야 함): g 누른 채 흰 공 옮기고 클릭"),
    (r"Hint: call shot", "콜샷 필요: c 누른 채 넣을 공 클릭 → 포켓 클릭, 그다음 치기"),
    (r"My turn: shoot", "내 차례 - 마우스로 조준, s 누른 채 마우스 아래→위로 치기 (h = 도움말)"),
    (r"(.+)'s turn: please wait", "{0} 차례 - 끝날 때까지 지켜보세요"),
    (r"(.+)'s turn: shoot", "{0} 차례 - 마우스로 조준, s 누른 채 마우스 아래→위로 치기 (h = 도움말)"),
]


def tr(s):
    if not isinstance(s, str) or not s:
        return s
    if s in KO:
        return KO[s]
    if s.endswith(":") and s[:-1] in KO:  # 설정 화면 이름표 "Game Type:"
        return KO[s[:-1]] + ":"
    m = re.match(r"^(\(\d[\d:.]*\) )(.*)$", s, re.S)  # 로그 창: "(경과시간) 메시지"
    if m:
        return m.group(1) + tr(m.group(2))
    for pat, fmt in PATTERNS:
        m = re.fullmatch(pat, s, re.S)
        if m:
            return fmt.format(*(GROUPS.get(g, tr(g)) for g in m.groups()))
    return s


def install() -> None:
    from direct.gui import DirectGuiGlobals as DGG
    from direct.gui.OnscreenText import OnscreenText
    from panda3d.core import Filename, FontPool, TextNode

    import pooltool.ani.fonts as fonts

    if FONT.exists():  # 모든 pooltool 폰트를 맑은 고딕으로 (원래 폰트엔 한글 글리프 없음)
        for name in fonts.font_paths:
            fonts.font_paths[name] = FONT_BOLD if name.startswith("LABTSEC") and FONT_BOLD.exists() else FONT
        # 드롭다운 목록 등 폰트를 따로 안 주는 위젯은 Panda3D 기본 폰트(한글 없음)를 씀 → 기본 폰트도 교체
        font = FontPool.load_font(Filename.from_os_specific(str(FONT)).get_fullpath())
        if font is not None:
            TextNode.set_default_font(font)
            DGG.setDefaultFont(font)
    set_text = OnscreenText.setText

    def setText(self, text):  # noqa: N802  (메뉴 버튼 글자도 OnscreenText 를 거침)
        set_text(self, tr(text))

    OnscreenText.setText = setText
    OnscreenText.text = property(OnscreenText.getText, setText)
