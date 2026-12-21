"""재질감: 당구대 위 조명 3개가 공·나무에 비치고, 천은 무광, 빛은 가운데가 밝고 가장자리로 갈수록 어두움.
simplepbr 은 이 PC(AMD)에서 죽어서 못 씀(sim/pool3d.py) → 화면을 따로 저장·합성하지 않고 물체에 바로 그리는 작은 셰이더.
GLSL 1.20 으로 씀: 이 panda3d 개발 빌드 + AMD 드라이버는 3.30 셰이더면 한 줄짜리도 죽고 1.20 은 됨."""
from __future__ import annotations

import functools

BALL, CLOTH, WOOD, SATIN, LEATHER = range(5)
KINDS = {"cloth": CLOTH, "good_wood": WOOD, "pocket": LEATHER, "black_plastic": LEATHER, "diamonds": SATIN,
         "Material": LEATHER}  # 당구대 모델의 재질 이름. "shadow" 는 원래대로

VERT = """#version 120
uniform mat4 p3d_ModelViewProjectionMatrix, p3d_ModelMatrix, p3d_ViewMatrixInverse;
attribute vec4 p3d_Vertex;
attribute vec3 p3d_Normal;
attribute vec2 p3d_MultiTexCoord0;
varying vec3 pos, normal, eye;
varying vec2 uv;
void main() {
    pos = (p3d_ModelMatrix * p3d_Vertex).xyz;
    normal = mat3(p3d_ModelMatrix) * p3d_Normal;
    eye = p3d_ViewMatrixInverse[3].xyz;
    uv = p3d_MultiTexCoord0;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

FRAG = """#version 120
uniform sampler2D p3d_Texture0;
uniform struct p3d_MaterialParameters { vec4 baseColor; } p3d_Material;
uniform vec4 p3d_ColorScale;
uniform vec4 look;   // 재질, 텍스처가 sRGB 그대로면 1, 테이블 너비, 길이
varying vec3 pos, normal, eye;
varying vec2 uv;

const float LAMP_Z = 0.95;                  // 천에서 조명까지 (m)
const vec2 LAMP = vec2(0.14, 0.24);         // 조명 반쪽 크기 (m)
const vec3 LIGHT = vec3(1.0, 0.93, 0.82);
const vec3 FELT = vec3(0.018, 0.085, 0.12);  // 공 아래쪽에 비치는 천 색

vec2 lamp(int i) { return vec2(0.5 * look.z, look.w * (0.5 + 0.33 * float(i - 1))); }

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// r 방향으로 비치는 것: 위 = 조명과 어두운 방, 아래 = 천. blur = 흐린 정도 (m)
vec3 mirror(vec3 r, float blur) {
    if (r.z <= 0.0) {
        vec2 q = pos.xy - r.xy * pos.z / min(r.z, -0.02);
        vec2 d = max(-q, q - look.zw);
        return FELT * (1.0 - smoothstep(0.0, 0.1, max(d.x, d.y)));
    }
    vec3 c = mix(vec3(0.05, 0.04, 0.035), vec3(0.015), r.z);
    vec2 q = pos.xy + r.xy * (LAMP_Z - pos.z) / max(r.z, 0.02);
    for (int i = 0; i < 3; ++i) {
        vec2 d = abs(q - lamp(i)) - LAMP;
        c += LIGHT * 11.0 * (1.0 - smoothstep(-blur, blur, d.x)) * (1.0 - smoothstep(-blur, blur, d.y));
    }
    return c;
}

void main() {
    int kind = int(look.x + 0.5);
    vec4 tex = texture2D(p3d_Texture0, uv);
    if (look.y > 0.5) tex.rgb = pow(tex.rgb, vec3(2.2));
    vec4 base = tex * p3d_Material.baseColor * p3d_ColorScale;
    vec3 n = normalize(normal), v = normalize(eye - pos);
    float nv = max(dot(n, v), 0.0);

    vec3 light = mix(vec3(0.06, 0.055, 0.05), vec3(0.17, 0.17, 0.18), 0.5 + 0.5 * n.z);
    for (int i = 0; i < 3; ++i) {
        vec3 l = vec3(lamp(i), LAMP_Z) - pos;
        float d2 = dot(l, l);
        l /= sqrt(d2);
        light += LIGHT * 0.52 * max((dot(n, l) + 0.15) / 1.15, 0.0) * max(l.z, 0.0) / (d2 + 0.1);
    }

    float gloss = 0.0, blur = 0.01;
    if (kind == 0) {            // 공: 광택 수지. 아래쪽은 천에 가려 어둡고 천 색이 비침
        gloss = 1.0;
        light = light * mix(0.45, 1.0, smoothstep(-1.0, 0.3, n.z)) + FELT * 1.2 * max(-n.z, 0.0);
    } else if (kind == 1) {     // 천: 무광 + 잔털. 멀면 잔털 무늬가 깜빡이지 않게 없앰
        float near = 1.0 - smoothstep(0.0004, 0.0015, length(fwidth(pos)));
        base.rgb *= 0.6;
        base.rgb *= 1.0 + 0.22 * near * (hash(floor(pos.xy * 1400.0)) - 0.5);
    } else if (kind == 2) {     // 니스 칠한 나무
        base.rgb = pow(base.rgb, vec3(1.35)) * vec3(1.0, 0.72, 0.5);
        gloss = 0.25;
        blur = 0.25;
    } else if (kind == 4) {     // 포켓·모서리: 무광 가죽. 구멍 안쪽은 깊을수록 어두움
        base.rgb = pow(base.rgb, vec3(1.3)) * vec3(1.9, 1.75, 1.6);
        base.rgb = max(base.rgb, vec3(0.017, 0.016, 0.015) * p3d_ColorScale.rgb);  // 모서리 덮개는 무늬 없이 새까만 재질이라
        light *= mix(0.06, 1.0, smoothstep(-0.075, 0.015, pos.z));
    } else {                    // 큐, 흰 점
        gloss = 0.35;
        blur = 0.25;
    }
    float fresnel = 0.04 + 0.96 * pow(1.0 - nv, 5.0) * (kind == 0 ? 0.6 : 0.3);
    vec3 c = base.rgb * light;
    if (gloss > 0.0) c += gloss * fresnel * mirror(reflect(-v, n), blur);
    c *= 1.05;
    c = c * (1.0 + c / 6.0) / (1.0 + 0.55 * c);  // 밝은 곳이 하얗게 뭉개지지 않게
    gl_FragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), base.a);
}
"""


@functools.cache
def _shader():
    """이 그래픽 드라이버에서 컴파일되면 셰이더, 아니면 None (→ 예전 화면 그대로)."""
    from panda3d.core import CardMaker, LVecBase4f, Shader
    from pooltool.ani.globals import Global

    shader = Shader.make(Shader.SL_GLSL, VERT, FRAG)
    if shader is None:
        return None
    card = Global.base.render2d.attachNewNode(CardMaker("look_test").generate())  # 실제로 그려야 컴파일됨
    card.setShader(shader)
    card.setShaderInput("look", LVecBase4f(0))
    Global.base.graphicsEngine.renderFrame()
    card.removeNode()
    return None if shader.getErrorFlag() else shader


def dress(node, kind: int, table) -> None:
    """node 하나에 재질을 입힘. 셰이더를 못 쓰면 그대로 둠."""
    from panda3d.core import LVecBase4f, SamplerState, Texture

    if _shader() is None:
        return
    tex = node.findTexture("*")
    if tex and kind != BALL:  # 비스듬히 봐도 나뭇결·천이 뭉개지지 않게
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setAnisotropicDegree(8)
    raw = tex is not None and tex.getFormat() not in (Texture.F_srgb, Texture.F_srgb_alpha)
    node.setShader(_shader())
    node.setShaderInput("look", LVecBase4f(kind, raw, table.w, table.l))


def _dress_model(root, table, kind=None) -> None:
    """root 아래 모델 전부. kind 를 안 주면 재질 이름으로."""
    from panda3d.core import MaterialAttrib

    for node in root.findAllMatches("**/+GeomNode"):
        mat = node.node().getGeomState(0).getAttrib(MaterialAttrib)
        k = kind if kind is not None else KINDS.get(mat.getMaterial().getName()) if mat else None
        if k is not None:
            dress(node, k, table)


def install() -> None:
    from panda3d.core import AntialiasAttrib, loadPrcFileData
    from pooltool.ani.animate import Game
    from pooltool.ani.globals import Global
    from pooltool.config import settings
    from pooltool.objects.ball.render import BallRender
    from pooltool.objects.cue.render import CueRender
    from pooltool.objects.table.render import TableRender
    from pooltool.system.datatypes import multisystem

    # 계단 현상 제거. gl-version 을 비움: 특정 버전을 요구하면 PC(드라이버)마다 옛 문법이 되고 안 되고가 갈림
    loadPrcFileData("pool3d-look", "framebuffer-multisample 1\nmultisamples 4\ngl-version")
    settings.graphics.physical_based_rendering = False  # 켜면 simplepbr 전용 모델을 읽어 색이 달라짐
    init, sphere, table, cue = Game.__init__, BallRender.init_sphere, TableRender.init_table, CueRender.init_model

    def new_init(self, *a, **k):
        init(self, *a, **k)
        Global.render.setAntialias(AntialiasAttrib.MMultisample)

    def new_sphere(self):
        sphere(self)
        _dress_model(self.nodes["sphere"], multisystem.active.table, BALL)

    def new_table(self):
        table(self)
        _dress_model(self.nodes["table"], self._table)

    def new_cue(self, *a, **k):
        cue(self, *a, **k)
        _dress_model(self.nodes["cue_stick_model"], multisystem.active.table, SATIN)

    Game.__init__, BallRender.init_sphere, TableRender.init_table = new_init, new_sphere, new_table
    CueRender.init_model = new_cue
