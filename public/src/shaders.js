import { FLAT_GLSL } from './flatProj.js';
export const STAR_VS = `#version 300 es
precision highp float;

out vec2 vNdc;

void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vNdc = p;
  gl_Position = vec4(p, 0.9999, 1.0);
}
`;

export const STAR_FS = `#version 300 es
precision highp float;

in vec2 vNdc;

uniform mat4 uInvMVP;
uniform float uProjMix;
uniform float uIsLight;

out vec4 fragColor;

vec3 hash33(vec3 p) {
  p = vec3(
    dot(p, vec3(127.1, 311.7, 74.7)),
    dot(p, vec3(269.5, 183.3, 246.1)),
    dot(p, vec3(113.5, 271.9, 124.6))
  );
  return fract(sin(p) * 43758.5453123);
}

vec3 starLayer(vec3 dir, float scale, float thresh) {
  vec3 p = dir * scale;
  vec3 cell = floor(p);
  vec3 f = fract(p) - 0.5;
  vec3 h = hash33(cell);
  if (h.x < thresh) return vec3(0.0);
  vec3 jitter = (h - 0.5) * 0.62;
  float d2 = dot(f - jitter, f - jitter);
  float core = exp(-d2 * 64.0);
  float halo = exp(-d2 * 14.0) * 0.22;
  float lum = (core + halo) * smoothstep(thresh, 1.0, h.x) * (0.45 + 0.55 * h.y);
  vec3 tint = mix(vec3(0.76, 0.87, 1.0), vec3(1.0, 0.91, 0.76), h.z);
  tint = mix(tint, vec3(1.0), 0.38);
  return tint * lum;
}

void main() {
  float vis = (1.0 - smoothstep(0.0, 0.35, uProjMix)) * (1.0 - uIsLight);
  if (vis < 0.01) {
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  vec4 np = uInvMVP * vec4(vNdc, -1.0, 1.0);
  vec4 fp = uInvMVP * vec4(vNdc, 1.0, 1.0);
  vec3 rd = normalize(fp.xyz / fp.w - np.xyz / np.w);

  vec3 stars = vec3(0.0);
  stars += starLayer(rd, 145.0, 0.960) * 1.10;
  stars += starLayer(rd + vec3(0.37, 0.19, 0.61), 270.0, 0.955) * 0.72;
  stars += starLayer(rd + vec3(0.73, 0.41, 0.17), 450.0, 0.950) * 0.44;

  float galacticPlane = pow(max(0.0, 1.0 - abs(rd.y * 0.82 + rd.x * 0.42 - rd.z * 0.24)), 4.0);
  float bandVar = 0.65 + 0.35 * sin(rd.x * 7.0 + rd.z * 5.0);
  vec3 dust = mix(vec3(0.014, 0.022, 0.040), vec3(0.028, 0.024, 0.042), bandVar) * galacticPlane;

  fragColor = vec4((stars + dust) * vis, 1.0);
}
`;

export const TERRAIN_VS = `#version 300 es
precision highp float;

in vec2 aUV;

uniform mat4 uMVP;
uniform sampler2D uElevTex;
uniform sampler2D uMetaTex;
uniform vec4 uUvRect;
uniform float uProjMix;
uniform float uRelief;
uniform float uMode;
uniform float uShowForest;
uniform float uDetailLod;
uniform float uCloseBoost;
uniform float uIsPatch;

out vec2 vUV;
out vec3 vSphereDir;
out vec3 vWorldPos;
out float vElevM;

const float PI = 3.14159265359;
${FLAT_GLSL}

// pürüzsüz sırt: abs() yerine yuvarlatılmış |t|; gradyanda kırılma çizgisi yok
float sRdg(float n) { float t = n * 2.0 - 1.0; return 1.0 - (sqrt(t * t + 0.05) - 0.2236) / 0.8011; }

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

float unpackElev(vec2 rg) {
  float hi = floor(rg.r * 255.0 + 0.5);
  float lo = floor(rg.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) - 32768.0;
}

float sampleElev(vec2 uv) {
  vec2 sz = vec2(textureSize(uElevTex, 0));
  vec2 p = vec2(fract(uv.x) * sz.x - 0.5, clamp(uv.y, 0.0, 1.0) * sz.y - 0.5);
  vec2 f = fract(p);
  int x0 = int(floor(p.x));
  int y0 = clamp(int(floor(p.y)), 0, int(sz.y) - 1);
  int x1 = (x0 + 1) % int(sz.x);
  if (x0 < 0) x0 += int(sz.x);
  int y1 = clamp(y0 + 1, 0, int(sz.y) - 1);
  float z00 = unpackElev(texelFetch(uElevTex, ivec2(x0, y0), 0).rg);
  float z10 = unpackElev(texelFetch(uElevTex, ivec2(x1, y0), 0).rg);
  float z01 = unpackElev(texelFetch(uElevTex, ivec2(x0, y1), 0).rg);
  float z11 = unpackElev(texelFetch(uElevTex, ivec2(x1, y1), 0).rg);
  return mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
}

float dispMeters(vec2 uv, vec3 spDir, vec2 aUV, float elevM, float metaG) {
  float canopyM = (elevM > 4.0) ? (metaG * uShowForest * 55.0) : 0.0;
  float microVertM = 0.0;
  if (uIsPatch > 0.5 && elevM > 10.0) {
    float edgeD = min(min(aUV.x, 1.0 - aUV.x), min(aUV.y, 1.0 - aUV.y));
    float edgeFade = smoothstep(0.0, 0.16, edgeD);
    float coastSafe = smoothstep(10.0, 75.0, elevM);
    float r1 = sRdg(vnoise3(spDir * 115.0));
    float r2 = sRdg(vnoise3(spDir * 290.0 + vec3(3.1, 7.4, 1.9)));
    float r3 = sRdg(vnoise3(spDir * 720.0 + vec3(9.2, 2.7, 5.8)));
    float r4 = uCloseBoost > 0.05 ? (sRdg(vnoise3(spDir * 1750.0 + vec3(5.3, 11.2, 4.1)))) : r3;
    float ridgeH = r1 * 0.58 + r2 * 0.30 + r3 * 0.09 + r4 * 0.03;
    float elevGain = 0.24 + 0.76 * clamp((elevM - 10.0) / 1500.0, 0.0, 1.0);
    float mtn = smoothstep(600.0, 3000.0, elevM);
    float zoomAmp = 480.0 * uDetailLod + 340.0 * uCloseBoost + 1500.0 * mtn * smoothstep(0.1, 0.9, uCloseBoost + 0.5 * uDetailLod); // dağlarda yakın yamada doruk yükselir
    microVertM = (ridgeH - 0.34) * elevGain * zoomAmp * coastSafe * edgeFade;
  }

  float dispM = elevM >= 0.0
    ? (elevM + canopyM + microVertM)
    : max(elevM * (uMode > 0.5 && uMode < 1.5 ? 0.52 : 0.35), -4200.0);
  float vEx = elevM >= 0.0 ? 1.0 + 0.32 * smoothstep(0.30, 0.78, uDetailLod + uCloseBoost * 0.5) : 1.0; // yakında hafif dikey abartı
  return dispM * vEx;
}

void main() {
  vec2 uv = uUvRect.xy + aUV * uUvRect.zw;
  vUV = uv;
  float elevM = sampleElev(uv);
  vElevM = elevM;

  float lon = (uv.x - 0.5) * 2.0 * PI;
  float lat = (0.5 - uv.y) * PI;
  float cl = cos(lat);
  vec3 spDir = vec3(cl * sin(lon), sin(lat), cl * cos(lon));
  vSphereDir = spDir;

  float metaG = texture(uMetaTex, vec2(fract(uv.x), clamp(uv.y, 0.001, 0.999))).g;
  float dispMv = dispMeters(uv, spDir, aUV, elevM, metaG);
  float dispUnit = (dispMv / 1000.0) * uRelief / 6371.0;

  vec3 posSphere = spDir * (1.0 + dispUnit);
  vec3 posFlat = vec3(lon, flatYOf(lat), dispUnit * 3.14159265);
  vec3 pos = mix(posSphere, posFlat, uProjMix);
  vWorldPos = pos;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;


export const TREE_VS = `#version 300 es
precision highp float;

in vec4 aInst;      // uv.x, uv.y, boyut (dünya birimi), rastgele
uniform mat4 uMVP;
uniform sampler2D uElevTex;
uniform sampler2D uMetaTex;
uniform vec4 uUvRect;
uniform float uRelief;
uniform float uMode;
uniform float uShowForest;
uniform float uDetailLod;
uniform float uCloseBoost;
uniform float uIsPatch;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamPos;
uniform float uTreeK;
uniform float uTreeScale;

out float vDist;
out vec2 vQ;
out float vRnd;
out vec3 vSpDir;

const float PI = 3.14159265359;

// pürüzsüz sırt: abs() yerine yuvarlatılmış |t|; gradyanda kırılma çizgisi yok
float sRdg(float n) { float t = n * 2.0 - 1.0; return 1.0 - (sqrt(t * t + 0.05) - 0.2236) / 0.8011; }

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

float unpackElev(vec2 rg) {
  float hi = floor(rg.r * 255.0 + 0.5);
  float lo = floor(rg.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) - 32768.0;
}

float sampleElev(vec2 uv) {
  vec2 sz = vec2(textureSize(uElevTex, 0));
  vec2 p = vec2(fract(uv.x) * sz.x - 0.5, clamp(uv.y, 0.0, 1.0) * sz.y - 0.5);
  vec2 f = fract(p);
  int x0 = int(floor(p.x));
  int y0 = clamp(int(floor(p.y)), 0, int(sz.y) - 1);
  int x1 = (x0 + 1) % int(sz.x);
  if (x0 < 0) x0 += int(sz.x);
  int y1 = clamp(y0 + 1, 0, int(sz.y) - 1);
  float z00 = unpackElev(texelFetch(uElevTex, ivec2(x0, y0), 0).rg);
  float z10 = unpackElev(texelFetch(uElevTex, ivec2(x1, y0), 0).rg);
  float z01 = unpackElev(texelFetch(uElevTex, ivec2(x0, y1), 0).rg);
  float z11 = unpackElev(texelFetch(uElevTex, ivec2(x1, y1), 0).rg);
  return mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
}

float dispMeters(vec2 uv, vec3 spDir, vec2 aUV, float elevM, float metaG) {
  float canopyM = (elevM > 4.0) ? (metaG * uShowForest * 55.0) : 0.0;
  float microVertM = 0.0;
  if (uIsPatch > 0.5 && elevM > 10.0) {
    float edgeD = min(min(aUV.x, 1.0 - aUV.x), min(aUV.y, 1.0 - aUV.y));
    float edgeFade = smoothstep(0.0, 0.16, edgeD);
    float coastSafe = smoothstep(10.0, 75.0, elevM);
    float r1 = sRdg(vnoise3(spDir * 115.0));
    float r2 = sRdg(vnoise3(spDir * 290.0 + vec3(3.1, 7.4, 1.9)));
    float r3 = sRdg(vnoise3(spDir * 720.0 + vec3(9.2, 2.7, 5.8)));
    float r4 = uCloseBoost > 0.05 ? (sRdg(vnoise3(spDir * 1750.0 + vec3(5.3, 11.2, 4.1)))) : r3;
    float ridgeH = r1 * 0.58 + r2 * 0.30 + r3 * 0.09 + r4 * 0.03;
    float elevGain = 0.24 + 0.76 * clamp((elevM - 10.0) / 1500.0, 0.0, 1.0);
    float mtn = smoothstep(600.0, 3000.0, elevM);
    float zoomAmp = 480.0 * uDetailLod + 340.0 * uCloseBoost + 1500.0 * mtn * smoothstep(0.1, 0.9, uCloseBoost + 0.5 * uDetailLod); // dağlarda yakın yamada doruk yükselir
    microVertM = (ridgeH - 0.34) * elevGain * zoomAmp * coastSafe * edgeFade;
  }

  float dispM = elevM >= 0.0
    ? (elevM + canopyM + microVertM)
    : max(elevM * (uMode > 0.5 && uMode < 1.5 ? 0.52 : 0.35), -4200.0);
  float vEx = elevM >= 0.0 ? 1.0 + 0.32 * smoothstep(0.30, 0.78, uDetailLod + uCloseBoost * 0.5) : 1.0; // yakında hafif dikey abartı
  return dispM * vEx;
}


void main() {
  int vid = gl_VertexID;
  vec2 q = vec2(float(vid & 1), float((vid >> 1) & 1)) * 2.0 - 1.0;
  vec2 uv = aInst.xy;
  vec2 aUV = (uv - uUvRect.xy) / uUvRect.zw;
  float elevM = sampleElev(uv);
  float metaG = texture(uMetaTex, vec2(fract(uv.x), clamp(uv.y, 0.001, 0.999))).g;
  float lon = (uv.x - 0.5) * 2.0 * PI;
  float lat = (0.5 - uv.y) * PI;
  float cl = cos(lat);
  vec3 spDir = vec3(cl * sin(lon), sin(lat), cl * cos(lon));
  float dispUnit = (dispMeters(uv, spDir, aUV, elevM, metaG) / 1000.0) * uRelief / 6371.0;
  float sz = aInst.z * (0.75 + 0.5 * aInst.w) * uTreeK * uTreeScale;
  vec3 base = spDir * (1.0 + dispUnit) + spDir * sz * 0.30;
  vec3 pos = base + (uCamRight * q.x + uCamUp * q.y) * sz;
  vQ = q;
  vDist = length(pos - uCamPos);
  vRnd = aInst.w;
  vSpDir = spDir;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;

export const TREE_FS = `#version 300 es
precision highp float;

in vec2 vQ;
in float vRnd;
in vec3 vSpDir;
in float vDist;
uniform vec3 uSunDir;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
out vec4 fragColor;

float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

uniform float uShadowPass;

vec3 acesTone(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec2 L2 = normalize(mix(vec2(-0.45, 0.85), vec2(dot(uSunDir, uCamRight), dot(uSunDir, uCamUp)) + vec2(0.001), 0.5));
  if (uShadowPass > 0.5) {
    // yumuşak zemin gölgesi: ışığın ters yönüne kaymış, ayakta yassı elips
    vec2 d = (vQ - vec2(-L2.x * 0.30, -0.42 - L2.y * 0.18)) / vec2(0.76, 0.33);
    float a = (1.0 - smoothstep(0.32, 1.0, length(d))) * 0.56;
    if (a < 0.02) discard;
    fragColor = vec4(0.02, 0.05, 0.12, a);
    return;
  }
  // Tür çeşitliliği: ince koyu Akdeniz selvisi/ladin + geniş güneşli zeytin/meşe kümeleri
  float isCypress = step(0.56, fract(vRnd * 9.31 + abs(vSpDir.y) * 0.35));
  vec2 q = vQ * 1.12;
  if (isCypress > 0.5) {
    q.x *= mix(0.95, 1.68, clamp((q.y + 0.70) * 0.72, 0.0, 1.0));
  }
  float r = length(q);
  float ang = atan(q.y, q.x);
  float edge = (isCypress > 0.5 ? 0.74 : 0.81) + 0.07 * sin(ang * 5.0 + vRnd * 40.0) + 0.04 * sin(ang * 11.0 + vRnd * 17.0);
  if (r > edge) discard;
  float best = -1.0; vec3 nB = vec3(0.0, 0.0, 1.0);
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    float a0 = vRnd * 6.283 + fi * 2.094;
    vec2 c = vec2(cos(a0), sin(a0)) * (0.30 + 0.12 * h21(vec2(vRnd, fi)));
    float R = 0.55 + 0.12 * h21(vec2(fi, vRnd * 7.0));
    vec2 dq = (q - c) / R;
    float h = sqrt(max(0.0, 1.0 - dot(dq, dq)));
    if (h > best) { best = h; nB = normalize(vec3(dq, h + 0.15)); }
  }
  vec3 nG = normalize(vec3(q / edge, sqrt(max(0.0, 1.0 - r * r / (edge * edge)))));
  vec3 n = normalize(mix(nG, nB, 0.55));
  float lamb = clamp(dot(n, normalize(vec3(L2 * 0.75, 0.62))), 0.0, 1.0);
  vec2 g = q * 4.2 + vRnd * 9.0;
  float blob = h21(floor(g)) * 0.5 + h21(floor(g * 2.0 + 3.0)) * 0.5;
  float tone = 0.88 + 0.24 * fract(vRnd * 13.7);
  vec3 darkC = mix(vec3(0.02, 0.09, 0.08), vec3(0.015, 0.065, 0.065), isCypress);
  vec3 midC  = mix(vec3(0.07, 0.24, 0.12), vec3(0.045, 0.18, 0.11), isCypress);
  vec3 litC  = mix(
    mix(vec3(0.26, 0.42, 0.12), vec3(0.38, 0.48, 0.15), fract(vRnd * 5.3)),
    vec3(0.16, 0.30, 0.12),
    isCypress
  );
  vec3 col = mix(darkC, midC, smoothstep(0.14, 0.52, lamb));
  col = mix(col, litC, smoothstep(0.48, 0.88, lamb) * (0.72 + 0.28 * blob));
  col *= (0.86 + 0.24 * blob) * tone;
  col *= 1.0 - 0.46 * smoothstep(0.18, 0.88, -dot(q / edge, L2)); // alt kenar gölgesi
  float sunDot = dot(vSpDir, uSunDir);
  float dayMaskT = smoothstep(-0.18, 0.24, sunDot);
  float twiT = exp(-pow((sunDot - 0.01) / 0.15, 2.0));
  float sunRimT = pow(max(dot(n, normalize(vec3(L2, 0.42))), 0.0), 4.0) * 0.24 * dayMaskT;
  vec3 nightPine = col * vec3(0.12, 0.16, 0.28);
  col = mix(nightPine, col * (0.62 + 0.58 * max(sunDot, 0.0)) + vec3(0.42, 0.48, 0.18) * sunRimT, dayMaskT);
  col += vec3(0.40, 0.20, 0.09) * twiT * 0.18;
  float fogD = clamp(1.0 - exp(-max(vDist - 0.02, 0.0) * 3.0), 0.0, 0.18);
  col = mix(col, mix(vec3(0.08, 0.12, 0.22), vec3(0.54, 0.66, 0.76), dayMaskT), fogD);
  fragColor = vec4(acesTone(col * 1.04), 1.0);
}
`;

export const TERRAIN_FS = `#version 300 es
precision highp float;

in vec2 vUV;
in vec3 vSphereDir;
in vec3 vWorldPos;
in float vElevM;

uniform sampler2D uElevTex;
uniform sampler2D uMetaTex;
uniform sampler2D uRiverTex;
uniform float uProjMix;
uniform float uRelief;
uniform float uMode;
uniform float uShowForest;
uniform float uShowRivers;
uniform float uDbg;
uniform float uShowClouds;
uniform float uShowEvents;
uniform float uShowGrid;
uniform float uShowContours;
uniform float uShowCountries;
uniform float uSimBiome;
uniform float uDetailLod;
uniform float uCloseBoost;
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uCamPos;
uniform vec3 uCountryCols[10];
uniform vec4 uEventPosRad[8];
uniform vec4 uEventData[8];

uniform sampler2D uDetailTex;
uniform sampler2D uTopoAuxTex;
uniform sampler2D uAtmoTex;
uniform sampler2D uWindTex;
uniform sampler2D uDiagTex;
uniform float uUseSimAtmo;

vec2 detailOff(float k) {
  return vec2(fract(k * 0.381966), fract(k * 0.618034));
}

// Sürekli log2 kademe: piksel ayak izine göre 3 oktav çapraz geçişli; fade uzakta 0.
// R: faset kaya, G: fırça, B: ağaç tacı, A: kostik ağı
vec4 detailCascade(vec2 uv, out float fade) {
  vec2 g = uv * vec2(2.0, 1.0);
  float fp = max(length(fwidth(g)), 1e-7);
  float x = clamp(-log2(fp) - 8.0, 0.0, 13.0);
  float c0 = floor(x);
  float w = x - c0;
  vec4 a = texture(uDetailTex, g * exp2(c0 - 1.0) + detailOff(c0 - 1.0));
  vec4 b = texture(uDetailTex, g * exp2(c0) + detailOff(c0));
  vec4 c = texture(uDetailTex, g * exp2(c0 + 1.0) + detailOff(c0 + 1.0));
  fade = smoothstep(0.4, 3.0, x);
  return (a * (1.0 - w) + b + c * w) * 0.5;
}

out vec4 fragColor;

const float PI = 3.14159265359;

// pürüzsüz sırt: abs() yerine yuvarlatılmış |t|; gradyanda kırılma çizgisi yok
float sRdg(float n) { float t = n * 2.0 - 1.0; return 1.0 - (sqrt(t * t + 0.05) - 0.2236) / 0.8011; }

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

// Gradyan için hafif sürüm: yalnız büyük ölçekli oktavlar (sırt/vadi yapısı baskın, ince buruşukluk yok)
vec2 fbmLandLite(vec3 p, float lod) {
  float n1 = vnoise3(p * 85.0);
  float val = n1 * 0.45;
  float rdg = (sRdg(n1)) * 0.45;
  float wsum = 0.45;
  float w2 = 0.26 * smoothstep(0.05, 0.25, lod);
  float n2 = vnoise3(p * 210.0 + vec3(4.2, 1.7, 8.9));
  val += n2 * w2; rdg += (sRdg(n2)) * w2; wsum += w2;
  float w3 = 0.15 * smoothstep(0.20, 0.48, lod);
  float n3 = vnoise3(p * 520.0 + vec3(11.3, 6.1, 2.4));
  val += n3 * w3; rdg += (sRdg(n3)) * w3; wsum += w3;
  return vec2(val / wsum, rdg / wsum);
}

vec2 fbmLand(vec3 p, float lod, float closeBoost) {
  float n1 = vnoise3(p * 85.0);
  float val = n1 * 0.45;
  float rdg = (sRdg(n1)) * 0.45;
  float wsum = 0.45;
  if (lod > 0.05) {
    float w2 = 0.26 * smoothstep(0.05, 0.25, lod);
    float n2 = vnoise3(p * 210.0 + vec3(4.2, 1.7, 8.9));
    val += n2 * w2;
    rdg += (sRdg(n2)) * w2;
    wsum += w2;
  }
  if (lod > 0.20) {
    float w3 = 0.15 * smoothstep(0.20, 0.48, lod);
    float n3 = vnoise3(p * 520.0 + vec3(11.3, 6.1, 2.4));
    val += n3 * w3;
    rdg += (sRdg(n3)) * w3;
    wsum += w3;
  }
  if (lod > 0.42) {
    float w4 = 0.09 * smoothstep(0.42, 0.72, lod);
    float n4 = vnoise3(p * 1300.0 + vec3(23.1, 14.7, 5.2));
    val += n4 * w4;
    rdg += (1.0 - abs(n4 * 2.0 - 1.0)) * w4;
    wsum += w4;
  }
  if (lod > 0.66) {
    float w5 = 0.06 * smoothstep(0.66, 0.94, lod);
    float n5 = vnoise3(p * 3200.0 + vec3(3.9, 27.4, 19.8));
    val += n5 * w5;
    rdg += (1.0 - abs(n5 * 2.0 - 1.0)) * w5;
    wsum += w5;
  }
  if (closeBoost > 0.05) {
    float w6 = 0.04 * smoothstep(0.05, 0.65, closeBoost);
    float n6 = vnoise3(p * 7600.0 + vec3(17.2, 8.5, 41.3));
    val += n6 * w6;
    rdg += (1.0 - abs(n6 * 2.0 - 1.0)) * w6;
    wsum += w6;
  }
  return vec2(val / wsum, rdg / wsum);
}

float coastMicro(vec3 spN, float lod, float closeBoost) {
  float c = vnoise3(spN * 140.0) - 0.5;
  if (lod > 0.22) c += (vnoise3(spN * 380.0) - 0.5) * 0.48 * smoothstep(0.22, 0.60, lod);
  if (lod > 0.50) c += (vnoise3(spN * 1050.0) - 0.5) * 0.28 * smoothstep(0.50, 0.90, lod);
  if (closeBoost > 0.08) c += (vnoise3(spN * 2800.0) - 0.5) * 0.16 * smoothstep(0.08, 0.70, closeBoost);
  return c * (12.0 * (0.25 + 0.75 * lod + 0.30 * closeBoost));
}

float evShadow(vec3 spN) {
  if (uUseSimAtmo > 0.5) return 0.0;
  float sh = 0.0;
  for (int i = 0; i < 6; i++) {
    float evInt = uEventData[i].y;
    if (evInt < 0.02 || uEventData[i].x > 4.5) continue;
    vec3 c = uEventPosRad[i].xyz - uSunDir * 0.03;
    float rad = max(0.01, uEventPosRad[i].w);
    float ds = length(spN - c);
    sh = max(sh, (1.0 - smoothstep(rad * 0.40, rad * 0.85, ds)) * evInt);
  }
  return sh;
}

float sampleCloudShadow(vec3 spN) {
  if (uShowClouds < 0.5 || uMode >= 0.5 || uProjMix >= 0.45) return 1.0;
  float zoomFade = mix(0.25, 1.0, 1.0 - smoothstep(0.18, 0.68, uDetailLod));
  if (uUseSimAtmo > 0.5) {
    vec3 sh = normalize(spN + uSunDir * 0.016);
    vec2 cuv = vec2(fract(atan(sh.x, sh.z) / 6.2831853 + 0.5), clamp(0.5 - asin(clamp(sh.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998));
    float c = smoothstep(0.16, 0.74, texture(uAtmoTex, cuv).r);
    return 1.0 - c * 0.42 * zoomFade * (1.0 - smoothstep(0.0, 0.45, uProjMix));
  }
  vec3 sh = normalize(spN + uSunDir * 0.014);
  float ca = cos(uTime * 0.015), sa = sin(uTime * 0.015);
  vec3 q = vec3(sh.x * ca + sh.z * sa, sh.y, -sh.x * sa + sh.z * ca);
  vec3 swirl = vec3(
    vnoise3(q * 3.1 + vec3(1.7, 4.2, 0.8)) - 0.5,
    vnoise3(q * 3.1 + vec3(8.3, 2.1, 5.4)) - 0.5,
    vnoise3(q * 3.1 + vec3(3.9, 6.5, 9.1)) - 0.5
  );
  vec3 p = normalize(q + swirl * 0.28);
  float n1 = vnoise3(p * 4.2 + vec3(sin(q.y * 5.0) * 0.35, 0.0, 0.0));
  float n2 = vnoise3(p * 9.5 + swirl * 1.4);
  float belt = 0.85 + 0.15 * cos(q.y * 7.5);
  float c = smoothstep(0.50, 0.75, (n1 * 0.62 + n2 * 0.38) * belt);
  return 1.0 - c * 0.26 * zoomFade * (1.0 - smoothstep(0.0, 0.45, uProjMix));
}

float unpackElev(vec2 rg) {
  float hi = floor(rg.r * 255.0 + 0.5);
  float lo = floor(rg.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) - 32768.0;
}

float sampleElev(vec2 uv) {
  vec2 sz = vec2(textureSize(uElevTex, 0));
  vec2 p = vec2(fract(uv.x) * sz.x - 0.5, clamp(uv.y, 0.0, 1.0) * sz.y - 0.5);
  vec2 f = fract(p);
  int x0 = int(floor(p.x));
  int y0 = clamp(int(floor(p.y)), 0, int(sz.y) - 1);
  int x1 = (x0 + 1) % int(sz.x);
  if (x0 < 0) x0 += int(sz.x);
  int y1 = clamp(y0 + 1, 0, int(sz.y) - 1);
  float z00 = unpackElev(texelFetch(uElevTex, ivec2(x0, y0), 0).rg);
  float z10 = unpackElev(texelFetch(uElevTex, ivec2(x1, y0), 0).rg);
  float z01 = unpackElev(texelFetch(uElevTex, ivec2(x0, y1), 0).rg);
  float z11 = unpackElev(texelFetch(uElevTex, ivec2(x1, y1), 0).rg);
  return mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
}

int sampleRegion(vec2 uv) {
  vec2 sz = vec2(textureSize(uMetaTex, 0));
  int ix = clamp(int(floor(fract(uv.x) * sz.x)), 0, int(sz.x) - 1);
  int iy = clamp(int(floor(clamp(uv.y, 0.0, 1.0) * sz.y)), 0, int(sz.y) - 1);
  return int(floor(texelFetch(uMetaTex, ivec2(ix, iy), 0).r * 255.0 + 0.5));
}

float calcShadow(vec2 uv, float zHere, vec3 spN, vec3 east, vec3 north, float cosLat) {
  if (zHere < -120.0) return 1.0;
  float sunE = dot(uSunDir, east);
  float sunN = dot(uSunDir, north);
  float sunUp = dot(uSunDir, mix(spN, vec3(0.0, 0.0, 1.0), uProjMix));
  if (uProjMix > 0.5) {
    sunE = uSunDir.x;
    sunN = uSunDir.y;
    sunUp = uSunDir.z;
  }
  if (sunUp <= 0.02) return 0.30;
  vec2 rayDir = vec2(sunE / max(0.22, cosLat), -sunN);
  float rayLen = length(rayDir);
  if (rayLen < 1e-4) return 1.0;
  float detailMix = clamp(uDetailLod * 0.70 + uCloseBoost * 0.30, 0.0, 1.0);
  float stepUvLen = mix(0.00220, 0.00024, detailMix);
  vec2 stepUv = (rayDir / rayLen) * stepUvLen;
  float tanSun = clamp(sunUp / rayLen, 0.08, 4.0);
  float stepGroundM = stepUvLen * PI * 6371000.0;
  float reliefBoost = max(1.0, uRelief * (0.72 + 0.42 * uDetailLod + 0.36 * uCloseBoost));
  int maxSteps = int(mix(3.0, 5.0, uDetailLod) + 0.5);
  float maxOcc = 0.0;
  for (int i = 1; i <= 5; i++) {
    if (i > maxSteps) break;
    float fi = float(i);
    float zRay = zHere + (fi * stepGroundM * tanSun) / reliefBoost;
    float zSamp = sampleElev(uv + stepUv * fi);
    float occ = (zSamp - zRay) / mix(165.0 + fi * 34.0, 52.0 + fi * 12.0, uCloseBoost);
    maxOcc = max(maxOcc, occ);
  }
  return 1.0 - clamp(maxOcc, 0.0, mix(0.65, 0.80, detailMix));
}

vec3 acesTone(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  float dbgV[14];
  for (int i = 0; i < 14; i++) dbgV[i] = 0.0;
  vec2 sz = vec2(textureSize(uElevTex, 0));
  vec2 du = vec2(1.0 / sz.x, 0.0);
  vec2 dv = vec2(0.0, 1.0 / sz.y);

  float z = sampleElev(vUV);
  vec3 spN = normalize(vSphereDir);
  float zEff = abs(z) < 36.0 ? z + coastMicro(spN, uDetailLod, uCloseBoost) * smoothstep(36.0, 0.0, abs(z)) : z;
  bool isLand = zEff >= 0.0;

  if (!isLand && uMode < 0.5 && uDbg < 0.5 && z < -45.0) {
    float farK0 = 1.0 - smoothstep(0.10, 0.42, uDetailLod);
    float dT0 = clamp((-z) / 4800.0, 0.0, 1.0);
    vec3 sandBed0 = vec3(0.50, 0.76, 0.74);
    vec3 slopeBed0 = vec3(0.22, 0.42, 0.50);
    vec3 abyssBed0 = vec3(0.06, 0.16, 0.29);
    vec3 bed0 = dT0 < 0.18 ? mix(sandBed0, slopeBed0, dT0 / 0.18) : mix(slopeBed0, abyssBed0, (dT0 - 0.18) / 0.82);
    float sunCos0 = mix(dot(spN, uSunDir), 0.85, uProjMix);
    float dayMask0 = mix(smoothstep(-0.18, 0.24, sunCos0), 1.0, uProjMix);
    float twilight0 = exp(-pow((sunCos0 - 0.01) / 0.15, 2.0)) * (1.0 - uProjMix);
    float ndotl0 = max(dot(spN, uSunDir), 0.0);
    vec3 amb0 = mix(vec3(0.04, 0.07, 0.16), vec3(0.14, 0.22, 0.38), dayMask0);
    vec3 lit0 = bed0 * (amb0 + vec3(1.26, 1.08, 0.84) * ndotl0 + vec3(1.12, 0.44, 0.16) * twilight0 * 0.48);
    if (uProjMix < 0.5) {
      vec3 V0 = normalize(uCamPos - vWorldPos);
      float hazeFade0 = (1.0 - uProjMix * 2.0) * (1.0 - smoothstep(0.18, 0.74, uDetailLod));
      float limb0 = pow(clamp(1.0 - max(dot(spN, V0), 0.0), 0.0, 1.0), 2.8);
      vec3 rayCol0 = mix(vec3(0.07, 0.14, 0.24), vec3(0.32, 0.66, 0.88), dayMask0) + vec3(0.45, 0.25, 0.16) * twilight0;
      lit0 = mix(lit0, rayCol0, limb0 * hazeFade0 * mix(0.48, 0.28, farK0));
    }
    lit0 = acesTone(lit0 * 1.04);
    if (uShowGrid > 0.5) {
      float lonDeg0 = (vUV.x - 0.5) * 360.0;
      float latDeg0 = (0.5 - vUV.y) * 180.0;
      float cosLat0 = max(0.25, cos(radians(latDeg0)));
      float dLon0 = abs(fract(lonDeg0 / 15.0 + 0.5) - 0.5);
      float dLat0 = abs(fract(latDeg0 / 15.0 + 0.5) - 0.5);
      float gLine0 = max(1.0 - smoothstep(0.0, 0.016 / cosLat0, dLon0), 1.0 - smoothstep(0.0, 0.016, dLat0));
      float eqLine0 = 1.0 - smoothstep(0.0, 0.30, abs(latDeg0));
      lit0 = mix(lit0, mix(vec3(0.65, 0.76, 0.80), vec3(0.34, 0.27, 0.19), farK0), gLine0 * mix(0.20, 0.30, farK0));
      lit0 = mix(lit0, vec3(0.35, 0.78, 0.82), eqLine0 * 0.34 * (1.0 - farK0 * 0.5));
    }
    fragColor = vec4(lit0, 1.0);
    return;
  }

  vec2 zx10 = vec2(sampleElev(vUV + du), sampleElev(vUV - du));
  vec2 zy10 = vec2(sampleElev(vUV - dv), sampleElev(vUV + dv));
  float zx1 = zx10.x;
  float zx0 = zx10.y;
  float zy1 = zy10.x;
  float zy0 = zy10.y;

  float lat = (0.5 - vUV.y) * PI;
  float cosLat = max(0.18, cos(lat));
  float stepX_m = (2.0 * PI * 6371000.0 * cosLat) * (2.0 / sz.x);
  float stepY_m = (PI * 6371000.0) * (2.0 / sz.y);
  float gx = (zx1 - zx0) / stepX_m;
  float gy = (zy1 - zy0) / stepY_m;
  float slopeTan = sqrt(gx * gx + gy * gy);
  float slopeDeg = degrees(atan(slopeTan));

  vec3 upAxis = abs(spN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(upAxis, spN));
  vec3 north = cross(spN, east);

  int reg = sampleRegion(vUV);

  // Uzak (strateji haritası) ve yakın (gezinti) mod ağırlıkları: sürekli, eşiksiz
  float farK = 1.0 - smoothstep(0.10, 0.42, uDetailLod);
  float nearK = smoothstep(0.30, 0.78, uDetailLod + uCloseBoost * 0.5);
  float fwZ = fwidth(z);
  vec2 fwUV = max(fwidth(vUV), vec2(1e-6));
  float detailMix = clamp(uDetailLod * 0.72 + uCloseBoost * 0.28, 0.0, 1.0);
  float eps = mix(0.0045, 0.00014, detailMix);
  vec2 bL = vec2(0.5);
  vec2 b0 = bL;
  float mgx = 0.0;
  float mgy = 0.0;
  if (uDetailLod >= 0.14) {
    bL = fbmLandLite(spN, uDetailLod);
    b0 = bL;
    vec2 bx = fbmLandLite(normalize(spN + east * eps), uDetailLod);
    vec2 by = fbmLandLite(normalize(spN + north * eps), uDetailLod);
    float biomeGain = (reg == 6) ? 0.52 : (reg == 2 ? 1.30 : 1.0);
    float microGain = isLand
      ? (0.00050 + 0.0022 * uDetailLod + 0.0021 * uCloseBoost) * biomeGain * (0.48 + 0.30 * nearK + 0.72 * clamp(zEff / 1500.0, 0.0, 1.0) + 0.65 * smoothstep(4.5, 16.0, slopeDeg))
      : (0.00016 + 0.00024 * uDetailLod) * smoothstep(550.0, 20.0, -zEff);
    float dbx = ((bx.x - bL.x) * 0.45 + (bx.y - bL.y) * 0.55) / max(0.00012, eps);
    float dby = ((by.x - bL.x) * 0.45 + (by.y - bL.y) * 0.55) / max(0.00012, eps);
    mgx = clamp(dbx * microGain, -1.15, 1.15);
    mgy = clamp(dby * microGain, -1.15, 1.15);
  }

  float effSlopeTan = sqrt(gx * gx + gy * gy + 0.42 * (mgx * mgx + mgy * mgy));
  float effSlopeDeg = max(slopeDeg, degrees(atan(effSlopeTan)));
  float rockSlopeDeg = slopeDeg + 0.22 * (effSlopeDeg - slopeDeg); // kaya/uçurum maskesi gerçek eğimden; gürültü eğimi halka/kurt çizgisi üretiyordu
  dbgV[1] = effSlopeDeg / 45.0; dbgV[2] = slopeDeg / 45.0; dbgV[3] = length(vec2(mgx, mgy));

  vec4 aux = texture(uTopoAuxTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
  float detFade = 0.0;
  vec4 det = vec4(0.5);
  if (isLand && uDetailLod >= 0.14) det = detailCascade(vUV, detFade);
  float valleyAO = isLand
    ? mix(1.0, clamp(0.56 + 0.84 * aux.b, 0.58, 1.18), 0.46 + 0.54 * smoothstep(0.05, 0.55, uDetailLod + uCloseBoost * 0.5))
    : 1.0;

  valleyAO = mix(valleyAO, clamp(0.36 + 1.42 * aux.b, 0.38, 1.34), nearK * 0.72 * (isLand ? 1.0 : 0.0));

  float bDx = 0.0;
  float bDy = 0.0;
  if (isLand && detFade > 0.02) {
    vec2 gUV = vUV * vec2(2.0, 1.0);
    float fpDet = max(length(fwidth(gUV)), 1e-7);
    float cDet = floor(clamp(-log2(fpDet) - 8.0, 0.0, 13.0));
    vec2 dBase = gUV * exp2(cDet) + detailOff(cDet);
    vec2 detC = texture(uDetailTex, dBase).rg;
    vec2 detX = texture(uDetailTex, dBase + vec2(0.0025, 0.0)).rg;
    vec2 detY = texture(uDetailTex, dBase + vec2(0.0, 0.0025)).rg;
    float hDetC = detC.r * 0.74 + detC.g * 0.26;
    float hDetX = detX.r * 0.74 + detX.g * 0.26;
    float hDetY = detY.r * 0.74 + detY.g * 0.26;
    bDx = clamp((hDetX - hDetC) * 6.8, -0.90, 0.90);
    bDy = clamp((hDetY - hDetC) * 6.8, -0.90, 0.90);
  }
  float bumpW = detFade * (isLand ? (0.28 + 0.62 * smoothstep(1.5, 14.0, slopeDeg)) : 0.0);
  vec2 sobelAux = (aux.rg - 0.5) * 2.0 * (0.62 * farK * (isLand ? 1.0 : 0.0));
  float normBoost = max(4.8, uRelief * 0.76) * (1.0 + 1.15 * uDetailLod + 0.96 * uCloseBoost) * (1.0 + 0.45 * smoothstep(0.30, 0.78, uDetailLod));
  float dEast = gx * normBoost + mgx + sobelAux.x + bDx * bumpW;
  float dNorth = gy * normBoost + mgy - sobelAux.y - bDy * bumpW;
  vec3 Nflat = normalize(vec3(-dEast, -dNorth, 1.0));
  vec3 Nsphere = normalize(spN - east * dEast - north * dNorth);
  vec3 N = normalize(mix(Nsphere, Nflat, uProjMix));

  vec4 meta = texture(uMetaTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
  bool riverNear = texture(uRiverTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999))).r > 0.02;
  float mouthTaper = smoothstep(8.0, 95.0, zEff);
  vec2 rivShift1 = riverNear ? vec2(vnoise3(spN * 135.0 + 3.1) - 0.5, vnoise3(spN * 135.0 + 9.7) - 0.5) : vec2(0.0);
  vec2 rivShift2 = (riverNear && uDetailLod > 0.28)
    ? vec2(vnoise3(spN * 480.0 + 1.4) - 0.5, vnoise3(spN * 480.0 + 6.2) - 0.5) * 0.38
    : vec2(0.0);
  vec2 rivShift = (rivShift1 + rivShift2) * (0.00125 * smoothstep(0.05, 0.58, uDetailLod) * mouthTaper);
  vec2 rUV = vec2(fract(vUV.x + rivShift.x), clamp(vUV.y + rivShift.y, 0.001, 0.999));
  float riverStr = texture(uRiverTex, rUV).r;
  float forest = meta.g;
  float snow = meta.a;

  // Guaj/fırça darbesi akışı (konsept resim grafik dili)
  float brushCoarse = vnoise3(spN * 95.0 + vec3(b0.x * 1.4, b0.y * 1.4, 0.3));
  float brushFine = vnoise3(spN * 320.0 + vec3(brushCoarse * 1.8));
  float brushBand = floor(clamp(brushCoarse * 0.65 + brushFine * 0.35, 0.0, 0.999) * 5.0) / 4.0;

  vec2 jOff = vec2(0.0);
  float wDesert = float(reg == 6);
  float wVolc = float(reg == 2);
  if (uSimBiome <= 0.5 && farK <= 0.80) {
    jOff = vec2(vnoise3(spN * 58.0) - 0.5, vnoise3(spN * 58.0 + 4.3) - 0.5) * 0.0022;
    int rC = reg;
    int r1 = sampleRegion(vUV + vec2( 0.0024, 0.0) + jOff);
    int r2 = sampleRegion(vUV + vec2(-0.0024, 0.0) + jOff);
    int r3 = sampleRegion(vUV + vec2(0.0,  0.0044) + jOff);
    int r4 = sampleRegion(vUV + vec2(0.0, -0.0044) + jOff);
    wDesert = (float(rC==6) + float(r1==6) + float(r2==6) + float(r3==6) + float(r4==6)) * 0.2;
    wVolc   = (float(rC==2) + float(r1==2) + float(r2==2) + float(r3==2) + float(r4==2)) * 0.2;
  }
  wDesert = mix(wDesert, meta.b, uSimBiome);
  dbgV[10] = wDesert;
  float marb = vnoise3(spN * 18.0) * 0.55 + vnoise3(spN * 54.0 + vec3(3.2, 1.7, 5.4)) * 0.45;

  vec3 col;
  float roughWaterMask = 0.0;
  float wetGround = 0.0;
  float snowAmt = 0.0;
  vec3 eventEmit = vec3(0.0);
  vec3 eventVeil = vec3(0.0);
  float eventVeilA = 0.0;

  if (uMode < 0.5) {
    if (!isLand) {
      float dT = clamp((-zEff) / 4800.0, 0.0, 1.0);
      vec3 sandBed = vec3(0.50, 0.76, 0.74); // sığ taban uzak su sahanlık rengiyle aynı: iç kanal/delta bej görünmesin
      vec3 slopeBed = vec3(0.22, 0.42, 0.50);
      vec3 abyssBed = vec3(0.06, 0.16, 0.29);
      col = dT < 0.18 ? mix(sandBed, slopeBed, dT / 0.18) : mix(slopeBed, abyssBed, (dT - 0.18) / 0.82);
      vec3 farBed = col * (0.93 + 0.14 * brushBand);
      // yakında sığ taban yalnız ilk ~45 m'de açık (teal-kum); geniş düz şelf kum şeridi gibi görünmesin
      float bedSand = 1.0 - smoothstep(0.0, 16.0, -zEff);
      vec3 deepBed = mix(vec3(0.05, 0.19, 0.31), abyssBed, smoothstep(0.02, 0.30, dT)); // sığdan hızla koyu mavi
      vec3 nearBed = mix(deepBed, vec3(0.26, 0.46, 0.44), bedSand * 0.85 * (1.0 - smoothstep(0.0, 120.0, -zEff)));
      col = mix(farBed, nearBed * (0.93 + 0.14 * brushBand), nearK);
      // delta/iç kanal: nehir dokusu suda da varsa nehir rengi (veri: build_world_data.py chan_t)
      float chanT = uShowRivers > 0.5 ? smoothstep(0.10, 0.55, riverStr) : 0.0;
      col = mix(col, mix(vec3(0.12, 0.62, 0.70), vec3(0.08, 0.34, 0.44), nearK), chanT);
    } else {
      // Referans Akdeniz konsept resim paleti: kireçtaşı krem + zeytin/zümrüt yeşili + sıcak kumtaşı
      float hT = clamp(zEff / 3800.0, 0.0, 1.0);
      vec3 coastStone = vec3(0.84, 0.79, 0.67);
      vec3 meadow = mix(vec3(0.42, 0.50, 0.28), vec3(0.58, 0.54, 0.34), marb);
      vec3 highland = mix(vec3(0.46, 0.41, 0.33), vec3(0.55, 0.47, 0.37), marb);
      vec3 peakStone = vec3(0.70, 0.66, 0.60);
      // kumsal genişliği kıyı eğimine bağlı: düz kıyıda dar-orta, dik kıyıda yok; kenar gürültüyle düzensiz
      float coastFlat = 1.0 - smoothstep(2.0, 12.0, effSlopeDeg);
      float coastNz = vnoise3(spN * 900.0 + 3.0) * 0.6 + vnoise3(spN * 2600.0 + 1.0) * 0.4;
      float sandWh = mix(120.0, 700.0, coastFlat) * (0.25 + 1.5 * coastNz); // yatay kumsal genişliği (m)
      float coastMix = mix(smoothstep(0.01, 0.12, hT), smoothstep(0.0, sandWh, zEff / max(slopeTan, 0.003)), nearK);
      dbgV[11] = coastMix;
      col = mix(coastStone, meadow, coastMix);
      col = mix(col, highland, smoothstep(0.12, 0.48, hT));
      col = mix(col, peakStone, smoothstep(0.48, 0.88, hT));

      float cliff = smoothstep(mix(7.5, 4.6, uDetailLod), mix(18.0, 13.5, uDetailLod), rockSlopeDeg) * smoothstep(45.0, 220.0, zEff);
      dbgV[5] = cliff;
      vec3 rockPaint = mix(vec3(0.46, 0.40, 0.33), vec3(0.34, 0.31, 0.28), smoothstep(0.3, 0.7, brushCoarse));
      col = mix(col, rockPaint, cliff * 0.65);

      // Kumi Çölü (K4) ve kurak yayla: sıcak oyulmuş kumtaşı, terakota ve kayalık sırtlar
      float dunePat = clamp(brushBand * 0.55 + b0.y * 0.45, 0.0, 1.0);
      vec3 desertCol = mix(vec3(0.74, 0.54, 0.33), vec3(0.54, 0.33, 0.21), smoothstep(0.22, 0.80, marb * 0.62 + dunePat * 0.38));
      desertCol = mix(desertCol, vec3(0.40, 0.30, 0.24), smoothstep(0.20, 0.70, cliff) * 0.65);
      col = mix(col, desertCol, wDesert * 0.88 * (1.0 - cliff * 0.18));

      // Tamuk: koyu arduvaz kayası + pas/terakota damarlar (sıfır orman)
      vec3 volcCol = mix(vec3(0.26, 0.27, 0.32), vec3(0.54, 0.35, 0.27), brushBand * 0.75);
      col = mix(col, volcCol, wVolc * 0.82);

      // Yumuşak boyalı fırça tonu ve tabaka kontrastı
      float strata = sin(zEff * 0.032 + b0.x * 4.5) * 0.5 + 0.5;
      float strataMod = mix(1.0, 0.86 + 0.28 * strata, cliff * smoothstep(0.15, 0.75, uDetailLod));
      col *= (0.91 + 0.17 * brushBand) * strataMod;

      // Doku kademesi: faset kaya + fırça + ağaç taçları (piksel ayak izine göre sürekli)
      float facet = 0.52 + 1.00 * det.r;
      float rockAmt = clamp(cliff * 0.95 + wDesert * 0.30 + wVolc * 0.55, 0.0, 1.0);
      col *= mix(1.0, facet, rockAmt * detFade);
      col *= 1.0 + (det.g - 0.5) * 0.46 * detFade;

      // Selvi / zeytin konsept ormanları (koyu zümrüt gölge -> sıcak güneşli zeytin uçlar)
      float c1 = vnoise3(spN * 260.0);
      float c2 = uDetailLod > 0.25 ? vnoise3(spN * 780.0 + vec3(3.1, 7.2, 1.4)) : c1;
      float c3 = uDetailLod > 0.55 ? vnoise3(spN * 2100.0 + vec3(9.4, 2.3, 5.1)) : c2;
      float canopyFbm = c1 * 0.48 + c2 * 0.32 + c3 * 0.20;
      float canopyStep = mix(canopyFbm, floor(canopyFbm * 4.0 + 0.3) / 4.0, 0.42);
      float forestCov = mix(forest, smoothstep(0.14, 0.56, forest * mix(1.0, 1.35, nearK) + (canopyStep - 0.5) * mix(0.48, 0.95, nearK)), uDetailLod);
      vec3 fDark = vec3(0.04, 0.15, 0.13);
      vec3 fMid  = vec3(0.10, 0.31, 0.17);
      vec3 fTip  = vec3(0.24, 0.38, 0.15);
      vec3 forestCol = canopyStep < 0.55 ? mix(fDark, fMid, canopyStep / 0.55) : mix(fMid, fTip, (canopyStep - 0.55) / 0.45);
      forestCol *= mix(1.0, mix(0.50 + 1.00 * det.b, 0.38 + 1.25 * det.b, nearK), detFade);
      col = mix(col, forestCol, forestCov * uShowForest * (1.0 - cliff * 0.74) * 0.94);

      // Yakın mod: doygun çimen, gri-kahve kayalık, bağımsız orman kümeleri
      if (nearK > 0.02) {
        float gN = vnoise3(spN * 420.0) * 0.6 + vnoise3(spN * 1300.0) * 0.4;
        vec3 grass = mix(vec3(0.19, 0.26, 0.09), vec3(0.44, 0.37, 0.17), gN); // sıcak doygun zeytin-sarı çayır
        float grassMask = (1.0 - smoothstep(0.10, 0.34, cliff)) * (1.0 - smoothstep(1100.0, 2200.0, zEff)) * (1.0 - wDesert) * (1.0 - wVolc);
        col = mix(col, grass, nearK * 0.96 * grassMask);
        dbgV[12] = grassMask;
        float rkLow = vnoise3(spN * 70.0 + 5.0) * 0.6 + vnoise3(spN * 210.0 + 2.0) * 0.4;
        float rkM = smoothstep(5.0, 26.0, rockSlopeDeg + (rkLow - 0.5) * 12.0);
        vec3 rockN = mix(vec3(0.26, 0.22, 0.18), vec3(0.47, 0.40, 0.33), smoothstep(0.30, 0.75, rkLow));
        col = mix(col, rockN, nearK * rkM * 0.85);
        dbgV[4] = rkM;
        // dik kıyıda sıcak gri kaya çıkıntısı (kumun yerine); çevresine su kodu köpük basar
        float shoreRk = (1.0 - smoothstep(0.0, 160.0, zEff)) * smoothstep(4.5, 11.0, rockSlopeDeg + (rkLow - 0.5) * 10.0) * (0.7 + 0.6 * rkLow);
        col = mix(col, mix(vec3(0.34, 0.29, 0.25), vec3(0.55, 0.49, 0.42), smoothstep(0.3, 0.75, rkLow)), nearK * shoreRk * 0.92);
      }
      // Yöresine göre tarım alanı (delta, taşkın ovası, verimli akarsu kenarı — ağaçsız ekili parseller)
      float riverFertile = smoothstep(0.03, 0.24, riverStr);
      if (uDetailLod > 0.18) {
        float lowPlainCrop = (1.0 - smoothstep(140.0, 420.0, zEff)) * smoothstep(2.0, 24.0, zEff) * (1.0 - wDesert * 0.85);
        float valleyCropMask = max(riverFertile, lowPlainCrop * 0.55) * (1.0 - smoothstep(2.5, 9.0, slopeDeg)) * (1.0 - smoothstep(0.10, 0.36, forestCov)) * (1.0 - wVolc);
        vec3 valleyTint = (reg == 3)
          ? vec3(0.32, 0.50, 0.20)
          : ((reg == 1 || reg == 5) ? vec3(0.56, 0.54, 0.24) : ((reg == 4 || reg == 6) ? vec3(0.42, 0.48, 0.21) : vec3(0.40, 0.47, 0.25)));
        col = mix(col, valleyTint, valleyCropMask * smoothstep(0.18, 0.50, uDetailLod) * 0.34);
      }
      if (nearK > 0.02) {
        float basinPlain = smoothstep(0.42, 0.72, vnoise3(spN * 42.0 + 2.0));
        float fieldArea = max(riverFertile, basinPlain * 0.72);
        float fieldMask = fieldArea * (1.0 - smoothstep(2.5, 9.0, slopeDeg)) * (1.0 - smoothstep(0.10, 0.36, forestCov)) * smoothstep(3.0, 40.0, zEff) * (1.0 - smoothstep(380.0, 950.0, zEff)) * (1.0 - wVolc) * (1.0 - wDesert * (1.0 - riverFertile));
        float cellH = hash31(floor(spN * 760.0));
        float toneH = 0.88 + 0.24 * hash31(floor(spN * 760.0) + 3.7);
        vec3 regC0 = vec3(0.48, 0.51, 0.22);
        vec3 regC1 = vec3(0.64, 0.56, 0.27);
        if (reg == 3) {
          regC0 = vec3(0.28, 0.48, 0.19);
          regC1 = vec3(0.42, 0.54, 0.22);
        } else if (reg == 1 || reg == 5) {
          regC0 = vec3(0.54, 0.52, 0.23);
          regC1 = vec3(0.72, 0.60, 0.28);
        } else if (reg == 4 || reg == 6) {
          regC0 = vec3(0.36, 0.46, 0.20);
          regC1 = vec3(0.56, 0.50, 0.25);
        } else if (reg == 7) {
          regC0 = vec3(0.38, 0.45, 0.24);
          regC1 = vec3(0.50, 0.49, 0.28);
        }
        vec3 fieldCol = mix(regC0, regC1, step(0.52, cellH));
        col = mix(col, fieldCol * toneH, fieldMask * nearK * mix(0.38, 0.58, riverFertile));
        // Ek ölçekler: yaklaştıkça yeni frekans (çim/kaya tutamı), kıyıda kaya çıkıntıları
        if (uCloseBoost > 0.30) {
          float fineN = vnoise3(spN * 6200.0) * 0.6 + vnoise3(spN * 14500.0) * 0.4;
          col *= 1.0 + (fineN - 0.5) * 0.30 * smoothstep(0.30, 1.0, uCloseBoost);
        }
        float shoreRock = smoothstep(0.62, 0.78, vnoise3(spN * 950.0 + 7.0)) * smoothstep(1.0, 8.0, zEff) * (1.0 - smoothstep(10.0, 140.0, zEff));
        col = mix(col, vec3(0.38, 0.34, 0.31) * (0.80 + 0.45 * brushBand), shoreRock * nearK * 0.85);
        float shore = 1.0 - smoothstep(0.5, 4.0, zEff);
        float wet = 1.0 - smoothstep(0.0, 4.0, zEff);
        dbgV[13] = shore;
        col = mix(col, vec3(0.80, 0.73, 0.54), shore * smoothstep(0.38, 0.62, vnoise3(spN * 260.0 + 7.0)) * nearK * 0.50);
        col *= 1.0 - wet * nearK * 0.26;
        // doygunluğu kıs: toprak/zeytin/haki tonlara çek (G0 ve G1.5 aynı aile)
        float lumC = dot(col, vec3(0.299, 0.587, 0.114));
        col = mix(vec3(lumC), col, mix(1.0, 0.92, nearK));
      }
      // Sabit KB ışıklı eğim gölgesi (hillshade): yükseklik türevinden yüzey normali, güneşten bağımsız
      {
        float hsK = nearK + 0.12 * (1.0 - nearK) * (1.0 - farK);
        if (hsK > 0.01) {
          float hsB = 3.0 + 7.0 * nearK;
          vec3 Nh = normalize(spN - east * (gx * hsB + mgx * 1.1) - north * (gy * hsB + mgy * 1.1));
          vec3 Lh = normalize(-0.60 * east + 0.62 * north + 0.52 * spN);
          float hsRel = dot(Nh, Lh) - dot(spN, Lh);
          dbgV[6] = 0.5 + hsRel * 3.0;
          float shade = clamp(1.0 + hsRel * 0.95, 0.66, 1.20);
          col *= mix(1.0, shade, hsK);
          col = mix(col, col * vec3(0.90, 0.96, 1.06), hsK * clamp(-hsRel * 1.4, 0.0, 1.0) * 0.55);
          col = mix(col, col * vec3(1.06, 1.03, 0.94), hsK * clamp(hsRel * 1.4, 0.0, 1.0) * 0.50);
        }
      }

      // Turkuaz-camgöbeği boyalı nehir ve vadi yatakları
      if (uShowRivers > 0.5 && riverStr > 0.08) {
        float bankT = smoothstep(0.08, 0.32, riverStr);
        float streamLo = mix(mix(0.26, 0.34, uCloseBoost), 0.50, nearK);
        float streamHi = mix(mix(0.60, 0.62, uCloseBoost), 0.72, nearK);
        // Yakında su: tepe çizgisine metre cinsinden uzaklık (doku texel boyundan bağımsız ince çizgi)
        float streamT = smoothstep(streamLo, streamHi, riverStr);
        float sandT = 0.0;
        if (nearK > 0.02) {
          vec2 tx = 1.0 / vec2(textureSize(uRiverTex, 0));
          float rR = texture(uRiverTex, rUV + vec2(tx.x, 0.0)).r, rL = texture(uRiverTex, rUV - vec2(tx.x, 0.0)).r;
          float rU = texture(uRiverTex, rUV + vec2(0.0, tx.y)).r, rD = texture(uRiverTex, rUV - vec2(0.0, tx.y)).r;
          vec2 g = vec2(rR - rL, rU - rD) * 0.5;
          float lap = (rR + rL + rU + rD - 4.0 * riverStr) * 0.5;
          float curv = max(-lap, 0.004);
          float dTex = length(g) / curv;                      // tepe çizgisine texel uzaklığı
          float pk = max(riverStr, max(max(rR, rL), max(rU, rD)));
          float texM = 19600.0 * max(sqrt(max(1.0 - spN.y * spN.y, 0.0)), 0.25);
          float dM = dTex * texM * 0.9;
          float pxM = length(fwidth(vUV * vec2(2.0, 1.0))) * 20037000.0;
          float wM = mix(130.0, 2600.0, pow(smoothstep(0.14, 0.80, pk), 1.35));
          wM = max(wM, pxM * 0.9);
          float fw = max(pxM * 0.8, 6.0);
          float ok = smoothstep(0.10, 0.18, pk) * smoothstep(0.0, 0.012, -lap);
          float wLine = (1.0 - smoothstep(wM - fw, wM + fw, dM)) * ok;
          float stripM = wM * 0.30 + 60.0 + pxM;
          sandT = (1.0 - smoothstep(wM + stripM - fw, wM + stripM + fw, dM)) * ok * (1.0 - wLine);
          streamT = mix(streamT, wLine, nearK);
        }
        col = mix(col, mix(vec3(0.16, 0.42, 0.20), vec3(0.18, 0.34, 0.16), nearK), bankT * 0.46 * (1.0 - 0.55 * nearK));
        float ripple = uCloseBoost > 0.15 ? vnoise3(spN * 3200.0 + vec3(uTime * 0.9, 0.0, uTime * 0.7)) : vnoise3(spN * 500.0);
        float flowShimmer = 0.93 + 0.07 * sin(ripple * 6.283 + uTime * 2.4);
        vec3 streamCol = mix(mix(vec3(0.08, 0.50, 0.62), vec3(0.05, 0.24, 0.34), nearK), mix(vec3(0.20, 0.78, 0.78), vec3(0.10, 0.42, 0.50), nearK), streamT) * flowShimmer;
        float riverW = mix(0.56, 0.96, smoothstep(0.06, 0.48, uDetailLod));
        col = mix(col, vec3(0.32, 0.28, 0.20), sandT * nearK * 0.48); // koyu ıslak çakıl kenar (beyaz değil)
        col = mix(col, streamCol, streamT * riverW);
        roughWaterMask = streamT * riverW;
      }

      if (uUseSimAtmo > 0.5 && reg == 3) {
        vec3 lakeCol = mix(vec3(0.06, 0.34, 0.48), vec3(0.12, 0.48, 0.62), smoothstep(0.0, 0.5, uDetailLod));
        col = mix(col, lakeCol, 0.92);
        roughWaterMask = 0.92;
      }

      // Krem-beyaz kar ve kutup örtüsü (dik yamaçlarda kaya açılır, buzul mavi gölge)
      float snowField = snow + (brushBand - 0.5) * 0.30 * uDetailLod - smoothstep(12.0, 26.0, effSlopeDeg) * 0.62;
      float crispSnow = mix(snow, smoothstep(0.24, 0.50, snowField), smoothstep(0.12, 0.55, uDetailLod));
      snowAmt = crispSnow * clamp(snow * 1.45, 0.0, 1.0);
      col = mix(col, vec3(0.96, 0.97, 0.99), snowAmt);

      // Uzak mod: zengin boyalı-uydu heykelsi rölyef paleti (zümrüt orman, sıcak kumtaşı, koyu arduvaz zirveler)
      if (farK > 0.001) {
        float hF = clamp(zEff / 3200.0, 0.0, 1.0);
        vec3 fc = mix(vec3(0.24, 0.40, 0.20), vec3(0.38, 0.44, 0.24), smoothstep(0.02, 0.22, hF));
        fc = mix(fc, vec3(0.45, 0.37, 0.27), smoothstep(0.20, 0.54, hF));
        fc = mix(fc, vec3(0.52, 0.48, 0.44), smoothstep(0.56, 0.92, hF));
        fc = mix(fc, vec3(0.06, 0.25, 0.14), forest * uShowForest * 0.84);
        fc = mix(fc, mix(vec3(0.74, 0.53, 0.31), vec3(0.54, 0.32, 0.20), marb), wDesert * 0.90);
        fc = mix(fc, vec3(0.24, 0.23, 0.28), wVolc * 0.82);
        float wash = vnoise3(spN * 34.0) * 0.6 + vnoise3(spN * 110.0) * 0.4;
        fc *= 0.84 + 0.30 * (wash * 0.55 + marb * 0.45);
        float ridgeF = smoothstep(0.7, 6.8, slopeDeg) * smoothstep(30.0, 480.0, zEff);
        float sunSlopeF = clamp(dot(N, uSunDir) * 0.88 + 0.12, 0.0, 1.0);
        fc = mix(fc, fc * mix(vec3(0.32, 0.36, 0.48), vec3(1.16, 1.06, 0.88), sunSlopeF), ridgeF * 0.86);
        fc = mix(fc, vec3(0.95, 0.97, 1.00), smoothstep(0.28, 0.60, snow) * 0.95);
        if (uShowRivers > 0.5) fc = mix(fc, vec3(0.12, 0.52, 0.66), smoothstep(0.26, 0.66, riverStr) * 0.86);
        if (uUseSimAtmo > 0.5 && reg == 3) fc = mix(fc, vec3(0.09, 0.42, 0.60), 0.92);
        if (uShowCountries > 0.5 && reg > 0) {
          fc = mix(fc, mix(fc, uCountryCols[clamp(reg, 0, 9)], 0.62), 0.78);
        }
        col = mix(col, fc, farK * 0.46);
      }
      // Ülke sınırı (anahtar): yumuşak koyu mürekkep çizgi, tüm yakınlıklarda
      if (uShowCountries > 0.5) {
        vec2 bo = fwUV * 1.25;
        int ra = sampleRegion(vUV + vec2(bo.x, 0.0) + jOff);
        int rb = sampleRegion(vUV - vec2(bo.x, 0.0) + jOff);
        int rc = sampleRegion(vUV + vec2(0.0, bo.y) + jOff);
        int rd = sampleRegion(vUV - vec2(0.0, bo.y) + jOff);
        float edge = clamp(float(reg != ra) + float(reg != rb) + float(reg != rc) + float(reg != rd), 0.0, 1.0);
        col = mix(col, vec3(0.30, 0.16, 0.11), edge * 0.62);
      }
      // Kıyı mürekkep çizgisi: ekranda sabit incelikte, yumuşak
      float coastInk = 1.0 - smoothstep(0.0, max(fwZ * 1.6, 3.0), zEff);
      float coastWide = 1.0 - smoothstep(0.0, max(fwZ * 6.0, 14.0), zEff);
      col = mix(col, vec3(0.28, 0.20, 0.13), farK * (coastInk * 0.68 + coastWide * 0.14));

      // Canlı doğa olayları ve afetlerin arazi tepkileri
      if (uShowEvents > 0.5) {
        if (uUseSimAtmo > 0.5) {
          vec4 atmoS = texture(uAtmoTex, vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998)));
          vec4 wndS = texture(uWindTex, vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998)));
          float pr = smoothstep(0.14, 0.62, atmoS.g);
          wetGround = max(wetGround, pr);
          col *= (1.0 - 0.32 * pr * (1.0 - 0.65 * farK));
          if (reg == 2 && wndS.a > 0.62 && zEff > 1100.0) {
            float lavaCore = smoothstep(0.62, 0.96, wndS.a);
            float fissure = smoothstep(0.58, 0.92, vnoise3(spN * 180.0 + uTime * 0.45));
            float glow = clamp(lavaCore * (0.45 + 0.55 * fissure), 0.0, 1.0);
            eventEmit += mix(vec3(0.95, 0.22, 0.02), vec3(1.35, 0.58, 0.12), glow) * glow * 0.75;
            col = mix(col, vec3(0.16, 0.14, 0.15), lavaCore * 0.45);
          } else {
            eventEmit += vec3(0.85, 0.94, 1.0) * smoothstep(0.55, 0.95, wndS.a) * pr * 0.65;
          }
          if (atmoS.a > 0.08) {
            float veil = smoothstep(0.08, 0.72, atmoS.a) * (0.65 + 0.35 * vnoise3(spN * 48.0 + uTime * 0.25));
            vec3 dCol = mix(vec3(0.86, 0.68, 0.42), vec3(0.26, 0.24, 0.26), wndS.a);
            eventVeil = mix(eventVeil, dCol, clamp(veil * 0.72, 0.0, 1.0));
            eventVeilA = max(eventVeilA, veil * 0.58 * (1.0 - 0.72 * farK));
          }
        } else {
          for (int i = 0; i < 8; i++) {
            float evInt = uEventData[i].y;
            if (evInt < 0.02) continue;
            float d = length(spN - uEventPosRad[i].xyz);
            float rad = max(0.01, uEventPosRad[i].w);
            if (d >= rad) continue;
            float w = (1.0 - smoothstep(0.0, rad, d)) * evInt;
            float etype = uEventData[i].x;
            float flash = uEventData[i].z;

            if (etype < 3.5) {
              wetGround = max(wetGround, w);
              col *= (1.0 - 0.36 * w * (1.0 - 0.7 * farK));
              eventEmit += vec3(0.85, 0.94, 1.0) * flash * w * 0.72;
            } else if (etype < 4.5) {
              float lavaCore = smoothstep(rad * 0.48 * mix(1.0, 0.16, farK), 0.0, d) * evInt;
              float fissure = smoothstep(0.45, 0.85, vnoise3(spN * 140.0 + uTime * 0.45));
              float glow = clamp(lavaCore * (0.65 + 0.55 * fissure), 0.0, 1.0);
              eventEmit += mix(vec3(0.95, 0.22, 0.02), vec3(1.45, 0.62, 0.12), glow) * glow * 1.35;
              col = mix(col, vec3(0.18, 0.15, 0.16), w * 0.55 * (1.0 - 0.85 * farK));
            } else if (etype < 5.5) {
              float dust = 0.65 + 0.35 * vnoise3(spN * 52.0 + vec3(uTime * 0.35, 0.0, -uTime * 0.25));
              eventVeil = mix(eventVeil, vec3(0.88, 0.68, 0.40), w * 0.62 * dust);
              eventVeilA = max(eventVeilA, w * 0.55 * dust * (1.0 - 0.8 * farK));
            } else if (etype < 6.5) {
              float fl = 0.65 + 0.35 * vnoise3(spN * 68.0 - vec3(uTime * 0.4, uTime * 0.2, 0.0));
              eventVeil = mix(eventVeil, vec3(0.90, 0.95, 0.98), w * 0.62 * fl);
              eventVeilA = max(eventVeilA, w * 0.58 * fl * (1.0 - 0.8 * farK));
            }
          }
        }
      }
    }
  } else if (uMode < 1.5) {
    if (!isLand) {
      float t = clamp((-zEff) / 8000.0, 0.0, 1.0);
      col = mix(vec3(0.28, 0.58, 0.65), vec3(0.06, 0.10, 0.22), pow(t, 0.72));
    } else {
      float t = clamp(zEff / 4200.0, 0.0, 1.0);
      vec3 c0 = vec3(0.27, 0.49, 0.34), c1 = vec3(0.69, 0.62, 0.38), c2 = vec3(0.62, 0.38, 0.27), c3 = vec3(0.92, 0.92, 0.94);
      col = t < 0.33 ? mix(c0, c1, t / 0.33) : (t < 0.68 ? mix(c1, c2, (t - 0.33) / 0.35) : mix(c2, c3, (t - 0.68) / 0.32));
    }
  } else if (uMode < 2.5) {
    if (!isLand) col = vec3(0.11, 0.14, 0.19);
    else {
      float t = clamp(effSlopeDeg / 22.0, 0.0, 1.0);
      vec3 c0 = vec3(0.25, 0.55, 0.42), c1 = vec3(0.83, 0.63, 0.25), c2 = vec3(0.76, 0.25, 0.22);
      col = t < 0.5 ? mix(c0, c1, t * 2.0) : mix(c1, c2, (t - 0.5) * 2.0);
    }
  } else if (uMode < 3.5) {
    if (uUseSimAtmo > 0.5) {
      vec4 dg = texture(uDiagTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
      vec3 pal = 0.52 + 0.34 * cos(dg.r * 25.13 + vec3(0.0, 2.094, 4.188));
      col = isLand ? mix(pal, vec3(0.86, 0.84, 0.78), 0.22) : pal * 0.36;
      float divT = smoothstep(0.45, 0.10, dg.g);
      float convT = smoothstep(0.55, 0.90, dg.g);
      col = mix(col, vec3(0.95, 0.64, 0.22), divT * 0.85);
      col = mix(col, vec3(0.88, 0.22, 0.34), convT * 0.88);
      if (isLand && reg == 2) col = mix(col, vec3(1.0, 0.45, 0.18), 0.55);
      float fwZ = fwidth(zEff);
      float coastInk = 1.0 - smoothstep(0.0, max(fwZ * 1.6, 3.0), abs(zEff));
      col = mix(col, vec3(0.10, 0.12, 0.15), coastInk * 0.65);
    } else if (!isLand) {
      col = vec3(0.11, 0.15, 0.20);
    } else {
      col = uCountryCols[clamp(reg, 0, 9)];
      if (uShowRivers > 0.5 && riverStr > 0.40) col = mix(col, vec3(0.20, 0.48, 0.62), 0.75);
      int rE = sampleRegion(vUV + du), rN = sampleRegion(vUV - dv);
      if (reg != rE || reg != rN) col = mix(col, vec3(0.08, 0.09, 0.10), 0.72);
    }
  } else {
    vec4 dg = texture(uDiagTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
    if (!isLand) {
      col = mix(vec3(0.08, 0.14, 0.28), vec3(0.18, 0.48, 0.62), dg.a);
    } else {
      float pr = clamp(dg.b, 0.0, 1.0);
      vec3 cDry = vec3(0.86, 0.70, 0.44);
      vec3 cSteppe = vec3(0.68, 0.74, 0.36);
      vec3 cLush = vec3(0.24, 0.62, 0.34);
      vec3 cRain = vec3(0.08, 0.48, 0.58);
      col = pr < 0.25 ? mix(cDry, cSteppe, pr / 0.25) : (pr < 0.58 ? mix(cSteppe, cLush, (pr - 0.25) / 0.33) : mix(cLush, cRain, (pr - 0.58) / 0.42));
      float cold = smoothstep(0.44, 0.28, dg.a);
      col = mix(col, vec3(0.84, 0.91, 0.96), cold * 0.72);
      if (uShowRivers > 0.5 && riverStr > 0.35) col = mix(col, vec3(0.18, 0.62, 0.80), 0.70);
    }
  }

  float ndotl = max(dot(N, uSunDir), 0.0);
  float shadow = (uProjMix > 0.5 || ndotl < 0.01) ? 1.0 : calcShadow(vUV, z, spN, east, north, cosLat);
  float cloudSh = sampleCloudShadow(spN) * (1.0 - 0.34 * (uShowEvents > 0.5 ? evShadow(spN) : 0.0));

  vec3 lit;
  if (uMode < 0.5) {
    // Yumuşak boyalı cel basamaklı ışık (sıcak güneş + serin arduvaz-turkuaz gölge)
    float ndlPaint = mix(ndotl, floor(ndotl * 4.5 + 0.35) / 4.5, 0.40);
    float sunCos = mix(dot(spN, uSunDir), 0.85, uProjMix);
    float dayMask = mix(smoothstep(-0.18, 0.24, sunCos), 1.0, uProjMix);
    float twilight = exp(-pow((sunCos - 0.01) / 0.15, 2.0)) * (1.0 - uProjMix);

    vec3 coolShadowAmb = mix(vec3(0.05, 0.08, 0.19), vec3(0.18, 0.27, 0.48), dayMask) * mix(1.0, 0.82, uDetailLod * 0.55) * valleyAO * (1.0 + 0.10 * nearK);
    coolShadowAmb = mix(coolShadowAmb, vec3(0.34, 0.50, 0.76) * dayMask + vec3(0.08, 0.12, 0.24) * (1.0 - dayMask), snowAmt * 0.65);
    vec3 warmSun = vec3(1.36, 1.14, 0.86) * (ndlPaint * shadow * cloudSh) * (1.0 + 0.45 * nearK);
    col = mix(col, col * vec3(1.08, 1.04, 0.88), nearK * 0.5);
    coolShadowAmb *= mix(vec3(1.0), vec3(0.90, 0.93, 1.24), 1.0 - shadow);
    vec3 twiGlow = vec3(1.12, 0.44, 0.16) * twilight * 0.48;
    lit = col * (coolShadowAmb + warmSun + twiGlow) * valleyAO;
    vec3 Vview = normalize(uCamPos - vWorldPos);
    lit += col * pow(clamp(1.0 - max(dot(N, Vview), 0.0), 0.0, 1.0), 2.5) * ndotl * shadow * cloudSh * nearK * 0.14 * vec3(1.0, 0.88, 0.68);
    vec3 orbShadowAmb = mix(vec3(0.04, 0.07, 0.16), vec3(0.12, 0.19, 0.34), dayMask) * mix(1.0, 1.24, smoothstep(0.25, 0.7, snow));
    vec3 farLit = col * (orbShadowAmb + vec3(1.26, 1.08, 0.84) * ndotl * mix(1.0, shadow, 0.72) * cloudSh + vec3(1.12, 0.44, 0.16) * twilight * 0.52) * mix(1.0, valleyAO, 0.68);
    lit = mix(lit, farLit, farK * 0.62);
    lit = mix(lit, eventVeil, eventVeilA);
    lit += eventEmit;

    float waterGloss = max(roughWaterMask, wetGround * 0.38);
    if (waterGloss > 0.12) {
      vec3 Hw = normalize(uSunDir + Vview);
      vec3 wN = normalize(mix(spN, vec3(0.0, 0.0, 1.0), uProjMix));
      float sp = pow(max(dot(wN, Hw), 0.0), 40.0) * 0.38 * shadow * cloudSh;
      lit += vec3(0.98, 0.93, 0.78) * sp * waterGloss;
    }

    if (uProjMix < 0.5) {
      vec3 V = Vview;
      float hazeFade = (1.0 - uProjMix * 2.0) * (1.0 - smoothstep(0.18, 0.74, uDetailLod));
      float limb = pow(clamp(1.0 - max(dot(spN, V), 0.0), 0.0, 1.0), 2.8);
      vec3 rayCol = mix(vec3(0.07, 0.14, 0.24), vec3(0.32, 0.66, 0.88), dayMask) + vec3(0.45, 0.25, 0.16) * twilight;
      lit = mix(lit, rayCol, limb * hazeFade * mix(0.48, 0.28, farK));
      // Eğik ufukta atmosferik derinlik (yakın çekim)
      float dist = length(uCamPos - vWorldPos);
      float graze = pow(clamp(1.0 - max(dot(spN, V), 0.0), 0.0, 1.0), 1.4);
      float aerial = (1.0 - exp(-max(dist - 0.015, 0.0) * 3.2)) * graze * smoothstep(0.12, 0.55, uDetailLod);
      lit = mix(lit, mix(vec3(0.46, 0.66, 0.78), vec3(0.78, 0.74, 0.62), 0.25 * dayMask), clamp(aerial * mix(0.50, 0.15, nearK), 0.0, 0.45) * dayMask);
      // Bannerlord hissi: kamera mesafesine bağlı sıcak-mavi sis, ufukta eriyen uzak plan
      float fogD = 1.0 - exp(-max(dist - 0.02, 0.0) * 3.4);
      vec3 fogCol = mix(vec3(0.07, 0.11, 0.18), mix(vec3(0.50, 0.70, 0.90), vec3(0.90, 0.80, 0.62), 0.30), dayMask);
      lit = mix(lit, fogCol, clamp(fogD * nearK * 0.28, 0.0, 0.30));
    }

    lit = acesTone(lit * 1.04);
  } else {
    lit = col * (0.36 + 0.72 * ndotl * shadow);
  }

  if (uShowContours > 0.5 && isLand && zEff > 20.0) {
    float c500 = abs(fract(zEff / 500.0) - 0.5);
    float c1000 = abs(fract(zEff / 1000.0) - 0.5);
    float line5 = 1.0 - smoothstep(0.0, 0.045, c500);
    float line10 = 1.0 - smoothstep(0.0, 0.065, c1000);
    lit = mix(lit, vec3(0.09, 0.09, 0.08), line5 * 0.22 + line10 * 0.36);
  }

  if (uShowGrid > 0.5) {
    float lonDeg = (vUV.x - 0.5) * 360.0;
    float latDeg = (0.5 - vUV.y) * 180.0;
    float dLon = abs(fract(lonDeg / 15.0 + 0.5) - 0.5);
    float dLat = abs(fract(latDeg / 15.0 + 0.5) - 0.5);
    float gLine = max(1.0 - smoothstep(0.0, 0.016 / max(cosLat, 0.25), dLon), 1.0 - smoothstep(0.0, 0.016, dLat));
    float eqLine = 1.0 - smoothstep(0.0, 0.30, abs(latDeg));
    lit = mix(lit, mix(vec3(0.65, 0.76, 0.80), vec3(0.34, 0.27, 0.19), farK), gLine * mix(0.20, 0.30, farK));
    lit = mix(lit, vec3(0.35, 0.78, 0.82), eqLine * 0.34 * (1.0 - farK * 0.5));
  }

  if (uDbg > 0.5) {
    int dI = int(uDbg + 0.5);
    float dv = dI == 7 ? dot(col, vec3(0.299, 0.587, 0.114)) : (dI == 8 ? dot(lit, vec3(0.299, 0.587, 0.114)) : (dI == 9 ? vElevM / 3000.0 : dbgV[dI]));
    fragColor = vec4(vec3(clamp(dv, 0.0, 1.0)), 1.0);
    return;
  }
  fragColor = vec4(lit, 1.0);
}
`;

export const WATER_VS = `#version 300 es
precision highp float;

in vec2 aUV;

uniform mat4 uMVP;
uniform float uProjMix;

out vec2 vUV;
out vec3 vSphereDir;
out vec3 vWorldPos;

const float PI = 3.14159265359;
${FLAT_GLSL}

void main() {
  vUV = aUV;
  float lon = (aUV.x - 0.5) * 2.0 * PI;
  float lat = (0.5 - aUV.y) * PI;
  float cl = cos(lat);
  vec3 spDir = vec3(cl * sin(lon), sin(lat), cl * cos(lon));
  vSphereDir = spDir;
  vec3 pos = mix(spDir, vec3(lon, flatYOf(lat), 0.0), uProjMix);
  vWorldPos = pos;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;

export const WATER_FS = `#version 300 es
precision highp float;

in vec2 vUV;
in vec3 vSphereDir;
in vec3 vWorldPos;

uniform sampler2D uElevTex;
uniform sampler2D uMetaTex;
uniform sampler2D uRiverTex;
uniform float uProjMix;
uniform float uMode;
uniform float uShowClouds;
uniform float uShowEvents;
uniform float uShowGrid;
uniform float uDetailLod;
uniform float uCloseBoost;
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uCamPos;
uniform vec4 uEventPosRad[8];
uniform vec4 uEventData[8];

uniform sampler2D uDetailTex;
uniform sampler2D uTopoAuxTex;
uniform sampler2D uAtmoTex;
uniform sampler2D uWindTex;
uniform sampler2D uDiagTex;
uniform float uUseSimAtmo;

vec2 detailOff(float k) {
  return vec2(fract(k * 0.381966), fract(k * 0.618034));
}

// Sürekli log2 kademe: piksel ayak izine göre 3 oktav çapraz geçişli; fade uzakta 0.
// R: faset kaya, G: fırça, B: ağaç tacı, A: kostik ağı
vec4 detailCascade(vec2 uv, out float fade) {
  vec2 g = uv * vec2(2.0, 1.0);
  float fp = max(length(fwidth(g)), 1e-7);
  float x = clamp(-log2(fp) - 8.0, 0.0, 13.0);
  float c0 = floor(x);
  float w = x - c0;
  vec4 a = texture(uDetailTex, g * exp2(c0 - 1.0) + detailOff(c0 - 1.0));
  vec4 b = texture(uDetailTex, g * exp2(c0) + detailOff(c0));
  vec4 c = texture(uDetailTex, g * exp2(c0 + 1.0) + detailOff(c0 + 1.0));
  fade = smoothstep(0.4, 3.0, x);
  return (a * (1.0 - w) + b + c * w) * 0.5;
}

out vec4 fragColor;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

float coastMicro(vec3 spN, float lod, float closeBoost) {
  float c = vnoise3(spN * 140.0) - 0.5;
  if (lod > 0.22) c += (vnoise3(spN * 380.0) - 0.5) * 0.48 * smoothstep(0.22, 0.60, lod);
  if (lod > 0.50) c += (vnoise3(spN * 1050.0) - 0.5) * 0.28 * smoothstep(0.50, 0.90, lod);
  if (closeBoost > 0.08) c += (vnoise3(spN * 2800.0) - 0.5) * 0.16 * smoothstep(0.08, 0.70, closeBoost);
  return c * (12.0 * (0.25 + 0.75 * lod + 0.30 * closeBoost));
}

float evShadow(vec3 spN) {
  if (uUseSimAtmo > 0.5) return 0.0;
  float sh = 0.0;
  for (int i = 0; i < 6; i++) {
    float evInt = uEventData[i].y;
    if (evInt < 0.02 || uEventData[i].x > 4.5) continue;
    vec3 c = uEventPosRad[i].xyz - uSunDir * 0.03;
    float rad = max(0.01, uEventPosRad[i].w);
    float ds = length(spN - c);
    sh = max(sh, (1.0 - smoothstep(rad * 0.40, rad * 0.85, ds)) * evInt);
  }
  return sh;
}

float sampleCloudShadow(vec3 spN) {
  if (uShowClouds < 0.5 || uMode >= 0.5 || uProjMix >= 0.45) return 1.0;
  float zoomFade = mix(0.25, 1.0, 1.0 - smoothstep(0.18, 0.68, uDetailLod));
  if (uUseSimAtmo > 0.5) {
    vec3 sh = normalize(spN + uSunDir * 0.016);
    vec2 cuv = vec2(fract(atan(sh.x, sh.z) / 6.2831853 + 0.5), clamp(0.5 - asin(clamp(sh.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998));
    float c = smoothstep(0.16, 0.74, texture(uAtmoTex, cuv).r);
    return 1.0 - c * 0.42 * zoomFade * (1.0 - smoothstep(0.0, 0.45, uProjMix));
  }
  vec3 sh = normalize(spN + uSunDir * 0.014);
  float ca = cos(uTime * 0.015), sa = sin(uTime * 0.015);
  vec3 q = vec3(sh.x * ca + sh.z * sa, sh.y, -sh.x * sa + sh.z * ca);
  vec3 swirl = vec3(
    vnoise3(q * 3.1 + vec3(1.7, 4.2, 0.8)) - 0.5,
    vnoise3(q * 3.1 + vec3(8.3, 2.1, 5.4)) - 0.5,
    vnoise3(q * 3.1 + vec3(3.9, 6.5, 9.1)) - 0.5
  );
  vec3 p = normalize(q + swirl * 0.28);
  float n1 = vnoise3(p * 4.2 + vec3(sin(q.y * 5.0) * 0.35, 0.0, 0.0));
  float n2 = vnoise3(p * 9.5 + swirl * 1.4);
  float belt = 0.85 + 0.15 * cos(q.y * 7.5);
  float c = smoothstep(0.50, 0.75, (n1 * 0.62 + n2 * 0.38) * belt);
  return 1.0 - c * 0.26 * zoomFade * (1.0 - smoothstep(0.0, 0.45, uProjMix));
}

float unpackElev(vec2 rg) {
  float hi = floor(rg.r * 255.0 + 0.5);
  float lo = floor(rg.g * 255.0 + 0.5);
  return (hi * 256.0 + lo) - 32768.0;
}

float sampleElev(vec2 uv) {
  vec2 sz = vec2(textureSize(uElevTex, 0));
  vec2 p = vec2(fract(uv.x) * sz.x - 0.5, clamp(uv.y, 0.0, 1.0) * sz.y - 0.5);
  vec2 f = fract(p);
  int x0 = int(floor(p.x));
  int y0 = clamp(int(floor(p.y)), 0, int(sz.y) - 1);
  int x1 = (x0 + 1) % int(sz.x);
  if (x0 < 0) x0 += int(sz.x);
  int y1 = clamp(y0 + 1, 0, int(sz.y) - 1);
  float z00 = unpackElev(texelFetch(uElevTex, ivec2(x0, y0), 0).rg);
  float z10 = unpackElev(texelFetch(uElevTex, ivec2(x1, y0), 0).rg);
  float z01 = unpackElev(texelFetch(uElevTex, ivec2(x0, y1), 0).rg);
  float z11 = unpackElev(texelFetch(uElevTex, ivec2(x1, y1), 0).rg);
  return mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
}

vec3 acesTone(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 spN = normalize(vSphereDir);
  float bedElev = sampleElev(vUV);
  float bedEff = bedElev + coastMicro(spN, uDetailLod, uCloseBoost) * smoothstep(36.0, 0.0, abs(bedElev));
  if (bedEff >= 0.0) discard;

  float depthM = -bedEff;
  vec3 baseN = normalize(mix(spN, vec3(0.0, 0.0, 1.0), uProjMix));
  float farK = 1.0 - smoothstep(0.10, 0.42, uDetailLod);
  vec3 upAxis = abs(spN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(upAxis, spN));
  vec3 north = cross(spN, east);

  // Rüzgara göre akan anizotropik Akdeniz dalga normalleri
  float wE = 0.0;
  float wN = 0.0;
  if (farK <= 0.88) {
    vec2 wFlow = uUseSimAtmo > 0.5
      ? (texture(uWindTex, vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998))).rg - 0.5) * 1.4
      : vec2(0.18, 0.05);
    vec3 wDr1 = vec3(wFlow.x * 0.45 + 0.36, wFlow.y * 0.35 - 0.24, 0.18) * uTime;
    wE = (vnoise3(spN * 64.0 + wDr1) - 0.5) * (0.028 + 0.036 * uDetailLod);
    wN = (vnoise3(spN * 64.0 + vec3(5.3, 2.1, 0.7) - wDr1 * 0.85) - 0.5) * (0.028 + 0.036 * uDetailLod);
    if (uDetailLod > 0.22) {
      float mLod = smoothstep(0.22, 0.65, uDetailLod);
      wE += (vnoise3(spN * 220.0 + vec3(uTime * (0.65 + wFlow.x), 0.0, -uTime * 0.48)) - 0.5) * 0.048 * mLod;
      wN += (vnoise3(spN * 220.0 + vec3(7.1, uTime * (0.55 + wFlow.y), uTime * 0.42)) - 0.5) * 0.048 * mLod;
    }
    if (uDetailLod > 0.40) {
      float fLod = smoothstep(0.40, 0.90, uDetailLod);
      wE += (vnoise3(spN * 780.0 - vec3(uTime * 0.9, uTime * 0.7, 0.0)) - 0.5) * 0.046 * fLod;
      wN += (vnoise3(spN * 780.0 + vec3(3.7, -uTime * 0.8, uTime * 0.6)) - 0.5) * 0.046 * fLod;
      wE += (vnoise3(spN * 1850.0 + vec3(uTime * 1.1, 0.0, -uTime * 0.9)) - 0.5) * 0.032 * fLod;
      wN += (vnoise3(spN * 1850.0 + vec3(2.9, -uTime * 1.0, uTime * 0.8)) - 0.5) * 0.032 * fLod;
    }
  }
  vec3 waveN = normalize(baseN + east * wE + north * wN);

  vec3 V = normalize(uCamPos - vWorldPos);
  float fresnel = pow(clamp(1.0 - max(dot(waveN, V), 0.0), 0.0, 1.0), 3.2);
  vec3 H = normalize(uSunDir + V);
  float cloudSh = sampleCloudShadow(spN) * (1.0 - 0.34 * (uShowEvents > 0.5 ? evShadow(spN) : 0.0));
  float specTight = pow(max(dot(waveN, H), 0.0), 180.0) * 1.25;
  float glintS = pow(max(dot(waveN, H), 0.0), 22.0);
  float specBroad = pow(max(dot(waveN, H), 0.0), 18.0) * 0.28;

  // Mücevher tonlu Akdeniz turkuaz/zümrüt/safir su paleti (kıyı şelfi + batimetri)
  vec4 aux = texture(uTopoAuxTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
  float nearAmp = smoothstep(0.25, 0.80, uDetailLod + uCloseBoost * 0.5);
  float cbW = max(uCloseBoost, nearAmp * 0.85); // yakın aile: uzaklık/LOD'a göre erken geçiş
  float depthJ = depthM;
  float depthNz = 0.5;
  if (nearAmp > 0.03 && depthM < 3000.0) { // pahalı gürültü yalnız yakında ve sığda
    depthNz = vnoise3(spN * mix(300.0, 1400.0, cbW) + 7.0) * 0.6 + vnoise3(spN * mix(900.0, 4200.0, cbW) + 2.0) * 0.4;
    depthJ = depthM * mix(1.0, 0.72 + 0.56 * depthNz, nearAmp);
  }
  float pxM = max(length(fwidth(vUV * vec2(2.0, 1.0))) * 20037000.0, 1.0);
  float shelfScaleM = max(mix(420.0, 110.0, cbW), pxM * 0.045);
  float auxShelf = smoothstep(0.24, 0.60, aux.a) * exp(-depthJ / max(460.0, shelfScaleM * 1.4));
  float shallowT = max(exp(-depthJ / shelfScaleM), auxShelf * 0.88) * mix(1.0, 0.74 + 0.52 * depthNz, nearAmp);
  shallowT = clamp(shallowT, 0.0, 1.0);
  float midT = exp(-depthJ / mix(2600.0, 720.0, cbW));
  vec3 shallowCol = mix(vec3(0.14, 0.78, 0.72), vec3(0.10, 0.68, 0.64), cbW);
  vec3 midCol = mix(vec3(0.05, 0.42, 0.62), vec3(0.04, 0.34, 0.54), cbW);
  vec3 abyssCol = mix(vec3(0.02, 0.12, 0.28), vec3(0.01, 0.08, 0.22), cbW);
  vec3 waterCol = mix(abyssCol, midCol, midT);
  waterCol = mix(waterCol, shallowCol, shallowT);

  // Boyalı fırça dalga şeritleri
  if (farK <= 0.88) {
    float strokePat = vnoise3(spN * mix(90.0, 420.0, uDetailLod) + vec3(uTime * 0.25, 0.0, -uTime * 0.18));
    float strokeBand = floor(strokePat * 4.0) / 3.0;
    float strokeLong = vnoise3(spN * mix(60.0, 260.0, uDetailLod) * vec3(1.0, 2.6, 1.0) + vec3(uTime * 0.12, 0.0, uTime * 0.08));
    waterCol *= (0.90 + 0.10 * strokeBand + 0.16 * (strokeLong - 0.5) * (0.4 + 0.6 * uDetailLod));
  }
  // uzun hafif kavisli fırça darbesi şeritleri (doğu-batı uzamış, kıvrık); yakında belirgin, uzakta sakin
  float strokeM = 0.5;
  if (nearAmp > 0.08) { // uzakta üç gürültüyü atla
    float strokeF = mix(3000.0, 55000.0, smoothstep(0.2, 0.9, uDetailLod));
    vec2 stUV = vec2(vUV.x * 0.16, vUV.y) * strokeF;
    float stWarp = vnoise3(vec3(stUV * vec2(0.5, 0.9), uTime * 0.04)) * 2.4;
    float stroke = vnoise3(vec3(stUV.x + stWarp * 3.0, stUV.y * 1.0 + sin(stUV.x * 0.5) * 0.6, uTime * 0.06 + 3.0));
    strokeM = smoothstep(0.32, 0.68, stroke);
    float stroke2 = smoothstep(0.35, 0.65, vnoise3(vec3(stUV.x * 0.4 + stWarp * 2.0 + 9.0, stUV.y * 2.3, uTime * 0.09)));
    waterCol *= mix(1.0, 0.86 + 0.28 * strokeM + 0.12 * (stroke2 - 0.5), nearAmp);
  }

  float ndotl = max(dot(waveN, uSunDir), 0.0);
  float sunCos = mix(dot(spN, uSunDir), 0.85, uProjMix);
  float dayMask = mix(smoothstep(-0.18, 0.24, sunCos), 1.0, uProjMix);
  float twilight = exp(-pow((sunCos - 0.01) / 0.15, 2.0)) * (1.0 - uProjMix);

  if (uMode < 0.5) {
    float extraFoam = 0.0;
    vec3 flashLight = vec3(0.0);
    if (uShowEvents > 0.5) {
      if (uUseSimAtmo > 0.5) {
        vec4 atmoS = texture(uAtmoTex, vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998)));
        vec4 wndS = texture(uWindTex, vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998)));
        float pr = smoothstep(0.16, 0.68, atmoS.g);
        float wSpd = length(wndS.rg - 0.5) * 2.0;
        waterCol = mix(waterCol, vec3(0.04, 0.16, 0.30), pr * 0.48);
        float swellCap = smoothstep(0.76, 0.97, vnoise3(spN * 420.0 + vec3(uTime * 0.8, 0.0, -uTime * 0.6))) * smoothstep(0.62, 0.96, wSpd + pr * 0.45);
        extraFoam = max(extraFoam, swellCap * 0.26);
        flashLight += vec3(0.82, 0.94, 1.0) * smoothstep(0.55, 0.95, wndS.a) * pr * 0.72;
      } else {
        for (int i = 0; i < 8; i++) {
          float evInt = uEventData[i].y;
          if (evInt < 0.02) continue;
          vec3 cDir = uEventPosRad[i].xyz;
          float d = length(spN - cDir);
          float rad = max(0.01, uEventPosRad[i].w);
          if (d >= rad) continue;
          float w = (1.0 - smoothstep(0.0, rad, d)) * evInt;
          float etype = uEventData[i].x;
          float flash = uEventData[i].z;

          if (etype < 2.5) {
            waterCol = mix(waterCol, vec3(0.05, 0.18, 0.32), w * 0.56);
            flashLight += vec3(0.82, 0.94, 1.0) * flash * w * 0.78;
          } else if (etype < 3.5) {
            vec3 eA = normalize(cross(abs(cDir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), cDir));
            vec3 nA = cross(cDir, eA);
            vec3 rel = spN - cDir;
            float ang = atan(dot(rel, nA), dot(rel, eA));
            float arm = 0.5 + 0.5 * sin(ang * 3.0 - d * 34.0 + uTime * 3.2);
            extraFoam = max(extraFoam, arm * smoothstep(rad * 0.14, rad * 0.55, d) * w * 0.92);
            flashLight += vec3(0.80, 0.94, 1.0) * flash * w * 0.62;
          }
        }
      }
    }

    vec3 skyAmb = mix(vec3(0.05, 0.10, 0.18), vec3(0.26, 0.44, 0.58), dayMask);
    vec3 dirL = vec3(1.08, 1.04, 0.92) * (ndotl * cloudSh);
    waterCol = waterCol * (skyAmb + dirL + vec3(0.42, 0.22, 0.12) * twilight * 0.35);
    float sss = pow(clamp(dot(V, normalize(-uSunDir + waveN * 0.5)), 0.0, 1.0), 3.0) * (0.25 + 0.75 * shallowT) * dayMask * cloudSh;
    waterCol += vec3(0.08, 0.64, 0.58) * sss * 0.42;
    waterCol += mix(vec3(1.0, 0.95, 0.82), vec3(1.0, 0.56, 0.26), twilight * 0.45) * (specTight + specBroad + glintS * 0.18 * strokeM * nearAmp) * cloudSh * mix(0.25, 1.0, dayMask);
    waterCol += flashLight;

    // Çift kayan turkuaz sualtı kostikleri (sığ suda + kıyı şelfinde)
    if (uDetailLod >= 0.18 && depthM <= 320.0) {
      vec2 cg = vUV * vec2(2.0, 1.0);
      float cx = clamp(-log2(max(length(fwidth(cg)), 1e-7)) - 8.0, 0.0, 13.0);
      float cs = exp2(floor(cx) + 0.0);
      float ca1 = texture(uDetailTex, cg * cs * 0.5 + vec2(uTime * 0.012, uTime * 0.007)).a;
      float ca2 = texture(uDetailTex, cg * cs * 0.71 + vec2(0.31 - uTime * 0.009, 0.57 + uTime * 0.011)).a;
      float caustic = clamp(ca1 * ca2 * 2.8, 0.0, 1.0) * smoothstep(0.3, 2.5, cx);
      float shelf = max(exp(-depthM / 220.0), auxShelf * 0.70);
      waterCol += vec3(0.40, 0.90, 0.82) * caustic * shelf * dayMask * (0.35 + 0.65 * max(ndotl, 0.25)) * mix(0.62, 0.52, nearAmp) * cloudSh;
    }
    waterCol = mix(waterCol, mix(vec3(0.36, 0.74, 0.90), vec3(0.18, 0.36, 0.48), nearAmp) * (0.14 + 0.86 * dayMask), fresnel * mix(0.40, 0.32, nearAmp));

    // Boyalı kremsi kıyı köpüğü (kıyı eğimine ve piksel ayak izine uyumlu dantel sörf)
    float foam = clamp(extraFoam, 0.0, 1.0);
    vec2 gDepth = vec2(dFdx(depthM), dFdy(depthM));
    if (depthM <= 380.0 && farK <= 0.88) {
      float surfScale = mix(0.46, 0.94, uDetailLod);
      float foamPat = vnoise3(spN * mix(280.0, 1200.0, uCloseBoost));
      float foamNoise = 0.58 + 0.42 * sin(uTime * 2.2 + foamPat * 6.283);
      float steepW = smoothstep(0.06, 0.32, length(gDepth) / pxM) * nearAmp;
      float foamW = max(mix(90.0, 22.0, cbW), pxM * 0.028) * (1.0 + 0.8 * steepW);
      float edgeT = 1.0 - smoothstep(0.0, foamW, depthM);
      float brkN = vnoise3(spN * mix(280.0, 2200.0, uCloseBoost) + vec3(0.0, 0.0, uTime * 0.30));
      float swell = 0.5 + 0.5 * sin(depthM / max(foamW * 0.45, 1.0) * 3.1416 - uTime * 1.3 + brkN * 6.0);
      float coastFoam = edgeT * mix(0.65 + 0.35 * foamNoise, smoothstep(0.42, 0.66, brkN * 0.55 + swell * 0.55 + steepW * 0.20), nearAmp) * max(surfScale, 0.85);
      waterCol = mix(waterCol, vec3(0.24, 0.72, 0.68), (1.0 - smoothstep(0.0, max(90.0, foamW * 2.2), depthM)) * (0.35 + 0.65 * steepW));
      // Katmanlı krem köpük bantları: kıyı rafı boyunca iki dalga sırası
      float bandPhase = depthM / max(45.0, foamW * 1.4) - uTime * 0.22;
      float swash = pow(0.5 + 0.5 * sin(bandPhase * 6.2831 + foamPat * 3.5), 3.2);
      float shelfFoam = (1.0 - smoothstep(foamW * 0.5, foamW * 3.2, depthM)) * swash * 0.48 * surfScale * smoothstep(0.32, 0.60, aux.a);
      coastFoam = max(coastFoam, shelfFoam);
      foam = clamp(max(coastFoam, extraFoam), 0.0, 1.0);
      waterCol = mix(waterCol, vec3(0.94, 0.97, 0.95) * (0.20 + 0.80 * dayMask), foam * mix(0.82, 0.90, nearAmp));
    }

    if (uProjMix < 0.5) {
      float hazeFade = (1.0 - uProjMix * 2.0) * (1.0 - smoothstep(0.18, 0.74, uDetailLod));
      float limb = pow(clamp(1.0 - max(dot(spN, V), 0.0), 0.0, 1.0), 2.5);
      vec3 rayCol = mix(vec3(0.07, 0.14, 0.24), vec3(0.38, 0.72, 0.88), dayMask) + vec3(0.45, 0.25, 0.16) * twilight;
      waterCol = mix(waterCol, rayCol, limb * hazeFade * 0.68);
      float dist = length(uCamPos - vWorldPos);
      float graze = pow(clamp(1.0 - max(dot(spN, V), 0.0), 0.0, 1.0), 1.4);
      float aerial = (1.0 - exp(-max(dist - 0.015, 0.0) * 3.2)) * graze * smoothstep(0.12, 0.55, uDetailLod);
      waterCol = mix(waterCol, vec3(0.46, 0.66, 0.78), clamp(aerial * mix(0.80, 0.25, uCloseBoost), 0.0, 0.70) * dayMask);
    }

    // Uzak mod: mücevher tonlu derin safir-turkuaz okyanus, bulut gölgesi ve parıltı
    if (farK > 0.001) {
      float dt = clamp(depthM / 5200.0, 0.0, 1.0);
      vec3 shelfC = vec3(0.24, 0.74, 0.72);
      vec3 slopeC = vec3(0.08, 0.40, 0.62);
      vec3 abyssC = vec3(0.03, 0.14, 0.32);
      vec3 sc = mix(shelfC, slopeC, smoothstep(0.012, 0.08, dt));
      sc = mix(sc, abyssC, smoothstep(0.07, 0.34, dt));
      float swell = vnoise3(spN * 46.0 + vec3(uTime * 0.03, 0.0, 0.0)) * 0.6 + vnoise3(spN * 150.0) * 0.4;
      sc *= 0.94 + 0.12 * swell;
      sc *= mix(vec3(0.12, 0.18, 0.32), vec3(0.92, 0.96, 1.0), dayMask) * (0.68 + 0.44 * max(dot(waveN, uSunDir), 0.0) * cloudSh) + vec3(0.32, 0.16, 0.10) * twilight * 0.22;
      sc += vec3(0.98, 0.92, 0.80) * pow(max(dot(waveN, H), 0.0), 48.0) * 0.24 * cloudSh * dayMask;
      // kıyı mürekkep çizgisi (kara tarafıyla ekranda aynı incelik)
      float fwD = fwidth(depthM);
      float inkW = 1.0 - smoothstep(0.0, max(fwD * 1.6, 3.0), depthM);
      sc = mix(sc, vec3(0.14, 0.32, 0.38), inkW * 0.48);
      float gLineW = 0.0;
      if (uShowGrid > 0.5) {
        float lonDeg = (vUV.x - 0.5) * 360.0;
        float latDeg = (0.5 - vUV.y) * 180.0;
        float cosL = max(0.25, cos(radians(latDeg)));
        float dLon = abs(fract(lonDeg / 15.0 + 0.5) - 0.5);
        float dLat = abs(fract(latDeg / 15.0 + 0.5) - 0.5);
        gLineW = max(1.0 - smoothstep(0.0, 0.016 / cosL, dLon), 1.0 - smoothstep(0.0, 0.016, dLat));
      }
      sc = mix(sc, vec3(0.86, 0.90, 0.84), gLineW * 0.22);
      waterCol = mix(waterCol, sc, farK * 0.74);
    }
    float alpha = mix(0.70, 0.96, clamp(1.0 - shallowT * 0.65 + fresnel * 0.30, 0.0, 1.0));
    alpha = mix(alpha, max(alpha, 0.92), nearAmp); // sığda zemin kumu görünmesin
    alpha = mix(alpha, 0.97, farK);
    alpha = max(alpha, foam * 0.85 * (1.0 - farK * 0.7));
    float seaIceRaw = texture(uMetaTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999))).a;
    if (uUseSimAtmo > 0.5 && uMode < 0.5 && seaIceRaw > 0.08) {
      float floe = vnoise3(spN * 26.0) * 0.58 + vnoise3(spN * 96.0) * 0.42;
      float iceCov = smoothstep(0.28, 0.72, seaIceRaw + (floe - 0.5) * 0.36) * smoothstep(18.0, 260.0, depthM);
      vec3 iceBase = mix(vec3(0.72, 0.83, 0.92), vec3(0.92, 0.95, 0.98), smoothstep(0.35, 0.82, floe));
      vec3 iceLit = iceBase * (mix(vec3(0.16, 0.21, 0.34), vec3(0.46, 0.52, 0.60), dayMask) + vec3(0.86, 0.84, 0.80) * max(dot(spN, uSunDir), 0.0) * cloudSh + vec3(0.40, 0.20, 0.12) * twilight * 0.30);
      waterCol = mix(waterCol, iceLit, iceCov * 0.94);
      alpha = mix(alpha, 0.98, iceCov);
    }
    // delta/iç kanal: kara içindeki sığ su nehirle aynı renk ve opaklıkta
    float chanW = texture(uRiverTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999))).r;
    float chanWT = smoothstep(0.10, 0.55, chanW) * (1.0 - smoothstep(60.0, 120.0, depthM));
    vec3 chanCol = mix(vec3(0.12, 0.62, 0.70), vec3(0.08, 0.34, 0.44), nearAmp) * mix(vec3(0.20, 0.26, 0.40), vec3(1.0), dayMask) * (0.62 + 0.45 * max(dot(spN, uSunDir), 0.0) * cloudSh);
    waterCol = mix(waterCol, chanCol, chanWT * 0.92);
    alpha = mix(alpha, 0.96, chanWT);
    fragColor = vec4(acesTone(waterCol * 1.03), alpha);
  } else if (uUseSimAtmo > 0.5 && uMode >= 2.5 && uMode < 3.5) {
    vec4 dg = texture(uDiagTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
    vec3 pal = (0.42 + 0.28 * cos(dg.r * 25.13 + vec3(0.0, 2.094, 4.188))) * 0.52;
    float divT = smoothstep(0.45, 0.10, dg.g);
    float convT = smoothstep(0.55, 0.90, dg.g);
    pal = mix(pal, vec3(0.95, 0.66, 0.22), divT * 0.88);
    pal = mix(pal, vec3(0.86, 0.20, 0.36), convT * 0.90);
    float fwD = fwidth(depthM);
    float inkW = 1.0 - smoothstep(0.0, max(fwD * 1.6, 3.0), depthM);
    pal = mix(pal, vec3(0.09, 0.11, 0.14), inkW * 0.55);
    fragColor = vec4(pal * (0.55 + 0.50 * ndotl), 0.90);
  } else if (uUseSimAtmo > 0.5 && uMode >= 3.5) {
    vec4 dg = texture(uDiagTex, vec2(fract(vUV.x), clamp(vUV.y, 0.001, 0.999)));
    float sst = clamp(dg.a, 0.0, 1.0);
    vec3 coldC = vec3(0.10, 0.18, 0.42);
    vec3 coolC = vec3(0.12, 0.44, 0.56);
    vec3 warmC = vec3(0.26, 0.68, 0.62);
    vec3 hotC = vec3(0.90, 0.66, 0.30);
    vec3 sstCol = sst < 0.35 ? mix(coldC, coolC, sst / 0.35) : (sst < 0.70 ? mix(coolC, warmC, (sst - 0.35) / 0.35) : mix(warmC, hotC, (sst - 0.70) / 0.30));
    fragColor = vec4(sstCol * (0.52 + 0.52 * ndotl), 0.88);
  } else {
    waterCol *= (0.48 + 0.55 * ndotl);
    float alpha = mix(0.26, 0.50, 1.0 - shallowT);
    fragColor = vec4(acesTone(waterCol * 0.98), alpha);
  }
}
`;

export const CLOUD_VS = `#version 300 es
precision highp float;

in vec2 aUV;

uniform mat4 uMVP;
uniform float uProjMix;
uniform float uRelief;

out vec2 vUV;
out vec3 vSphereDir;
out vec3 vWorldPos;

const float PI = 3.14159265359;
${FLAT_GLSL}

void main() {
  vUV = aUV;
  float lon = (aUV.x - 0.5) * 2.0 * PI;
  float lat = (0.5 - aUV.y) * PI;
  float cl = cos(lat);
  vec3 spDir = vec3(cl * sin(lon), sin(lat), cl * cos(lon));
  vSphereDir = spDir;
  float rCloud = 1.0 + max(0.014, (3.2 * uRelief) / 6371.0);
  vec3 posSphere = spDir * rCloud;
  vec3 posFlat = vec3(lon, flatYOf(lat), 0.02);
  vec3 pos = mix(posSphere, posFlat, uProjMix);
  vWorldPos = pos;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;

export const CLOUD_FS = `#version 300 es
precision highp float;

in vec2 vUV;
in vec3 vSphereDir;
in vec3 vWorldPos;

uniform float uProjMix;
uniform float uShowEvents;
uniform float uDetailLod;
uniform float uTime;
uniform float uUseSimAtmo;
uniform vec3 uSunDir;
uniform vec3 uCamPos;
uniform vec4 uEventPosRad[8];
uniform vec4 uEventData[8];
uniform sampler2D uAtmoTex;
uniform sampler2D uWindTex;

out vec4 fragColor;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}

// Gölge örnekleri ana pikselin swirl'ünü paylaşır (yavaş değişir) ve en ince oktavı atlar
float cloudFieldLite(vec3 spN, float t, vec3 swirl) {
  float ca = cos(t * 0.015), sa = sin(t * 0.015);
  vec3 q = vec3(spN.x * ca + spN.z * sa, spN.y, -spN.x * sa + spN.z * ca);
  vec3 p = normalize(q + swirl * 0.28);
  float n1 = vnoise3(p * 4.2 + vec3(sin(q.y * 5.0) * 0.35, 0.0, 0.0));
  float n2 = vnoise3(p * 9.5 + swirl * 1.4);
  float n3 = vnoise3(p * 22.0 + vec3(2.4, 7.1, 3.8));
  float belt = 0.85 + 0.15 * cos(q.y * 7.5);
  return smoothstep(0.46, 0.72, (n1 * 0.44 + n2 * 0.28 + n3 * 0.18) * belt * 1.111);
}

float cloudField(vec3 spN, float t, out vec3 swirl) {
  float ca = cos(t * 0.015), sa = sin(t * 0.015);
  vec3 q = vec3(spN.x * ca + spN.z * sa, spN.y, -spN.x * sa + spN.z * ca);
  float sw0 = vnoise3(q * 3.1 + vec3(1.7, 4.2, 0.8));
  swirl = vec3(sw0 - 0.5, fract(sw0 * 7.31 + 0.27) - 0.5, fract(sw0 * 13.7 + 0.61) - 0.5) * vec3(1.0, 0.8, 0.8);
  vec3 p = normalize(q + swirl * 0.28);
  float n1 = vnoise3(p * 4.2 + vec3(sin(q.y * 5.0) * 0.35, 0.0, 0.0));
  float n2 = vnoise3(p * 9.5 + swirl * 1.4);
  float n3 = vnoise3(p * 22.0 + vec3(2.4, 7.1, 3.8));
  float belt = 0.85 + 0.15 * cos(q.y * 7.5);
  float raw = (n1 * 0.44 + n2 * 0.28 + n3 * 0.18) * 1.111 * belt;
  return smoothstep(0.46, 0.72, raw);
}

void main() {
  if (uProjMix > 0.45) discard;
  float projFade = 1.0 - smoothstep(0.0, 0.35, uProjMix);
  float zoomAmb = mix(0.45, 1.0, 1.0 - smoothstep(0.25, 0.78, uDetailLod));

  vec3 spN = normalize(vSphereDir);
  vec3 V = normalize(uCamPos - vWorldPos);
  float limbFade = smoothstep(0.05, 0.28, dot(spN, V));
  if (limbFade < 0.01) discard;

  float farKc = 1.0 - smoothstep(0.10, 0.42, uDetailLod);
  float cov = 0.0;
  float dSun = 0.5;
  vec3 customCol = vec3(0.0);
  float customMix = 0.0;
  float eventCov = 0.0;

  if (uUseSimAtmo > 0.5) {
    vec2 cuvBase = vec2(fract(vUV.x), clamp(vUV.y, 0.002, 0.998));
    vec4 wnd = texture(uWindTex, cuvBase);
    vec2 adv = (wnd.rg - 0.5) * 0.25;
    vec3 wAdv = vec3(adv.x * 4.0, adv.y * 4.0, uTime * 0.025);
    vec2 cWarp = (vec2(vnoise3(spN * 9.0 - wAdv), vnoise3(spN * 9.0 + vec3(5.2, 8.7, 2.1) - wAdv)) - 0.5) * 0.024;
    vec2 cuv = vec2(fract(cuvBase.x + cWarp.x), clamp(cuvBase.y + cWarp.y, 0.002, 0.998));
    vec4 atmo = texture(uAtmoTex, cuv);
    float brushW = vnoise3(spN * 16.0 - vec3(adv.x * 8.0, adv.y * 8.0, uTime * 0.04)) * 0.46 +
                   vnoise3(spN * 38.0 - vec3(adv.x * 14.0, adv.y * 14.0, uTime * 0.07)) * 0.34 +
                   vnoise3(spN * 82.0 + vec3(2.4, 7.1, 3.8)) * 0.20;
    float baseC = smoothstep(0.22, 0.60, atmo.r * (0.72 + 0.78 * brushW));
    cov = baseC * zoomAmb * mix(1.0, 0.82, farKc);

    // 3 örnekli güneş yönlü öz-gölge (doğrudan uAtmoTex bulut sahasından)
    vec3 s1 = normalize(spN + uSunDir * 0.009);
    vec3 s2 = normalize(spN + uSunDir * 0.020);
    vec2 uv1 = vec2(fract(atan(s1.x, s1.z) / 6.2831853 + 0.5), clamp(0.5 - asin(clamp(s1.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998));
    vec2 uv2 = vec2(fract(atan(s2.x, s2.z) / 6.2831853 + 0.5), clamp(0.5 - asin(clamp(s2.y, -1.0, 1.0)) / 3.14159265, 0.002, 0.998));
    float occ = (texture(uAtmoTex, uv1).r * 0.60 + texture(uAtmoTex, uv2).r * 0.40) * zoomAmb;
    float beer = exp(-occ * 1.55);
    float lightAmt = clamp(mix(1.0 - occ * 0.85 + (1.0 - cov) * 0.32, beer, 0.50), 0.0, 1.0);
    dSun = mix(lightAmt, floor(lightAmt * 4.0 + 0.5) / 4.0, 0.30);

    if (uShowEvents > 0.5) {
      float pr = smoothstep(0.18, 0.75, atmo.g);
      float stFlash = smoothstep(0.45, 0.95, wnd.a);
      vec3 stormC = mix(vec3(0.32, 0.40, 0.52), vec3(1.0, 0.96, 0.84), stFlash * 0.82);
      customCol = mix(customCol, stormC, pr);
      customMix = max(customMix, pr * 0.85);
      if (atmo.a > 0.08) {
        float da = smoothstep(0.08, 0.65, atmo.a) * (0.60 + 0.40 * brushW);
        cov = max(cov, da * 0.92 * mix(1.0, 0.55, farKc));
        vec3 dustCol = mix(vec3(0.88, 0.70, 0.44), vec3(0.28, 0.25, 0.27), wnd.a);
        customCol = mix(customCol, dustCol, da);
        customMix = max(customMix, da);
      }
    }
    if (cov < 0.02) discard;
  } else {
    vec3 swM;
    cov = cloudField(spN, uTime, swM) * zoomAmb * mix(1.0, 0.30, farKc);

    if (uShowEvents > 0.5) {
      for (int i = 0; i < 8; i++) {
        float evInt = uEventData[i].y;
        if (evInt < 0.02) continue;
        vec3 cDir = uEventPosRad[i].xyz;
        float d = length(spN - cDir);
        float rad = max(0.01, uEventPosRad[i].w);
        if (d >= rad * 1.15) continue;
        float w = (1.0 - smoothstep(0.0, rad, d)) * evInt;
        float etype = uEventData[i].x;
        float flash = uEventData[i].z;

        if (etype < 1.5) {
          float cPat = 0.55 + 0.45 * vnoise3(spN * 18.0 + vec3(uTime * 0.08, 0.0, 0.0));
          float addC = w * cPat * 0.92;
          eventCov = max(eventCov, addC);
          customCol = mix(customCol, vec3(0.52, 0.64, 0.78), addC);
          customMix = max(customMix, addC);
        } else if (etype < 2.5) {
          float cPat = 0.60 + 0.40 * vnoise3(spN * 22.0 + vec3(uTime * 0.12, 0.0, 0.0));
          float addC = w * cPat * 0.96;
          eventCov = max(eventCov, addC);
          vec3 stCol = mix(vec3(0.28, 0.36, 0.48), vec3(1.0, 0.96, 0.82), flash * 0.88);
          customCol = mix(customCol, stCol, addC);
          customMix = max(customMix, addC);
        } else if (etype < 3.5) {
          vec3 eA = normalize(cross(abs(cDir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), cDir));
          vec3 nA = cross(cDir, eA);
          vec3 rel = spN - cDir;
          float ang = atan(dot(rel, nA), dot(rel, eA));
          float eyeMask = smoothstep(rad * 0.05, rad * 0.22, d);
          float spiral = 0.52 + 0.48 * sin(ang * 2.0 - d * 32.0 + uTime * 2.4);
          float addC = w * spiral * eyeMask * 0.98;
          eventCov = max(eventCov, addC);
          vec3 cyCol = mix(vec3(0.76, 0.88, 0.95), vec3(0.99, 0.98, 0.94), spiral);
          cyCol = mix(cyCol, vec3(1.0, 0.98, 0.86), flash * 0.55);
          customCol = mix(customCol, cyCol, addC);
          customMix = max(customMix, addC);
        } else if (etype < 4.5) {
          vec3 downwind = normalize(cDir + vec3(0.04, 0.015, 0.02));
          float dp = length(spN - downwind);
          float plume = (1.0 - smoothstep(0.0, rad * 1.15, dp)) * evInt * (0.65 + 0.35 * vnoise3(spN * 42.0 - vec3(uTime * 0.3, uTime * 0.2, 0.0)));
          eventCov = max(eventCov, plume * 0.92);
          vec3 ashCol = mix(vec3(0.22, 0.20, 0.22), vec3(0.98, 0.46, 0.14), smoothstep(rad * 0.55, 0.0, d) * (0.6 + 0.4 * flash));
          customCol = mix(customCol, ashCol, plume);
          customMix = max(customMix, plume);
        } else if (etype < 5.5) {
          float pat = 0.55 + 0.45 * vnoise3(spN * 34.0 + vec3(uTime * 0.22, 0.0, -uTime * 0.15));
          float addC = w * pat * 0.84;
          eventCov = max(eventCov, addC);
          customCol = mix(customCol, vec3(0.90, 0.72, 0.44), addC);
          customMix = max(customMix, addC);
        } else if (etype < 6.5) {
          float pat = 0.62 + 0.38 * vnoise3(spN * 32.0 - vec3(uTime * 0.2, uTime * 0.1, 0.0));
          float addC = w * pat * 0.88;
          eventCov = max(eventCov, addC);
          customCol = mix(customCol, vec3(0.90, 0.96, 1.0), addC);
          customMix = max(customMix, addC);
        }
      }
    }

    cov = max(cov, eventCov * mix(1.0, 0.18, farKc));
    if (cov < 0.02) discard;

    // 3 örnekli öz-gölge: güneşe doğru üç adımda yoğunluk biriktir (guaj: hafif basamaklı)
    float sh1 = cloudFieldLite(normalize(spN + uSunDir * 0.007), uTime, swM);
    float sh2 = cloudFieldLite(normalize(spN + uSunDir * 0.016), uTime, swM);
    float sh3 = cloudFieldLite(normalize(spN + uSunDir * 0.030), uTime, swM);
    float occ = (sh1 * 0.45 + sh2 * 0.35 + sh3 * 0.20) * zoomAmb;
    float lightAmt = clamp(1.0 - occ * 0.92 + (1.0 - cov) * 0.30, 0.0, 1.0);
    dSun = mix(lightAmt, floor(lightAmt * 4.0 + 0.5) / 4.0, 0.38);
  }

  float sunCos = dot(spN, uSunDir);
  float dayMask = smoothstep(-0.18, 0.22, sunCos);
  float twilight = exp(-pow((sunCos - 0.01) / 0.15, 2.0));

  float cosTheta = dot(V, -uSunDir);
  float gHG = 0.52;
  float hg = (1.0 - gHG * gHG) / (4.0 * 3.14159 * pow(max(0.05, 1.0 + gHG * gHG - 2.0 * gHG * cosTheta), 1.5));
  float silver = clamp(hg * 0.42, 0.0, 0.65) * (1.0 - cov * 0.55) * dayMask;

  vec3 sunlit = vec3(1.06, 1.01, 0.94);
  vec3 shaded = vec3(0.28, 0.38, 0.56);
  vec3 baseCol = mix(shaded, sunlit, 0.26 + 0.74 * dSun) + vec3(1.0, 0.96, 0.88) * silver;
  vec3 col = mix(baseCol, customCol, clamp(customMix, 0.0, 0.92));
  col = mix(vec3(0.06, 0.11, 0.22), col, dayMask);
  col = mix(col, vec3(1.12, 0.48, 0.22), twilight * 0.54 * cov);

  float alpha = clamp(cov * 0.92, 0.0, 0.96) * projFade * limbFade * (0.24 + 0.76 * dayMask);
  fragColor = vec4(col, alpha);
}
`;

export const ATMO_VS = `#version 300 es
precision highp float;

out vec2 vNdc;

void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vNdc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const ATMO_FS = `#version 300 es
precision highp float;

in vec2 vNdc;

uniform mat4 uInvMVP;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform float uProjMix;
uniform float uIsLight;

out vec4 fragColor;

void main() {
  float projFade = 1.0 - smoothstep(0.0, 0.38, uProjMix);
  if (projFade < 0.01) discard;

  float camAltFade = smoothstep(0.08, 0.48, length(uCamPos) - 1.0);
  if (camAltFade < 0.01) discard;

  vec4 np = uInvMVP * vec4(vNdc, -1.0, 1.0);
  vec4 fp = uInvMVP * vec4(vNdc, 1.0, 1.0);
  vec3 rd = normalize(fp.xyz / fp.w - np.xyz / np.w);
  vec3 ro = uCamPos;

  float b = dot(ro, rd);
  if (b >= 0.0) discard;
  float c2 = dot(ro, ro) - b * b;
  float dClosest = sqrt(max(0.0, c2));
  if (dClosest < 0.992 || dClosest >= 1.088) discard;

  float innerRing = exp(-max(0.0, dClosest - 0.998) / 0.0085) * smoothstep(0.992, 1.001, dClosest);
  float outerScatter = exp(-max(0.0, dClosest - 0.998) / 0.026) * smoothstep(0.992, 1.003, dClosest);
  float mieFwd = pow(max(dot(rd, uSunDir), 0.0), 6.0) * outerScatter;
  vec3 pLimb = normalize(ro - rd * b);
  float sunCos = dot(pLimb, uSunDir);
  float sunSide = smoothstep(-0.28, 0.38, sunCos);
  float twi = exp(-pow((sunCos - 0.02) / 0.16, 2.0));

  vec3 haloCol = mix(vec3(0.18, 0.54, 0.98), vec3(0.76, 0.94, 1.0), innerRing);
  haloCol += vec3(1.15, 0.52, 0.20) * twi * (0.48 * outerScatter + 0.32 * innerRing);
  haloCol += vec3(1.0, 0.86, 0.64) * mieFwd * 0.45;

  float alpha = clamp((innerRing * 0.65 + outerScatter * 0.55) * sunSide, 0.0, 1.0) * camAltFade * projFade * mix(0.90, 0.46, uIsLight);
  fragColor = vec4(haloCol * alpha, alpha);
}
`;

export const FX_LINE_VS = `#version 300 es
precision highp float;

in vec3 aSpherePos;
in vec3 aFlatPos;
in vec4 aColor;

uniform mat4 uMVP;
uniform float uProjMix;

out vec4 vColor;

void main() {
  vec3 pos = mix(aSpherePos, aFlatPos, uProjMix);
  gl_Position = uMVP * vec4(pos, 1.0);
  vColor = aColor;
}
`;

export const FX_LINE_FS = `#version 300 es
precision highp float;

in vec4 vColor;
out vec4 fragColor;

void main() {
  fragColor = vColor;
}
`;

export const FX_QUAD_VS = `#version 300 es
precision highp float;

in vec3 aSpherePos;
in vec3 aFlatPos;
in vec2 aUV;
in vec4 aColor;

uniform mat4 uMVP;
uniform float uProjMix;

out vec2 vUV;
out vec4 vColor;

void main() {
  vec3 pos = mix(aSpherePos, aFlatPos, uProjMix);
  gl_Position = uMVP * vec4(pos, 1.0);
  vUV = aUV;
  vColor = aColor;
}
`;

export const FX_QUAD_FS = `#version 300 es
precision highp float;

in vec2 vUV;
in vec4 vColor;

uniform sampler2D uFxAtlas;
uniform float uFxSharp;
out vec4 fragColor;

void main() {
  vec4 t = texture(uFxAtlas, vUV);
  float ta = mix(t.a, smoothstep(0.26, 0.46, t.a) * 0.60, uFxSharp);
  float a = ta * vColor.a;
  if (a < 0.012) discard;
  fragColor = vec4(min(t.rgb * vColor.rgb * 1.65, vec3(1.0)), a);
}
`;

export const SOLID_VS = `#version 300 es
precision highp float;

in vec3 aSpherePos;
in vec3 aFlatPos;
in vec3 aSphereNorm;
in vec3 aFlatNorm;
in vec3 aColor;

uniform mat4 uMVP;
uniform float uProjMix;

out vec3 vNorm;
out vec3 vColor;

void main() {
  vec3 pos = mix(aSpherePos, aFlatPos, uProjMix);
  vNorm = normalize(mix(aSphereNorm, aFlatNorm, uProjMix));
  vColor = aColor;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;

export const SOLID_FS = `#version 300 es
precision highp float;

in vec3 vNorm;
in vec3 vColor;

uniform vec3 uSunDir;
out vec4 fragColor;

void main() {
  float ndl = max(dot(normalize(vNorm), uSunDir), 0.0);
  float band = mix(ndl, floor(ndl * 4.0 + 0.3) / 4.0, 0.42);
  vec3 lit = vColor * (vec3(0.28, 0.36, 0.46) + vec3(0.92, 0.88, 0.78) * band);
  fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
`;

export const OVERLAY_VS = `#version 300 es
precision highp float;

in vec3 aSpherePos;
in vec3 aFlatPos;
in vec4 aColor;

uniform mat4 uMVP;
uniform float uProjMix;

out vec4 vColor;

void main() {
  vec3 pos = mix(aSpherePos, aFlatPos, uProjMix);
  gl_Position = uMVP * vec4(pos, 1.0);
  vColor = aColor;
}
`;

export const OVERLAY_FS = `#version 300 es
precision highp float;

in vec4 vColor;
out vec4 fragColor;

void main() {
  fragColor = vColor;
}
`;
