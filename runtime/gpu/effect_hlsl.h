#pragma once
// The passes a title's own picture settings add over a frame, as every renderer draws them: the gun out of focus and
// depth of field while aiming, ambient occlusion, SMAA's entry points, the HDR10 picture. In HLSL: the Vulkan
// renderer has DXC make SPIR-V of it. Constants are at b1, the views at t0 to t2, a linear sampler at s0 and a point
// sampler at s1, both clamped.
#include <dxgiformat.h>

#include <cstring>
#include <string>

namespace gpu {

// The gun out of focus while aiming: run when the gun's own scene is complete, over a depth buffer that holds the gun
// alone (reversed: 0 where it is not, 1 / depth its distance in near planes). A tap's own blur decides whether it
// reaches a pixel, so the gun spreads over the sharp world behind it and the world never smears into the gun.
// p0: 1 / width, 1 / height, amount 0 to 1, the widest radius in pixels; p1: the distances of full blur and of none,
// width / height, and how far from the middle of the frame (in half heights) the blur starts when the aim point is to
// stay sharp (0: no such middle); it is whole 0.28 further out
inline constexpr const char* kGunBlurHlsl = R"(
cbuffer P : register(b1) { float4 p0; float4 p1; };
Texture2D frame : register(t0);
Texture2D<float> depth : register(t1);
SamplerState LinearSampler : register(s0);
SamplerState PointSampler : register(s1);
struct V { float4 p : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint id : SV_VertexID) {
    V o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float blur(float2 uv) {
    float d = depth.SampleLevel(PointSampler, uv, 0);
    if (d <= 0) return 0;
    float b = p0.z * saturate((p1.y - 1 / d) / (p1.y - p1.x));
    if (p1.w > 0) b *= smoothstep(p1.w, p1.w + 0.28, length((uv - 0.5) * float2(2 * p1.z, 2)));
    return b;
}
float4 gun_blur(V i) : SV_Target {
    float4 own = frame.SampleLevel(LinearSampler, i.uv, 0);
    float3 sum = own.rgb;
    float n = 1;
    const int kTaps = 24;
    for (int k = 1; k <= kTaps; k++) {
        float t = sqrt(k / float(kTaps));
        float a = k * 2.39996323;
        float2 uv = i.uv + float2(cos(a), sin(a)) * t * p0.w * p0.xy;
        float w = saturate((blur(uv) - t) * 6 + 1);
        sum += frame.SampleLevel(LinearSampler, uv, 0).rgb * w;
        n += w;
    }
    return float4(sum / n, own.a);
}
)";

// Depth of field while aiming: the sight picture in the middle of the frame stays sharp and everything around it,
// gun and world alike, goes out of focus the further from the middle it is. Run when the gun's scene is complete and
// the HUD is not yet drawn.
// p0: 1 / width, 1 / height, amount 0 to 1, the widest radius in pixels; p1: width / height, and the distances from
// the middle (in half heights) where the blur starts and where it is whole
inline constexpr const char* kDofHlsl = R"(
cbuffer P : register(b1) { float4 p0; float4 p1; };
Texture2D frame : register(t0);
SamplerState LinearSampler : register(s0);
struct V { float4 p : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint id : SV_VertexID) {
    V o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float4 dof(V i) : SV_Target {
    float4 own = frame.SampleLevel(LinearSampler, i.uv, 0);
    float2 from = (i.uv - 0.5) * float2(2 * p1.x, 2);
    float blur = p0.z * smoothstep(p1.y, p1.z, length(from));
    if (blur <= 0.001) return own;
    float3 sum = own.rgb;
    const int kTaps = 32;
    for (int k = 1; k <= kTaps; k++) {
        float t = sqrt(k / float(kTaps));
        float a = k * 2.39996323;
        sum += frame.SampleLevel(LinearSampler, i.uv + float2(cos(a), sin(a)) * t * blur * p0.w * p0.xy, 0).rgb;
    }
    return float4(sum / (kTaps + 1), own.a);
}
)";

// Ambient occlusion (d3d::Occlusion, a Clear with kClearOcclusion): from the scene's depth an occlusion pass, then a
// blur across and one down that multiplies it into the colour.
// The sky is far: a pixel's samples there span less than one pixel and it stays lit
inline constexpr const char* kAoHlsl = R"(
cbuffer A : register(b1) { float4 proj; float4 zp; float4 vp; float4 opt; float4 fog; float4 fogcolor; };
// the depth as the renderer stores it: reversed, 1 at the near clip, so near 0 over most of a scene
Texture2D<float> depth : register(t0);
float Raw(int2 p) { return depth.Load(int3(p, 0)); }
Texture2D<float2> ao : register(t1);
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
}
// view space position of a pixel. proj: 1 / scale xy, centre xy; zp: z = x / (y - stored depth); vp: viewport in pixels
float3 View(float2 px) {
    int2 p = clamp(int2(px), int2(vp.xy), int2(vp.xy + vp.zw) - 1);
    float z = zp.x / (zp.y - Raw(p));
    float2 ndc = (p + 0.5 - vp.xy) / vp.zw * float2(2, -2) + float2(-1, 1);
    return float3((ndc - proj.zw) * proj.xy * z, z);
}
// the pixels beside a pixel, left, right, up and down: read once for its normal and for Thin
struct Sides { float3 l, r, u, d; };
Sides Beside(float2 pos) {
    Sides q;
    q.l = View(pos - float2(1, 0));
    q.r = View(pos + float2(1, 0));
    q.u = View(pos - float2(0, 1));
    q.d = View(pos + float2(0, 1));
    return q;
}
// a pixel's view z alone
float Deep(float2 px) {
    int2 p = clamp(int2(px), int2(vp.xy), int2(vp.xy + vp.zw) - 1);
    return zp.x / (zp.y - Raw(p));
}
// normal from the nearer neighbour each way: no bend over depth edges
float3 Normal(Sides q, float3 c) {
    float3 dx = abs(q.r.z - c.z) < abs(c.z - q.l.z) ? q.r - c : c - q.l;
    float3 dy = abs(q.d.z - c.z) < abs(c.z - q.u.z) ? q.d - c : c - q.u;
    return normalize(cross(dx, dy));
}
// 1 on a thing a few pixels thin that stands in front of what is behind it on both sides: a blade of grass, a wire.
// Its normal from the depth is noise and everything about it reads as an occluder, so it is left unshaded.
// The pixels one away are the normal's, the pixels two away are read here.
float Thin(float2 pos, Sides q, float3 c) {
    float x = max(min(q.l.z, q.r.z), min(Deep(pos - float2(2, 0)), Deep(pos + float2(2, 0)))) - c.z;
    float y = max(min(q.u.z, q.d.z), min(Deep(pos - float2(0, 2)), Deep(pos + float2(0, 2)))) - c.z;
    float m = max(0, max(x, y));
    return saturate(m / max(c.z * 0.01, 1e-4) - 1);
}
// A sample's reach: one nearer the eye than the pixel counts as twice as far, so a thin thing in front (grass, a
// post) throws less shade on what is behind it.
float3 Reach(float3 d) { return float3(d.xy, d.z < 0 ? d.z * 2 : d.z); }
// 0 for a sample that rises less than 8% of the radius above the pixel's surface, 1 from twice that: a decal laid
// just over the ground (a shell crater) is a step that small, and shaded the ground along its whole edge.
// R is the radius in use: near the eye it is cut to what the pass may span, and a step measured by the whole
// radius was then more than any sample could rise, so nothing near was shaded (lying prone, all the ground in view).
float Rise(float h, float R) { return saturate(h / max(sqrt(opt.x * R) * 0.08, 1e-4) - 1); }
static const float kDither[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
// opt: world radius, most pixels it may span; out: occlusion, view z
// 12 samples on a spiral, turned by the pixel's place in a 4 x 4 pattern that the blur passes average: 16 gave the
// same shade for a third more reads
float2 occlusion(float4 pos : SV_Position) : SV_Target {
    float3 c = View(pos.xy);
    float2 rad = opt.x * 0.5 * vp.zw / (proj.xy * c.z);
    float span = max(rad.x, rad.y);
    if (span < 1) return float2(1, c.z);
    Sides q = Beside(pos.xy);
    float3 n = Normal(q, c);
    float k = min(1, opt.y / span);
    float R = opt.x * k;
    int2 cell = int2(pos.xy) & 3;
    float turn = kDither[cell.y * 4 + cell.x] * (6.2831853 / 16);
    float a = 0;
    for (int i = 0; i < 12; i++) {
        float f = (i + 0.5) / 12;
        float t = i * 2.3999632 + turn;
        float3 v = (View(pos.xy + float2(cos(t), sin(t)) * rad * (k * f)) - c) / R;
        float3 rv = Reach(v);
        float vv = dot(rv, rv);
        float w = max(1 - vv, 0);
        a += w * w * w * max((dot(v, n) - 0.05) / (vv + 0.01), 0) * Rise(dot(v, n) * R, R);
    }
    return float2(lerp(max(1 - a / 3, 0), 1, Thin(pos.xy, q, c)), c.z);
}
static const float kHalfPi = 1.5707963;
// GTAO (Jimenez 2016) at XeGTAO's high preset: 3 slices, 3 steps a side, squared step spread, falloff over the outer
// 61.5% of the radius, power 2.2. Per slice the highest horizon each side, the visible arc between integrated against
// the normal projected into the slice
float2 gtao(float4 pos : SV_Position) : SV_Target {
    float3 c = View(pos.xy);
    float2 rad = opt.x * 0.5 * vp.zw / (proj.xy * c.z);
    float span = max(rad.x, rad.y);
    if (span < 1) return float2(1, c.z);
    Sides q = Beside(pos.xy);
    float3 n = Normal(q, c);
    float3 v = normalize(-c);
    float k = min(1, opt.y / span);
    float R = opt.x * k;
    int2 cell = int2(pos.xy) & 3;
    float slice_noise = kDither[cell.y * 4 + cell.x] / 16;
    float step_noise = kDither[cell.x * 4 + cell.y] / 16;
    float vis = 0;
    for (int s = 0; s < 3; s++) {
        float phi = (s + slice_noise) * (kHalfPi * 2 / 3);
        float3 dir = float3(cos(phi), sin(phi), 0);
        // in pixels; screen y runs down, view y up
        float2 omega = float2(dir.x, -dir.y) * rad * k;
        float3 ortho = dir - dot(dir, v) * v;
        float3 axis = normalize(cross(ortho, v));
        float3 pn = n - axis * dot(n, axis);
        float pn_len = max(length(pn), 1e-4);
        float cos_n = saturate(dot(pn, v) / pn_len);
        float an = sign(dot(ortho, pn)) * acos(cos_n);
        // x: the +omega side, y: the -omega side; lowest is flat along the slice's tangent
        float2 low = float2(cos(an + kHalfPi), cos(an - kHalfPi));
        float2 hc = low;
        for (int j = 0; j < 3; j++) {
            float f = (j + step_noise) / 3;
            // at least 1.3 pixels out, off the centre pixel
            float2 off = omega * (f * f + 1.3 / length(omega));
            float3 d0 = View(pos.xy + off) - c;
            float3 d1 = View(pos.xy - off) - c;
            float2 len = max(float2(length(d0), length(d1)), 1e-4);
            float2 reach = float2(length(Reach(d0)), length(Reach(d1)));
            float2 w = saturate((R - reach) / (R * 0.615)) * float2(Rise(dot(d0, n), R), Rise(dot(d1, n), R));
            float2 sc = float2(dot(d0, v), dot(d1, v)) / len;
            hc = max(hc, lerp(low, sc, w));
        }
        float h0 = an + clamp(-acos(hc.y) - an, -kHalfPi, kHalfPi);
        float h1 = an + clamp(acos(hc.x) - an, -kHalfPi, kHalfPi);
        float sin_n = sin(an);
        float arc0 = (cos_n + 2 * h0 * sin_n - cos(2 * h0 - an)) / 4;
        float arc1 = (cos_n + 2 * h1 * sin_n - cos(2 * h1 - an)) / 4;
        vis += pn_len * (arc0 + arc1);
    }
    return float2(lerp(pow(saturate(vis / 3), 2.2), 1, Thin(pos.xy, q, c)), c.z);
}
// opt.zw: step; 5 taps average the 4 pixel dither, depth edges left out
float Smooth(float2 pos, out float z) {
    int2 p = int2(pos);
    int2 lo = int2(vp.xy);
    int2 hi = int2(vp.xy + vp.zw) - 1;
    z = ao.Load(int3(p, 0)).y;
    float sum = 0;
    float n = 0;
    for (int i = -2; i <= 2; i++) {
        float2 s = ao.Load(int3(clamp(p + i * int2(opt.zw), lo, hi), 0));
        float w = (abs(i) == 2 ? 0.5 : 1) * saturate(2 - abs(s.y - z) / (z * 0.02));
        sum += s.x * w;
        n += w;
    }
    return sum / n;
}
float2 occlusion_blur(float4 pos : SV_Position) : SV_Target {
    float z;
    float a = Smooth(pos.xy, z);
    return float2(a, z);
}
// the fog is already drawn: only the scene share under it is occluded, blended as colour * a + rgb
float4 occlusion_apply(float4 pos : SV_Position) : SV_Target {
    float z;
    float a = pow(saturate(Smooth(pos.xy, z)), fog.w);  // fog.w: the title's strength
    float fogged = min(saturate(fog.x * z + fog.y), fog.z);
    return float4(fogcolor.rgb * fogged * (1 - a), a);
}
)";
// The last pass where the title gave the view's place in the shadow picture (d3d::SunOcclusion): kAoHlsl with four
// more constants (kAoSunConstants) and this after it. A text of its own, so the passes above stay as they were
// compiled, and if this one does not compile the plain last pass is used.
inline constexpr const char* kAoConstantsEnd = "float4 fogcolor; };";
inline constexpr const char* kAoSunConstants = "float4 fogcolor; float4 sunu; float4 sunv; float4 sunz; float4 sunk; };";
inline constexpr const char* kAoSunHlsl = R"(
// the shadow picture's depth (d3d::SunShadows), stored reversed
Texture2D<float> sundepth : register(t2);
#ifdef SUN_TWO
// its kept part, where the picture is in two (kTexSunTwo): the nearer of the two at each texel
Texture2D<float> sunkept : register(t3);
#endif
// 1 where the sun reaches the pixel, from the shadow picture's depth: 3 x 3 texels 2 apart. sunu, sunv, sunz: the
// view to the picture's u, v and depth; sunk: the share of the shade kept in the sun, the bias. 0 outside the picture,
// coming in over a twentieth of it from its edges and far end.
float Sunlit(float2 pos) {
    float4 c = float4(View(pos), 1);
    float3 p = float3(dot(c, sunu), dot(c, sunv), dot(c, sunz));
    if (any(p.xy <= 0) || any(p.xy >= 1) || !(p.z > 0 && p.z < 1)) return 0;
    float w, h;
    sundepth.GetDimensions(w, h);
    int2 at = int2(p.xy * float2(w, h));
    int2 most = int2(w, h) - 1;
    float limit = 1 - p.z + sunk.y;
    float open = 0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int3 tap = int3(clamp(at + int2(x, y) * 2, int2(0, 0), most), 0);
            float held = sundepth.Load(tap);
#ifdef SUN_TWO
            held = max(held, sunkept.Load(tap));
#endif
            if (held <= limit) open += 1;
        }
    }
    float2 e = min(p.xy, 1 - p.xy);
    return open / 9 * saturate(min(min(e.x, e.y), 1 - p.z) * 20);
}
float4 occlusion_apply_sun(float4 pos : SV_Position) : SV_Target {
    float z;
    float a = pow(saturate(Smooth(pos.xy, z)), fog.w);  // fog.w: the title's strength
    a = 1 - (1 - a) * lerp(1, sunk.x, Sunlit(pos.xy));    // in the sun, sunk.x of the shade
    float fogged = min(saturate(fog.x * z + fog.y), fog.z);
    return float4(fogcolor.rgb * fogged * (1 - a), a);
}
)";
// What the title holds near the eye, alone in its depth (d3d::OcclusionNear: a gun and the hands on it): kAoHlsl with
// this first pass after it. A text of its own, as the sun's part is: the other passes stay as they were compiled, and
// if this one does not compile the plain first pass is used. Such a model
// is a few large flat sides: a normal worked out from the depth is one per side, and shading by it drew the hands'
// sides as patches with lines between them and left the gun bare. So no normal here. Samples are taken in pairs, one
// each side of the pixel along a line through it, and each gives the angle it rises toward the eye. On a flat
// surface, however it is turned, the two angles cancel; where the surface is hollow between the two (a hand on a
// stock, a sight on its base) they add up to how far the hollow is closed, and that is the shade. 6 lines, 4 pairs
// on each, turned and shifted by the pixel's place in the 4 x 4 pattern (4 lines left faint spokes). opt.y is
// doubled: held this near, the radius spans much of the view. Where nothing is drawn nothing is read, so the pass
// costs by how much of the view the thing fills.
inline constexpr const char* kAoNearHlsl = R"(
static const float kNearFlat = 0.2;  // radians closed that still count as flat: the bends between a model's sides
float2 occlusion_near(float4 pos : SV_Position) : SV_Target {
    float3 c = View(pos.xy);
    if (c.z > 0.98 * zp.x / zp.y) return float2(1, c.z);  // the cleared depth: nothing drawn here
    float2 rad = opt.x * 0.5 * vp.zw / (proj.xy * c.z);
    float k = min(1, opt.y * 2 / max(rad.x, rad.y));
    float R = opt.x * k;
    float3 v = normalize(-c);
    int2 cell = int2(pos.xy) & 3;
    float slice_noise = kDither[cell.y * 4 + cell.x] / 16;
    float step_noise = kDither[cell.x * 4 + cell.y] / 16;
    // how far each way the view reaches from the pixel: a pair is drawn in so both its samples are in the view
    float2 room = min(pos.xy - vp.xy, vp.xy + vp.zw - pos.xy);
    float shade = 0;
    for (int s = 0; s < 6; s++) {
        float phi = (s + slice_noise) * (kHalfPi / 3);
        float2 omega = float2(cos(phi), -sin(phi)) * rad * k;
        float2 fit = room / max(abs(omega), 1e-3);
        omega *= min(1, min(fit.x, fit.y));
        float lo = 2.5 / max(length(omega), 2.5);
        float closed = 0;
        for (int j = 0; j < 4; j++) {
            float f = (j + step_noise) / 4;
            float2 off = omega * lerp(lo, 1, f * f);
            float3 d0 = View(pos.xy + off) - c;
            float3 d1 = View(pos.xy - off) - c;
            float2 len = max(float2(length(d0), length(d1)), 1e-4);
            float2 up = float2(dot(d0, v), dot(d1, v)) / len;
            // the nearer of the two is what stands over the pixel: it counts less the farther off it is
            float w = saturate(2 - 2 * (up.x > up.y ? len.x : len.y) / R);
            closed = max(closed, (asin(clamp(up.x, -1, 1)) + asin(clamp(up.y, -1, 1)) - kNearFlat) * w);
        }
        shade += saturate(closed / (kHalfPi * 2 - kNearFlat));
    }
    return float2(1 - shade / 6, c.z);
}
)";
inline const std::string& AoNearHlsl() {
    static const std::string text = std::string(kAoHlsl) + kAoNearHlsl;
    return text;
}
// kAoHlsl, or with the sun's part, or that with the shadow picture in two
inline const std::string& AoHlsl(bool sun, bool two = false) {
    static const std::string plain = kAoHlsl;
    static const std::string with = [] {
        std::string t = kAoHlsl;
        size_t at = t.find(kAoConstantsEnd);
        if (at != std::string::npos) t.replace(at, std::strlen(kAoConstantsEnd), kAoSunConstants);
        return t + kAoSunHlsl;
    }();
    static const std::string with_two = "#define SUN_TWO 1\n" + with;
    return sun ? (two ? with_two : with) : plain;
}
constexpr int kAoTargets = 2;
constexpr int kAoConstants = 40;  // kAoHlsl's b1, and kAoSunConstants after it
constexpr DXGI_FORMAT kAoFormat = DXGI_FORMAT_R16G16_FLOAT;
constexpr float kAoMaxSpan = 0.15f;  // of the view's height, the most one pixel's samples may cover
// kAoHlsl's opt.zw: the pass's blur step
constexpr int kAoStepX = 14;
constexpr int kAoStepY = 15;

inline constexpr const char* kSmaaConfig = R"(
cbuffer P : register(b1) { float4 metrics; };
#define SMAA_RT_METRICS metrics
#define SMAA_CUSTOM_SL
#define SMAA_THRESHOLD 0.05
#define SMAA_MAX_SEARCH_STEPS 16
#define SMAA_MAX_SEARCH_STEPS_DIAG 8
#define SMAA_CORNER_ROUNDING 25
SamplerState LinearSampler : register(s0);
SamplerState PointSampler : register(s1);
#define SMAATexture2D(tex) Texture2D tex
#define SMAATexturePass2D(tex) tex
#define SMAASampleLevelZero(tex, coord) tex.SampleLevel(LinearSampler, coord, 0)
#define SMAASampleLevelZeroPoint(tex, coord) tex.SampleLevel(PointSampler, coord, 0)
#define SMAASampleLevelZeroOffset(tex, coord, offset) tex.SampleLevel(LinearSampler, coord, 0, offset)
#define SMAASample(tex, coord) tex.Sample(LinearSampler, coord)
#define SMAASamplePoint(tex, coord) tex.Sample(PointSampler, coord)
#define SMAASampleOffset(tex, coord, offset) tex.Sample(LinearSampler, coord, offset)
#define SMAAGather(tex, coord) tex.Gather(LinearSampler, coord, 0)
#define SMAA_FLATTEN [flatten]
#define SMAA_BRANCH [branch]
)";

// after kSmaaHlsl: edges from the frame's luma, blend weights from edges, area and search, then the frame blended
inline constexpr const char* kSmaaPasses = R"(
Texture2D tex0 : register(t0);
Texture2D tex1 : register(t1);
Texture2D tex2 : register(t2);
struct SmaaEdgeV { float4 p : SV_Position; float2 uv : TEXCOORD0; float4 o[3] : TEXCOORD1; };
struct SmaaWeightV { float4 p : SV_Position; float2 uv : TEXCOORD0; float2 pix : TEXCOORD1; float4 o[3] : TEXCOORD2; };
struct SmaaBlendV { float4 p : SV_Position; float2 uv : TEXCOORD0; float4 o : TEXCOORD1; };
float4 corner(uint id, out float2 uv) {
    uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
SmaaEdgeV vs_edges(uint id : SV_VertexID) {
    SmaaEdgeV o;
    o.p = corner(id, o.uv);
    SMAAEdgeDetectionVS(o.uv, o.o);
    return o;
}
SmaaWeightV vs_weights(uint id : SV_VertexID) {
    SmaaWeightV o;
    o.p = corner(id, o.uv);
    SMAABlendingWeightCalculationVS(o.uv, o.pix, o.o);
    return o;
}
SmaaBlendV vs_blend(uint id : SV_VertexID) {
    SmaaBlendV o;
    o.p = corner(id, o.uv);
    SMAANeighborhoodBlendingVS(o.uv, o.o);
    return o;
}
float4 smaa_edges(SmaaEdgeV i) : SV_Target { return float4(SMAALumaEdgeDetectionPS(i.uv, i.o, tex0), 0, 0); }
float4 smaa_weights(SmaaWeightV i) : SV_Target { return SMAABlendingWeightCalculationPS(i.uv, i.pix, i.o, tex0, tex1, tex2, 0); }
float4 smaa_blend(SmaaBlendV i) : SV_Target { return SMAANeighborhoodBlendingPS(i.uv, i.o, tex0, tex1); }
)";
constexpr int kSmaaTargets = 3;

// HDR10 output. Nothing the title draws is over SDR white, so the highlights are made: the 3D scene's brightest
// part is stretched towards the display's peak (expand), and everything else is shown as an SDR screen shows it, white
// at paper white. The HUD, the menus and movies are part of that everything else.
inline constexpr const char* kHdrHlsl = R"(
cbuffer P : register(b1) { float4 p0; float4 p1; };
Texture2D frame : register(t0);
Texture2D other : register(t1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = t;
    return o;
}
// The frame as it is shown and, in other, the 3D scene as it was before the HUD was drawn over it, both the frame's
// size. Alpha tells the two apart for hdr10: 0 where the frame still is the scene, 1 where something was drawn over
// it. SMAA has moved an edge by a pixel at most, so the scene's pixel is taken with the eight around it.
// p0: the difference that still is the scene, the range over which it stops being it, the frame's width and height
float4 hdr_mix(O i) : SV_Target {
    int2 px = int2(i.p.xy);
    int2 last = int2(p0.zw) - 1;
    float3 c = frame.Load(int3(px, 0)).rgb;
    float3 lo = 1, hi = 0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float3 s = other.Load(int3(clamp(px + int2(x, y), int2(0, 0), last), 0)).rgb;
            lo = min(lo, s);
            hi = max(hi, s);
        }
    }
    float3 d = max(max(lo - c, c - hi), 0);
    return float4(c, saturate((max(d.r, max(d.g, d.b)) - p0.x) / p0.y));
}
static const float3 kLum = float3(0.2126, 0.7152, 0.0722);
static const float3x3 k709To2020 = {0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.0880, 0.8956};
static const float kKnee = 0.45;  // of SDR white, in light: the scene under it is as the SDR picture has it
static const float kDark = 0.18;  // and the shadows are what is under this
// gamma 2.2 as SDR monitors show it; sRGB's linear toe lifts the darks
float3 to_linear(float3 c) {
    return pow(max(c, 0), 2.2);
}
// the black level: what is darker than kDark goes by the power e (1 leaves it), easing in so nothing steps at kDark
float3 shadows(float3 c, float e) {
    float r = dot(c, kLum) / kDark;
    if (r <= 0 || r >= 1) return c;
    return c * pow(r, (e - 1) * (1 - r) * (1 - r));
}
// the highlights: one gain for the three channels, so hues keep; nothing under kKnee, white reaches most
float3 expand(float3 c, float most) {
    float v = lerp(dot(c, kLum), max(c.r, max(c.g, c.b)), 0.5);
    float t = saturate((v - kKnee) / (1 - kKnee));
    return c * (1 + (most - 1) * t * t);
}
float3 pq(float3 nits) {
    float3 y = pow(saturate(nits / 10000), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375);
}
float noise(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}
// frame: the picture in the window (alpha from hdr_mix, 1 where there was no scene); other: the panel drawn over it,
// its colour multiplied by its alpha.
// p0: paper white and the peak in nits, the shadows' power
// p1: a test patch (left, top, right, bottom in pixels; none when right is not past left)
float4 hdr10(O i) : SV_Target {
    int3 px = int3(i.p.xy, 0);
    float4 f = frame.Load(px);
    float3 c = shadows(to_linear(f.rgb), p0.z);
    c = lerp(expand(c, max(p0.y / p0.x, 1)), c, f.a);
    float4 u = other.Load(px);
    // the panel goes over the frame as it does on an SDR screen, where the two are mixed as they are stored
    if (u.a > 0) c = pow(lerp(pow(c, 1 / 2.2), saturate(u.rgb / u.a), u.a), 2.2);
    float3 nits = min(c * p0.x, p0.y);
    return float4(pq(mul(k709To2020, nits)) + (noise(i.p.xy) - 0.5) / 1023, 1);
}
)";

}  // namespace gpu
