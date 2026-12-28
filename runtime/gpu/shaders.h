#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/state.h"

// HLSL for the title's shaders and for its fixed function state, per the XDK's definitions of both
namespace gpu {

enum TexKind : uint8_t { kTexNone, kTex2D, kTex3D, kTexCube };

struct TexInfo {
    uint8_t kind = kTexNone;
    uint8_t rect = 0;    // linear texture, coordinates in texels
    uint8_t shadow = 0;  // depth texture: 1 D24, 2 D16
    uint8_t flags = 0;   // kTexWide, kTexTarget; bits 0 and 1 are a backend extension's
    uint32_t sun = 0;    // kTexCrisp, kTexSun, kTexSunLight, kTexSunTwo
};
enum : uint8_t {
    kTexWide = 4,    // an upscaled target shrunk or blurred by the pass: each tap averaged over console texels
    kTexTarget = 8,  // a render target, read where the console's pixel offset puts it (DrawConstants::rtshift)
    kTexSign = 16,   // times TextureDesc::sign, bits 4 to 7
};
// TexInfo::sun
enum : uint32_t {
    kTexCrisp = 1,  // a target made larger for a silhouette laid on the world (g_boost): its alpha's edge is kept sharp
    kTexSun = 2,    // that target read by its depth (d3d::SunShadows): sunshadow() in place of its alpha
    kTexSunLight = 4,  // with kTexSun: the stage before holds the surface's baked light
    // with kTexSun: the picture is in two, what moves on the stage and the kept part of what does not at t4, read as
    // one (the nearer of the two at each texel)
    kTexSunTwo = 8,
};

struct PixelKey {
    uint32_t programmable = 0;
    // combiners, D3DPIXELSHADERDEF words as the registers hold them
    uint32_t count = 0, rgb_in[8] = {}, rgb_out[8] = {}, a_in[8] = {}, a_out[8] = {}, final_abcd = 0, final_efg = 0;
    uint32_t tex_modes = 0, dot_mapping = 0, input_texture = 0, compare_mode = 0;
    // fixed function stages: colorop, arg1, arg2, arg0, alphaop, arg1, arg2, arg0, result
    uint32_t ff[4][9] = {};
    TexInfo tex[4];
    uint32_t alphakill = 0;  // bit per stage
    uint32_t flat = 0, two_sided = 0;
    uint32_t proj = 0;       // fixed function: bit per stage sampled at coordinates divided by w
    uint32_t cutout = 0;     // fixed function: bit per stage whose filtered colour is taken from opaque texels alone
    uint32_t quad = 0;       // a screen quad: QuadHlsl
    uint32_t alphatest = 0;  // alpha test on: only then may the shader discard, which turns off early depth tests
    uint32_t variant = 0;    // ShaderHooks::PixelVariant
    bool operator==(const PixelKey& o) const;
};

uint64_t Hash(const void* p, size_t n, uint64_t h = 1469598103934665603ull);

PixelKey MakePixelKey(const State& s, const TexInfo tex[4]);

// vertex program microcode to HLSL, regs is the bit mask of v registers the draw supplies
// decode: VertexDecode per register, 4 bits each, for elements the input assembler hands over raw
std::string VertexProgramHlsl(const std::vector<uint32_t>& program, uint16_t regs, uint64_t decode = 0);
// the program reads c-37, the viewport offset that carries the XDK's half pixel screen space offset
bool ReadsViewportOffset(const std::vector<uint32_t>& program);
// true when the bound vertex program computes a texture coordinate, false when it only copies input registers to them
bool ProgramMovesTexcoords(const State& s);
// fixed function vertex state a shader is built for
struct FixedKey {
    uint32_t light = 0;    // bit 0 lighting, 1 specular, 2 local viewer, 3 normalize, then D3DMCS 2 bits each from bit 8:
                           // diffuse, specular, ambient, emissive (material when the vertex lacks that colour)
    uint32_t types = 0;    // D3DLIGHTTYPE per light, 2 bits each, 0 off
    uint32_t screen = 0;   // positions as programs on GetProjectionViewportMatrix compute them, so EQUAL passes match
    uint32_t tex[4] = {};  // per stage: coordinate set, texgen at bit 4, D3DTTFF count at bit 8, projected bit 11, set size at bit 12
};
FixedKey MakeFixedKey(const State& s);
bool ScreenPositions(const State& s);  // FixedKey::screen
std::string FixedVertexHlsl(uint16_t regs, bool pretransformed, uint64_t decode = 0, const FixedKey& f = {});
std::string PixelHlsl(const PixelKey& k);
// PixelHlsl's shader can leave a pixel out (an alpha test, an alpha kill, a clip plane stage): a draw that keeps only
// depth needs it, any other needs none
bool Discards(const PixelKey& k);
// the same from the state alone, before the draw's textures are looked up: what the key adds does not change it
bool Discards(const State& s);
// a screen quad's vertex or pixel shader: texture coordinates as the quad was drawn, before its far edges were pulled
// out, and no further out than the console's first and last pixel centres across it
std::string QuadHlsl(std::string s);
std::string QuadHlsl(std::string s, const PixelKey* k);  // k: a pixel shader's key, null for a vertex shader
// depth stored reversed (1 at the near clip, 0 at the far one) from DrawConstants::zparams, for a vertex shader
std::string ReversedDepthHlsl(std::string s);
// The pixel shader of a second draw over a surface that mirrors (d3d::Reflections), for any vertex shader made here:
// what the last frame's picture holds along each pixel's mirrored line of sight, its alpha how much of it shows.
// t0 the last frame's colour, t1 its depth as the renderer stores it (reversed), both read with Load.
std::string MirrorHlsl();
// The pixel shader of a second draw over the dome of a title's sky (d3d::Clouds), for any vertex shader made here:
// the renderer's clouds, the sun and its glow, by night the stars and the moon's glow, to be laid over the dome with
// (one, 1 - alpha).
std::string SkyHlsl();
// One draw over a scene whose sky has those clouds (d3d::CloudShade): their shadows on the world from the scene's
// depth (t0), and the sky's colour in that shade and in the occlusion's (t1). The pixel shader is main, vs draws the
// whole target; its own constants at b1, as its comment lists them; to be blended (destination colour, source
// colour): twice the product.
std::string CloudShadeHlsl(bool baked = false);
// The clouds' pattern for CloudShadeHlsl(true), made once: kCloudBakeSize texels across, two bytes each (where the
// cloud is, and its patches), repeating every kCloudBakeSpan of the pattern's own units. Bound as t3.
constexpr uint32_t kCloudBakeSize = 1024;
constexpr float kCloudBakeSpan = 64.0f;
std::vector<uint8_t> BakeCloudShade();
// a program that writes screen positions itself: the offset the console's library adds taken back out, so they land
// where fixed function and c-37 programs do
std::string UnoffsetHlsl(std::string s);
// the geometry shader that draws a point as its console pixel
std::string PointHlsl();

// HLSL a backend extension adds; the defaults write the console path
struct ShaderHooks {
    virtual ~ShaderHooks() = default;
    // the cbuffer line for DrawConstants::ext
    virtual std::string Constants() const;
    // float4 shadow(Texture2D<float> t, SamplerComparisonState s, float2 uv, float z, int fmt, float2 px, float2 size)
    virtual std::string Shadow() const;
    // what spreadtap scales a render target's colour by
    virtual std::string ReadScale(const TexInfo&) const { return "1"; }
    // a cube sampled along dir at stage i, empty for a plain sample
    virtual std::string Cube(const TexInfo&, int, const std::string&) const { return {}; }
    // after stage i's fetch
    virtual std::string Fetched(const TexInfo&, int) const { return {}; }
    // outc to the target, after the alpha test
    virtual std::string Output() const;
    // which version of its shaders a draw takes, 0 the console's; Vertex and Pixel write the others from its HLSL
    virtual uint32_t VertexVariant(const State&) const { return 0; }
    virtual uint32_t PixelVariant(const State&) const { return 0; }
    virtual std::string Vertex(std::string hlsl, uint32_t /*variant*/) const { return hlsl; }
    virtual std::string Pixel(std::string hlsl, uint32_t /*variant*/) const { return hlsl; }
};
inline const ShaderHooks* g_shader_hooks = nullptr;
inline bool g_reversed_depth = false;  // the renderer stores depth reversed: shadow compares turn r with it

// the constant buffer layout both stages share, register b1
struct DrawConstants {
    float surf[4];      // target width, height, 1 / depth scale, 0
    float fog[4];       // start, end, density, mode
    float fog_color[4];
    float misc[4];      // alpha ref, alpha func, shadow func, specular
    float pc[18][4];    // combiner c0 c1 per stage, then final c0 c1
    float tfactor[4];
    float texsize[4][4];  // width, height, then a uv shift only renderer copies from before rtshift set
    float bump[4][4];   // 00 01 10 11
    float bumpl[4][4];  // scale offset
    float wvp[16];      // fixed function
    float ext[4];       // a backend extension's, declared by ShaderHooks::Constants
    float spread[4][4]; // kTexWide: tap step in uv, taps per axis
    // fixed function, lit in view space
    float wv[16];
    float wvn[16];       // normals: inverse transpose of wv
    float tm[4][16];     // texture transforms
    float mat[5][4];     // material diffuse, ambient, specular, emissive, power
    float amb[4];        // D3DRS_AMBIENT
    float lt[8][7][4];   // per light: diffuse, specular, ambient, position range, direction falloff, attenuation, cos theta/2 phi/2
    float rtshift[4];    // per kTexTarget stage: host pixels its reads move along x and y, negative up and left
    // ReversedDepthHlsl: a w buffer's scale (0 for a z buffer), its far w, the polygon offset, an EQUAL pass's nudge
    float zparams[4];
    // State::attr; a renderer that does not fill it draws with the start values
    std::array<std::array<float, 4>, 16> attr = UnsetAttributes();
    // QuadHlsl: a quad's position inputs, least x and y then greatest; all 0 holds no read
    float quad[4] = {};
    float sun[5][4];     // kTexSun, d3d::SunShadows: from; gain, shade, bias, slope; across; up; fade
    float mirror[26][4];  // MirrorHlsl, d3d::Reflections: as its comment lists them
    float sky[10][4];     // SkyHlsl, d3d::Clouds: as its comment lists them
};

}  // namespace gpu
