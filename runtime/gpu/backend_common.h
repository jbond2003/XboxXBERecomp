#pragma once
// What the Direct3D backends share: formats and sizes, guest state read into draw constants and pipeline keys,
// target bookkeeping, the perf diagnostic
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3dcommon.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/diag.h"
#include "gpu/backend.h"
#include "gpu/pass_hlsl.h"
#include "gpu/shaders.h"
#include "gpu/target.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"

namespace gpu {

constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;

// perf diagnostic: where a frame's time goes, logged once a second with diag::Perf
using PerfClock = std::chrono::steady_clock;
double PerfMs(PerfClock::time_point t);

struct Perf {
    // milliseconds
    double draw = 0;
    double assemble = 0;
    double bind = 0;
    double sig = 0;
    double texup = 0;
    double compile = 0;
    double clear = 0;
    double copy = 0;
    double present = 0;
    double wait = 0;
    double swap = 0;
    double sync = 0;
    // counts and bytes
    uint64_t draws = 0;
    uint64_t verts = 0;
    uint64_t upload = 0;
    uint64_t overflow = 0;
    uint64_t sigs = 0;
    uint64_t sig_bytes = 0;
    uint64_t texups = 0;
    uint64_t texup_bytes = 0;
    uint64_t newtex = 0;
    uint64_t targets = 0;
    uint64_t rtups = 0;
    uint64_t shrinks = 0;
    uint64_t syncs = 0;
    uint64_t psos = 0;
    uint64_t shaders = 0;
    uint64_t raw = 0;
    uint64_t lates = 0;
};

extern Perf g_perf;
struct PerfScope {
    double& acc;
    bool on = diag::Perf();
    PerfClock::time_point t = on ? PerfClock::now() : PerfClock::time_point{};
    ~PerfScope() {
        if (on) acc += PerfMs(t);
    }
};

// Depth is reversed in a 32 bit float buffer: 1 at the near clip, 0 at the far one, where a float keeps its finest
// steps; a 24 bit buffer storing z / w lost the steps that told distant surfaces apart
constexpr DXGI_FORMAT kDepthTypeless = DXGI_FORMAT_R32G8X24_TYPELESS;
constexpr DXGI_FORMAT kDepthFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
constexpr DXGI_FORMAT kDepthRead = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
constexpr float kDepthFar = 0;

// Windows HDR: an HDR10 swap chain shows SDR as Windows does; SDR white in nits when Windows can't tell
constexpr DXGI_FORMAT kHdr10Format = DXGI_FORMAT_R10G10B10A2_UNORM;
constexpr float kDefaultPaperNits = 200.0f;
// the HDR setting (app::Settings::hdr): the peak when neither the display nor the setting tells, and the most a
// display is believed to reach
constexpr float kDefaultPeakNits = 1000;
constexpr float kMaxDisplayPeak = 4000;

// D3DBLEND, the console uses GL values
constexpr uint32_t kBlendDestColor = 0x306;  // D3DBLEND_DESTCOLOR

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];  // per register: DXGI format, buffer << 8, offset << 16
    uint32_t blend;
    uint32_t src;
    uint32_t dst;
    uint32_t op;
    uint32_t wmask;
    uint32_t zen;
    uint32_t zwrite;
    uint32_t zfunc;
    uint32_t sten;
    uint32_t sfunc;
    uint32_t smask;
    uint32_t swmask;
    uint32_t sfail;
    uint32_t szfail;
    uint32_t spass;
    uint32_t cull;
    uint32_t ccw;
    uint32_t fill;
    int32_t zbias;
    float zslope;
    uint32_t rtfmt;
    uint32_t sprite;  // DrawShaders::sprite
    uint32_t msaa;    // samples of a multisampled target, 0 without
    uint32_t sun;     // drawn into the shadow picture with its depth
};

// Blit's settings past the source and its rectangle
struct BlitOptions {
    bool gamma = false;       // through the gamma lookup
    bool alpha = false;       // the source's alpha, else 1
    uint32_t taps = 1;        // n x n box filter per pixel
    float mul = 1;            // colour scale
    DXGI_FORMAT rtv = kBgra;  // the target's format
    bool over = false;        // premultiplied over the target, which keeps its alpha
    uint32_t samples = 1;     // the target's
};

// the last targets EnsureTarget and FindTarget marked used, so target_used_ is written once a frame each
struct UsedTarget {
    uint32_t data = 0;
    uint64_t frame = UINT64_MAX;
};

// a draw's shaders: what they are made from, their cache keys, the hashes Compile returned and the compiled blobs
struct DrawShaders {
    bool prog = false;  // a vertex program, else the fixed function pipeline
    bool quad = false;
    bool fixed_transform = false;  // fixed function on untransformed vertices: the shader reads matrices and lights
    bool sprite = false;           // a program's points drawn as point sprites (SpriteHlsl)
    FixedKey fk;
    uint64_t vkey = 0;
    uint64_t vh = 0;
    uint64_t pkey = 0;
    uint64_t ph = 0;
    ID3DBlob* vs_code = nullptr;
    ID3DBlob* ps_code = nullptr;
    bool vs_late = false;  // no code yet: left for the threads (LateShader)
    bool ps_late = false;
};

// A shader no session has compiled, of a draw that can wait for it (a backend's CanWait): its source, until one of
// the threads has compiled it for a pipeline, or a draw that can't wait has. Whoever asks first does the work, under
// `lock`, so it is done once.
struct LateShader {
    uint64_t hash = 0;  // Compile's, or ShaderHash
    std::string src;
    const char* entry = nullptr;
    const char* profile = nullptr;
    std::mutex lock;
    bool tried = false;     // under lock
    Microsoft::WRL::ComPtr<ID3DBlob> code;  // under lock: none once tried when it does not compile
};

// the render target's console size in pixels, or the depth buffer's without one
struct GuestExtent {
    uint32_t w;
    uint32_t h;
};

// what the constants and the pixel shader read of a draw's four texture stages
struct StageInfo {
    TexInfo info[4];
    bool rt[4] = {};            // stage samples a render target
    bool smooth[4] = {};        // a target made larger (g_boost): read between its texels whatever the title's filter
    float k[4] = {1, 1, 1, 1};  // Extension::Sample's k
    float wide[4] = {};         // host texels per console texel of a target read into a smaller one, 0 otherwise
    bool mirror = false;        // stage 0's texture is one the title marked as mirroring (texture_override::kMirror)
    bool sky = false;           // or as the dome of its sky (kSky)
    bool sky_layer = false;     // or as a layer of its sky the renderer's clouds stand in for (kSkyLayer)
};

// a smaller depth surface's console size, above the address bits
constexpr int kKeyWidthShift = 34;
constexpr int kKeyHeightShift = 48;

constexpr uint32_t kFillWireframe = 0x1B01;  // D3DFILL_WIREFRAME

constexpr float kUpscaledMin = 1.01f;  // host texels per console texel past rounding: the target is upscaled

// a P8 texture's palette: its colours, their address (part of the texture's key) and their hash, all 0 without one
struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

// D3DTEXF: 1 point, 2 linear, 3 anisotropic
constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;
// D3DTADDRESS values the samplers test
constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;

constexpr uint32_t kQuadVertices = 6;  // a quad drawn as two triangles

constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

struct GuestRect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
};

struct GuestPoint {
    int32_t x;
    int32_t y;
};

// a drawn copy's rect in guest pixels: the source corners and where it lands
struct DrawnRect {
    float x0 = 0;
    float y0 = 0;
    float x1 = 0;
    float y1 = 0;
    float dx = 0;
    float dy = 0;
};

// a drawn copy's taps round down a ratio a hair over a whole number
constexpr float kTapsSlack = 1e-3f;

// ramp_ holds the red, green and blue ramps, 256 entries each
constexpr int kRampRed = 0;
constexpr int kRampGreen = 256;
constexpr int kRampBlue = 512;

// diagnostics
bool CaptureOn();  // F3 captures only with diag::CaptureDir set
void LogPerf();    // once a second with diag::Perf

// guest values
float Bits(uint32_t v);
void Color(uint32_t argb, float* o);
// D3DCMP_NEVER 0x200 to D3DCMP_ALWAYS 0x207 as Direct3D 11 and 12 number them, from 1
uint32_t CmpFunc(uint32_t v);
DXGI_FORMAT HostFormat(Host h);
uint8_t ShadowDepthKind(uint32_t format);
uint32_t GuestPitch(uint32_t width);
uint32_t SimpleState(const State& s, uint32_t method);
TexKind TextureKind(const TextureDesc& d);
void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette);

// targets
uint64_t MemSig(uint32_t data, uint32_t total);
bool Changed(const TargetBase& t);
bool LatchCpuWrite(TargetBase& t);
std::vector<uint8_t> LatchCpuChanges(TargetBase& t);
uint64_t TargetMapKey(uint32_t data, bool depth);
RECT ScaledRect(const TargetBase& t, int x0, int y0, int x1, int y1);
RECT ViewportScissorRect(const State& s, uint32_t gw, float w, float h);

// shaders and pipeline keys
DrawShaders ClassifyShaders(const State& s, const Assembled& a, uint32_t count);
void EnsureProgramHash(const State& s);
uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh);
std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh);
std::string SpriteHlsl();
void KeyBlend(const State& s, PsoKey& k);
void KeyDepthStencil(const State& s, const Assembled& a, const TargetBase* ds, PsoKey& k);
void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k);
bool UnitTexcoords(const Assembled& a);
bool ReadsUnitTexcoords(const State& s, const Assembled& a);
bool AnyStageWraps(const State& s);
D3D_PRIMITIVE_TOPOLOGY PrimitiveTopology(const Assembled& a);
bool SpriteOnStage3(const State& s, uint32_t prim);
State SpriteStageZero(const State& s);

// draw constants
void FillSurfaceConstants(const State& s, GuestExtent size, DrawConstants& c);
void FillFogConstants(const State& s, bool vertex_program, DrawConstants& c);
void FillCombinerConstants(const State& s, DrawConstants& c);
void FillDepthConstants(const State& s, const DrawShaders& sh, const PsoKey& k, DrawConstants& c);
// target_scale: host pixels per console pixel of the bound target
float RenderTargetShift(const State& s, const DrawShaders& sh, float target_scale);
// rt_shift: RenderTargetShift, for the stages that read a target
void FillTextureConstants(const State& s, const StageInfo& stages, float rt_shift, DrawConstants& c);
void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c);
void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c);

// CopyRects' guest lists
GuestRect ReadGuestRect(uint32_t rects, uint32_t i);
GuestPoint ReadGuestPoint(uint32_t points, uint32_t i);
DrawnRect ReadDrawnRect(uint32_t src_rects, uint32_t dst_points, uint32_t i);
UINT ScaleUnsigned(int32_t v, float sc);

// one F3 frame capture: every draw in a text file, each target as the frame leaves it, the textures it read
struct CaptureLog {
    FILE* file = nullptr;
    std::filesystem::path dir;
    uint32_t i = 0;   // the next line's number
    uint32_t rt = 0;  // surface data of the target the frame is drawing to
    std::unordered_set<uint32_t> seen;     // textures saved
    std::unordered_set<uint64_t> shaders;  // shaders written
};
// a draw as its capture line has it: ds the depth surface bound, 0 without
struct DrawCall {
    uint32_t prim;
    uint32_t count;
    uint32_t ds;
};
void StartCapture(CaptureLog& cap);
// the draw's state, without its newline: the backend adds its textures, EndDrawLine ends it
void WriteDrawLine(CaptureLog& cap, const State& s, const DrawCall& d, const PsoKey& k, const DrawConstants& c);
void EndDrawLine(CaptureLog& cap, const State& s, const Assembled& a, uint32_t count, const DrawConstants& c);
void CaptureShaders(CaptureLog& cap, const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk);
// BGRA rows w x h as name.bmp
void WriteBmp(const CaptureLog& cap, const char* name, const std::vector<uint8_t>& px, uint32_t w, uint32_t h);

// The frame as the picture in a window (or a target) of w by h pixels: where it is shown, and the part of it shown as
// its corner and size in fractions of the frame. 16:9 when the console reports a widescreen display, else 4:3; wider
// when the title draws its frame for that (app::ShownShape); a band of the frame when the title shows only that
// (app::FrameBandView)
struct FramePlace {
    float x, y, w, h;
    float uv[4];
};
FramePlace PlaceFrame(float w, float h);

// Backend::HoldFrame's bookkeeping: presents show the last picture drawn until the title draws again
struct FrameHold {
    bool drew = false;     // the frame had a draw, a clear or a copy
    bool on = false, pending = false;
    uint64_t from = 0;
    uint32_t shown = 0;    // the guest frame buffer last presented
    // at a present, before drew is cleared: the frame presented last (shown) is to be shown again
    bool Again(uint64_t presents);
};

// w x h BGRA pixels, rows top down, as a 32 bit .bmp
bool WriteBmpFile(const std::filesystem::path& path, uint32_t w, uint32_t h, const uint8_t* px);
// gpu::g_screenshot: px, the w x h window's picture in BGRA, cut to the frame's picture (PlaceFrame's) and saved as a
// PNG named by the time under screenshots\ beside the exe
void SaveWindowPicture(const std::vector<uint8_t>& px, uint32_t w, uint32_t h);
// gpu::SaveFrame: the size the frame is filtered to for it (a 4:3 picture as wide as asked), and px, the frame at that
// size in BGRA, written with its rows cut out and made opaque; api names the backend in the log
struct FrameSaveSize {
    uint32_t w, h;
};
FrameSaveSize SaveSize(const FrameSave& save);
void WriteFrameSave(const FrameSave& save, std::vector<uint8_t>& px, const char* api);

// the output showing monitor mon, false when no adapter has it; Windows' SDR brightness there in nits
bool FindOutput(IDXGIFactory4* factory, HMONITOR mon, DXGI_OUTPUT_DESC1& desc);
float SdrWhiteNits(HMONITOR mon);
// kHdrHlsl hdr10's p0 from the settings: paper white (else sdr_white, Windows' SDR content brightness) and the peak
// (else display_peak, the display's own, 0 when it does not tell) in nits, and the black level as the shadows' power
struct HdrLevels {
    float paper, peak, power;
};
HdrLevels HdrSettingLevels(float sdr_white, float display_peak);

// Compiled shaders, and lists of what a backend made from them, kept beside the exe across sessions in the
// shader_cache folder. A shader is a file named by the backend's hash of its source, entry point and profile; ext
// tells Direct3D's bytecode ("dxbc": the Direct3D 12 backend keeps its own there in the same form, and the two
// share them) from Vulkan's ("spv"). A list is records one after another behind a header that tells whether they
// are this build's. The version changes when the compile flags or the HLSL generators change in a way the source
// hash misses.
namespace shader_cache {

constexpr uint32_t kVersion = 1;      // (d3d12.cpp's kShaderCacheVersion)
constexpr size_t kListMax = 32768;    // records in a list: no more are kept

std::filesystem::path Dir();
bool Load(uint64_t hash, const char* ext, ID3DBlob** code);
void Save(uint64_t hash, const char* ext, ID3DBlob* code);

struct ListHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t record_size;
    uint32_t pad;
};

// A list's records as earlier sessions left them, and the list opened for this session's to follow; null when it is
// full or can't be opened. A list of another build is started again.
template <typename T>
FILE* OpenList(const char* what, uint32_t magic, std::vector<T>& records) {
    char name[48];
    std::snprintf(name, sizeof(name), "%s_%u.bin", what, kVersion);
    std::filesystem::path path = Dir() / name;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const ListHeader want{magic, kVersion, uint32_t(sizeof(T)), 0};
    bool keep = false;
    if (FILE* f = _wfopen(path.c_str(), L"rb")) {
        ListHeader got{};
        keep = std::fread(&got, 1, sizeof(got), f) == sizeof(got) && !std::memcmp(&got, &want, sizeof(want));
        uintmax_t read = sizeof(got);
        T r;
        while (keep && records.size() < kListMax && std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
            read += sizeof(r);
            records.push_back(r);
        }
        std::fclose(f);
        if (records.size() >= kListMax) return nullptr;
        // a record cut short by a session that ended while writing it: dropped, so the next lands whole
        uintmax_t size = keep ? std::filesystem::file_size(path, ec) : 0;
        if (keep && !ec && size != read) std::filesystem::resize_file(path, read, ec);
    }
    FILE* f = _wfopen(path.c_str(), keep ? L"ab" : L"wb");
    if (f && !keep) {
        std::fwrite(&want, sizeof(want), 1, f);
        std::fflush(f);
    }
    return f;
}

}  // namespace shader_cache

}  // namespace gpu
