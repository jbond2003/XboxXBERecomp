// The title's Direct3D 8 calls drawn with Direct3D 11
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_dx11.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend_common.h"
#include "gpu/effect_hlsl.h"
#include "gpu/smaa_shader.h"
#include "gpu/smaa_textures.h"
#include "gpu/texture_override.h"
#include "gpu/texturedumper.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr UINT kSwapBuffers = 3;
// HDR10 output (app::Settings::hdr): the frame before PQ
constexpr DXGI_FORMAT kOutFrameFormat = DXGI_FORMAT_R16G16B16A16_UNORM;
// the shadow picture's depth (d3d::SunShadows)
constexpr DXGI_FORMAT kSunDepthTypeless = DXGI_FORMAT_R16_TYPELESS;
constexpr DXGI_FORMAT kSunDepthFormat = DXGI_FORMAT_D16_UNORM;
constexpr DXGI_FORMAT kSunDepthRead = DXGI_FORMAT_R16_UNORM;
constexpr uint32_t kSunSize = 4096;  // the most texels across it
constexpr int kLateCopies = 3;           // copies in flight per surface locked without a wait
constexpr uint64_t kStaleFrames = 8;     // frames a target may go unused and still be read back
constexpr UINT kRingBytes = 64u << 20;   // vertices and indices between wraps
constexpr size_t kStateObjectsMax = 4000;  // Direct3D 11 keeps at most 4096 of each kind
constexpr UINT kPassConstantBytes = 256;
constexpr uint32_t kQueries = 8192;  // occlusion queries in flight, several frames of counted draws
constexpr uint32_t kNoQuery = ~0u;
constexpr float kLodBiasMin = -16.0f;  // D3D11_MIP_LOD_BIAS_MIN and MAX
constexpr float kLodBiasMax = 15.99f;

// colour, depth and stencil over part of a target, where Direct3D 11 clears whole views only
const char* kRectClearHlsl = R"(
cbuffer C : register(b1) { float4 colour; float4 depth; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * float2(2, -2) + float2(-1, 1), depth.x, 1);
}
float4 ps() : SV_Target { return colour; }
)";

D3D11_BLEND Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return D3D11_BLEND_ZERO;
        case 1: return D3D11_BLEND_ONE;
        case 0x300: return alpha ? D3D11_BLEND_SRC_ALPHA : D3D11_BLEND_SRC_COLOR;
        case 0x301: return alpha ? D3D11_BLEND_INV_SRC_ALPHA : D3D11_BLEND_INV_SRC_COLOR;
        case 0x302: return D3D11_BLEND_SRC_ALPHA;
        case 0x303: return D3D11_BLEND_INV_SRC_ALPHA;
        case 0x304: return D3D11_BLEND_DEST_ALPHA;
        case 0x305: return D3D11_BLEND_INV_DEST_ALPHA;
        case kBlendDestColor: return alpha ? D3D11_BLEND_DEST_ALPHA : D3D11_BLEND_DEST_COLOR;
        case 0x307: return alpha ? D3D11_BLEND_INV_DEST_ALPHA : D3D11_BLEND_INV_DEST_COLOR;
        case 0x308: return D3D11_BLEND_SRC_ALPHA_SAT;
        case 0x8001: case 0x8003: return D3D11_BLEND_BLEND_FACTOR;
        case 0x8002: case 0x8004: return D3D11_BLEND_INV_BLEND_FACTOR;
        default: return D3D11_BLEND_ONE;
    }
}

D3D11_BLEND_OP BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return D3D11_BLEND_OP_SUBTRACT;
        case 0x800B: return D3D11_BLEND_OP_REV_SUBTRACT;
        case 0x8007: return D3D11_BLEND_OP_MIN;
        case 0x8008: return D3D11_BLEND_OP_MAX;
        default: return D3D11_BLEND_OP_ADD;
    }
}

D3D11_COMPARISON_FUNC Cmp(uint32_t v) { return D3D11_COMPARISON_FUNC(CmpFunc(v)); }

// a D3DCMP test on reversed depth: less and greater trade places
D3D11_COMPARISON_FUNC ReversedCmp(uint32_t v) {
    static const uint8_t mirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return D3D11_COMPARISON_FUNC(mirror[CmpFunc(v) - 1] + 1);
}

D3D11_STENCIL_OP StencilOp(uint32_t v) {
    switch (v) {
        case 0: return D3D11_STENCIL_OP_ZERO;
        case 0x1E01: return D3D11_STENCIL_OP_REPLACE;
        case 0x1E02: return D3D11_STENCIL_OP_INCR_SAT;
        case 0x1E03: return D3D11_STENCIL_OP_DECR_SAT;
        case 0x150A: return D3D11_STENCIL_OP_INVERT;
        case 0x8507: return D3D11_STENCIL_OP_INCR;
        case 0x8508: return D3D11_STENCIL_OP_DECR;
        default: return D3D11_STENCIL_OP_KEEP;
    }
}

D3D11_TEXTURE_ADDRESS_MODE Address(uint32_t v) {
    switch (v) {
        case 2: return D3D11_TEXTURE_ADDRESS_MIRROR;
        case 3: case 5: return D3D11_TEXTURE_ADDRESS_CLAMP;
        case 4: return D3D11_TEXTURE_ADDRESS_BORDER;
        default: return D3D11_TEXTURE_ADDRESS_WRAP;
    }
}

// one level, one sample, read by shaders; callers add their bind flags
D3D11_TEXTURE2D_DESC Texture2DDesc(DXGI_FORMAT fmt, UINT w, UINT h) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    return td;
}

// bytes of a 4x4 block for the compressed formats, else of a texel
UINT FormatBytes(DXGI_FORMAT f) {
    if (f == DXGI_FORMAT_BC1_UNORM) return 8;
    if (f == DXGI_FORMAT_BC2_UNORM || f == DXGI_FORMAT_BC3_UNORM) return 16;
    return 4;
}

bool Compressed(DXGI_FORMAT f) {
    return f == DXGI_FORMAT_BC1_UNORM || f == DXGI_FORMAT_BC2_UNORM || f == DXGI_FORMAT_BC3_UNORM;
}

struct Target : TargetBase {
    ComPtr<ID3D11Texture2D> res;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> srv;
    // a copy read by draws that sample the target they render to
    ComPtr<ID3D11Texture2D> fb;
    ComPtr<ID3D11ShaderResourceView> fb_srv;
    // MSAA (app::Settings::msaa): the scene and its depth are drawn into ms, and res is the single sample copy that
    // is read, brought up to date by Flatten when ms was written since (stale). ms_srv: the depth, read by Flatten
    ComPtr<ID3D11Texture2D> ms;
    ComPtr<ID3D11RenderTargetView> ms_rtv;
    ComPtr<ID3D11DepthStencilView> ms_dsv;
    ComPtr<ID3D11ShaderResourceView> ms_srv;
    uint32_t samples = 1;
    bool stale = false;
    bool boosted = false;  // made larger than the render scale makes it (g_boost)
    bool sun = false;      // the depth kept beside the shadow picture (d3d::SunShadows)
};

// the title's shadow picture: a colour target of the size it names for g_boost, made larger or not
bool ShadowPicture(const Target& t) {
    return !t.depth && !t.sun && t.gw && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed);
}

// what a write to the target draws into, marked written
ID3D11RenderTargetView* Rtv(Target& t) {
    t.stale = true;
    return t.ms ? t.ms_rtv.Get() : t.rtv.Get();
}
ID3D11DepthStencilView* Dsv(Target& t) {
    t.stale = true;
    return t.ms ? t.ms_dsv.Get() : t.dsv.Get();
}

struct Tex {
    ComPtr<ID3D11Resource> res;
    ComPtr<ID3D11ShaderResourceView> srv;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint32_t w = 0;  // as created, BC sizes rounded up to whole blocks
    uint32_t h = 0;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    const Tex* swap = nullptr;  // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // latch_gen_ the key was taken at, 0 after new bytes
    uint8_t mark = 0;           // texture_override::Marks of its bytes, taken with the key
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures : StageInfo {
    ID3D11ShaderResourceView* srv[4];
    uint32_t levels[4];  // mip levels of the view
    bool two = false;                          // a stage reads the shadow picture in two (kTexSunTwo): a view at t4
    ID3D11ShaderResourceView* kept = nullptr;  // its kept part, none while the stage's picture holds everything
};

// Shrink's settings past the source and the size; into: a copy from an earlier call to draw over again
struct ShrinkOptions {
    uint32_t taps = 1;
    ID3D11Texture2D* into = nullptr;
    float mul = 1;
};

// a full screen pass's shaders
struct Pass {
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
};

// a texture the passes draw into and read, or with no rtv one they only read
struct PassTexture {
    ComPtr<ID3D11Texture2D> res;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
    uint32_t w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
};

// what DrawPass draws: hlsl's two entry points over all of a w x h target, up to four views at t0 to t3, count
// floats of constants at b1; blend from 0 to 1 blends the result into the target by that much, shade lays it on as
// colour * a + rgb with the target's alpha kept, scissor keeps the draw inside it
struct PassDraw {
    const char* hlsl;
    const char* vs_entry;
    const char* ps_entry;
    ID3D11RenderTargetView* rtv;
    uint32_t w, h;
    ID3D11ShaderResourceView* src[4];
    const float* constants;
    size_t count;
    float blend = -1;
    bool shade = false;
    bool twice = false;  // colour * rgb * 2, alpha kept
    const RECT* scissor = nullptr;
};

// A shader object as the list of them keeps it for the next session (D3D11Backend::WarmStart): its bytecode by
// Compile's hash, and which kind it is.
struct ShaderRecord {
    uint64_t hash;
    uint32_t stage;  // kListVertex or kListPixel
    uint32_t pad;
};
constexpr uint32_t kListVertex = 0, kListPixel = 1;
constexpr uint32_t kCodeOnly = 2;  // not a list's: a shader asked of the threads for its bytecode alone
constexpr uint32_t kShaderListMagic = 0x31314853;  // "SH11"

// a draw's shaders, the geometry shader that draws points, and the input layout, null when one failed
struct Program {
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11GeometryShader> gs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11InputLayout> layout;
};

// what of a PsoKey the blend, depth stencil and rasterizer states are made from
struct StateKey {
    uint32_t blend, src, dst, op, wmask;
    uint32_t zen, zwrite, zfunc, sten, sfunc, smask, swmask, sfail, szfail, spass;
    uint32_t fill, cull, ccw, points;
    int32_t zbias;
    float zslope;
};

StateKey MakeStateKey(const PsoKey& k) {
    return {k.blend,  k.src,   k.dst,    k.op,    k.wmask, k.zen,  k.zwrite, k.zfunc,
            k.sten,   k.sfunc, k.smask,  k.swmask, k.sfail, k.szfail, k.spass, k.fill,
            k.cull,   k.ccw,   k.topo == uint32_t(Topology::Points), k.zbias, k.zslope};
}

struct States {
    ComPtr<ID3D11BlendState> blend;
    ComPtr<ID3D11DepthStencilState> depth;
    ComPtr<ID3D11RasterizerState> raster;
};

// a draw's four samplers
struct Samplers {
    ComPtr<ID3D11SamplerState> s[4];
};

// a resource and the view shaders read it through
struct Readable {
    ID3D11Texture2D* res;
    ID3D11ShaderResourceView* srv;
};

class D3D11Backend final : public Backend {
public:
    ~D3D11Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
              float src_kx, float src_ky) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_}); }
    bool Lost() override { return dev_ && FAILED(dev_->GetDeviceRemovedReason()); }
    void HoldFrame() override { hold_.pending = true; }

private:
    // Init, in order, each callee right after its caller
    bool CreateDevice();
    bool CreateSwapChain(HWND hwnd);
    void CreateBackBufferView();
    void CreateBuffers();
    void CreatePassStates();

    // passes over whole targets
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(ID3D11RenderTargetView* rtv, uint32_t w, uint32_t h);
    void WriteConstants(ID3D11Buffer* b, const void* p, size_t n);
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    const Pass* EnsurePass(uint64_t key, const char* hlsl, const char* vs_entry, const char* ps_entry);
    void BindPass(const Pass& pass, const void* constants, size_t bytes);
    void Blit(ID3D11ShaderResourceView* src, const float uvrect[4], const BlitOptions& o = {});
    bool DrawPass(const PassDraw& d);
    bool EnsurePassTexture(PassTexture& t, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool CreateLookupTexture(PassTexture& t, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t bpp, const uint8_t* data);

    // targets
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    bool CreateTargetResource(Target& t);
    bool CreateTargetViews(Target& t);
    void UpdateTargetUsed(uint32_t data);
    bool TargetStale(uint32_t data) const;
    void UploadTarget(Target& t, const Surface& s);
    ComPtr<ID3D11ShaderResourceView> CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w,
                                                        uint32_t h);
    ID3D11ShaderResourceView* Feedback(Target& t);
    float TargetScale() const;  // host pixels per console pixel of the bound target

    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    ID3D11ShaderResourceView* BindTexture(const State& s, int stage, DrawTextures& stages);
    ID3D11ShaderResourceView* BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                                DrawTextures& stages);
    ID3D11ShaderResourceView* BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                               DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const uint8_t* p, const uint32_t* colours);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    const Tex* OverrideTexture(std::shared_ptr<const texture_override::Picture> pic);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    const Program* EnsureProgram(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    ID3D11VertexShader* VertexShader(uint64_t hash, ID3DBlob* code);
    ID3D11PixelShader* PixelShader(uint64_t hash, ID3DBlob* code);
    void ListShader(uint64_t hash, uint32_t stage);
    void WarmStart();
    void AskPassShaders();
    void WarmRun();
    void WarmTake();
    bool CanWait(const State& s, const Assembled& a, bool into_sun) const;
    ID3DBlob* KnownShader(uint64_t hash, bool late, bool& waits);
    ID3DBlob* DrawShader(std::string src, const char* profile, uint32_t stage, bool late, uint64_t& hash, bool& waits);
    const States& EnsureStates(const PsoKey& k);
    void ApplyStates(const State& s, const PsoKey& k);
    void UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestExtent size, DrawConstants& c);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages);
    void SetViewportScissor(const State& s, uint32_t gw);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void DrawGeometry(const Assembled& a);
    bool MirrorReady(const State& s);
    void MirrorKeep(const State& s);
    void DrawMirror(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k);
    bool SkyReady(const State& s);
    void DrawSky(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k);
    UINT Stream(const void* p, UINT size, UINT align, ComPtr<ID3D11Buffer>& buf);

    // visibility tests
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();
    void WaitIdle();

    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void Occlusion(const State& s, const float p[4 * kOcclusionRects]);
    void CloudShade(const State& s, const float p[4 * kShadeRects]);
    Target* SunDepth(Target& rt, bool clear = false);
    bool MakeSunDepth(Target& t, const Target& rt);
    void SunBegin();
    void DropSunDepth();
    uint32_t Samples(uint32_t want);
    void Flatten(Target& t);
    void DepthOfFieldStep(const State& s, uint32_t flags);
    void GunBlur(const State& s, float amount);
    void DepthOfField(const State& s, float amount);
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs);
    void ClearRects(Target& t, const ClearArgs& c, const float col[4], uint8_t mask, const std::vector<RECT>& rs);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1, ky = 1;  // Copy's src_kx, src_ky
    };
    void CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l);
    void CopyByRegion(const Target& src_t, Target& dst_t, const CopyList& l);

    // Present, in call order, each callee right after its caller
    void FinishCapture(const Surface& front);
    void SaveFrame(const Surface& front, const FrameSave& save);
    void ResizeSwap();
    bool ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space);
    void UpdateHdrDisplay();
    void DropHdrTargets();
    bool DrawHdrFrame(Target* t, ID3D11ShaderResourceView* shown, bool shot);
    void SaveHdrScreenshot(PassTexture& frame);
    void HdrKeep(const State& s);
    void UploadGammaRamp();
    void DrawFrame(Target* t);
    ID3D11ShaderResourceView* PrepareShownFrame(Target& t);
    ID3D11ShaderResourceView* Smaa(ID3D11ShaderResourceView* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool EnsureSmaaTextures(DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool DrawSmaaPasses(ID3D11ShaderResourceView* src, uint32_t w, uint32_t h, const char* hlsl);
    void BlitFrame(ID3D11ShaderResourceView* shown, bool alpha = false);
    void RenderUi();
    void SaveScreenshot();
    void PollLate();
    void ReleaseOldTextures();
    void CountFps();
    void ApplySettings();

    // reading targets back
    struct CopySource {
        ID3D11Texture2D* res;
        ComPtr<ID3D11Texture2D> down;
    };
    CopySource PrepareCopySource(Target& t, const ShrinkOptions& o);
    ComPtr<ID3D11Texture2D> Shrink(ID3D11ShaderResourceView* src, uint32_t w, uint32_t h, const ShrinkOptions& o);
    bool ReadBack(ID3D11Texture2D* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    void ReadRows(ID3D11Texture2D* staging, uint32_t w, uint32_t h, uint8_t* out, uint32_t pitch);
    struct Late;
    void ResetLate(Late& l, const Target& t);
    void RecordLateCopy(Late& l, ID3D11Texture2D* src);

    // F3 capture: a view CapSave shrinks to w x h and writes, colour times mul
    void CapSave(ID3D11ShaderResourceView* srv, uint32_t w, uint32_t h, float mul, const char* name);
    void CapSave(Target& t, const char* name);
    void CapStep(const Surface& rt);

    ComPtr<IDXGIFactory2> factory_;
    ComPtr<ID3D11Device> dev_;
    ComPtr<ID3D11DeviceContext> ctx_;
    ComPtr<IDXGISwapChain1> swap_;
    ComPtr<ID3D11RenderTargetView> bb_rtv_;
    bool tearing_ = false;
    bool ready_ = false;  // ImGui's renderer is set up
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;

    // vertices and indices in one ring, constants per draw
    ComPtr<ID3D11Buffer> ring_;
    UINT ring_pos_ = kRingBytes;  // the first write discards
    ComPtr<ID3D11Buffer> vsc_cb_;
    ComPtr<ID3D11Buffer> dc_cb_;
    ComPtr<ID3D11Buffer> pass_cb_;
    // what the constant buffers hold, so a draw with the same constants writes none
    decltype(State::vsc) last_vsc_{};
    DrawConstants last_dc_{};
    bool constants_held_ = false;

    // full screen passes: no depth, no culling, the scissor set with the viewport
    ComPtr<ID3D11RasterizerState> pass_raster_;
    ComPtr<ID3D11DepthStencilState> no_depth_;
    ComPtr<ID3D11DepthStencilState> depth_copy_;   // depth always written
    ComPtr<ID3D11DepthStencilState> clear_depth_[4];  // by kClearZ | kClearStencil
    ComPtr<ID3D11BlendState> over_blend_;
    ComPtr<ID3D11BlendState> factor_blend_;  // by the blend factor: DrawPass's blend
    ComPtr<ID3D11BlendState> shade_blend_;   // colour * a + rgb, alpha kept: DrawPass's shade
    ComPtr<ID3D11BlendState> twice_blend_;   // colour * rgb * 2, alpha kept: DrawPass's twice
    ComPtr<ID3D11BlendState> channel_blend_[16];  // by colour write mask
    ComPtr<ID3D11SamplerState> blit_samplers_[4];  // linear at slot 0, point at 1 to 3
    std::unordered_map<uint64_t, Pass> passes_;

    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> blobs_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, ComPtr<ID3D11VertexShader>> vs_;  // by source hash
    std::unordered_map<uint64_t, ComPtr<ID3D11PixelShader>> ps_;
    ComPtr<ID3D11GeometryShader> point_gs_[2];  // PointHlsl, SpriteHlsl
    // Shaders of earlier sessions. Compiled shaders are kept on disk (shader_cache, as Direct3D 12's and shared with
    // it), and a shader object is made the first time a draw or a pass needs it, a hitch in the middle of play. So
    // each one made is kept in a list beside them (shader_list_, the hashes of its records in shader_listed_), and
    // the next session makes the list's objects again on threads of its own from its start (WarmStart), while the
    // title shows its first screens. warm_shaders_ is fixed while the threads run; what they make and the bytecode
    // they read reach vs_, ps_ and blobs_ at Present (WarmTake).
    struct Warmed {
        uint64_t hash;
        uint32_t stage;
        bool late = false;      // asked by a draw of this session (DrawShader): no code when it does not compile
        bool compiled = false;  // and compiled for it, not read from the cache
        ComPtr<ID3DBlob> code;
        ComPtr<ID3D11VertexShader> vs;
        ComPtr<ID3D11PixelShader> ps;
    };
    // The same threads then stay for what no session has made. A draw of the world that needs such a shader (CanWait)
    // asks them for it (DrawShader) and is left out of the frames until a Present has taken what they made: the
    // surface shows a few frames late, where the frame would have stopped for the compiler. What a draw asks comes
    // before the list's shaders.
    struct LateJob {
        std::shared_ptr<LateShader> shader;
        uint32_t stage = 0;
    };
    void MakeLate(LateJob& job);
    std::unordered_map<uint64_t, std::shared_ptr<LateShader>> late_shaders_;  // by hash, until blobs_ has the shader
    std::deque<LateJob> late_jobs_;                                           // under warm_lock_
    std::condition_variable late_wake_;
    uint32_t late_compiled_ = 0;  // for the log: shaders compiled and objects made this way
    uint32_t late_made_ = 0;
    std::vector<ShaderRecord> warm_shaders_;
    std::vector<std::thread> warm_threads_;
    std::mutex warm_lock_;
    std::vector<Warmed> warm_done_;  // under warm_lock_
    std::atomic<uint32_t> warm_next_{0};
    std::atomic<uint32_t> warm_running_{0};  // threads still at work
    std::atomic<bool> warm_stop_{false};
    std::chrono::steady_clock::time_point warm_from_;
    uint32_t warm_count_ = 0;  // shaders in the list as the session found it
    uint32_t warm_made_ = 0;
    bool warm_on_ = false;  // threads were started and their work is not all taken yet
    FILE* shader_list_ = nullptr;
    std::unordered_set<uint64_t> shader_listed_;
    bool list_dirty_ = false;  // records written since the last flush
    // what had to be made in the middle of the frames all the same, for the log: compiled shaders and their objects
    uint32_t new_shaders_ = 0;
    uint32_t new_objects_ = 0;
    uint64_t new_told_ = 0;  // presents_ when the log last had them
    std::unordered_map<uint64_t, Program> programs_;  // by shaders, vertex layout and points
    std::unordered_map<uint64_t, States> states_;     // by StateKey
    std::unordered_map<uint64_t, Samplers> samplers_;

    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> target_used_;  // target address to the frame it was last used
    std::array<UsedTarget, 4> recent_used_{};
    uint32_t recent_used_next_ = 0;
    std::unordered_map<uint64_t, Tex> textures_;  // by data address, a P8 texture's with its palette's above
    std::unordered_map<uint64_t, Tex> pack_textures_;  // texture pack images by key, kept for the run
    // the title's own pictures (texture_override), until what it gives changes
    std::unordered_map<const texture_override::Picture*, std::pair<std::shared_ptr<const texture_override::Picture>, Tex>>
        override_textures_;
    // moves when a texture's replacement may be another: the pack's settings, the title's pictures, the output's size
    uint32_t latch_gen_ = 1;
    uint32_t dump_gen_ = 0;
    uint32_t override_ver_ = 0;
    float override_scale_ = 0;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's copy is drawn
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    float scale_ = 1.0f;
    uint32_t msaa_ = 1;      // samples in use
    uint32_t msaa_set_ = 0;  // the setting they came from
    float boost_set_ = 1;    // g_boost as the targets were made with it

    // SMAA (app::Settings::smaa): its edges, its blend weights and the blended frame, and its two lookups
    PassTexture smaa_[kSmaaTargets];
    PassTexture smaa_lut_[2];
    PassTexture ao_[kAoTargets];
    // The shadow picture's depth (d3d::SunShadows), as the Direct3D 12 renderer keeps it. sun_w_: the one the world
    // reads. sun_k_: the kept part of what does not move, one copied under what moves (sun_k_[sun_kept_i_]) and one
    // being made by the frames that draw that part, which takes its place when a frame asks for it by its number.
    Target sun_w_, sun_k_[2];
    int sun_kept_i_ = 0;
    int sun_k_id_[2] = {-1, -1};  // the part each holds (d3d::SunPicture::id), -1 none
    bool sun_kept_ = false;       // a frame was made from the kept part, logged once
    // the picture the world reads holds only what moves and the kept part is read beside it (kTexSunTwo); false while
    // that picture holds everything
    bool sun_two_ = false;
    ID3D11ShaderResourceView* SunKept() { return sun_two_ ? sun_k_[sun_kept_i_].srv.Get() : nullptr; }
    // the clouds' shadow pattern, made once on a thread of its own (BakeCloudShade) and read by the pass from then on
    PassTexture shade_lut_;
    std::future<std::vector<uint8_t>> shade_bake_;
    int shade_lut_state_ = 0;  // 1 being made, 2 there, 3 could not be made: the pass works the pattern out
    ID3D11ShaderResourceView* ShadePattern();
    float sun_[4 * 5] = {};       // DrawConstants::sun
    int sun_keep_ = kSunWhole, sun_id_ = 0;  // d3d::SunPicture's, this frame
    bool sun_on_ = false;         // sent this frame
    bool sun_begun_ = false;      // this frame's picture was started: cleared, or brought from the kept part
    bool sun_drawn_ = false;      // a picture was cleared or drawn with its depth this frame
    bool sun_works_ = false;      // one was, in some frame
    bool sun_failed_ = false;     // no depth target, or its shaders did not compile: the picture's alpha as before
    bool sun_shade_failed_ = false;  // the ambient occlusion's pass that reads it did not compile: the plain one
    bool ao_near_failed_ = false;    // the pass for what is held near the eye did not compile: the plain one
    float sun_view_[4 * kSunViewRects] = {};  // d3d::SunOcclusion's
    bool sun_view_on_ = false;
    // Reflections and the new water (d3d::Reflections, d3d::Water), as the Direct3D 12 renderer has them: a frame's
    // view as the title sent it (p), with what a mirroring draw of the frame then told of it, the view z's two values
    // and the viewport in target pixels; this frame's and the last's
    struct MirrorView {
        float p[4 * kMirrorRects] = {};
        float zp[2] = {};
        float vp[4] = {};
        uint64_t sent = UINT64_MAX;  // presents_ it was sent in
        bool placed = false;         // zp and vp are filled
    };
    MirrorView mirror_v_[2];
    bool mirror_ok_ = false;             // this frame's mirroring draws get their second draw (set with placed)
    bool mirror_read_ = false;           // and it reads the last frame's copies (a water drawn whole may go without)
    float mirror_[26][4] = {};           // DrawConstants::mirror
    uint64_t mirror_seen_ = UINT64_MAX;  // presents_ of the last frame with a mirroring draw
    // single sample copies of the scene's colour and depth as the last frame's world left them, made while mirroring
    // draws are about
    ComPtr<ID3D11Texture2D> mirror_c_, mirror_z_;
    ComPtr<ID3D11ShaderResourceView> mirror_c_srv_, mirror_z_srv_;
    uint32_t mirror_w_ = 0, mirror_h_ = 0;
    DXGI_FORMAT mirror_fmt_ = DXGI_FORMAT_UNKNOWN;
    uint64_t mirror_kept_ = UINT64_MAX;  // presents_ of the frame they are of
    ID3DBlob* mirror_ps_ = nullptr;
    uint64_t mirror_ph_ = 0;
    bool mirror_failed_ = false;  // its shader did not compile, or no copies: no second draws
    // The sky's clouds (d3d::Clouds): a frame's sky as the title sent it (p), where its scene lies in the target
    struct SkyView {
        float p[4 * kSkyRects] = {};
        uint64_t sent = UINT64_MAX;  // presents_ of the frame it is of
        bool placed = false;         // its dome's first draw has filled sky_
    };
    SkyView sky_v_;
    float sky_[10][4] = {};              // DrawConstants::sky
    uint64_t sky_drawn_ = UINT64_MAX;    // presents_ of the last frame whose dome got the clouds: its layers are left out
    // the last scene that got its occlusion: the frame (presents_), its depth and the draws counted then (dof_draws_).
    // While all three stand nothing was drawn since: ao_[1] holds that scene's shade
    uint64_t ao_frame_ = UINT64_MAX;
    const Target* ao_ds_ = nullptr;
    uint32_t ao_draws_ = 0;
    int shade_said_ = 0;  // the log has said the clouds' shade is drawn (1) or could not be (2)
    ID3DBlob* sky_ps_ = nullptr;
    uint64_t sky_ph_ = 0;
    bool sky_failed_ = false;  // its shader did not compile: the title's sky is drawn as it is
    // HDR10 output (app::Settings::hdr), as Direct3D 12's: the display the window is on and what it tells, what the
    // swap chain was asked for and gives
    ComPtr<IDXGIFactory4> hdr_factory_;  // asks the displays: made anew when they change
    HMONITOR hdr_mon_ = nullptr;
    bool hdr_display_ = false;
    bool hdr_want_ = false;
    bool hdr_out_ = false;
    bool hdr_failed_ = false;  // its targets or its shader could not be made: SDR until the setting is switched again
    bool hdr_front_ = false;   // the window was the one in front at the last present
    bool hdr_told_ = false;    // the log has what the display tells
    uint64_t hdr_asked_ = 0;   // presents_ when the display was last asked
    float hdr_display_peak_ = 0;  // nits, 0 when the display does not tell
    float hdr_sdr_white_ = kDefaultPaperNits;
    // the frame before PQ and the panel, the window's size; what tells the 3D scene from what is drawn over it, the
    // frame's size; the 3D scene before anything is drawn over it, kept at the depth of field's steps
    PassTexture out_frame_, out_panel_, out_mix_;
    PassTexture hdr_scene_;
    uint64_t hdr_scene_kept_ = UINT64_MAX;  // presents_ of the frame it is of
    bool hdr_scene_live_ = false;  // the frame being shown is that frame
    bool hdr_scene_late_ = false;  // the last frame had a gun's scene and its end: this frame's copy waits for that

    ComPtr<ID3D11Texture2D> lut_;
    ComPtr<ID3D11ShaderResourceView> lut_srv_;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;

    // surfaces locked without a wait: copies in flight, polled at present; the newest finished one waits in px for
    // the title's thread to take
    struct Late {
        ComPtr<ID3D11Texture2D> rb[kLateCopies];
        ComPtr<ID3D11Query> done[kLateCopies];
        bool pending[kLateCopies] = {};
        uint64_t frame[kLateCopies] = {};
        ComPtr<ID3D11Texture2D> down;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t next = 0;
        std::vector<uint8_t> px;  // under late_lock_, rows at GuestPitch
        uint64_t px_frame = 0;
        uint64_t px_seq = 0;
        uint64_t delivered = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                    // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};  // presents_ for DeliverLate

    // visibility tests: an occlusion query per counted draw, summed into report memory once the GPU is done
    struct Query {
        uint32_t index;
        float samples_per_pixel;  // host samples one console pixel covers
    };
    struct Report {
        uint32_t va;
        std::vector<Query> queries;
    };
    std::vector<ComPtr<ID3D11Query>> queries_ = std::vector<ComPtr<ID3D11Query>>(kQueries);  // made on first use
    uint32_t query_next_ = 0;
    std::vector<Query> counted_;  // since the last ClearReport
    std::deque<Report> reports_;
    ComPtr<ID3D11Query> idle_;  // Flush waits for it

    CaptureLog cap_;
    struct CapTex {
        ComPtr<ID3D11ShaderResourceView> srv;
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;

    Assembled asm_;  // kept between draws for its buffers
    uint64_t presents_ = 0;
    FrameHold hold_;
    // DepthOfFieldStep: draws with a depth buffer since the last clear of depth alone, and how far the frame has come
    // (0 the world, 1 the gun, 2 past the gun)
    uint32_t dof_draws_ = 0;
    int dof_stage_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

bool D3D11Backend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!CreateDevice()) return false;
    if (!CreateSwapChain(hwnd)) return false;
    CreateBackBufferView();
    CreateBuffers();
    CreatePassStates();
    WarmStart();
    ready_ = ImGui_ImplDX11_Init(dev_.Get(), ctx_.Get());
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    boost_set_ = g_boost.load(std::memory_order_relaxed);
    // (said again at each Present, once a picture was drawn with its depth)
    g_sun_depth_ok.store(false, std::memory_order_relaxed);
    texturedumper::Update();
    LOGI("d3d11: %ux%u guest, %ux%u window, render scale %.3f", width, height, bb_w_, bb_h_, scale_);
    return true;
}

// another renderer may take the window next: the swap chain goes before the context lets go of it
D3D11Backend::~D3D11Backend() {
    // (the threads that make the list's shaders, and what the draws ask, use the device)
    {
        std::lock_guard lock(warm_lock_);
        warm_stop_.store(true);
    }
    late_wake_.notify_all();
    for (std::thread& t : warm_threads_) t.join();
    if (shader_list_) std::fclose(shader_list_);
    if (ready_) {
        std::lock_guard lock(app::UiLock());
        ImGui_ImplDX11_Shutdown();
    }
    bb_rtv_.Reset();
    swap_.Reset();
    if (!ctx_) return;
    ctx_->ClearState();
    ctx_->Flush();
}

bool D3D11Backend::CreateDevice() {
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    // dedicated GPU first on hybrid laptops
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f6)))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    D3D_DRIVER_TYPE type = adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
    HRESULT hr = D3D11CreateDevice(adapter.Get(), type, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &dev_, nullptr,
                                   &ctx_);
    if (FAILED(hr) && adapter) {
        adapter = nullptr;
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &dev_,
                               nullptr, &ctx_);
    }
    if (FAILED(hr)) {
        LOGE("d3d11: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D11 adapter: %ls", adapter ? ad.Description : L"default");
    // the swap chain comes from the factory that made the device's adapter
    ComPtr<IDXGIDevice1> dxgi;
    ComPtr<IDXGIAdapter> used;
    if (FAILED(dev_.As(&dxgi)) || FAILED(dxgi->GetAdapter(&used)) || FAILED(used->GetParent(IID_PPV_ARGS(&factory_)))) {
        LOGE("d3d11: no DXGI factory");
        return false;
    }
    // the title records the next frame while this one draws, as Direct3D 12 waits on the frame before
    dxgi->SetMaximumFrameLatency(1);
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D11Backend::CreateSwapChain(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    bb_w_ = std::max<LONG>(rc.right - rc.left, 1);
    bb_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    app::g_window_shape.store(float(bb_w_) / float(bb_h_), std::memory_order_relaxed);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = bb_w_;
    sd.Height = bb_h_;
    sd.Format = kBgra;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kSwapBuffers;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(factory_->CreateSwapChainForHwnd(dev_.Get(), hwnd, &sd, nullptr, nullptr, &swap_))) {
        LOGE("d3d11: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    return true;
}

// a flip model swap chain under Direct3D 11 draws to buffer 0, which is always the next one shown
void D3D11Backend::CreateBackBufferView() {
    ComPtr<ID3D11Texture2D> bb;
    swap_->GetBuffer(0, IID_PPV_ARGS(&bb));
    dev_->CreateRenderTargetView(bb.Get(), nullptr, &bb_rtv_);
}

void D3D11Backend::CreateBuffers() {
    D3D11_BUFFER_DESC bd{};
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    bd.ByteWidth = kRingBytes;
    bd.BindFlags = D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER;
    dev_->CreateBuffer(&bd, nullptr, &ring_);
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.ByteWidth = UINT(sizeof(State::vsc));
    dev_->CreateBuffer(&bd, nullptr, &vsc_cb_);
    bd.ByteWidth = UINT((sizeof(DrawConstants) + 15) & ~size_t(15));
    dev_->CreateBuffer(&bd, nullptr, &dc_cb_);
    bd.ByteWidth = kPassConstantBytes;
    dev_->CreateBuffer(&bd, nullptr, &pass_cb_);
    // gamma ramp as a 256 x 1 lookup
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(kBgra, 256, 1);
    dev_->CreateTexture2D(&td, nullptr, &lut_);
    dev_->CreateShaderResourceView(lut_.Get(), nullptr, &lut_srv_);
}

void D3D11Backend::CreatePassStates() {
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    dev_->CreateRasterizerState(&rd, &pass_raster_);
    D3D11_DEPTH_STENCIL_DESC dd{};
    dev_->CreateDepthStencilState(&dd, &no_depth_);
    dd.DepthEnable = TRUE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    dev_->CreateDepthStencilState(&dd, &depth_copy_);
    // premultiplied colour, the target keeps its alpha
    D3D11_BLEND_DESC bd{};
    auto& b = bd.RenderTarget[0];
    b.BlendEnable = TRUE;
    b.SrcBlend = D3D11_BLEND_ONE;
    b.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    b.SrcBlendAlpha = D3D11_BLEND_ZERO;
    b.DestBlendAlpha = D3D11_BLEND_ONE;
    b.BlendOp = b.BlendOpAlpha = D3D11_BLEND_OP_ADD;
    b.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev_->CreateBlendState(&bd, &over_blend_);
    b.SrcBlend = b.SrcBlendAlpha = D3D11_BLEND_BLEND_FACTOR;
    b.DestBlend = b.DestBlendAlpha = D3D11_BLEND_INV_BLEND_FACTOR;
    dev_->CreateBlendState(&bd, &factor_blend_);
    b.SrcBlend = D3D11_BLEND_ONE;
    b.DestBlend = D3D11_BLEND_SRC_ALPHA;
    b.SrcBlendAlpha = D3D11_BLEND_ZERO;
    b.DestBlendAlpha = D3D11_BLEND_ONE;
    dev_->CreateBlendState(&bd, &shade_blend_);
    b.SrcBlend = D3D11_BLEND_DEST_COLOR;
    b.DestBlend = D3D11_BLEND_SRC_COLOR;
    dev_->CreateBlendState(&bd, &twice_blend_);
    // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, Direct3D's write mask has the same order
    for (uint8_t mask = 0; mask < 16; mask++) {
        D3D11_BLEND_DESC cd{};
        cd.RenderTarget[0].RenderTargetWriteMask = mask;
        dev_->CreateBlendState(&cd, &channel_blend_[mask]);
    }
    for (int i = 0; i < 4; i++) {
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = i == 0 ? D3D11_FILTER_MIN_MAG_MIP_LINEAR : D3D11_FILTER_MIN_MAG_MIP_POINT;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        dev_->CreateSamplerState(&sd, &blit_samplers_[i]);
    }
    for (uint32_t flags = 0; flags < 4; flags++) {
        D3D11_DEPTH_STENCIL_DESC cd{};
        cd.DepthEnable = (flags & kClearZ) != 0;
        cd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        cd.DepthFunc = D3D11_COMPARISON_ALWAYS;
        cd.StencilEnable = (flags & kClearStencil) != 0;
        cd.StencilReadMask = cd.StencilWriteMask = 0xFF;
        D3D11_DEPTH_STENCILOP_DESC so{D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE, D3D11_STENCIL_OP_REPLACE,
                                      D3D11_COMPARISON_ALWAYS};
        cd.FrontFace = cd.BackFace = so;
        dev_->CreateDepthStencilState(&cd, &clear_depth_[flags]);
    }
}

void D3D11Backend::SetFullViewport(uint32_t w, uint32_t h) {
    D3D11_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D11_RECT scissor{0, 0, LONG(w), LONG(h)};
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &scissor);
}

// one w x h colour target for a Blit, the draw's bound targets forgotten
void D3D11Backend::SetBlitTarget(ID3D11RenderTargetView* rtv, uint32_t w, uint32_t h) {
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
}

void D3D11Backend::WriteConstants(ID3D11Buffer* b, const void* p, size_t n) {
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(b, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return;
    std::memcpy(m.pData, p, n);
    ctx_->Unmap(b, 0);
}

uint64_t ShaderHash(const std::string& src, const char* entry, const char* profile) {
    // one source can hold several entry points
    uint64_t profile_seed = Hash(profile, std::strlen(profile));
    uint64_t entry_seed = Hash(entry, std::strlen(entry), profile_seed);
    return Hash(src.data(), src.size(), entry_seed);
}

// The shader's code, on whatever thread asks: as compiled before, in this session or an earlier one, or compiled now
// and kept (`compiled` set). None when it does not compile.
ComPtr<ID3DBlob> LateCode(LateShader& s, bool& compiled) {
    std::lock_guard lock(s.lock);
    if (s.tried) return s.code;
    s.tried = true;
    // D3DCompile is what makes a new effect's first frame hitch
    if (shader_cache::Load(s.hash, "dxbc", &s.code)) return s.code;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(s.src.data(), s.src.size(), nullptr, nullptr, nullptr, s.entry, s.profile,
                            D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &s.code, &err);
    if (FAILED(hr)) {
        LOGE("d3d11: %s compile failed: %s", s.profile, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        LOGE("%s", s.src.c_str());
        s.code.Reset();
        return nullptr;
    }
    compiled = true;
    shader_cache::Save(s.hash, "dxbc", s.code.Get());
    return s.code;
}

ID3DBlob* D3D11Backend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
    hash = ShaderHash(src, entry, profile);
    auto it = blobs_.find(hash);
    if (it != blobs_.end()) return it->second.Get();
    PerfScope perf_compile{g_perf.compile};
    // (left for the threads by an earlier draw: theirs is taken, or waited for, so one shader is compiled once)
    auto late = late_shaders_.find(hash);
    std::shared_ptr<LateShader> s = late != late_shaders_.end() ? late->second : std::make_shared<LateShader>();
    if (late == late_shaders_.end()) {
        s->hash = hash;
        s->src = src;
        s->entry = entry;
        s->profile = profile;
    } else {
        late_shaders_.erase(late);
    }
    bool compiled = false;
    ComPtr<ID3DBlob> code = LateCode(*s, compiled);
    if (compiled) {
        g_perf.shaders++;
        new_shaders_++;
    }
    blobs_[hash] = code;
    return code.Get();
}

// A draw's shader by a hash it has had before: its code; or none, with `waits` set, while the threads have it to
// compile and the draw can wait (`late`). A draw that can't has it at once.
ID3DBlob* D3D11Backend::KnownShader(uint64_t hash, bool late, bool& waits) {
    auto it = blobs_.find(hash);
    if (it != blobs_.end()) return it->second.Get();
    auto slot = late_shaders_.find(hash);
    if (slot == late_shaders_.end()) return nullptr;
    if (late) {
        waits = true;
        return nullptr;
    }
    std::shared_ptr<LateShader> s = slot->second;
    late_shaders_.erase(slot);
    PerfScope perf_compile{g_perf.compile};
    bool compiled = false;
    ComPtr<ID3DBlob> code = LateCode(*s, compiled);
    if (compiled) {
        g_perf.shaders++;
        new_shaders_++;
    }
    blobs_[hash] = code;
    return code.Get();
}

// A draw's shader by its source, entry point main: Compile, but a draw that can wait (`late`) asks the threads for a
// shader there is no code of, and its object (`stage`: kListVertex or kListPixel), with `waits` set.
ID3DBlob* D3D11Backend::DrawShader(std::string src, const char* profile, uint32_t stage, bool late, uint64_t& hash,
                                   bool& waits) {
    if (!late) return Compile(src, "main", profile, hash);
    hash = ShaderHash(src, "main", profile);
    auto it = blobs_.find(hash);
    if (it != blobs_.end()) return it->second.Get();
    std::shared_ptr<LateShader>& slot = late_shaders_[hash];
    if (!slot) {
        slot = std::make_shared<LateShader>();
        slot->hash = hash;
        slot->src = std::move(src);
        slot->entry = "main";
        slot->profile = profile;
        {
            std::lock_guard lock(warm_lock_);
            late_jobs_.push_back({slot, stage});
        }
        late_wake_.notify_one();
    }
    waits = true;
    return nullptr;
}

// A draw that can be left out of some frames while other threads make its shaders: one of the world, tested against
// a depth buffer, which the title draws again every frame. What is laid over the screen untested (a menu, a loading
// picture, a copy into a texture) may be drawn once and looked at for long: it is made at once. What goes into the
// shadow picture's depth can wait too: a part of it that a title has kept between frames (d3d::SunKeep) lacks what
// was left out until the title draws that part again, so one that keeps a part is to draw it again from time to time.
bool D3D11Backend::CanWait(const State& s, const Assembled& a, bool into_sun) const {
    if (warm_threads_.empty() || !g_late_shaders.load(std::memory_order_relaxed)) return false;
    return bound_ds_ && (s.rs[kRsZEnable] || into_sun) && !a.pretransformed && !cap_.file;
}

// one of the threads: a draw's shader, compiled where there is no code of it, and its object
void D3D11Backend::MakeLate(LateJob& job) {
    Warmed w;
    w.late = true;
    w.hash = job.shader->hash;
    w.stage = job.stage;
    w.code = LateCode(*job.shader, w.compiled);
    if (w.code) {
        const void* code = w.code->GetBufferPointer();
        size_t size = w.code->GetBufferSize();
        if (job.stage == kListVertex) {
            dev_->CreateVertexShader(code, size, nullptr, &w.vs);
        } else if (job.stage == kListPixel) {
            dev_->CreatePixelShader(code, size, nullptr, &w.ps);
        }
    }
    std::lock_guard lock(warm_lock_);
    warm_done_.push_back(std::move(w));
}

// The shader object for the bytecode, by its hash: the one made before, by a draw, a pass or the session's start, or
// a new one, kept in the list for the next session's start. Null when it can't be made.
ID3D11VertexShader* D3D11Backend::VertexShader(uint64_t hash, ID3DBlob* code) {
    ComPtr<ID3D11VertexShader>& v = vs_[hash];
    if (!v && code) {
        new_objects_++;
        dev_->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &v);
        if (v) ListShader(hash, kListVertex);
    }
    return v.Get();
}

ID3D11PixelShader* D3D11Backend::PixelShader(uint64_t hash, ID3DBlob* code) {
    ComPtr<ID3D11PixelShader>& f = ps_[hash];
    if (!f && code) {
        new_objects_++;
        dev_->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &f);
        if (f) ListShader(hash, kListPixel);
    }
    return f.Get();
}

void D3D11Backend::ListShader(uint64_t hash, uint32_t stage) {
    const ShaderRecord r{hash, stage, 0};
    if (!shader_list_ || shader_listed_.size() >= shader_cache::kListMax) return;
    if (!shader_listed_.insert(Hash(&r, sizeof(r))).second) return;
    std::fwrite(&r, sizeof(r), 1, shader_list_);
    list_dirty_ = true;
}

// The list of shaders is read, and threads are started that make them. Read once, at the start: what this session
// adds is for the next one.
void D3D11Backend::WarmStart() {
    if (shader_list_ || warm_on_ || !warm_threads_.empty()) return;
    shader_list_ = shader_cache::OpenList("d3d11_shaders", kShaderListMagic, warm_shaders_);
    // (the list holds a shader once, unless two sessions wrote it at the same time)
    for (ShaderRecord& r : warm_shaders_) r.pad = 0;
    std::erase_if(warm_shaders_,
                  [this](const ShaderRecord& r) { return !shader_listed_.insert(Hash(&r, sizeof(r))).second; });
    warm_count_ = uint32_t(warm_shaders_.size());
    // half the processor's threads, four at most: the title is starting on the others
    uint32_t threads = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 4u);
    warm_running_.store(threads);
    warm_from_ = std::chrono::steady_clock::now();
    warm_on_ = warm_count_ != 0;
    if (warm_on_) {
        LOGR("d3d11: %u shaders from earlier sessions are being made ready on %u threads", warm_count_, threads);
    }
    AskPassShaders();
    // (with no list too: the threads stay for what the draws ask, DrawShader)
    for (uint32_t i = 0; i < threads; i++) warm_threads_.emplace_back([this] { WarmRun(); });
}

// SMAA's three passes: the preset, the reference shader, the passes' entry points
const std::string& SmaaHlsl() {
    static const std::string hlsl = std::string(kSmaaConfig) + kSmaaHlsl + kSmaaPasses;
    return hlsl;
}

// The shaders of the passes and of what else is made from fixed source, every one a setting or a scene can bring in:
// asked of the threads before they start. Where no session has compiled one (the first on a PC, or a build with new
// ones) it is compiled then, and not in the frame that first uses it: the first aim with depth of field, the first
// water. Compile takes it from them, or waits for the one being compiled.
void D3D11Backend::AskPassShaders() {
    struct Source {
        std::string hlsl;
        const char* entry;
        uint32_t stage;
    };
    constexpr uint32_t vs = kListVertex, ps = kListPixel;
    const std::string depth = kDepthHlsl, depth_ms = std::string("#define MS\n") + kDepthHlsl;
    const Source sources[] = {
        {kBlitHlsl, "vs", vs}, {kBlitHlsl, "psmain", ps},
        {depth, "vs", vs}, {depth, "psmain", ps}, {depth_ms, "vs", vs}, {depth_ms, "psmain", ps},
        {kRectClearHlsl, "vs", vs}, {kRectClearHlsl, "ps", ps},
        {kAoHlsl, "vs", vs}, {kAoHlsl, "occlusion", ps}, {kAoHlsl, "gtao", ps},
        {AoNearHlsl(), "vs", vs}, {AoNearHlsl(), "occlusion_near", ps},
        {kAoHlsl, "occlusion_blur", ps}, {kAoHlsl, "occlusion_apply", ps},
        {AoHlsl(true, true), "vs", vs}, {AoHlsl(true, true), "occlusion_apply_sun", ps},
        {kGunBlurHlsl, "vs", vs}, {kGunBlurHlsl, "gun_blur", ps}, {kDofHlsl, "vs", vs}, {kDofHlsl, "dof", ps},
        {SmaaHlsl(), "vs_edges", vs}, {SmaaHlsl(), "smaa_edges", ps}, {SmaaHlsl(), "vs_weights", vs},
        {SmaaHlsl(), "smaa_weights", ps}, {SmaaHlsl(), "vs_blend", vs}, {SmaaHlsl(), "smaa_blend", ps},
        {kHdrHlsl, "vs", vs}, {kHdrHlsl, "hdr_mix", ps}, {kHdrHlsl, "hdr10", ps},
        {MirrorHlsl(), "main", ps}, {SkyHlsl(), "main", ps}, {CloudShadeHlsl(), "vs", vs},
        {CloudShadeHlsl(), "main", ps}, {CloudShadeHlsl(true), "vs", vs}, {CloudShadeHlsl(true), "main", ps},
        {PointHlsl(), "main", kCodeOnly},
        {SpriteHlsl(), "main", kCodeOnly},
    };
    std::lock_guard lock(warm_lock_);
    for (const Source& s : sources) {
        const char* profile = s.stage == kListVertex ? "vs_5_0" : s.stage == kListPixel ? "ps_5_0" : "gs_5_0";
        uint64_t hash = ShaderHash(s.hlsl, s.entry, profile);
        if (blobs_.count(hash) || late_shaders_.count(hash)) continue;
        auto slot = std::make_shared<LateShader>();
        slot->hash = hash;
        slot->src = s.hlsl;
        slot->entry = s.entry;
        slot->profile = profile;
        late_shaders_[hash] = slot;
        late_jobs_.push_back({slot, s.stage});
    }
}

// one of the threads: what a draw asks first (MakeLate), else the list's next shader not yet taken, its bytecode from
// the cache, its object; and with the list done, it waits for what the draws ask until the renderer goes
void D3D11Backend::WarmRun() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    bool listing = true;  // counted in warm_running_
    for (;;) {
        LateJob job;
        bool asked = false;
        {
            std::unique_lock lock(warm_lock_);
            for (;;) {
                if (warm_stop_.load()) break;
                asked = !late_jobs_.empty();
                if (asked) {
                    job = std::move(late_jobs_.front());
                    late_jobs_.pop_front();
                }
                if (asked || listing) break;
                late_wake_.wait(lock);
            }
        }
        if (warm_stop_.load()) break;
        if (asked) {
            MakeLate(job);
            continue;
        }
        uint32_t i = warm_next_.fetch_add(1);
        if (i >= warm_count_) {
            listing = false;
            warm_running_.fetch_sub(1);
            continue;
        }
        const ShaderRecord& r = warm_shaders_[i];
        Warmed w;
        w.hash = r.hash;
        w.stage = r.stage;
        // its bytecode is gone from the cache: left to the draw that needs it
        if (!shader_cache::Load(r.hash, "dxbc", &w.code)) continue;
        const void* code = w.code->GetBufferPointer();
        size_t size = w.code->GetBufferSize();
        HRESULT hr = r.stage == kListVertex ? dev_->CreateVertexShader(code, size, nullptr, &w.vs)
                                            : dev_->CreatePixelShader(code, size, nullptr, &w.ps);
        if (FAILED(hr)) continue;
        std::lock_guard lock(warm_lock_);
        warm_done_.push_back(std::move(w));
    }
    if (listing) warm_running_.fetch_sub(1);
}

// Present: what the threads have made since the last one becomes the draws' and the passes', unless one was made
// for a draw meanwhile
void D3D11Backend::WarmTake() {
    if (list_dirty_) {
        std::fflush(shader_list_);
        list_dirty_ = false;
    }
    // what the list did not have, every ten seconds or so of frames while there is any
    constexpr uint64_t kTellEvery = 600;
    if ((new_shaders_ || new_objects_ || late_compiled_ || late_made_) && presents_ - new_told_ >= kTellEvery) {
        LOGR("d3d11: %u shaders compiled and %u made during the frames, %u and %u on other threads (kept for the next "
             "start)",
             new_shaders_, new_objects_, late_compiled_, late_made_);
        new_shaders_ = new_objects_ = late_compiled_ = late_made_ = 0;
        new_told_ = presents_;
    }
    if (warm_threads_.empty()) return;
    // (asked before the taking: threads done with the list have handed over all they made of it)
    bool ended = warm_on_ && warm_running_.load() == 0;
    std::vector<Warmed> done;
    {
        std::lock_guard lock(warm_lock_);
        done.swap(warm_done_);
    }
    for (Warmed& w : done) {
        // (what a draw asked is new: counted apart, and kept in the list; a shader that does not compile is kept as
        // none, as a draw that compiled its own keeps it)
        bool made = false;
        if (w.stage == kListVertex) {
            ComPtr<ID3D11VertexShader>& v = vs_[w.hash];
            made = !v && w.vs;
            if (made) v = w.vs;
        } else if (w.stage == kListPixel) {
            ComPtr<ID3D11PixelShader>& f = ps_[w.hash];
            made = !f && w.ps;
            if (made) f = w.ps;
        }
        if (w.late) {
            late_compiled_ += w.compiled;
            if (made) {
                late_made_++;
                ListShader(w.hash, w.stage);
            }
        } else if (made) {
            warm_made_++;
        }
        blobs_.try_emplace(w.hash, w.code);
        late_shaders_.erase(w.hash);
    }
    if (!ended) return;
    warm_shaders_ = {};
    warm_on_ = false;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_from_).count();
    LOGR("d3d11: %u of %u shaders from earlier sessions ready after %.1f s", warm_made_, warm_count_, secs);
}

// the pass's shaders, kept under key; null when they can't be made
const Pass* D3D11Backend::EnsurePass(uint64_t key, const char* hlsl, const char* vs_entry, const char* ps_entry) {
    auto it = passes_.find(key);
    if (it != passes_.end()) return it->second.vs ? &it->second : nullptr;
    Pass& p = passes_[key];
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(hlsl, vs_entry, "vs_5_0", vh);
    ID3DBlob* ps = Compile(hlsl, ps_entry, "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    p.vs = VertexShader(vh, vs);
    p.ps = PixelShader(ph, ps);
    if (!p.vs || !p.ps) {
        p = {};
        return nullptr;
    }
    return &p;
}

// the full screen triangle's shaders and states: constants at b0 and b1, the blit samplers, no depth, no blend;
// callers bind the views and the target
void D3D11Backend::BindPass(const Pass& pass, const void* constants, size_t bytes) {
    WriteConstants(pass_cb_.Get(), constants, bytes);
    constants_held_ = false;
    ID3D11Buffer* cbs[2] = {pass_cb_.Get(), pass_cb_.Get()};
    ctx_->VSSetConstantBuffers(0, 2, cbs);
    ctx_->PSSetConstantBuffers(0, 2, cbs);
    ID3D11SamplerState* smp[4];
    for (int i = 0; i < 4; i++) smp[i] = blit_samplers_[i].Get();
    ctx_->PSSetSamplers(0, 4, smp);
    ctx_->VSSetShader(pass.vs.Get(), nullptr, 0);
    ctx_->GSSetShader(nullptr, nullptr, 0);
    ctx_->PSSetShader(pass.ps.Get(), nullptr, 0);
    ctx_->IASetInputLayout(nullptr);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->RSSetState(pass_raster_.Get());
    ctx_->OMSetDepthStencilState(no_depth_.Get(), 0);
    ctx_->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFF);
}

constexpr uint64_t kBlitPassKey = 0xB117;

void D3D11Backend::Blit(ID3D11ShaderResourceView* src, const float uvrect[4], const BlitOptions& o) {
    const Pass* pass = EnsurePass(kBlitPassKey, kBlitHlsl, "vs", "psmain");
    if (!pass) return;
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    ID3D11ShaderResourceView* views[2] = {src, lut_srv_.Get()};
    ctx_->PSSetShaderResources(0, 2, views);
    BindPass(*pass, c, sizeof(c));
    if (o.over) ctx_->OMSetBlendState(over_blend_.Get(), nullptr, 0xFFFFFFFF);
    ctx_->Draw(3, 0);
}

// false when the pass's shaders can't be made: nothing is drawn. No view stays bound after it, so what was read can
// be drawn to next
bool D3D11Backend::DrawPass(const PassDraw& d) {
    uint64_t key = Hash(d.ps_entry, std::strlen(d.ps_entry), Hash(d.vs_entry, std::strlen(d.vs_entry)));
    key = Hash(d.hlsl, std::strlen(d.hlsl), key);
    const Pass* pass = EnsurePass(key, d.hlsl, d.vs_entry, d.ps_entry);
    if (!pass) return false;
    ID3D11ShaderResourceView* const none[4] = {};
    ctx_->PSSetShaderResources(0, 4, none);
    SetBlitTarget(d.rtv, d.w, d.h);
    ID3D11ShaderResourceView* const views[4] = {d.src[0], d.src[1], d.src[2], d.src[3]};
    ctx_->PSSetShaderResources(0, 4, views);
    BindPass(*pass, d.constants, d.count * sizeof(float));
    if (d.blend >= 0) {
        const float f[4] = {d.blend, d.blend, d.blend, d.blend};
        ctx_->OMSetBlendState(factor_blend_.Get(), f, 0xFFFFFFFF);
    }
    if (d.shade) ctx_->OMSetBlendState(shade_blend_.Get(), nullptr, 0xFFFFFFFF);
    if (d.twice) ctx_->OMSetBlendState(twice_blend_.Get(), nullptr, 0xFFFFFFFF);
    if (d.scissor) ctx_->RSSetScissorRects(1, d.scissor);
    ctx_->Draw(3, 0);
    ctx_->PSSetShaderResources(0, 4, none);
    return true;
}

// t as a fmt target of w x h the passes draw into and read, made when it is not that; false when it can't be
bool D3D11Backend::EnsurePassTexture(PassTexture& t, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (t.rtv && t.w == w && t.h == h && t.fmt == fmt) return true;
    t = {};
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(fmt, w, h);
    td.BindFlags |= D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.res)) ||
        FAILED(dev_->CreateRenderTargetView(t.res.Get(), nullptr, &t.rtv)) ||
        FAILED(dev_->CreateShaderResourceView(t.res.Get(), nullptr, &t.srv))) {
        t = {};
        return false;
    }
    t.w = w;
    t.h = h;
    t.fmt = fmt;
    return true;
}

// a texture the passes look values up in, filled from data: rows of w texels, bpp bytes each
bool D3D11Backend::CreateLookupTexture(PassTexture& t, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t bpp,
                                       const uint8_t* data) {
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(fmt, w, h);
    td.Usage = D3D11_USAGE_IMMUTABLE;
    D3D11_SUBRESOURCE_DATA init{data, w * bpp, 0};
    if (FAILED(dev_->CreateTexture2D(&td, &init, &t.res)) ||
        FAILED(dev_->CreateShaderResourceView(t.res.Get(), nullptr, &t.srv))) {
        t = {};
        return false;
    }
    t.w = w;
    t.h = h;
    t.fmt = fmt;
    return true;
}

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t D3D11Backend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// the surface's target at its size, null when there is none
Target* D3D11Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data);
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s, gw, gh);
    auto it = targets_.find(SizedTargetKey(data, depth, gw, gh));
    if (it == targets_.end() || it->second.gw != gw || it->second.gh != gh) return nullptr;
    UpdateTargetUsed(data);
    return &it->second;
}

// the surface's target, made again at its size when that changed
Target* D3D11Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data);
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = SizedTargetKey(data, depth, gw, gh);
    UpdateTargetUsed(data);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) {
        if (bound_rt_ == &it->second || bound_ds_ == &it->second) bound_rt_ = bound_ds_ = nullptr;
        targets_.erase(it);
    }
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
    if (!CreateTargetResource(t) || !CreateTargetViews(t)) return nullptr;
    g_perf.targets++;
    t.data = data;
    t.bytes = depth ? gw * gh * 4 : GuestPitch(gw) * gh;
    t.epoch = DirtyEpoch(data);
    t.sig = MemSig(data, t.bytes);
    auto& ref = targets_[key] = std::move(t);
    return &ref;
}

// the host texture of a new target, at render scale
bool D3D11Backend::CreateTargetResource(Target& t) {
    float sc = scale_;
    // the title's shadow picture and its depth, made larger (g_boost)
    if (boost_set_ > 1 && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed)) {
        constexpr float kMost = 8192.0f;
        float boosted = std::min(sc * boost_set_, kMost / float(t.gw));
        if (boosted > sc) {
            sc = boosted;
            t.boosted = true;
            if (!t.depth) LOGR("d3d11: the %ux%u target is made %.0f pixels wide", t.gw, t.gh, t.gw * sc);
        }
    }
    t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(t.depth ? kDepthTypeless : t.fmt, t.w, t.h);
    td.BindFlags |= t.depth ? D3D11_BIND_DEPTH_STENCIL : D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.res))) return false;
    // the scene and its depth multisampled (the title's small maps and copies stay as they are)
    if (msaa_ > 1 && t.gw == guest_w_ && t.gh == guest_h_) {
        td.SampleDesc.Count = msaa_;
        if (!t.depth) td.BindFlags = D3D11_BIND_RENDER_TARGET;
        if (SUCCEEDED(dev_->CreateTexture2D(&td, nullptr, &t.ms))) {
            t.samples = msaa_;
        } else {
            LOGE("d3d11: no %ux%u target with %u samples", t.w, t.h, msaa_);
        }
    }
    return true;
}

// The shadow picture's depth (d3d::SunShadows): where a draw into the picture's colour target rt goes while the title
// asks for it, with no colour. Depth targets of the renderer's own, no larger than kSunSize across (the colour
// picture is made up to twice that, to be read sharp; a depth compared over a box of texels need not be). The
// frame's first use starts its picture (SunBegin), and a clear of the picture starts it again. Null while the title
// does not ask for it this frame, or it could not be made.
Target* D3D11Backend::SunDepth(Target& rt, bool clear) {
    if (!sun_on_ || sun_failed_ || !ShadowPicture(rt) || rt.samples > 1) return nullptr;
    if (!MakeSunDepth(sun_w_, rt) || (sun_keep_ == kSunStill && !MakeSunDepth(sun_k_[1 - sun_kept_i_], rt))) {
        sun_failed_ = true;
        LOGE("d3d11: no depth for the shadow picture: its shadows are its silhouettes");
        return nullptr;
    }
    if (clear || !sun_begun_) SunBegin();
    return sun_keep_ == kSunStill ? &sun_k_[1 - sun_kept_i_] : &sun_w_;
}

// t as the picture rt's depth, made if it is not or the picture has another size; false if it could not be
bool D3D11Backend::MakeSunDepth(Target& t, const Target& rt) {
    uint32_t w = std::min(rt.w, kSunSize), h = std::min(rt.h, kSunSize);
    if (t.res && t.w == w && t.h == h) return true;
    if (t.res) DropSunDepth();  // all of them: a kept part of another size is no use
    t = Target{};
    t.depth = true;
    t.sun = true;
    t.gw = rt.gw, t.gh = rt.gh, t.w = w, t.h = h, t.data = rt.data;
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(kSunDepthTypeless, t.w, t.h);
    td.BindFlags |= D3D11_BIND_DEPTH_STENCIL;
    D3D11_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = kSunDepthFormat;
    dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = kSunDepthRead;
    sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.res)) ||
        FAILED(dev_->CreateDepthStencilView(t.res.Get(), &dv, &t.dsv)) ||
        FAILED(dev_->CreateShaderResourceView(t.res.Get(), &sv, &t.srv))) {
        t = Target{};
        return false;
    }
    ctx_->ClearDepthStencilView(t.dsv.Get(), D3D11_CLEAR_DEPTH, kDepthFar, 0);
    if (&t == &sun_w_) LOGR("d3d11: the shadow picture keeps its depth, %ux%u", t.w, t.h);
    return true;
}

// This frame's shadow picture started, by what the title said its draws will be (d3d::SunPicture::keep): all of it or
// only what moves, into the picture the world reads, cleared for all of it and for what moves a copy of the kept part;
// or what does not move, or a share of it, into the part being made, cleared when its number is new, the picture the
// world reads left as the last frame had it. The part being made becomes the kept one when a frame asks for it.
void D3D11Backend::SunBegin() {
    sun_begun_ = true;
    sun_drawn_ = true;
    auto clear = [&](Target& t) { ctx_->ClearDepthStencilView(t.dsv.Get(), D3D11_CLEAR_DEPTH, kDepthFar, 0); };
    // (the kept part's view at t4 off: the part may be the one drawn into next)
    ID3D11ShaderResourceView* const none = nullptr;
    ctx_->PSSetShaderResources(4, 1, &none);
    if (sun_keep_ == kSunStill) {
        int made = 1 - sun_kept_i_;
        if (sun_k_id_[made] != sun_id_) {
            clear(sun_k_[made]);
            sun_k_id_[made] = sun_id_;
        }
        return;
    }
    if (sun_keep_ == kSunMoving) {
        if (sun_k_id_[sun_kept_i_] != sun_id_ && sun_k_id_[1 - sun_kept_i_] == sun_id_) sun_kept_i_ = 1 - sun_kept_i_;
        Target& kept = sun_k_[sun_kept_i_];
        if (kept.res && sun_k_id_[sun_kept_i_] == sun_id_) {
            // what moves alone in the picture the world reads, the kept part read beside it: no copy of it
            clear(sun_w_);
            sun_two_ = true;
            if (!sun_kept_) {
                sun_kept_ = true;
                LOGR("d3d11: the shadow picture's still part is kept between frames, read beside what moves");
            }
            return;
        }
        g_sun_static_lost.fetch_add(1, std::memory_order_relaxed);  // the title draws that part again
    }
    clear(sun_w_);
    sun_two_ = false;
}

void D3D11Backend::DropSunDepth() {
    for (Target* t : {&sun_w_, &sun_k_[0], &sun_k_[1]}) {
        if (!t->res) continue;
        if (bound_ds_ == t) {
            ctx_->OMSetRenderTargets(0, nullptr, nullptr);
            bound_rt_ = bound_ds_ = nullptr;
        }
        *t = Target{};
    }
    sun_k_id_[0] = sun_k_id_[1] = -1;
    sun_two_ = false;
}

// the most samples up to want that the scene's formats take
uint32_t D3D11Backend::Samples(uint32_t want) {
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        UINT levels = 0;
        return SUCCEEDED(dev_->CheckMultisampleQualityLevels(f, n, &levels)) && levels;
    };
    while (n > 1 && !(has(kBgra) && has(kDepthFormat))) n--;
    if (want > 1 || n > 1) LOGR("d3d11: MSAA %ux (asked %u)", n, want);
    return n;
}

// a multisampled target's single sample copy, res, brought up to date for a read: colour resolved, depth by its first
// sample. No target is bound after a depth's
void D3D11Backend::Flatten(Target& t) {
    constexpr uint64_t kDepthFlattenKey = ~1ull;  // its shaders in passes_
    if (!t.ms || !t.stale) return;
    t.stale = false;
    if (!t.depth) {
        ctx_->ResolveSubresource(t.res.Get(), 0, t.ms.Get(), 0, t.fmt);
        return;
    }
    static const std::string hlsl = std::string("#define MS\n") + kDepthHlsl;
    const Pass* pass = EnsurePass(kDepthFlattenKey, hlsl.c_str(), "vs", "psmain");
    if (!pass) return;
    ID3D11ShaderResourceView* const none[4] = {};
    ctx_->PSSetShaderResources(0, 4, none);
    ctx_->OMSetRenderTargets(0, nullptr, t.dsv.Get());
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(t.w, t.h);
    ID3D11ShaderResourceView* view = t.ms_srv.Get();
    ctx_->PSSetShaderResources(0, 1, &view);
    float c[4] = {};
    BindPass(*pass, c, sizeof(c));
    ctx_->OMSetDepthStencilState(depth_copy_.Get(), 0);
    ctx_->Draw(3, 0);
    ctx_->PSSetShaderResources(0, 1, none);
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
}

// the target's views, cleared as a new Direct3D 12 target starts
bool D3D11Backend::CreateTargetViews(Target& t) {
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sv.Texture2D.MipLevels = 1;
    if (t.depth) {
        D3D11_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        if (FAILED(dev_->CreateDepthStencilView(t.res.Get(), &dv, &t.dsv))) return false;
        sv.Format = kDepthRead;
        ctx_->ClearDepthStencilView(t.dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, kDepthFar, 0);
        if (t.ms) {
            dv.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DMS;
            D3D11_SHADER_RESOURCE_VIEW_DESC mv{};
            mv.Format = kDepthRead;
            mv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMS;
            if (FAILED(dev_->CreateDepthStencilView(t.ms.Get(), &dv, &t.ms_dsv)) ||
                FAILED(dev_->CreateShaderResourceView(t.ms.Get(), &mv, &t.ms_srv))) {
                return false;
            }
            ctx_->ClearDepthStencilView(t.ms_dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, kDepthFar, 0);
        }
    } else {
        if (FAILED(dev_->CreateRenderTargetView(t.res.Get(), nullptr, &t.rtv))) return false;
        sv.Format = t.fmt;
        float black[4] = {0, 0, 0, 0};
        ctx_->ClearRenderTargetView(t.rtv.Get(), black);
        if (t.ms) {
            if (FAILED(dev_->CreateRenderTargetView(t.ms.Get(), nullptr, &t.ms_rtv))) return false;
            ctx_->ClearRenderTargetView(t.ms_rtv.Get(), black);
        }
    }
    return SUCCEEDED(dev_->CreateShaderResourceView(t.res.Get(), &sv, &t.srv));
}

void D3D11Backend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == presents_) return;
    }
    target_used_[data] = presents_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, presents_};
}

// long unused: the title freed it and other data is at this address now
bool D3D11Backend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return presents_ - used > kStaleFrames;
}

// BGRA pixels into a new w x h texture
ComPtr<ID3D11ShaderResourceView> D3D11Backend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch,
                                                                  uint32_t w, uint32_t h) {
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(kBgra, w, h);
    td.Usage = D3D11_USAGE_IMMUTABLE;
    D3D11_SUBRESOURCE_DATA init{px.data(), pitch, 0};
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    if (SUCCEEDED(dev_->CreateTexture2D(&td, &init, &tex))) dev_->CreateShaderResourceView(tex.Get(), nullptr, &srv);
    return srv;
}

// CPU pixels of a color surface into its host target, scaled
void D3D11Backend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        LOG_FIRST(4, "d3d11: CPU pixels drawn over target %08X", t.data);
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    ComPtr<ID3D11ShaderResourceView> tex = CreatePixelTexture(px, pitch, d.width, d.height);
    if (!tex) return;
    SetBlitTarget(Rtv(t), t.w, t.h);
    float uv[4] = {0, 0, 1, 1};
    Blit(tex.Get(), uv, {.alpha = true, .mul = 1 / t.range, .rtv = t.fmt, .over = over});
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// a copy of the target to read while drawing to it
ID3D11ShaderResourceView* D3D11Backend::Feedback(Target& t) {
    if (!t.fb) {
        D3D11_TEXTURE2D_DESC td = Texture2DDesc(t.fmt, t.w, t.h);
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.fb))) return nullptr;
        dev_->CreateShaderResourceView(t.fb.Get(), nullptr, &t.fb_srv);
    }
    Flatten(t);
    ctx_->CopyResource(t.fb.Get(), t.res.Get());
    return t.fb_srv.Get();
}

float D3D11Backend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw) return 1;
    return float(t->w) / float(t->gw);
}

constexpr uint64_t kDepthCopyKey = ~0ull;  // DepthCopy's shaders in passes_

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool D3D11Backend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1) {
        return false;
    }
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    const Pass* pass = EnsurePass(kDepthCopyKey, kDepthHlsl, "vs", "psmain");
    if (!pass) return false;
    Target& dst = di->second;
    Target& src = si->second;
    if (cap_.file) fprintf(cap_.file, "%04u depth copy %08X to %08X\n", cap_.i++, src.data, dst.data);
    Flatten(src);
    ctx_->OMSetRenderTargets(0, nullptr, Dsv(dst));
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(dst.w, dst.h);
    ID3D11ShaderResourceView* view = src.srv.Get();
    ctx_->PSSetShaderResources(0, 1, &view);
    float none[4] = {};
    BindPass(*pass, none, sizeof(none));
    ctx_->OMSetDepthStencilState(depth_copy_.Get(), 0);
    ctx_->Draw(3, 0);
    dst.drawn = true;
    return true;
}

bool D3D11Backend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h || rt->samples != ds->samples)) ds = nullptr;
    if (rt && !ds) {
        // the shadow picture while its depth is kept: into that alone, no colour
        ds = SunDepth(*rt);
        if (ds) rt = nullptr;
    }
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        rt->drawn = true;
        rt->stale = true;
    }
    if (ds) {
        ds->drawn = true;
        ds->stale = true;
    }
    if (rt != bound_rt_ || ds != bound_ds_) {
        ID3D11RenderTargetView* rtv = rt ? Rtv(*rt) : nullptr;
        ctx_->OMSetRenderTargets(rt ? 1 : 0, rt ? &rtv : nullptr, ds ? Dsv(*ds) : nullptr);
        bound_rt_ = rt;
        bound_ds_ = ds;
    }
    return true;
}

// sets sh.vh and sh.vs_code, compiling the shader on a cache miss
// (or, for a draw that can wait, `late`, leaving it to the threads with sh.vs_late set)
void D3D11Backend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) {
        sh.vh = vit->second;
        sh.vs_code = KnownShader(sh.vh, late, sh.vs_late);
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    if (sh.quad) src = QuadHlsl(std::move(src));
    sh.vs_code = DrawShader(std::move(src), "vs_5_0", kListVertex, late, sh.vh, sh.vs_late);
    shader_src_[sh.vkey] = sh.vh;
}

bool D3D11Backend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < 4; i++) stages.srv[i] = BindTexture(s, i, stages);
    }
    // textures may have drawn copies that unbound the targets
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    // (a texture's copy of a target this draw writes was made before the draw)
    if (bound_rt_) bound_rt_->stale = true;
    if (bound_ds_) bound_ds_->stale = true;
    return true;
}

ID3D11ShaderResourceView* D3D11Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    stages.levels[stage] = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return nullptr;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;
    // rendered by the GPU: sample the target itself; DXT data loaded over a target's memory is not it
    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height));
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed) {
        return BindTargetTexture(s, stage, d, tit->second, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}

ID3D11ShaderResourceView* D3D11Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                                          DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return nullptr;
    bool feedback = &t == draw_rt_;
    bool sun = sun_on_ && !sun_failed_ && sun_w_.res && !feedback && ShadowPicture(t);
    // Into the shadow picture's depth nothing reads the picture: the level's meshes are drawn into it with it still on
    // their stages, as the world reads it.
    if (sun && draw_ds_ && draw_ds_->sun) return nullptr;
    // the shadow picture read by its depth (d3d::SunShadows). Read before anything cleared or drew it this frame (a
    // frame with nothing to put in it), it is started here: what moved in the last frame is not left in it.
    if (sun) {
        if (!sun_begun_ && sun_keep_ != kSunStill) SunBegin();
        stages.rt[stage] = true;
        info.kind = kTex2D;
        info.flags |= kTexTarget | kTexSun | kTexSunTwo;
        stages.two = true;
        stages.kept = SunKept();
        bool light = stage > 0 && stages.srv[stage - 1] && stages.info[stage - 1].kind == kTex2D && !stages.rt[stage - 1];
        if (light) info.flags |= kTexSunLight;
        return sun_w_.srv.Get();
    }
    stages.rt[stage] = true;
    stages.smooth[stage] = t.boosted;
    info.flags |= kTexTarget;
    if (t.boosted && !t.depth) info.flags |= kTexCrisp;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    // a pass shrinking it averages each tap over a console texel, else upscaled taps skip texels and ghost. Shrinking:
    // the target read holds more texels than the one drawn to. One only taller or wider is a picture laid on the
    // scene (a 512x512 shadow picture drawn over a 640x480 frame was boxed into a blur, at many taps a pixel).
    Target* rt = FindTarget(s.rt, false);
    float k = float(t.w) / (t.gw * stages.k[stage]);
    bool shrinks = rt && (t.gw > rt->gw || t.gh > rt->gh) && uint64_t(t.gw) * t.gh > uint64_t(rt->gw) * rt->gh;
    if (!t.depth && k > kUpscaledMin && rt != &t && shrinks) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return Feedback(t);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    Flatten(t);
    return t.srv.Get();
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
ID3D11ShaderResourceView* D3D11Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d,
                                                         const FormatInfo& fi, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    const uint32_t* colours = palette.va ? palette.colours : nullptr;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return nullptr;
    // cheap change check once per frame: lock epochs plus a sample of the bytes
    if (tx.frame != presents_ + 1 || !same || tx.palette != palette.hash) {
        tx.frame = presents_ + 1;
        tx.palette = palette.hash;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        auto perf_t = PerfClock::now();
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data) ^ palette.hash;
        g_perf.sig += PerfMs(perf_t);
        if (sig != tx.sig || !same) {
            PerfScope perf_up{g_perf.texup};
            g_perf.texups++;
            g_perf.texup_bytes += total;
            tx.sig = sig;
            UploadTexture(tx, d, p, colours);
            tx.pack_gen = 0;
        }
    }
    if (tx.pack_gen != latch_gen_) LatchPackKey(tx, d, fi, colours);
    if (tx.pack_key) LatchPackImage(tx);
    if (stage == 0 && (tx.mark & texture_override::kMirror)) stages.mirror = true;
    if (stage == 0 && (tx.mark & texture_override::kSky)) stages.sky = true;
    if (stage == 0 && (tx.mark & texture_override::kSkyLayer)) stages.sky_layer = true;
    const Tex& drawn = tx.swap ? *tx.swap : tx;
    stages.levels[stage] = drawn.levels;
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    return drawn.srv.Get();
}

// false when the texture could not be made, its entry dropped
bool D3D11Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    tx.w = d.width;
    tx.h = d.height;
    tx.levels = d.levels;
    if (fi.compressed && ((tx.w & 3) || (tx.h & 3))) {
        tx.w = (tx.w + 3) & ~3u;
        tx.h = (tx.h + 3) & ~3u;
        tx.levels = 1;
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = tx.fmt;
    HRESULT hr;
    if (d.depth > 1) {
        D3D11_TEXTURE3D_DESC td{tx.w, tx.h, d.depth, tx.levels, tx.fmt, D3D11_USAGE_DEFAULT,
                                D3D11_BIND_SHADER_RESOURCE, 0, 0};
        ComPtr<ID3D11Texture3D> t3;
        hr = dev_->CreateTexture3D(&td, nullptr, &t3);
        tx.res = t3;
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D;
        sv.Texture3D.MipLevels = tx.levels;
    } else {
        D3D11_TEXTURE2D_DESC td = Texture2DDesc(tx.fmt, tx.w, tx.h);
        td.MipLevels = tx.levels;
        td.ArraySize = d.cube ? 6 : 1;
        td.MiscFlags = d.cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0;
        ComPtr<ID3D11Texture2D> t2;
        hr = dev_->CreateTexture2D(&td, nullptr, &t2);
        tx.res = t2;
        sv.ViewDimension = d.cube ? D3D11_SRV_DIMENSION_TEXTURECUBE : D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = tx.levels;
    }
    if (FAILED(hr) || FAILED(dev_->CreateShaderResourceView(tx.res.Get(), &sv, &tx.srv))) {
        textures_.erase(key);
        return false;
    }
    return true;
}

// one level as UpdateSubresource reads it: rows of row_size bytes, pitch apart, slices of rows each; px is used as
// it is when it holds them all, else copied into scratch with the missing rows zero
struct LevelRows {
    const uint8_t* p;
    UINT pitch;
    UINT slice;
};

LevelRows PadLevel(const std::vector<uint8_t>& px, uint32_t pitch, UINT row_size, UINT rows, UINT slices,
                   std::vector<uint8_t>& scratch) {
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    if (pitch >= row_size && src_rows >= rows) return {px.data(), pitch, UINT(src_rows * pitch)};
    scratch.assign(size_t(row_size) * rows * slices, 0);
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows && y < src_rows; y++) {
            uint8_t* dst = scratch.data() + (size_t(z) * rows + y) * row_size;
            std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
        }
    }
    return {scratch.data(), row_size, row_size * rows};
}

void D3D11Backend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                      uint32_t pitch) {
    UINT w = std::max(1u, tx.w >> l);
    UINT h = std::max(1u, tx.h >> l);
    UINT slices = std::max(1u, tx.d.depth >> l);
    bool bc = Compressed(tx.fmt);
    UINT row_size = (bc ? (w + 3) / 4 : w) * FormatBytes(tx.fmt);
    UINT rows = bc ? (h + 3) / 4 : h;
    std::vector<uint8_t> scratch;
    LevelRows r = PadLevel(px, pitch, row_size, rows, slices, scratch);
    ctx_->UpdateSubresource(tx.res.Get(), D3D11CalcSubresource(l, f, tx.levels), nullptr, r.p, r.pitch, r.slice);
}

void D3D11Backend::UploadTexture(Tex& tx, const TextureDesc& d, const uint8_t* p, const uint32_t* colours) {
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void D3D11Backend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    tx.pack_gen = latch_gen_;
    tx.swap = nullptr;
    uint64_t key = texturedumper::Key(d, fi, p, colours);
    texturedumper::Dump(key, d, p, colours);
    // dumping alone keys the bytes too: the pack image is not drawn then
    tx.pack_key = texturedumper::Replacing() ? key : 0;
    tx.mark = texture_override::Marks(d, p);
    // the title's own picture comes before the pack's
    if (auto pic = texture_override::Find(d, p, scale_)) {
        tx.swap = OverrideTexture(std::move(pic));
        tx.pack_key = 0;
    }
}

// a GPU copy of the title's picture, made once for each picture it hands out
const Tex* D3D11Backend::OverrideTexture(std::shared_ptr<const texture_override::Picture> pic) {
    auto it = override_textures_.find(pic.get());
    if (it == override_textures_.end()) {
        texturedumper::Image img;
        img.format = DXGI_FORMAT_B8G8R8A8_UNORM;
        img.width = pic->width;
        img.height = pic->height;
        img.levels.resize(1);
        img.levels[0].pitch = pic->width * 4;
        img.levels[0].px.resize(pic->argb.size() * 4);
        std::memcpy(img.levels[0].px.data(), pic->argb.data(), img.levels[0].px.size());  // 0xAARRGGBB is BGRA in memory
        const texture_override::Picture* id = pic.get();
        it = override_textures_.emplace(id, std::make_pair(std::move(pic), Tex{})).first;
        CreatePackTexture(it->second.second, img);
    }
    return it->second.second.srv ? &it->second.second : nullptr;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void D3D11Backend::LatchPackImage(Tex& tx) {
    auto it = pack_textures_.find(tx.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tx.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tx.pack_key = 0;
            return;
        }
        it = pack_textures_.emplace(tx.pack_key, Tex{}).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.srv) tx.swap = &it->second;
    tx.pack_key = 0;
}

void D3D11Backend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    r.w = img.width;
    r.h = img.height;
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(r.fmt, img.width, img.height);
    td.MipLevels = r.levels;
    ComPtr<ID3D11Texture2D> t2;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t2))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    r.res = t2;
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    dev_->CreateShaderResourceView(r.res.Get(), nullptr, &r.srv);
}

// sets sh.ph and sh.ps_code, compiling the shader on a cache miss
// (`late` as for the vertex shader, with sh.ps_late)
void D3D11Backend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(sh.pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) {
        sh.ph = pit->second;
        sh.ps_code = KnownShader(sh.ph, late, sh.ps_late);
        return;
    }
    sh.ps_code = DrawShader(PixelHlsl(pk), "ps_5_0", kListPixel, late, sh.ph, sh.ps_late);
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

void D3D11Backend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    }
    k.topo = uint32_t(a.topology);
    k.has_rt = bound_rt_ != nullptr;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? bound_rt_->fmt : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, bound_ds_, k);
    if (bound_ds_ && bound_ds_->sun) {
        // into the shadow picture: the nearest to its camera kept whatever the title's depth state, pushed a little
        // further along the light where a surface slants to it, so it does not shadow itself where it is read
        constexpr uint32_t kLessEqual = 0x203;  // GL_LEQUAL, as the title's states hold it
        constexpr int32_t kSunBias = -8;        // 16 bit steps
        constexpr float kSunSlope = -1.5f;
        k.sun = 1;
        k.zen = 1;
        k.zwrite = 1;
        k.blend = k.src = k.dst = k.op = k.wmask = 0;  // no colour: one set of states whatever the title blends by
        k.zfunc = kLessEqual;
        k.sten = 0;
        k.zbias = kSunBias;
        k.zslope = kSunSlope;
    }
    KeyRasterizer(s, a, k);
}

// the program for the key's shaders, vertex layout and points, made once
const Program* D3D11Backend::EnsureProgram(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    bool points = k.topo == uint32_t(Topology::Points);
    uint64_t shaders[3] = {k.vs, k.ps, points ? 1 + uint64_t(k.sprite) : 0};
    uint64_t key = Hash(k.elements, sizeof(k.elements), Hash(shaders, sizeof(shaders), k.regs));
    auto it = programs_.find(key);
    if (it != programs_.end()) return &it->second;
    g_perf.psos++;
    Program& p = programs_[key];
    ComPtr<ID3D11VertexShader>& v = vs_[k.vs];
    if (!v) VertexShader(k.vs, vs);
    ComPtr<ID3D11PixelShader>& f = ps_[k.ps];
    // (none for a draw of depth alone, into the shadow picture's)
    if (!f && ps) PixelShader(k.ps, ps);
    // a point is drawn as its whole console pixel, or a sprite as its square, by a geometry shader
    if (points) {
        ComPtr<ID3D11GeometryShader>& gs = point_gs_[k.sprite];
        uint64_t h;
        ID3DBlob* code = gs ? nullptr : Compile(k.sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_5_0", h);
        if (code) dev_->CreateGeometryShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &gs);
        p.gs = gs;
    }
    D3D11_INPUT_ELEMENT_DESC el[16];
    UINT n = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        el[n++] = {"ATTR", r, DXGI_FORMAT(e & 0xFF), (e >> 8) & 0xFF, e >> 16, D3D11_INPUT_PER_VERTEX_DATA, 0};
    }
    if (n && FAILED(dev_->CreateInputLayout(el, n, vs->GetBufferPointer(), vs->GetBufferSize(), &p.layout))) {
        LOGE("d3d11: input layout creation failed");
        return &p;
    }
    p.vs = v;
    p.ps = f;
    return &p;
}

// blend, depth stencil and rasterizer states as the key has them, dropped together when Direct3D 11's limit nears
const States& D3D11Backend::EnsureStates(const PsoKey& k) {
    StateKey sk = MakeStateKey(k);
    uint64_t key = Hash(&sk, sizeof(sk));
    auto it = states_.find(key);
    if (it != states_.end()) return it->second;
    if (states_.size() >= kStateObjectsMax) states_.clear();
    States& st = states_[key];
    D3D11_BLEND_DESC bd{};
    auto& b = bd.RenderTarget[0];
    b.BlendEnable = k.blend;
    b.SrcBlend = Blend(k.src, false);
    b.DestBlend = Blend(k.dst, false);
    b.BlendOp = BlendOp(k.op);
    b.SrcBlendAlpha = Blend(k.src, true);
    b.DestBlendAlpha = Blend(k.dst, true);
    b.BlendOpAlpha = BlendOp(k.op);
    b.RenderTargetWriteMask = UINT8(k.wmask);
    dev_->CreateBlendState(&bd, &st.blend);
    D3D11_DEPTH_STENCIL_DESC dd{};
    dd.DepthEnable = k.zen;
    dd.DepthWriteMask = k.zwrite ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
    dd.DepthFunc = ReversedCmp(k.zfunc);
    dd.StencilEnable = k.sten;
    dd.StencilReadMask = UINT8(k.smask);
    dd.StencilWriteMask = UINT8(k.swmask);
    D3D11_DEPTH_STENCILOP_DESC so{StencilOp(k.sfail), StencilOp(k.szfail), StencilOp(k.spass), Cmp(k.sfunc)};
    dd.FrontFace = dd.BackFace = so;
    dev_->CreateDepthStencilState(&dd, &st.depth);
    // points are drawn by the geometry shader solid, front facing and never culled
    bool points = k.topo == uint32_t(Topology::Points);
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = k.fill == kFillWireframe && !points ? D3D11_FILL_WIREFRAME : D3D11_FILL_SOLID;
    rd.CullMode = k.cull && !points ? D3D11_CULL_BACK : D3D11_CULL_NONE;
    rd.FrontCounterClockwise = k.ccw && !points;
    rd.DepthBias = k.zbias;
    rd.SlopeScaledDepthBias = k.zslope;
    rd.DepthClipEnable = TRUE;
    rd.ScissorEnable = TRUE;
    dev_->CreateRasterizerState(&rd, &st.raster);
    return st;
}

// the key's states with the blend factor and stencil reference
void D3D11Backend::ApplyStates(const State& s, const PsoKey& k) {
    const States& st = EnsureStates(k);
    float factor[4];
    Color(SimpleState(s, kMBlendColor), factor);
    ctx_->OMSetBlendState(st.blend.Get(), factor, 0xFFFFFFFF);
    ctx_->OMSetDepthStencilState(st.depth.Get(), SimpleState(s, kMStencilRef) & 0xFF);
    ctx_->RSSetState(st.raster.Get());
}

void D3D11Backend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                                   GuestExtent size, DrawConstants& c) {
    FillSurfaceConstants(s, size, c);
    // points: host pixels per console pixel, also keeps them off the far edge pull out of screen passes
    if (k.topo == uint32_t(Topology::Points)) c.surf[3] = TargetScale();
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    FillDepthConstants(s, sh, k, c);
    bool reads_target = stages.rt[0] || stages.rt[1] || stages.rt[2] || stages.rt[3];
    float rt_shift = reads_target ? RenderTargetShift(s, sh, TargetScale()) : 0.0f;
    FillTextureConstants(s, stages, rt_shift, c);
    std::memcpy(c.sun, sun_, sizeof(c.sun));
    std::memcpy(c.mirror, mirror_, sizeof(c.mirror));
    std::memcpy(c.sky, sky_, sizeof(c.sky));
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    if (!constants_held_ || std::memcmp(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc))) {
        WriteConstants(vsc_cb_.Get(), s.vsc.data(), sizeof(s.vsc));
        std::memcpy(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    }
    if (!constants_held_ || std::memcmp(&last_dc_, &c, sizeof(c))) {
        WriteConstants(dc_cb_.Get(), &c, sizeof(c));
        last_dc_ = c;
    }
    if (!constants_held_) {
        ID3D11Buffer* cbs[2] = {vsc_cb_.Get(), dc_cb_.Get()};
        ctx_->VSSetConstantBuffers(0, 2, cbs);
        ctx_->GSSetConstantBuffers(0, 2, cbs);
        ctx_->PSSetConstantBuffers(0, 2, cbs);
        constants_held_ = true;
    }
}

D3D11_SAMPLER_DESC StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, bool fixed,
                                uint32_t aniso) {
    D3D11_SAMPLER_DESC sd = {};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    D3D11_FILTER_TYPE fmin = lin(min) ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT;
    D3D11_FILTER_TYPE fmag = lin(mag) ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT;
    D3D11_FILTER_TYPE fmip = mip == kTexfLinear ? D3D11_FILTER_TYPE_LINEAR : D3D11_FILTER_TYPE_POINT;
    if (stages.smooth[i]) fmin = fmag = D3D11_FILTER_TYPE_LINEAR;
    sd.Filter = D3D11_FILTER(fmin << 4 | fmag << 2 | fmip);
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced only where the title filters across mip levels and the texture has them
    if (aniso && lin(min) && mip && stages.levels[i] > 1 && !stages.info[i].shadow) an = aniso;
    if (an > 1) {
        sd.Filter = D3D11_FILTER_ANISOTROPIC;
        sd.MaxAnisotropy = std::min<uint32_t>(an, 16);
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp, unless the fixed
    // function moves this stage's out of that range with a texture matrix or generates them
    if (fixed && ((t[kTssTexCoordIndex] >> 16 & 7) || (t[kTssTextureTransformFlags] & 7))) clamp = false;
    sd.AddressU = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.AddressV = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.AddressW = Address(t[kTssAddressW]);
    // the title can ask past the range the hardware takes
    sd.MipLODBias = std::clamp(Bits(t[kTssMipLodBias]), kLodBiasMin, kLodBiasMax);
    sd.MinLOD = float(t[kTssMaxMipLevel]);
    sd.MaxLOD = mip ? D3D11_FLOAT32_MAX : sd.MinLOD;
    Color(t[kTssBorderColor], sd.BorderColor);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, Direct3D tests r OP texel; both reversed (g_reversed_depth) keep the OP
        sd.Filter = lin(min) || lin(mag) ? D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                                         : D3D11_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
        sd.ComparisonFunc = Cmp(s.rs[kRsShadowFunc]);
        sd.MaxAnisotropy = 0;
    }
    return sd;
}

// a stage without a texture reads a null view, which gives 0 as Direct3D 12's null views do
void D3D11Backend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages) {
    ctx_->PSSetShaderResources(0, 4, stages.srv);
    if (stages.two) ctx_->PSSetShaderResources(4, 1, &stages.kept);
    bool fixed = !a.pretransformed && !((s.vs_handle & 1) && s.vs && !s.vs->program.empty());
    bool clamp = ReadsUnitTexcoords(s, a) && UnitTexcoords(a);
    uint32_t aniso = app::Get().aniso;
    D3D11_SAMPLER_DESC sd[4];
    for (int i = 0; i < 4; i++) sd[i] = StageSampler(s, i, stages, clamp, fixed, aniso);
    uint64_t key = Hash(sd, sizeof(sd));
    auto it = samplers_.find(key);
    if (it == samplers_.end()) {
        if (samplers_.size() >= kStateObjectsMax / 4) samplers_.clear();
        it = samplers_.emplace(key, Samplers{}).first;
        for (int i = 0; i < 4; i++) dev_->CreateSamplerState(&sd[i], &it->second.s[i]);
    }
    ID3D11SamplerState* smp[4];
    for (int i = 0; i < 4; i++) smp[i] = it->second.s[i].Get();
    ctx_->PSSetSamplers(0, 4, smp);
}

void D3D11Backend::SetViewportScissor(const State& s, uint32_t gw) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    D3D11_VIEWPORT vp{0, 0, W, H, 0, 1};
    ctx_->RSSetViewports(1, &vp);
    D3D11_RECT rect = ViewportScissorRect(s, gw, W, H);
    ctx_->RSSetScissorRects(1, &rect);
}

// size bytes of p into the ring at the returned offset, or into a buffer of their own when they don't fit it
UINT D3D11Backend::Stream(const void* p, UINT size, UINT align, ComPtr<ID3D11Buffer>& buf) {
    g_perf.upload += size;
    if (size > kRingBytes) {
        g_perf.overflow++;
        D3D11_BUFFER_DESC bd{size, D3D11_USAGE_IMMUTABLE, D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER, 0, 0, 0};
        D3D11_SUBRESOURCE_DATA init{p, 0, 0};
        dev_->CreateBuffer(&bd, &init, &buf);
        return 0;
    }
    UINT at = (ring_pos_ + align - 1) & ~(align - 1);
    D3D11_MAP mode = D3D11_MAP_WRITE_NO_OVERWRITE;
    if (at + size > kRingBytes) {
        at = 0;
        mode = D3D11_MAP_WRITE_DISCARD;
    }
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(ring_.Get(), 0, mode, 0, &m))) return 0;
    std::memcpy(static_cast<uint8_t*>(m.pData) + at, p, size);
    ctx_->Unmap(ring_.Get(), 0);
    ring_pos_ = at + size;
    buf = ring_;
    return at;
}

void D3D11Backend::DrawGeometry(const Assembled& a) {
    ComPtr<ID3D11Buffer> bufs[16];
    ID3D11Buffer* raw[16];
    UINT strides[16];
    UINT offsets[16];
    // One draw's vertices and indices are in the ring together: a wrap discards what the ring held, so it comes
    // before the draw's first bytes and not between its vertices and its indices (which drew one frame's mesh from
    // whatever the new memory held).
    uint64_t need = 0;
    for (uint32_t i = 0; i < a.buffer_count; i++)
        if (a.buffers[i].bytes <= kRingBytes) need += uint64_t(a.buffers[i].bytes) + 16;
    uint64_t ibytes64 = uint64_t(a.index_count) * (a.index16 ? 2 : 4);
    if (ibytes64 <= kRingBytes) need += ibytes64 + 4;
    if (need <= kRingBytes && ring_pos_ + need > kRingBytes) ring_pos_ = kRingBytes;
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        offsets[i] = Stream(b.src, b.bytes, 16, bufs[i]);
        raw[i] = bufs[i].Get();
        strides[i] = b.stride;
    }
    ctx_->IASetVertexBuffers(0, a.buffer_count, raw, strides, offsets);
    ctx_->IASetPrimitiveTopology(PrimitiveTopology(a));
    if (!a.index_count) {
        ctx_->Draw(a.draw_count, 0);
        return;
    }
    ComPtr<ID3D11Buffer> ib;
    UINT ibytes = a.index_count * (a.index16 ? 2 : 4);
    UINT at = Stream(a.index_src, ibytes, 4, ib);
    ctx_->IASetIndexBuffer(ib.Get(), a.index16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT, at);
    ctx_->DrawIndexed(a.index_count, 0, a.base_vertex);
}

void D3D11Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    hold_.drew = true;
    if (SpriteOnStage3(s, prim)) {
        Draw(SpriteStageZero(s), prim, start, count, indices);
        return;
    }
    PerfScope perf_draw{g_perf.draw};
    if (s.zs.data) dof_draws_++;
    g_perf.draws++;
    if (cap_.file) CapStep(s.rt);
    if (DepthCopy(s)) return;
    Assembled& a = asm_;
    {
        PerfScope perf_assemble{g_perf.assemble};
        if (!Assemble(s, prim, start, count, indices, a)) return;
    }
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    if (!BindTargets(s)) return;
    // Into the shadow picture's depth. What is blended in with no alpha test is see-through all over (glass, water, a
    // mark laid on the ground): it casts nothing a depth test would make solid, and is not drawn.
    bool into_sun = bound_ds_ && bound_ds_->sun;
    if (into_sun && SimpleState(s, kMBlendEnable) && !SimpleState(s, kMAlphaTestEnable)) return;
    // And there a pixel shader is run only where it can leave a pixel out (a fence's or a tree's cut-out). The rest is
    // depth alone, from the vertex shader: no pixel shader, and none of the work on the stages' textures.
    bool depth_only = into_sun && !bound_rt_ && !Discards(s);

    // vertex shader
    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    // (what no session has compiled is left to other threads where the draw can wait for it: not drawn then)
    bool late = CanWait(s, a, into_sun);
    EnsureVertexShader(s, a, sh, late);

    // stage textures, then the pixel shader made for them
    DrawTextures stages{};
    PixelKey pk;
    if (!depth_only) {
        if (!BindStageTexturesAndTargets(s, stages)) return;
        pk = MakePixelKey(s, stages.info);
        pk.quad = sh.quad;
        sh.pkey = Hash(&pk, sizeof(pk));
        EnsurePixelShader(pk, sh, late);
        if (!sh.ps_code && !sh.ps_late && !sun_failed_ && std::any_of(std::begin(pk.tex), std::end(pk.tex), [](const TexInfo& t) { return t.flags & kTexSun; })) {
            sun_failed_ = true;  // from the next draw the picture's alpha, as before
            LOGE("d3d11: the shadow picture's depth test did not compile: its shadows are its silhouettes");
        }
    }
    if (!sh.vs_code || (!sh.ps_code && !depth_only)) return;  // (also: left to the threads, vs_late or ps_late)

    // shaders and states
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite;
    const Program* prog = EnsureProgram(k, sh.vs_code, sh.ps_code);
    if (!prog->vs) return;
    // a solid surface with a mirroring texture: drawn again after, with the last frame's picture mirrored in it
    bool mirror = stages.mirror && !k.blend && k.zen && k.has_rt && k.topo == uint32_t(Topology::Triangles) &&
                  !sh.quad && !sh.sprite && MirrorReady(s);
    // a layer of the sky the renderer's clouds stand in for, in a frame whose dome got them: left out
    if (stages.sky_layer && sky_drawn_ == presents_ && sky_v_.sent == presents_ && bound_rt_ && !depth_only) return;
    // the dome of the sky: drawn again after, with the renderer's clouds over it
    bool sky = stages.sky && !k.blend && k.has_rt && !depth_only && k.topo == uint32_t(Topology::Triangles) && !sh.quad &&
               !sh.sprite && SkyReady(s);
    ctx_->VSSetShader(prog->vs.Get(), nullptr, 0);
    ctx_->GSSetShader(prog->gs.Get(), nullptr, 0);
    ctx_->PSSetShader(prog->ps.Get(), nullptr, 0);
    ctx_->IASetInputLayout(prog->layout.Get());
    ApplyStates(s, k);

    // constants, texture views and samplers, viewport and scissor
    GuestExtent size;
    SurfaceSize(bound_rt_ || into_sun ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    UploadConstants(s, sh, k, stages, size, c);
    if (cap_.file) {
        WriteDrawLine(cap_, s, {prim, count, bound_ds_ ? s.zs.data : 0}, k, c);
        CaptureTextures(s, stages);
        EndDrawLine(cap_, s, a, count, c);
        if (!depth_only) CaptureShaders(cap_, s, a, sh, pk);
    }
    if (!depth_only) SetTextureViewsAndSamplers(s, a, stages);
    SetViewportScissor(s, size.w);

    // geometry, counted while the title runs a visibility test
    uint32_t query = BeginCountedDraw(s);
    DrawGeometry(a);
    EndCountedDraw(query);
    if (mirror) DrawMirror(s, a, sh, k);
    if (sky) DrawSky(s, a, sh, k);
}

// A mirroring draw of the frame's scene (stage 0's texture marked, bound_rt_ and bound_ds_ its targets): whether it
// gets its second draw. The frame's first such draw says where the view lies in the target (the title's Reflections
// call comes before the scene has set its viewport) and fills the constants; the answer holds for the frame.
// It takes the last frame's view, the copies made of that frame and the same viewport in both; a water drawn whole
// (d3d::Water) is drawn without them too, with the sky's colour for its mirror.
bool D3D11Backend::MirrorReady(const State& s) {
    MirrorView& now = mirror_v_[0];
    if (now.sent != presents_ || mirror_failed_) return false;
    Target* rt = bound_rt_;
    if (!rt || !bound_ds_ || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    mirror_seen_ = presents_;
    if (now.placed) return mirror_ok_;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    float x0 = std::clamp(std::floor(float(v.x) * sc), 0.0f, float(rt->w));
    float y0 = std::clamp(std::floor(float(v.y) * sc), 0.0f, float(rt->h));
    float x1 = std::clamp(std::floor(float(v.x + v.w) * sc), 0.0f, float(rt->w));
    float y1 = std::clamp(std::floor(float(v.y + v.h) * sc), 0.0f, float(rt->h));
    if (x1 <= x0 || y1 <= y0 || v.max_z <= v.min_z) return false;
    const float* p = now.p;
    float zr = v.max_z - v.min_z;
    now.vp[0] = x0, now.vp[1] = y0, now.vp[2] = x1 - x0, now.vp[3] = y1 - y0;
    // (as Occlusion: the title's depth is 1 - the stored one)
    now.zp[0] = p[4] * zr;
    now.zp[1] = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    now.placed = true;
    mirror_ok_ = false;
    const MirrorView& was = mirror_v_[1];
    bool last = was.placed && was.sent + 1 == presents_ && !std::memcmp(was.vp, now.vp, sizeof(now.vp));
    bool copies = mirror_c_srv_ && mirror_z_srv_ && mirror_kept_ + 1 == presents_ && mirror_w_ == rt->w &&
                  mirror_h_ == rt->h && mirror_fmt_ == rt->fmt;
    bool whole = p[23] > 0;
    mirror_read_ = last && copies;
    if (!mirror_read_ && !whole) return false;
    if (!mirror_ps_) {
        mirror_ps_ = Compile(MirrorHlsl(), "main", "ps_5_0", mirror_ph_);
        if (!mirror_ps_) {
            mirror_failed_ = true;
            LOGE("d3d11: the reflections' shader did not compile: surfaces are drawn without");
            return false;
        }
        LOGR("d3d11: %s, from the last frame's picture, %ux%u", whole ? "new water on, its mirror" : "reflections on",
             rt->w, rt->h);
    }
    // the view matrices' rows (the world's axes in view space) and places; with no last frame to read, this one's
    // stands in its place and the shader is told not to read
    const MirrorView& from = mirror_read_ ? was : now;
    const float* a = p + 8;
    const float* b = from.p + 8;
    const float* t = p + 17;
    const float* u = from.p + 17;
    float (*m)[4] = mirror_;
    for (int i = 0; i < 4; i++) m[0][i] = p[i], m[2][i] = from.p[i];
    m[1][0] = now.zp[0], m[1][1] = now.zp[1], m[1][2] = p[6], m[1][3] = p[7];
    m[3][0] = from.zp[0], m[3][1] = from.zp[1], m[3][2] = mirror_read_ ? 1.0f : 0.0f, m[3][3] = 0;
    // this view to the world (the rotation's transpose), the world to the last view
    for (int j = 0; j < 3; j++) {
        float place = u[j];
        for (int c = 0; c < 3; c++) {
            float e = a[0 + c] * b[0 + j] + a[3 + c] * b[3 + j] + a[6 + c] * b[6 + j];
            m[4 + j][c] = e;
            place -= t[c] * e;
        }
        m[4 + j][3] = place;
    }
    // (with w the dot with (position, 1) is the height in the world)
    for (int c = 0; c < 3; c++) m[7][c] = a[6 + c];
    m[7][3] = -(t[0] * a[6] + t[1] * a[7] + t[2] * a[8]);
    for (int r = 0; r < 2; r++) {
        float place = 0;
        for (int c = 0; c < 3; c++) {
            m[8 + r][c] = a[r * 3 + c];
            place -= t[c] * a[r * 3 + c];
        }
        m[8 + r][3] = place;
    }
    std::memcpy(m[10], now.vp, sizeof(now.vp));
    // the water drawn whole: its colour and how rough, the sky and the glint, the way to the sun in view space
    for (int c = 0; c < 4; c++) m[11][c] = p[20 + c], m[12][c] = p[24 + c];
    for (int c = 0; c < 3; c++) m[13][c] = p[28] * a[c] + p[29] * a[3 + c] + p[30] * a[6 + c];
    m[13][3] = p[31];  // how hard it rains
    std::memcpy(m[14], p + 32, sizeof(float) * 4 * 12);  // what fell in it
    mirror_ok_ = true;
    return true;
}

// The draw just made, again: the same geometry (its buffers are still set) and vertex shader, the mirror's pixel
// shader blended over it by its alpha where the surface is the nearest thing (its own depth, drawn a moment ago,
// passes), writing no depth. A water drawn whole is the same draw: its alpha is 1 but far off and in the fog.
void D3D11Backend::DrawMirror(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k) {
    constexpr uint32_t kSrcAlpha = 0x302, kInvSrcAlpha = 0x303, kAdd = 0x8006;  // as the title's states hold them
    constexpr uint32_t kLessEqual = 0x203;
    constexpr uint32_t kColour = 7;  // red, green and blue: the target's alpha stays the surface's
    PsoKey mk;
    std::memcpy(&mk, &k, sizeof(mk));
    mk.ps = mirror_ph_;
    mk.blend = 1;
    mk.src = kSrcAlpha;
    mk.dst = kInvSrcAlpha;
    mk.op = kAdd;
    mk.wmask = k.wmask & kColour;
    mk.zwrite = 0;
    mk.zfunc = kLessEqual;
    const Program* prog = EnsureProgram(mk, sh.vs_code, mirror_ps_);
    if (!prog->vs || !prog->ps) return;
    ctx_->PSSetShader(prog->ps.Get(), nullptr, 0);
    ApplyStates(s, mk);
    // (not read: null views, the shader loads none of them)
    ID3D11ShaderResourceView* from[4] = {};
    if (mirror_read_) from[0] = mirror_c_srv_.Get(), from[1] = mirror_z_srv_.Get();
    ctx_->PSSetShaderResources(0, 4, from);
    if (a.index_count) {
        ctx_->DrawIndexed(a.index_count, 0, a.base_vertex);
    } else {
        ctx_->Draw(a.draw_count, 0);
    }
}

// The dome of the title's sky is being drawn into the frame's scene (stage 0's texture marked, bound_rt_ its target):
// whether it gets its second draw. The frame's first such draw says where the scene lies in the target (the title's
// Clouds call comes before the scene has set its viewport) and fills the constants.
bool D3D11Backend::SkyReady(const State& s) {
    SkyView& now = sky_v_;
    if (now.sent != presents_ || sky_failed_) return false;
    Target* rt = bound_rt_;
    if (!rt || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    if (!sky_ps_) {
        sky_ps_ = Compile(SkyHlsl(), "main", "ps_5_0", sky_ph_);
        if (!sky_ps_) {
            sky_failed_ = true;
            LOGE("d3d11: the sky's shader did not compile: the sky is drawn without its clouds");
            return false;
        }
        LOGR("d3d11: the sky's clouds are on, %ux%u", rt->w, rt->h);
    }
    if (!now.placed) {
        const Viewport& v = s.viewport;
        float sc = float(rt->w) / float(rt->gw);
        float x0 = std::clamp(std::floor(float(v.x) * sc), 0.0f, float(rt->w));
        float y0 = std::clamp(std::floor(float(v.y) * sc), 0.0f, float(rt->h));
        float x1 = std::clamp(std::floor(float(v.x + v.w) * sc), 0.0f, float(rt->w));
        float y1 = std::clamp(std::floor(float(v.y + v.h) * sc), 0.0f, float(rt->h));
        if (x1 <= x0 || y1 <= y0) return false;
        const float* p = now.p;
        float (*m)[4] = sky_;
        for (int i = 0; i < 4; i++) m[0][i] = p[i];
        m[1][0] = x0, m[1][1] = y0, m[1][2] = x1 - x0, m[1][3] = y1 - y0;
        std::memcpy(m[2], p + 4, sizeof(float) * 4 * 8);
        now.placed = true;
    }
    sky_drawn_ = presents_;
    return true;
}

// The dome's draw just made, again: the same geometry (its buffers are still set), vertex shader and constants, the
// sky's pixel shader laid over it by (one, 1 - alpha), writing colour alone.
void D3D11Backend::DrawSky(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k) {
    constexpr uint32_t kOne = 1, kInvSrcAlpha = 0x303, kAdd = 0x8006;  // as the title's states hold them
    constexpr uint32_t kColour = 7;  // red, green and blue: the target's alpha stays the dome's
    PsoKey sk;
    std::memcpy(&sk, &k, sizeof(sk));
    sk.ps = sky_ph_;
    sk.blend = 1;
    sk.src = kOne;
    sk.dst = kInvSrcAlpha;
    sk.op = kAdd;
    sk.wmask = k.wmask & kColour;
    sk.zwrite = 0;
    const Program* prog = EnsureProgram(sk, sh.vs_code, sky_ps_);
    if (!prog->vs || !prog->ps) {
        sky_drawn_ = UINT64_MAX;  // (this frame's sky is the title's own, whole)
        return;
    }
    ctx_->PSSetShader(prog->ps.Get(), nullptr, 0);
    ApplyStates(s, sk);
    if (a.index_count) {
        ctx_->DrawIndexed(a.index_count, 0, a.base_vertex);
    } else {
        ctx_->Draw(a.draw_count, 0);
    }
}

// The world's scene is done (s its targets): its colour and depth are kept for the next frame's mirroring draws, in a
// frame the title sent Reflections and while such draws were seen in the last half second of frames.
void D3D11Backend::MirrorKeep(const State& s) {
    constexpr uint64_t kIdle = 30;
    if (mirror_v_[0].sent != presents_ || mirror_failed_ || mirror_seen_ == UINT64_MAX || presents_ - mirror_seen_ > kIdle) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    if (!mirror_c_srv_ || !mirror_z_srv_ || mirror_w_ != rt->w || mirror_h_ != rt->h || mirror_fmt_ != rt->fmt) {
        mirror_c_srv_.Reset();
        mirror_z_srv_.Reset();
        mirror_c_.Reset();
        mirror_z_.Reset();
        mirror_w_ = rt->w;
        mirror_h_ = rt->h;
        mirror_fmt_ = rt->fmt;
        // (the depth's copy is made as the depth itself is: a copy takes the same format, read through the same view)
        D3D11_TEXTURE2D_DESC cd = Texture2DDesc(rt->fmt, rt->w, rt->h);
        D3D11_TEXTURE2D_DESC zd = Texture2DDesc(kDepthTypeless, ds->w, ds->h);
        zd.BindFlags |= D3D11_BIND_DEPTH_STENCIL;
        D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = kDepthRead;
        sv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sv.Texture2D.MipLevels = 1;
        if (FAILED(dev_->CreateTexture2D(&cd, nullptr, &mirror_c_)) ||
            FAILED(dev_->CreateShaderResourceView(mirror_c_.Get(), nullptr, &mirror_c_srv_)) ||
            FAILED(dev_->CreateTexture2D(&zd, nullptr, &mirror_z_)) ||
            FAILED(dev_->CreateShaderResourceView(mirror_z_.Get(), &sv, &mirror_z_srv_))) {
            mirror_c_srv_.Reset();
            mirror_z_srv_.Reset();
            mirror_failed_ = true;
            LOGE("d3d11: no copies of the frame for the reflections: surfaces are drawn without");
            return;
        }
    }
    Flatten(*rt);
    Flatten(*ds);
    ctx_->CopyResource(mirror_c_.Get(), rt->res.Get());
    ctx_->CopyResource(mirror_z_.Get(), ds->res.Get());
    mirror_kept_ = presents_;
}

void D3D11Backend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        TextureDesc d;
        if (!s.textures[size_t(i)] || !Describe(s.textures[size_t(i)], d)) continue;
        bool tg = targets_.count(SizedTargetKey(d.data, Format(d.format).depth, d.width, d.height));
        ID3D11ShaderResourceView* srv = stages.srv[i];
        fprintf(cap_.file, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height,
                tg ? " target" : "", srv ? "" : " unbound");
        if (srv && !tg && stages.info[i].kind == kTex2D && cap_.seen.insert(d.data).second) {
            cap_tex_.push_back({srv, d.data, d.width, d.height});
        }
    }
}

// a draw while the title counts visible pixels gets an occlusion query of its own, kNoQuery otherwise
uint32_t D3D11Backend::BeginCountedDraw(const State& s) {
    if (!s.simple[kMCountEnable >> 2]) return kNoQuery;
    uint32_t query = query_next_++ % kQueries;
    ComPtr<ID3D11Query>& q = queries_[query];
    D3D11_QUERY_DESC qd{D3D11_QUERY_OCCLUSION, 0};
    if (!q && FAILED(dev_->CreateQuery(&qd, &q))) {
        LOG_FIRST(1, "d3d11: no occlusion queries, visibility tests stay pending");
        return kNoQuery;
    }
    ctx_->Begin(q.Get());
    return query;
}

void D3D11Backend::EndCountedDraw(uint32_t query) {
    if (query == kNoQuery) return;
    ctx_->End(queries_[query].Get());
    counted_.push_back({query, SamplesPerPixel()});
}

// the console counts its own pixels: the bound target's scale comes out
float D3D11Backend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1;
    return float(t->w) * float(t->h) / (float(t->gw) * float(t->gh)) * float(t->samples);
}

// reports whose queries the GPU has finished, in order, written as the console's GPU writes them: time, count, then 0
// for done
void D3D11Backend::DeliverReports() {
    constexpr uint32_t kTime = 0;
    constexpr uint32_t kTimeHigh = 4;
    constexpr uint32_t kCount = 8;
    constexpr uint32_t kStatus = 12;
    while (!reports_.empty()) {
        const Report& r = reports_.front();
        double pixels = 0;
        for (const Query& q : r.queries) {
            UINT64 n = 0;
            if (ctx_->GetData(queries_[q.index].Get(), &n, sizeof(n), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) return;
            pixels += double(n) / q.samples_per_pixel;
        }
        kernel::W32(r.va + kTime, uint32_t(presents_));
        kernel::W32(r.va + kTimeHigh, 0);
        kernel::W32(r.va + kCount, uint32_t(std::lround(pixels)));
        std::atomic_thread_fence(std::memory_order_release);
        kernel::W32(r.va + kStatus, 0);
        reports_.pop_front();
    }
}

// the GPU is idle after it: every report asked for so far is written, as a title waiting on one expects
void D3D11Backend::Flush() {
    WaitIdle();
    DeliverReports();
}

// Direct3D 11 has no fence to wait on: an event query ends what was sent, a read without DONOTFLUSH sends it
void D3D11Backend::WaitIdle() {
    D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
    if (!idle_ && FAILED(dev_->CreateQuery(&qd, &idle_))) {
        ctx_->Flush();
        return;
    }
    ctx_->End(idle_.Get());
    while (ctx_->GetData(idle_.Get(), nullptr, 0, 0) == S_FALSE) SwitchToThread();
}

// rs: the rects buffer, reused across targets
void D3D11Backend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs) {
    rs.clear();
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; i++) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * sizeof(r), sizeof(r));
            rs.push_back(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        rs.push_back(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    bool whole = rs.size() == 1 && rs[0].left == 0 && rs[0].top == 0 && rs[0].right == LONG(t.w) &&
                 rs[0].bottom == LONG(t.h);
    float col[4] = {};
    uint8_t mask = 0;
    if (!t.depth) {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, Direct3D's write mask has the same order
        mask = uint8_t((c.flags & kClearTarget) >> 4);
    }
    if (!whole || (!t.depth && mask != D3D11_COLOR_WRITE_ENABLE_ALL)) {
        ClearRects(t, c, col, mask, rs);
    } else if (t.depth) {
        UINT cf = ((c.flags & kClearZ) ? D3D11_CLEAR_DEPTH : 0) | ((c.flags & kClearStencil) ? D3D11_CLEAR_STENCIL : 0);
        ctx_->ClearDepthStencilView(Dsv(t), cf, 1 - std::clamp(c.z, 0.0f, 1.0f), UINT8(c.stencil));
    } else {
        ctx_->ClearRenderTargetView(Rtv(t), col);
    }
    t.drawn = true;
}

constexpr uint64_t kRectClearKey = 0xC1EA;

// a quad per rect, scissored to it: the colour channels in mask, or depth and stencil written whatever they hold
void D3D11Backend::ClearRects(Target& t, const ClearArgs& c, const float col[4], uint8_t mask,
                              const std::vector<RECT>& rs) {
    const Pass* pass = EnsurePass(kRectClearKey, kRectClearHlsl, "vs", "ps");
    if (!pass) return;
    float k[8] = {col[0], col[1], col[2], col[3], 1 - std::clamp(c.z, 0.0f, 1.0f)};
    if (t.depth) {
        ctx_->OMSetRenderTargets(0, nullptr, Dsv(t));
    } else {
        ID3D11RenderTargetView* rtv = Rtv(t);
        ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    }
    bound_rt_ = bound_ds_ = nullptr;
    D3D11_VIEWPORT vp{0, 0, float(t.w), float(t.h), 0, 1};
    ctx_->RSSetViewports(1, &vp);
    BindPass(*pass, k, sizeof(k));
    ctx_->OMSetBlendState(channel_blend_[t.depth ? 0 : mask].Get(), nullptr, 0xFFFFFFFF);
    if (t.depth) {
        uint32_t which = c.flags & (kClearZ | kClearStencil);
        ctx_->OMSetDepthStencilState(clear_depth_[which].Get(), c.stencil & 0xFF);
    }
    for (const RECT& r : rs) {
        if (r.right <= r.left || r.bottom <= r.top) continue;
        ctx_->RSSetScissorRects(1, &r);
        ctx_->Draw(3, 0);
    }
}

void D3D11Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                         uint32_t stencil) {
    hold_.drew = true;
    PerfScope perf_clear{g_perf.clear};
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_.i++, s.rt.data, s.zs.data,
                flags, color, z);
    }
    // not D3DCLEAR values (backend.h): what a title asks of its picture beside the console's own
    if (flags & kClearSun) {
        if (count == kSunRects && rects) {
            float p[4 * kSunRects];
            std::memcpy(p, rects, sizeof(p));
            std::memcpy(sun_, p, sizeof(sun_));
            sun_keep_ = int(p[20]);
            sun_id_ = int(p[21]);
            sun_on_ = true;
            sun_begun_ = false;
        }
        return;
    }
    if (flags & kClearSunView) {
        if (count == kSunViewRects && rects) {
            std::memcpy(sun_view_, rects, sizeof(sun_view_));
            sun_view_on_ = true;
        }
        return;
    }
    if (flags & kClearSky) {
        if (count == kSkyRects && rects) {
            sky_v_ = {};
            std::memcpy(sky_v_.p, rects, sizeof(sky_v_.p));
            sky_v_.sent = presents_;
        }
        return;
    }
    if (flags & kClearMirror) {
        if (count == kMirrorRects && rects) {
            // a new frame's view: the one before becomes the last
            if (mirror_v_[0].sent != presents_) mirror_v_[1] = mirror_v_[0];
            mirror_v_[0] = {};
            std::memcpy(mirror_v_[0].p, rects, sizeof(mirror_v_[0].p));
            mirror_v_[0].sent = presents_;
            mirror_ok_ = false;
        }
        return;
    }
    if (flags & kClearOcclusion) {
        if (count == kOcclusionRects && rects) {
            float p[4 * kOcclusionRects];
            std::memcpy(p, rects, sizeof(p));
            Occlusion(s, p);
        }
        return;
    }
    if (flags & kClearShade) {
        if (count == kShadeRects && rects) {
            float p[4 * kShadeRects];
            std::memcpy(p, rects, sizeof(p));
            CloudShade(s, p);
        }
        return;
    }
    DepthOfFieldStep(s, flags);
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    std::vector<RECT> rs;
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    // the shadow picture while its depth is kept: that is started in the colour's place (SunBegin), which is not drawn
    if (rt && SunDepth(*rt, true)) rt = nullptr;
    for (Target* t : {rt, ds}) {
        if (t) ClearTarget(*t, s, c, rs);
    }
}

// multiplies occlusion from the scene's depth into its colour, p as d3d::Occlusion sends it. The frame's own scene
// only: views drawn to smaller targets are left. Where the title gave the view's place in the shadow picture
// (d3d::SunOcclusion) and its depth was drawn this frame, the shade is lighter in the sun.
void D3D11Backend::Occlusion(const State& s, const float p[4 * kOcclusionRects]) {
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    for (PassTexture& t : ao_) {
        if (!EnsurePassTexture(t, kAoFormat, rt->w, rt->h)) {
            LOGE("d3d11: no %ux%u ambient occlusion target", rt->w, rt->h);
            return;
        }
    }
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u occlusion rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    LOG_FIRST(1, "d3d11: ambient occlusion %s %ux%u, radius %.1f, projection %.4f %.4f, view z %.6f / (depth - %.8f)",
              p[6] == 2 ? "near" : p[6] ? "GTAO" : "SSAO", rt->w, rt->h, p[7], 1 / p[0], 1 / p[1], p[4], p[5]);
    // b1 of kAoHlsl: proj, zp with the viewport's depth range and the stored depth reversed, vp, opt (its step written
    // per pass), fog, fog colour
    float zr = v.max_z - v.min_z;
    float w = float(rect.right - rect.left);
    float h = float(rect.bottom - rect.top);
    // (the title's depth is 1 - the stored one: taken from the constant here, where the small difference is kept)
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, 0, 0,
                             float(rect.left), float(rect.top), w, h, p[7], kAoMaxSpan * h, 0, 0,
                             p[8], p[9], p[10], p[11] > 0 ? p[11] : 1.0f, p[12], p[13], p[14], 0};
    Target* sun = sun_view_on_ && sun_on_ && sun_begun_ && !sun_failed_ && !sun_shade_failed_ ? &sun_w_ : nullptr;
    sun_view_on_ = false;  // for this view only (the gun's scene is shaded after it)
    if (sun) {
        std::memcpy(c + 24, sun_view_, 12 * sizeof(float));
        c[36] = std::clamp(sun_view_[12], 0.0f, 1.0f);
        c[37] = sun_view_[13];
        c[39] = 1;
    }
    Flatten(*ds);
    PassDraw raw{kAoHlsl, "vs", p[6] == 1 ? "gtao" : "occlusion", ao_[0].rtv.Get(), rt->w, rt->h, {ds->srv.Get()},
                 c, kAoConstants};
    raw.scissor = &rect;
    // what is held near the eye (d3d::OcclusionNear) has a first pass of its own
    bool held_drawn = false;
    if (p[6] == 2 && !ao_near_failed_) {
        PassDraw held = raw;
        held.hlsl = AoNearHlsl().c_str();
        held.ps_entry = "occlusion_near";
        held_drawn = DrawPass(held);
        if (!held_drawn) {
            ao_near_failed_ = true;  // the plain pass from here on
            LOGE("d3d11: ambient occlusion's pass for the gun and hands was not made: they are shaded as the world is");
        }
    }
    if (!held_drawn && !DrawPass(raw)) return;
    PassDraw across{kAoHlsl, "vs", "occlusion_blur", ao_[1].rtv.Get(), rt->w, rt->h, {nullptr, ao_[0].srv.Get()},
                    c, kAoConstants};
    across.scissor = &rect;
    c[kAoStepX] = 1;
    if (!DrawPass(across)) return;
    PassDraw down{kAoHlsl, "vs", "occlusion_apply", Rtv(*rt), rt->w, rt->h, {nullptr, ao_[1].srv.Get()},
                  c, kAoConstants};
    down.scissor = &rect;
    down.shade = true;
    c[kAoStepX] = 0;
    c[kAoStepY] = 1;
    if (sun) {
        // the same pass with the scene's depth at t0 and the picture's at t2
        PassDraw lit = down;
        lit.hlsl = AoHlsl(true, true).c_str();
        lit.ps_entry = "occlusion_apply_sun";
        lit.src[0] = ds->srv.Get();
        lit.src[2] = sun->srv.Get();
        lit.src[3] = SunKept();
        if (DrawPass(lit)) {
            rt->drawn = true;
            ao_frame_ = presents_, ao_ds_ = ds, ao_draws_ = dof_draws_;
            return;
        }
        sun_shade_failed_ = true;  // the plain pass from here on
        LOGE("d3d11: ambient occlusion cannot read the shadow picture's depth: it shades the same in sun and shade");
    }
    if (DrawPass(down)) {
        rt->drawn = true;
        ao_frame_ = presents_, ao_ds_ = ds, ao_draws_ = dof_draws_;
    }
}

// The clouds' shadows over the scene just drawn, and the sky's colour in its shade (d3d::CloudShade): one pass that
// multiplies the colour, from the scene's depth and, where the occlusion was laid just before, its picture. Only in a
// frame whose sky got the clouds: the shadows are those clouds'.
// The pattern's picture once it is made; until then, and if it cannot be made, none: the pass works the pattern out
// for every pixel.
ID3D11ShaderResourceView* D3D11Backend::ShadePattern() {
    if (shade_lut_state_ == 0) {
        shade_bake_ = std::async(std::launch::async, BakeCloudShade);
        shade_lut_state_ = 1;
    }
    if (shade_lut_state_ == 1 && shade_bake_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        std::vector<uint8_t> data = shade_bake_.get();
        const uint32_t n = kCloudBakeSize;
        if (data.size() == size_t(n) * n * 2 && CreateLookupTexture(shade_lut_, DXGI_FORMAT_R8G8_UNORM, n, n, 2, data.data())) {
            shade_lut_state_ = 2;
            LOGR("d3d11: the clouds' shadow pattern is read from a picture made once, %ux%u", n, n);
        } else {
            shade_lut_ = {};
            shade_lut_state_ = 3;
            LOGE("d3d11: no picture for the clouds' shadow pattern: it is worked out for every pixel");
        }
    }
    return shade_lut_state_ == 2 ? shade_lut_.srv.Get() : nullptr;
}

void D3D11Backend::CloudShade(const State& s, const float p[4 * kShadeRects]) {
    static const std::string computed = CloudShadeHlsl(), read = CloudShadeHlsl(true);
    if (sky_drawn_ != presents_) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u cloud shade rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    // the occlusion was laid on this scene just before: its picture is this scene's
    bool after = ao_frame_ == presents_ && ao_ds_ == ds && ao_draws_ == dof_draws_;
    bool occluded = p[7] > 0.5f && after && ao_[1].srv && ao_[1].w == rt->w && ao_[1].h == rt->h;
    // b1 of CloudShadeHlsl: the depth as Occlusion gives it, the rest as sent
    float zr = v.max_z - v.min_z;
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    const float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, p[20], p[21],
                                   float(rect.left), float(rect.top), float(rect.right - rect.left), float(rect.bottom - rect.top),
                                   p[6], occluded ? 1.0f : 0.0f, 0, 0,
                                   p[8], p[9], p[10], p[22], p[12], p[13], p[14], p[23], p[16], p[17], p[18], p[11],
                                   p[28], p[29], p[30], p[15], p[27], p[31], p[32], p[33],
                                   p[24], p[25], p[26], p[19]};
    Flatten(*ds);
    ID3D11ShaderResourceView* lut = ShadePattern();
    PassDraw pass{(lut ? read : computed).c_str(), "vs", "main", Rtv(*rt), rt->w, rt->h,
                  {ds->srv.Get(), occluded ? ao_[1].srv.Get() : nullptr, nullptr, lut}, c, kAoConstants};
    pass.scissor = &rect;
    pass.twice = true;
    bool drawn = DrawPass(pass);
    if (drawn) rt->drawn = true;
    if (shade_said_ != (drawn ? 1 : 2)) {
        shade_said_ = drawn ? 1 : 2;
        if (drawn) {
            LOGR("d3d11: the clouds' shadows are on, %ux%u (the most %.2f, the sky's colour %.2f %.2f %.2f)", rt->w, rt->h,
                 p[11], p[24], p[25], p[26]);
        } else {
            LOGE("d3d11: the clouds' shadows could not be drawn: their shader was not made");
        }
    }
}

// A title that draws the world, clears depth alone, draws the gun and clears depth again (g_dof's): the clear that
// ends the gun's scene is where the frame goes out of focus, the gun's depth still there and the HUD not yet drawn.
void D3D11Backend::DepthOfFieldStep(const State& s, uint32_t flags) {
    constexpr uint32_t kWorldDraws = 25;  // fewer is not the world's scene
    if ((flags & kClearTarget) || !(flags & kClearZ) || !s.zs.data) return;
    uint32_t draws = dof_draws_;
    dof_draws_ = 0;
    if (dof_stage_ == 0) {
        if (draws >= kWorldDraws) {
            dof_stage_ = 1;
            MirrorKeep(s);
            // (not when the last frame went on to the gun's end, where this frame's copy is then made: one a frame)
            if (!hdr_scene_late_) HdrKeep(s);
        }
        return;
    }
    if (dof_stage_ != 1) return;
    dof_stage_ = 2;
    if (draws) {
        // the gun by its own depth first, then the frame around the sight picture
        float gun = std::clamp(g_gun_blur.load(std::memory_order_relaxed), 0.0f, 1.0f);
        float around = std::clamp(g_dof.load(std::memory_order_relaxed), 0.0f, 1.0f);
        if (gun > 0.01f) GunBlur(s, gun);
        if (around > 0.01f) DepthOfField(s, around);
    }
    HdrKeep(s);
}

void D3D11Backend::GunBlur(const State& s, float amount) {
    constexpr float kRadius = 0.011f;            // the widest blur, of the frame's height
    constexpr float kNear = 8.0f, kFar = 30.0f;  // near planes away: all of the blur, and none
    // a title's own end for the gun in hand (g_gun_reach), the start kept in proportion: one steady distance for a
    // gun, where reading the end off the picture made the blur jump as the gun kicked
    float end = g_gun_reach.load(std::memory_order_relaxed);
    end = end > 0 && std::isfinite(end) ? std::clamp(end, 2.0f, 400.0f) : kFar;
    float start = kNear * end / kFar;
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = EnsureTarget(s.zs, true);
    if (!rt || !ds || rt->w != ds->w || rt->h != ds->h) return;
    ID3D11ShaderResourceView* colour = Feedback(*rt);
    if (!colour) return;
    Flatten(*ds);
    float clear = g_gun_clear.load(std::memory_order_relaxed);
    clear = clear > 0 && std::isfinite(clear) ? std::min(clear, 2.0f) : 0.0f;
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, start, end,
                        float(rt->w) / float(rt->h), clear};
    if (DrawPass({kGunBlurHlsl, "vs", "gun_blur", Rtv(*rt), rt->w, rt->h, {colour, ds->srv.Get()}, p, 8})) {
        rt->drawn = true;
    }
}

void D3D11Backend::DepthOfField(const State& s, float amount) {
    constexpr float kRadius = 0.014f;              // the widest blur, of the frame's height
    constexpr float kSharp = 0.30f, kWhole = 0.95f;  // half heights from the middle: sharp inside, all of the blur outside
    Target* rt = EnsureTarget(s.rt, false);
    if (!rt) return;
    ID3D11ShaderResourceView* colour = Feedback(*rt);
    if (!colour) return;
    // the frame is shown as a picture of this shape whatever the target's own
    float aspect = app::ShownShape();
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, aspect, kSharp, kWhole};
    if (DrawPass({kDofHlsl, "vs", "dof", Rtv(*rt), rt->w, rt->h, {colour}, p, 8})) rt->drawn = true;
}

// one Blit per rect: for formats or scales that differ
void D3D11Backend::CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l) {
    Flatten(src_t);
    ID3D11RenderTargetView* rtv = Rtv(dst_t);
    ctx_->OMSetRenderTargets(1, &rtv, nullptr);
    float gw = src_t.gw * l.kx, gh = src_t.gh * l.ky;  // the source in the guest pixels the rects use
    float src_scale = float(src_t.w) / gw;
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        float whole_w = std::min(gw, float(dst_t.gw));
        float whole_h = std::min(gh, float(dst_t.gh));
        DrawnRect r{.x0 = 0, .y0 = 0, .x1 = whole_w, .y1 = whole_h};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        D3D11_VIEWPORT vp{r.dx * dst_scale, r.dy * dst_scale, (r.x1 - r.x0) * dst_scale, (r.y1 - r.y0) * dst_scale,
                          0, 1};
        LONG right = std::min(LONG(vp.TopLeftX + vp.Width), LONG(dst_t.w));
        LONG bottom = std::min(LONG(vp.TopLeftY + vp.Height), LONG(dst_t.h));
        D3D11_RECT scissor{LONG(vp.TopLeftX), LONG(vp.TopLeftY), right, bottom};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        ctx_->RSSetViewports(1, &vp);
        ctx_->RSSetScissorRects(1, &scissor);
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        Blit(src_t.srv.Get(), uv, {.alpha = true, .taps = taps, .mul = 1 / dst_t.range, .rtv = dst_t.fmt});
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// one CopySubresourceRegion per rect, clamped to both targets
void D3D11Backend::CopyByRegion(const Target& src_t, Target& dst_t, const CopyList& l) {
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        D3D11_BOX b{0, 0, 0, std::min(src_t.w, dst_t.w), std::min(src_t.h, dst_t.h), 1};
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            b.left = ScaleUnsigned(r.left, dst_scale);
            b.top = ScaleUnsigned(r.top, dst_scale);
            b.right = std::min(ScaleUnsigned(r.right, dst_scale), src_t.w);
            b.bottom = std::min(ScaleUnsigned(r.bottom, dst_scale), src_t.h);
            dx = b.left;
            dy = b.top;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_scale);
                dy = ScaleUnsigned(p.y, dst_scale);
            }
        }
        if (b.right <= b.left || b.bottom <= b.top || dx >= dst_t.w || dy >= dst_t.h) continue;
        b.right = std::min<UINT>(b.right, b.left + dst_t.w - dx);
        b.bottom = std::min<UINT>(b.bottom, b.top + dst_t.h - dy);
        ctx_->CopySubresourceRegion(dst_t.res.Get(), 0, dx, dy, 0, src_t.res.Get(), 0, &b);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D11Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points, float src_kx, float src_ky) {
    hold_.drew = true;
    PerfScope perf_copy{g_perf.copy};
    Target* src_t = FindTarget(src, false);
    if (cap_.file) {
        const char* from = "memory";
        if (src_t) from = src_t->drawn ? "target" : "idle target";
        fprintf(cap_.file, "%04u copy %08X %s to %08X\n", cap_.i++, src.data, from, dst.data);
    }
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "d3d11: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points, .kx = src_kx, .ky = src_ky};
    if (src_t->fmt != dst_t->fmt || src_kx != 1 || src_ky != 1 || dst_t->ms) {
        // formats or scales differ, or the target is multisampled: drawn across
        CopyByDraw(*src_t, *dst_t, l);
        return;
    }
    Flatten(*src_t);
    CopyByRegion(*src_t, *dst_t, l);
    if (cap_.file) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_.i, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void D3D11Backend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    for (auto& t : cap_tex_) {
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        CapSave(t.srv.Get(), t.w, t.h, 1, name);
    }
    fclose(cap_.file);
    cap_.file = nullptr;
    cap_tex_.clear();
    LOGI("d3d11: frame captured to %s", cap_.dir.string().c_str());
}

void D3D11Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = std::max<LONG>(rc.bottom - rc.top, 1);
    // HDR10 when the setting is on and the window's display has Windows HDR on: the back buffers change their format
    // as they change their size, so the setting and the display can change while the game runs
    const app::Settings& set = app::Get();
    if (!set.hdr) hdr_failed_ = false;  // switched off and on again is another try
    bool hdr = hdr_display_ && set.hdr && !hdr_failed_;
    if (w == bb_w_ && h == bb_h_ && hdr == hdr_want_) return;
    // the context lets go of the back buffer first
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    bb_rtv_.Reset();
    ctx_->Flush();
    bool was = hdr_out_;
    hdr_want_ = hdr;
    hdr_out_ = hdr && ResizeBackBuffers(w, h, kHdr10Format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    if (!hdr_out_) {
        UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        if (FAILED(swap_->ResizeBuffers(kSwapBuffers, w, h, kBgra, flags))) LOGE("d3d11: back buffers not resized");
        // (a swap chain that never left SDR is not told anything: it is as it always was)
        ComPtr<IDXGISwapChain3> swap3;
        if ((was || hdr) && SUCCEEDED(swap_.As(&swap3))) swap3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    }
    if (hdr && !hdr_out_) LOGR("d3d11: HDR is on but the swap chain can't show HDR10: the picture is the SDR one");
    if (hdr_out_ != was) {
        LOGR("d3d11: HDR10 output %s", hdr_out_ ? "on" : "off");
        if (!hdr_out_) DropHdrTargets();
    }
    app::g_hdr_out.store(hdr_out_, std::memory_order_relaxed);
    CreateBackBufferView();
    bb_w_ = w;
    bb_h_ = h;
    app::g_window_shape.store(float(w) / float(h), std::memory_order_relaxed);
}

void D3D11Backend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    uint8_t bgra[kRampBytes];
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = bgra + i * 4;
        p[0] = ramp_[kRampBlue + i];
        p[1] = ramp_[kRampGreen + i];
        p[2] = ramp_[kRampRed + i];
        p[3] = 255;
        identity &= ramp_[kRampRed + i] == i && ramp_[kRampGreen + i] == i && ramp_[kRampBlue + i] == i;
    }
    gamma_ = !identity;
    ctx_->UpdateSubresource(lut_.Get(), 0, nullptr, bgra, kRampBytes, 0);
}

// false when the swap chain can't present in that colour space
bool D3D11Backend::ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space) {
    ComPtr<IDXGISwapChain3> swap3;
    if (FAILED(swap_.As(&swap3))) return false;
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(swap_->ResizeBuffers(kSwapBuffers, w, h, fmt, flags))) return false;
    UINT support = 0;
    swap3->CheckColorSpaceSupport(space, &support);
    if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) return false;
    return SUCCEEDED(swap3->SetColorSpace1(space));
}

void D3D11Backend::DropHdrTargets() {
    out_frame_ = out_panel_ = out_mix_ = hdr_scene_ = {};
    hdr_scene_kept_ = UINT64_MAX;
    hdr_scene_live_ = false;
}

// What the window's display tells: whether Windows has HDR on for it, its peak, and Windows' SDR content brightness.
// Asked again when the window is on another display or the displays changed (a factory made before Windows HDR was
// switched no longer tells, hence the new one), and the brightness when the window comes back to the front, which is
// when its slider in Windows' settings may have been moved.
void D3D11Backend::UpdateHdrDisplay() {
    HWND hwnd = static_cast<HWND>(app::Window());
    HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    bool front = GetForegroundWindow() == hwnd;
    bool back = front && !hdr_front_;
    hdr_front_ = front;
    bool current = hdr_factory_ && hdr_factory_->IsCurrent();
    // (a factory that cannot be made anew is not asked for every frame)
    constexpr uint64_t kAskAgain = 60;
    if (mon == hdr_mon_ && (current || presents_ - hdr_asked_ < kAskAgain)) {
        if (back && hdr_display_) {
            hdr_sdr_white_ = SdrWhiteNits(mon);
            app::g_hdr_sdr_white.store(hdr_sdr_white_, std::memory_order_relaxed);
        }
        return;
    }
    hdr_mon_ = mon;
    hdr_asked_ = presents_;
    ComPtr<IDXGIFactory4> fresh;
    if (!current && SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fresh)))) hdr_factory_ = fresh;
    DXGI_OUTPUT_DESC1 desc{};
    bool found = hdr_factory_ && FindOutput(hdr_factory_.Get(), mon, desc);
    bool was = hdr_display_;
    float peak = hdr_display_peak_;
    hdr_display_ = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    hdr_display_peak_ = found && desc.MaxLuminance > 0 && desc.MaxLuminance <= kMaxDisplayPeak ? desc.MaxLuminance : 0;
    hdr_sdr_white_ = hdr_display_ ? SdrWhiteNits(mon) : kDefaultPaperNits;
    app::g_hdr_display.store(hdr_display_, std::memory_order_relaxed);
    app::g_hdr_display_peak.store(hdr_display_peak_, std::memory_order_relaxed);
    app::g_hdr_sdr_white.store(hdr_sdr_white_, std::memory_order_relaxed);
    if (hdr_told_ && was == hdr_display_ && peak == hdr_display_peak_) return;
    hdr_told_ = true;
    if (hdr_display_) {
        LOGR("d3d11: the display has HDR on, peak %.0f nits%s, SDR content brightness %.0f nits; the HDR setting is %s",
             hdr_display_peak_ > 0 ? hdr_display_peak_ : kDefaultPeakNits, hdr_display_peak_ > 0 ? "" : " (not told)",
             hdr_sdr_white_, app::Get().hdr ? "on" : "off");
    } else {
        LOGR("d3d11: the display has HDR off%s", found ? "" : " (no output found for the window)");
    }
}

// alpha: the frame's own alpha is written, else 1
void D3D11Backend::BlitFrame(ID3D11ShaderResourceView* shown, bool alpha) {
    FramePlace at = PlaceFrame(float(bb_w_), float(bb_h_));
    D3D11_VIEWPORT vp{at.x, at.y, at.w, at.h, 0, 1};
    D3D11_RECT scissor{0, 0, LONG(bb_w_), LONG(bb_h_)};
    ctx_->RSSetViewports(1, &vp);
    ctx_->RSSetScissorRects(1, &scissor);
    Blit(shown, at.uv, {.gamma = gamma_, .alpha = alpha});
}

// what the frame shows: the target, SMAA's blend of it when that is on
ID3D11ShaderResourceView* D3D11Backend::PrepareShownFrame(Target& t) {
    Flatten(t);
    if (app::Get().smaa && !g_smaa_off.load(std::memory_order_relaxed)) {
        if (ID3D11ShaderResourceView* aa = Smaa(t.srv.Get(), t.fmt, t.w, t.h)) return aa;
    }
    return t.srv.Get();
}

// SMAA's blend of src, null when it can't run
ID3D11ShaderResourceView* D3D11Backend::Smaa(ID3D11ShaderResourceView* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (EnsureSmaaTextures(fmt, w, h) && DrawSmaaPasses(src, w, h, SmaaHlsl().c_str())) return smaa_[2].srv.Get();
    static bool told = false;  // report level: a release log drops LOG_FIRST's lines
    if (!told) LOGR("d3d11: SMAA is on but could not run: the frame is shown without it");
    told = true;
    return nullptr;
}

// SMAA's lookups (smaa_textures.h: area 160 x 560 in two channels, search 64 x 16 in one) and its own targets: edges,
// then blend weights, then the blended frame in the frame's format
bool D3D11Backend::EnsureSmaaTextures(DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    constexpr DXGI_FORMAT kEdgeFormat = DXGI_FORMAT_R8G8_UNORM, kWeightFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    static_assert(sizeof(kSmaaArea) == 160 * 560 * 2);
    static_assert(sizeof(kSmaaSearch) == 64 * 16);
    if (!smaa_lut_[1].srv) {
        if (!CreateLookupTexture(smaa_lut_[0], DXGI_FORMAT_R8G8_UNORM, 160, 560, 2, kSmaaArea) ||
            !CreateLookupTexture(smaa_lut_[1], DXGI_FORMAT_R8_UNORM, 64, 16, 1, kSmaaSearch)) {
            smaa_lut_[0] = smaa_lut_[1] = {};
            return false;
        }
    }
    bool made = !smaa_[2].rtv || smaa_[2].w != w || smaa_[2].h != h || smaa_[2].fmt != fmt;
    const DXGI_FORMAT f[kSmaaTargets] = {kEdgeFormat, kWeightFormat, fmt};
    for (int i = 0; i < kSmaaTargets; i++) {
        if (!EnsurePassTexture(smaa_[i], f[i], w, h)) {
            for (PassTexture& t : smaa_) t = {};
            return false;
        }
    }
    if (made) LOGR("d3d11: SMAA on, %ux%u", w, h);
    return true;
}

// edges, blend weights, then the blend of src into smaa_[2]
bool D3D11Backend::DrawSmaaPasses(ID3D11ShaderResourceView* src, uint32_t w, uint32_t h, const char* hlsl) {
    // edge detection discards where there is no edge, so the edges start clear each frame
    const float clear[4] = {};
    const float p[8] = {1.0f / w, 1.0f / h, float(w), float(h)};
    ctx_->ClearRenderTargetView(smaa_[0].rtv.Get(), clear);
    if (!DrawPass({hlsl, "vs_edges", "smaa_edges", smaa_[0].rtv.Get(), w, h, {src}, p, 8})) return false;
    ctx_->ClearRenderTargetView(smaa_[1].rtv.Get(), clear);
    if (!DrawPass({hlsl, "vs_weights", "smaa_weights", smaa_[1].rtv.Get(), w, h,
                   {smaa_[0].srv.Get(), smaa_lut_[0].srv.Get(), smaa_lut_[1].srv.Get()}, p, 8})) {
        return false;
    }
    return DrawPass({hlsl, "vs_blend", "smaa_blend", smaa_[2].rtv.Get(), w, h, {src, smaa_[1].srv.Get()}, p, 8});
}

void D3D11Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
}

void D3D11Backend::DrawFrame(Target* t) {
    ID3D11ShaderResourceView* shown = t ? PrepareShownFrame(*t) : nullptr;
    float black[4] = {0, 0, 0, 1};
    ctx_->ClearRenderTargetView(bb_rtv_.Get(), black);
    if (hdr_out_) {
        // the SDR passes do not fit an HDR10 back buffer: when its own cannot be made this frame stays black, and
        // the next one is an SDR frame again (ResizeSwap)
        if (!DrawHdrFrame(t, shown, g_screenshot.exchange(false))) {
            hdr_failed_ = true;
            LOGR("d3d11: the HDR picture could not be drawn: back to the SDR one");
        }
        constants_held_ = false;
        return;
    }
    ID3D11RenderTargetView* bb = bb_rtv_.Get();
    ctx_->OMSetRenderTargets(1, &bb, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    if (shown) BlitFrame(shown);
    RenderUi();
    if (g_screenshot.exchange(false)) SaveScreenshot();
    constants_held_ = false;
}

// gpu::g_screenshot: the back buffer as it is about to be shown
// The frame and the panel into targets of their own, then both into the back buffer as HDR10. Where the frame still
// is the 3D scene kept by HdrKeep, its highlights are stretched towards the peak; what was drawn over the scene since
// (the HUD), a frame with no scene (a menu, a movie, a loading screen) and the panel are at paper white.
bool D3D11Backend::DrawHdrFrame(Target* t, ID3D11ShaderResourceView* shown, bool shot) {
    constexpr float kSame = 2.0f / 255, kSoft = 14.0f / 255;  // hdr_mix's: still the scene, and no longer
    if (!EnsurePassTexture(out_frame_, kOutFrameFormat, bb_w_, bb_h_) ||
        !EnsurePassTexture(out_panel_, kBgra, bb_w_, bb_h_)) {
        LOGE("d3d11: no %ux%u target for the HDR picture", bb_w_, bb_h_);
        return false;
    }
    bool mixed = false;
    if (t && shown && hdr_scene_live_ && hdr_scene_.srv && hdr_scene_.w == t->w && hdr_scene_.h == t->h &&
        EnsurePassTexture(out_mix_, kBgra, t->w, t->h)) {
        const float p[8] = {kSame, kSoft, float(t->w), float(t->h)};
        mixed = DrawPass({kHdrHlsl, "vs", "hdr_mix", out_mix_.rtv.Get(), t->w, t->h, {shown, hdr_scene_.srv.Get()},
                          p, 8});
        if (mixed) shown = out_mix_.srv.Get();
    }
    const float clear[4] = {};
    ctx_->ClearRenderTargetView(out_frame_.rtv.Get(), clear);
    ctx_->ClearRenderTargetView(out_panel_.rtv.Get(), clear);
    ID3D11RenderTargetView* frame = out_frame_.rtv.Get();
    ctx_->OMSetRenderTargets(1, &frame, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    // (without hdr_mix's alpha the blit writes 1: all of the frame is at paper white)
    if (shown) BlitFrame(shown, mixed);
    // a PNG holds an SDR picture: the frame as an SDR window shows it, the panel put over it when it is saved
    PassTexture sdr;
    if (shot && EnsurePassTexture(sdr, kBgra, bb_w_, bb_h_)) {
        ctx_->ClearRenderTargetView(sdr.rtv.Get(), clear);
        ID3D11RenderTargetView* to = sdr.rtv.Get();
        ctx_->OMSetRenderTargets(1, &to, nullptr);
        if (shown) BlitFrame(shown);
    }
    ID3D11RenderTargetView* panel = out_panel_.rtv.Get();
    ctx_->OMSetRenderTargets(1, &panel, nullptr);
    RenderUi();
    // paper white: the setting, else Windows' SDR content brightness; the peak: the setting, else the display's own
    HdrLevels l = HdrSettingLevels(hdr_sdr_white_, hdr_display_peak_);
    const float p[8] = {l.paper, l.peak, l.power, 0};
    bool drawn = DrawPass({kHdrHlsl, "vs", "hdr10", bb_rtv_.Get(), bb_w_, bb_h_,
                           {out_frame_.srv.Get(), out_panel_.srv.Get()}, p, 8});
    if (shot) SaveHdrScreenshot(sdr);
    return drawn;
}

// gpu::g_screenshot while the output is HDR10: the frame as DrawHdrFrame drew it for an SDR window, and the panel,
// its colour multiplied by its alpha already, over it
void D3D11Backend::SaveHdrScreenshot(PassTexture& frame) {
    std::vector<uint8_t> px, panel;
    if (!bb_w_ || !bb_h_ || !frame.res || !ReadBack(frame.res.Get(), bb_w_, bb_h_, px) ||
        !ReadBack(out_panel_.res.Get(), bb_w_, bb_h_, panel)) {
        LOGW("d3d11: no picture of the window for a screenshot");
        return;
    }
    for (size_t i = 0, n = px.size(); i + 3 < n; i += 4) {
        uint32_t rest = 255 - panel[i + 3];
        for (int c = 0; c < 3; c++) {
            px[i + c] = uint8_t(std::min<uint32_t>(panel[i + c] + (px[i + c] * rest + 127) / 255, 255));
        }
    }
    SaveWindowPicture(px, bb_w_, bb_h_);
}

// HDR10 output: the 3D scene is done, the world or the world and the gun (s its targets), and nothing is drawn over
// it yet. A copy is kept for the frame's end, where what has changed since is the HUD (DrawHdrFrame).
void D3D11Backend::HdrKeep(const State& s) {
    if (!hdr_out_) return;
    Target* rt = FindTarget(s.rt, false);
    if (!rt) return;
    if (!hdr_scene_.srv || hdr_scene_.w != rt->w || hdr_scene_.h != rt->h || hdr_scene_.fmt != rt->fmt) {
        hdr_scene_ = {};
        D3D11_TEXTURE2D_DESC td = Texture2DDesc(rt->fmt, rt->w, rt->h);
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &hdr_scene_.res)) ||
            FAILED(dev_->CreateShaderResourceView(hdr_scene_.res.Get(), nullptr, &hdr_scene_.srv))) {
            hdr_scene_ = {};
            return;
        }
        hdr_scene_.w = rt->w;
        hdr_scene_.h = rt->h;
        hdr_scene_.fmt = rt->fmt;
    }
    Flatten(*rt);
    ctx_->CopyResource(hdr_scene_.res.Get(), rt->res.Get());
    hdr_scene_kept_ = presents_;
}

void D3D11Backend::SaveScreenshot() {
    ComPtr<ID3D11Texture2D> back;
    std::vector<uint8_t> px;
    if (!bb_w_ || !bb_h_ || FAILED(swap_->GetBuffer(0, IID_PPV_ARGS(&back))) || !ReadBack(back.Get(), bb_w_, bb_h_, px)) {
        LOGW("d3d11: no picture of the window for a screenshot");
        return;
    }
    SaveWindowPicture(px, bb_w_, bb_h_);
}

// gpu::SaveFrame: the frame about to be presented, filtered to the asked width, its rows cut out and made opaque
void D3D11Backend::SaveFrame(const Surface& front, const FrameSave& save) {
    Target* t = FindTarget(front, false);
    FrameSaveSize size = SaveSize(save);
    std::vector<uint8_t> px;
    if (t) Flatten(*t);
    ComPtr<ID3D11Texture2D> down = t ? Shrink(t->srv.Get(), size.w, size.h, {.mul = t->range}) : nullptr;
    if (!down || !ReadBack(down.Get(), size.w, size.h, px)) {
        LOGW("d3d11: no picture of the frame for %s", save.path.filename().string().c_str());
        return;
    }
    WriteFrameSave(save, px, "d3d11");
}

void D3D11Backend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void D3D11Backend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void D3D11Backend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    if (cap_.file) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture(cap_);
    }
    if (auto save = TakeFrameSave()) SaveFrame(front, *save);
    UpdateHdrDisplay();
    ResizeSwap();
    // HoldFrame: the picture drawn last is shown until the title draws again
    Target* t = nullptr;
    if (hold_.Again(presents_)) {
        for (auto& [key, target] : targets_)
            if (!target.depth && target.data == hold_.shown) t = &target;
    }
    if (!t) {
        t = EnsureTarget(front, false);
        if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
        hold_.shown = t ? t->data : 0;
    }
    // the scene kept for the HDR picture is this frame's when the title drew it; a frame shown again keeps what it had
    if (hold_.drew) hdr_scene_live_ = hdr_scene_kept_ == presents_;
    hdr_scene_late_ = dof_stage_ == 2;
    hold_.drew = false;
    // the title asks for the picture's depth each frame. It works once a picture was cleared or drawn with its depth,
    // and from then on (a frame without a picture, a pause, does not take it back) unless something failed
    if (sun_on_ && sun_drawn_ && !sun_failed_ && !sun_works_) {
        sun_works_ = true;
        LOGR("d3d11: shadows from the picture's depth");
    }
    g_sun_depth_ok.store(sun_works_ && !sun_failed_, std::memory_order_relaxed);
    sun_on_ = sun_drawn_ = sun_view_on_ = sun_begun_ = false;
    dof_draws_ = 0;
    dof_stage_ = 0;
    if (ramp_dirty_) UploadGammaRamp();
    DrawFrame(t);
    bool vsync = app::Get().vsync;
    auto perf_swap = PerfClock::now();
    swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    g_perf.swap += PerfMs(perf_swap);
    // a flip model present unbinds the back buffer
    bound_rt_ = bound_ds_ = nullptr;

    DeliverReports();
    presents_++;
    presents_seen_.store(presents_);
    PollLate();
    ReleaseOldTextures();
    WarmTake();
    CountFps();
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

void D3D11Backend::ApplySettings() {
    if (texturedumper::Update()) pack_textures_.clear();
    float want = app::RenderScale(guest_h_);
    // a new pack setting, new pictures from the title or a new output size: every texture lets go of its old copy and
    // looks again before it draws
    uint32_t dump_gen = texturedumper::Generation(), override_ver = texture_override::Version();
    if (dump_gen != dump_gen_ || override_ver != override_ver_ || want != override_scale_) {
        if (override_ver != override_ver_ || want != override_scale_) override_textures_.clear();
        dump_gen_ = dump_gen;
        override_ver_ = override_ver;
        override_scale_ = want;
        latch_gen_++;
    }
    uint32_t msaa = app::Get().msaa;
    float boost = g_boost.load(std::memory_order_relaxed);
    if (std::fabs(want - scale_) <= 1e-4f && msaa == msaa_set_ && boost == boost_set_) return;
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    targets_.clear();
    DropSunDepth();
    scale_ = want;
    boost_set_ = boost;
    if (msaa != msaa_set_) {
        msaa_set_ = msaa;
        msaa_ = Samples(msaa_set_);
    }
    bound_rt_ = bound_ds_ = nullptr;
}

// the target shrunk with o when it is not guest sized BGRA; res null on failure
D3D11Backend::CopySource D3D11Backend::PrepareCopySource(Target& t, const ShrinkOptions& o) {
    Flatten(t);
    CopySource out{t.res.Get(), nullptr};
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) {
        out.down = Shrink(t.srv.Get(), t.gw, t.gh, o);
        out.res = out.down.Get();
    }
    return out;
}

// filters src into a w x h BGRA target, o.into or a new one
ComPtr<ID3D11Texture2D> D3D11Backend::Shrink(ID3D11ShaderResourceView* src, uint32_t w, uint32_t h,
                                             const ShrinkOptions& o) {
    g_perf.shrinks++;
    ComPtr<ID3D11Texture2D> down = o.into;
    if (!down) {
        D3D11_TEXTURE2D_DESC td = Texture2DDesc(kBgra, w, h);
        td.BindFlags |= D3D11_BIND_RENDER_TARGET;
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &down))) return nullptr;
    }
    ComPtr<ID3D11RenderTargetView> rtv;
    if (FAILED(dev_->CreateRenderTargetView(down.Get(), nullptr, &rtv))) return nullptr;
    SetBlitTarget(rtv.Get(), w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    // the next draw binds its own targets; down must not stay bound while it is copied from
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    return down;
}

// rows of a mapped staging copy into out, pitch apart
void D3D11Backend::ReadRows(ID3D11Texture2D* staging, uint32_t w, uint32_t h, uint8_t* out, uint32_t pitch) {
    D3D11_MAPPED_SUBRESOURCE m;
    if (FAILED(ctx_->Map(staging, 0, D3D11_MAP_READ, 0, &m))) return;
    const uint8_t* p = static_cast<const uint8_t*>(m.pData);
    for (uint32_t y = 0; y < h; y++) std::memcpy(out + size_t(y) * pitch, p + size_t(y) * m.RowPitch, w * 4);
    ctx_->Unmap(staging, 0);
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool D3D11Backend::ReadBack(ID3D11Texture2D* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    D3D11_TEXTURE2D_DESC td = Texture2DDesc(kBgra, w, h);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> rb;
    if (FAILED(dev_->CreateTexture2D(&td, nullptr, &rb))) return false;
    ctx_->CopyResource(rb.Get(), res);
    out.resize(size_t(w) * h * 4);
    ReadRows(rb.Get(), w, h, out.data(), w * 4);
    return true;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void D3D11Backend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    Target& t = it->second;
    // src.down, when there is one, stays alive until ReadBack is done
    CopySource src = PrepareCopySource(t, {});
    if (!src.res) return;
    std::vector<uint8_t> px;
    if (!ReadBack(src.res, t.gw, t.gh, px)) return;
    // color targets are 32 bit linear in guest memory, the pitch rounds to 64 bytes
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

// A NOOVERWRITE lock: the console reads whatever the GPU has finished, so a surface locked every frame gets the newest
// finished copy (a frame or two old) and the CPU never waits on the GPU; one locked now and then still waits in Sync
void D3D11Backend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool D3D11Backend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end() || it->second.px.empty()) return false;
    Late& l = it->second;
    if (presents_seen_.load() - l.px_frame > uint64_t(kLateCopies) + 1) return false;
    if (l.px_seq > l.delivered) {
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, &l.px[size_t(y) * pitch], l.gw * 4);
        l.delivered = l.px_seq;
    }
    return true;
}

// each finished copy into its surface's px, the newest last; never waits
void D3D11Backend::PollLate() {
    std::lock_guard lock(late_lock_);
    for (auto& [data, l] : late_) {
        for (uint32_t k = 0; k < uint32_t(kLateCopies); k++) {
            uint32_t slot = (l.next + k) % kLateCopies;
            if (!l.pending[slot]) continue;
            if (ctx_->GetData(l.done[slot].Get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
            l.pending[slot] = false;
            if (l.px_seq && l.frame[slot] < l.px_frame) continue;
            l.px.resize(size_t(GuestPitch(l.gw)) * l.gh);
            ReadRows(l.rb[slot].Get(), l.gw, l.gh, l.px.data(), GuestPitch(l.gw));
            l.px_frame = l.frame[slot];
            l.px_seq++;
        }
    }
}

// a surface set for another size starts over
void D3D11Backend::ResetLate(Late& l, const Target& t) {
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// src into the next slot's staging copy, made on first use, with a query that tells when it is done
void D3D11Backend::RecordLateCopy(Late& l, ID3D11Texture2D* src) {
    uint32_t slot = l.next;
    if (!l.rb[slot]) {
        D3D11_TEXTURE2D_DESC td = Texture2DDesc(kBgra, l.gw, l.gh);
        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        D3D11_QUERY_DESC qd{D3D11_QUERY_EVENT, 0};
        if (FAILED(dev_->CreateTexture2D(&td, nullptr, &l.rb[slot])) ||
            FAILED(dev_->CreateQuery(&qd, &l.done[slot]))) {
            l.rb[slot].Reset();
            return;
        }
    }
    ctx_->CopyResource(l.rb[slot].Get(), src);
    ctx_->End(l.done[slot].Get());
    l.pending[slot] = true;
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kLateCopies;
}

void D3D11Backend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second;
    PerfScope perf_sync{g_perf.sync};
    g_perf.lates++;
    // what DeliverLate or Sync left in guest memory is no CPU write to upload back
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) ResetLate(l, t);
    // a copy for a later lock, unless the GPU is a whole ring behind
    if (l.pending[l.next]) return;
    CopySource src = PrepareCopySource(t, {.into = l.down.Get()});
    if (!src.res) return;
    if (src.down) l.down = src.down;
    RecordLateCopy(l, src.res);
}

void D3D11Backend::CapSave(ID3D11ShaderResourceView* srv, uint32_t w, uint32_t h, float mul, const char* name) {
    ComPtr<ID3D11Texture2D> down = Shrink(srv, w, h, {.mul = mul});
    std::vector<uint8_t> px;
    if (down && ReadBack(down.Get(), w, h, px)) WriteBmp(cap_, name, px, w, h);
}

void D3D11Backend::CapSave(Target& t, const char* name) {
    Flatten(t);
    CapSave(t.srv.Get(), t.gw, t.gh, t.depth ? 1 : t.range, name);
}

// the frame moves to another target: save the one it leaves
void D3D11Backend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == cap_.rt) return;
    auto it = targets_.find(TargetMapKey(cap_.rt, false));
    if (cap_.rt && it != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X", cap_.i, cap_.rt);
        CapSave(it->second, name);
    }
    auto z = targets_.find(TargetMapKey(cap_.rt, true));
    if (cap_.rt && z != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X_z", cap_.i, cap_.rt);
        CapSave(z->second, name);
    }
    cap_.rt = d;
}

void D3D11Backend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateD3D11Backend() { return std::make_unique<D3D11Backend>(); }

}  // namespace gpu
