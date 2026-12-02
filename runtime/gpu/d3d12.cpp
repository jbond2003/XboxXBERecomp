// The title's Direct3D 8 calls drawn with Direct3D 12
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <vector>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <imgui.h>
#include <backends/imgui_impl_dx12.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/backend_common.h"
#include "gpu/effect_hlsl.h"
#include "gpu/ext.h"
#include "gpu/shaders.h"
#include "gpu/smaa_shader.h"
#include "gpu/smaa_textures.h"
#include "gpu/texture.h"
#include "gpu/texture_override.h"
#include "gpu/texturedumper.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;  // frames a target may go unused and still be read back
constexpr uint64_t kUploadSize = 64ull << 20;
// a draw starting with less than this left in the frame's ring waits for the GPU and starts the ring over
constexpr uint64_t kUploadReserve = 8ull << 20;
constexpr uint32_t kSrvCount = 3 * 32768;
constexpr uint32_t kSamplerCount = 2048;
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
// HDR10 output (app::Settings::hdr): back buffers in PQ over BT.2020. The frame and the panel (the UI) are drawn into
// targets of their own, the window's size, and a third, the frame's size, tells the 3D scene from what is drawn over it
constexpr DXGI_FORMAT kOutFrameFormat = DXGI_FORMAT_R16G16B16A16_UNORM;  // the frame before PQ
constexpr int kOutFrame = 0, kOutPanel = 1, kOutMix = 2, kOutTargets = 3;
constexpr uint32_t kQueries = 8192;  // occlusion queries in flight, several frames of counted draws
constexpr uint32_t kNoQuery = ~0u;

PerfClock::time_point PerfStart() { return diag::Perf() ? PerfClock::now() : PerfClock::time_point{}; }
// the depth kept beside the shadow picture (d3d::SunShadows): 16 bits over its depth, a few hundredths of a unit in
// a picture some thousands deep, and a quarter of the memory of the scene's own format at 8192 x 8192
constexpr DXGI_FORMAT kSunDepthTypeless = DXGI_FORMAT_R16_TYPELESS;
constexpr DXGI_FORMAT kSunDepthFormat = DXGI_FORMAT_D16_UNORM;
constexpr DXGI_FORMAT kSunDepthRead = DXGI_FORMAT_R16_UNORM;
D3D12_BLEND Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 0x300: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 0x301: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 0x302: return D3D12_BLEND_SRC_ALPHA;
        case 0x303: return D3D12_BLEND_INV_SRC_ALPHA;
        case 0x304: return D3D12_BLEND_DEST_ALPHA;
        case 0x305: return D3D12_BLEND_INV_DEST_ALPHA;
        case kBlendDestColor: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 0x307: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 0x308: return D3D12_BLEND_SRC_ALPHA_SAT;
        case 0x8001: case 0x8003: return D3D12_BLEND_BLEND_FACTOR;
        case 0x8002: case 0x8004: return D3D12_BLEND_INV_BLEND_FACTOR;
        default: return D3D12_BLEND_ONE;
    }
}

// D3DBLENDOP, GL values
D3D12_BLEND_OP BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return D3D12_BLEND_OP_SUBTRACT;
        case 0x800B: return D3D12_BLEND_OP_REV_SUBTRACT;
        case 0x8007: return D3D12_BLEND_OP_MIN;
        case 0x8008: return D3D12_BLEND_OP_MAX;
        default: return D3D12_BLEND_OP_ADD;
    }
}

D3D12_COMPARISON_FUNC Cmp(uint32_t v) { return D3D12_COMPARISON_FUNC(CmpFunc(v)); }

// D3DSTENCILOP, GL values
D3D12_STENCIL_OP StencilOp(uint32_t v) {
    switch (v) {
        case 0: return D3D12_STENCIL_OP_ZERO;
        case 0x1E01: return D3D12_STENCIL_OP_REPLACE;
        case 0x1E02: return D3D12_STENCIL_OP_INCR_SAT;
        case 0x1E03: return D3D12_STENCIL_OP_DECR_SAT;
        case 0x150A: return D3D12_STENCIL_OP_INVERT;
        case 0x8507: return D3D12_STENCIL_OP_INCR;
        case 0x8508: return D3D12_STENCIL_OP_DECR;
        default: return D3D12_STENCIL_OP_KEEP;
    }
}

// D3DTADDRESS: 1 wrap, 2 mirror, 3 clamp, 4 border, 5 clamp to edge
D3D12_TEXTURE_ADDRESS_MODE Address(uint32_t v) {
    switch (v) {
        case 2: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3: case 5: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        case 4: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    }
}

// rows of a texture upload start D3D12_TEXTURE_DATA_PITCH_ALIGNMENT apart
uint32_t UploadPitch(uint32_t row_bytes) { return (row_bytes + 255) & ~255u; }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return bd;
}

// one level, one sample: callers set Flags where they differ
D3D12_RESOURCE_DESC Texture2DDesc(DXGI_FORMAT fmt, uint64_t w, uint32_t h) {
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    return td;
}

// a target's samples a pixel, 1 unless it is multisampled
uint32_t Ms(const Target& t) { return t.res->GetDesc().SampleDesc.Count; }

struct Tex {
    ComPtr<ID3D12Resource> res;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    uint8_t flags = 0;  // Extension::Decoded's
    const Tex* swap = nullptr;  // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // latch_gen_ the key was taken at, 0 after new bytes
    uint8_t mark = 0;           // texture_override::Marks of its bytes, taken with the key
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    // into: a copy from an earlier call to draw over again, in state into_state
    ID3D12Resource* into = nullptr;
    D3D12_RESOURCE_STATES into_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    float mul = 1;
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures : StageInfo {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv[4];
    ID3D12Resource* res[4];
    bool two = false;                // a stage reads the shadow picture in two (kTexSunTwo): a fifth view, t4
    ID3D12Resource* kept = nullptr;  // its kept part, none while the stage's picture holds everything
};

// what the last draw set on the command list, so the next one sets only what differs; anything else that sets them
// clears it
struct DrawBinds {
    ID3D12PipelineState* pso = nullptr;
    D3D_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    bool rasterizer = false;  // viewport and scissor hold
    D3D12_VIEWPORT viewport{};
    D3D12_RECT scissor{};
    bool output = false;  // blend and stencil hold
    float blend[4] = {};
    uint32_t stencil = 0;
    D3D12_GPU_VIRTUAL_ADDRESS vsc = 0;  // root constant buffers
    D3D12_GPU_VIRTUAL_ADDRESS dc = 0;
    uint32_t views = UINT32_MAX;  // root descriptor table slots
    uint32_t samplers = UINT32_MAX;
};

// A full screen pass's pipeline as the list of them keeps it for the next session (D3D12Backend::WarmStart): its key
// in blit_psos_, its shaders by Compile's hash, and its description without the pointers.
struct PassRecord {
    uint64_t key;
    uint64_t vs;
    uint64_t ps;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d;
};

class D3D12Backend final : public Backend, public Context {
public:
    ~D3D12Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
              float src_kx, float src_ky) override;
    void Present(const Surface& front) override;
    void HoldFrame() override { hold_pending_ = true; }
    void WaitGpuFrame(uint64_t n) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    // done once the list being recorded, the next fence value, has run
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_, fence_value_ + 1}); }
    bool Lost() override { return dev_ && FAILED(dev_->GetDeviceRemovedReason()); }

    ID3D12Device* Device() override { return dev_.Get(); }
    ID3D12GraphicsCommandList* List() override { return cl_.Get(); }
    void Release(ComPtr<ID3D12Resource> r) override { CurrentFrame().garbage.push_back(std::move(r)); }
    D3D12_CPU_DESCRIPTOR_HANDLE View(const Target& t) override { return Cpu(rtv_heap_.Get(), t.view, rtv_inc_); }
    void Unbind() override { bound_rt_ = bound_ds_ = nullptr; }
    void Capture(Target& t, const char* tag, float mul) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    struct Frame {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12Resource> upload;
        uint8_t* map = nullptr;
        uint64_t used = 0;
        uint64_t fence = 0;
        std::vector<ComPtr<ID3D12Resource>> garbage;
        uint32_t srv = 0;
    };
    struct Alloc {
        ID3D12Resource* res;
        uint64_t off;
        uint8_t* cpu;
        D3D12_GPU_VIRTUAL_ADDRESS gpu;
    };

    Alloc Upload(uint64_t size, uint64_t align = 256);
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    uint32_t AllocSrvSlots(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE Cpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto c = h->GetCPUDescriptorHandleForHeapStart();
        c.ptr += size_t(i) * inc;
        return c;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE Gpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto g = h->GetGPUDescriptorHandleForHeapStart();
        g.ptr += uint64_t(i) * inc;
        return g;
    }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) override;
    void Begin();
    void Submit(bool wait);
    void WaitFence(uint64_t value);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h);
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha, uint32_t taps = 1,
              float mul = 1, DXGI_FORMAT rtv = kBgra) override {
        Blit(src, fmt, uvrect, BlitOptions{.gamma = gamma, .alpha = alpha, .taps = taps, .mul = mul, .rtv = rtv});
    }
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o);
    uint32_t EnsureBlitSamplers();
    void DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                        std::optional<uint32_t> sampler_slot = {});
    ID3D12Resource* Feedback(Target& t) override;
    ID3D12Resource* Flat(Target& t, D3D12_RESOURCE_STATES*& st);
    uint32_t Samples(uint32_t want);
    void Resolve(Target& t) {
        if (t.range != 1 && ext_) ext_->Resolve(*this, t);
    }
    // Pass, then its step
    void Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w,
              uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3], const float p[8],
              float blend) override;
    bool Pass(const char* hlsl, const char* vs_entry, const char* entry, DXGI_FORMAT rtv,
              D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w, uint32_t h, ID3D12Resource* const src[3],
              const DXGI_FORMAT fmt[3], const float p[8], float blend, uint32_t samples = 1);
    ID3D12PipelineState* EnsurePassPipeline(const char* hlsl, const char* vs_entry, const char* entry, DXGI_FORMAT rtv,
                                            float blend, uint32_t samples = 1);
    void DepthOfFieldStep(const State& s, uint32_t flags);
    bool MirrorReady(const State& s);
    void MirrorKeep(const State& s);
    bool MirrorCopy(Target& t, ComPtr<ID3D12Resource>& copy, D3D12_RESOURCE_STATES& state);
    void DrawMirror(const Assembled& a, const DrawShaders& sh, const PsoKey& k);
    bool SkyReady(const State& s);
    void DrawSky(const Assembled& a, const DrawShaders& sh, const PsoKey& k);
    void GunBlur(const State& s, float amount);
    void DepthOfField(const State& s, float amount);
    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    bool DepthPass(ID3D12Resource* src, uint32_t src_samples, D3D12_CPU_DESCRIPTOR_HANDLE dh, uint32_t w, uint32_t h,
                   uint32_t samples);
    ID3D12PipelineState* EnsureDepthCopyPipeline(bool ms, uint32_t samples);
    bool AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices,
                      Assembled& a);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    ID3D12Resource* BindTexture(const State& s, int stage, DrawTextures& stages);
    ID3D12Resource* BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                      DrawTextures& stages);
    ID3D12Resource* BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                     DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours,
                       bool same);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    const Tex* OverrideTexture(std::shared_ptr<const texture_override::Picture> pic);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    ID3D12PipelineState* EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    void FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    ID3DBlob* PointShader(bool sprite);
    static void ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, ID3DBlob* gs);
    bool MakePassPipeline(uint64_t key, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, uint64_t vs, uint64_t ps,
                          ComPtr<ID3D12PipelineState>& pso);
    void WarmStart();
    void AskPassShaders();
    void WarmRun();
    void WarmTake();
    bool CanWait(const State& s, const Assembled& a, bool into_sun) const;
    ID3DBlob* KnownShader(uint64_t hash, bool late, bool& waits);
    ID3DBlob* DrawShader(std::string src, const char* profile, bool late, uint64_t& hash, bool& waits);
    ID3D12PipelineState* LatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    void ListPipeline(uint64_t h, const PsoKey& k);
    float TargetScale() const;  // host pixels per console pixel of the bound target
    uint8_t* UploadVertexConstants(const State& s);
    void UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestExtent size, DrawConstants& c);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages);
    uint32_t EnsureViewSet(const DrawTextures& stages);
    uint32_t EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp, bool fixed);
    void SetViewportScissor(const State& s, uint32_t gw);
    void SetBlendFactorStencilRef(const State& s);
    void UpdateTargetUsed(uint32_t data);
    void DrawGeometry(const Assembled& a);
    void UploadVertexBuffers(const Assembled& a);
    // visibility tests
    bool EnsureQueries();
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();
    // shaders by source hash: Compile returns the bytecode and sets hash
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    // Blit's pipeline
    ID3D12PipelineState* EnsureBlitPipeline(DXGI_FORMAT rtv, bool over = false, uint32_t samples = 1);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv,
                                                              uint32_t samples = 1) const;
    // Init, in order, each callee right after its caller
    bool CreateDevice();
    bool CreateSwapChain(HWND hwnd);
    void CreateHeaps();
    uint32_t CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out);
    void CreateBackBufferViews();
    bool CreateRootSignature();
    void CreateFrames();
    void CreateGammaLut();
    void LoadSettings();
    // Present, in call order, each callee right after its caller; DrawFrame runs the two after it
    void FinishCapture(const Surface& front);
    void SaveFrame(const Surface& front, const FrameSave& save);
    void UpdateHdrDisplay();
    void ResizeSwap();
    bool ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space);
    void DropHdrTargets();
    void UploadGammaRamp();
    void DrawFrame(Target* t, uint32_t bi);
    bool DrawHdrFrame(Target* t, ID3D12Resource* shown, D3D12_CPU_DESCRIPTOR_HANDLE bb);
    bool EnsureOutTarget(int i, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    D3D12_CPU_DESCRIPTOR_HANDLE OutView(int i) {
        return Cpu(rtv_heap_.Get(), kRtvCount + kFrames + kSmaaTargets + kAoTargets + i, rtv_inc_);
    }
    void HdrKeep(const State& s);
    void SaveScreenshot(ID3D12Resource* back);
    void SaveHdrScreenshot();
    ID3D12Resource* PrepareShownFrame(Target* t);
    ID3D12Resource* Smaa(ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    struct SmaaLookup {
        DXGI_FORMAT fmt;
        uint32_t w;
        uint32_t h;
        uint32_t bpp;  // bytes per texel
        const uint8_t* data;
    };
    struct AoPass {
        const char* entry;
        DXGI_FORMAT out = kAoFormat;
        uint32_t samples = 1;  // of the target written
        bool blend = false;    // onto that target: colour * a + rgb
        bool shade = false;    // CloudShadeHlsl's one pass: colour * rgb * 2
        bool held = false;     // AoNearHlsl's first pass
        D3D12_CPU_DESCRIPTOR_HANDLE rtv;
        ID3D12Resource* depth = nullptr;  // the scene's depth, read by the first pass
        ID3D12Resource* src = nullptr;    // the pass before
        ID3D12Resource* sun = nullptr;    // the shadow picture's depth (d3d::SunOcclusion), read by the last
        ID3D12Resource* lut = nullptr;    // CloudShadeHlsl(true)'s picture of the pattern
        ID3D12Resource* kept = nullptr;   // with sun: the shadow picture's kept part (AoHlsl(true, true)), or none
        float step_x = 0;
        float step_y = 0;
    };
    void Occlusion(const State& s, const float p[4 * kOcclusionRects]);
    void CloudShade(const State& s, const float p[4 * kShadeRects]);
    bool EnsureOcclusionTargets(uint32_t w, uint32_t h);
    ID3D12PipelineState* EnsureOcclusionPipeline(const AoPass& a);
    bool OcclusionPass(const AoPass& a, float c[kAoConstants], const D3D12_RECT& rect, uint32_t w, uint32_t h);
    D3D12_CPU_DESCRIPTOR_HANDLE OcclusionView(int i) {
        return Cpu(rtv_heap_.Get(), kRtvCount + kFrames + kSmaaTargets + i, rtv_inc_);
    }
    bool EnsureSmaaLookups();
    bool CreateLookupTexture(ComPtr<ID3D12Resource>& r, const SmaaLookup& l);
    bool EnsureSmaaTargets(DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool CreateSmaaTarget(int i, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool DrawSmaaPasses(ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h, const char* hlsl);
    D3D12_CPU_DESCRIPTOR_HANDLE SmaaView(int i) { return Cpu(rtv_heap_.Get(), kRtvCount + kFrames + i, rtv_inc_); }
    void BlitFrame(ID3D12Resource* shown, DXGI_FORMAT fmt, DXGI_FORMAT rtv = kBgra, bool alpha = false);
    void RenderUi();
    void ReleaseOldTextures();
    void ResetFrame();
    void CountFps();
    void ApplySettings();
    ComPtr<ID3D12Resource> Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt, uint32_t w,
                                  uint32_t h, const ShrinkOptions& o = {});
    bool ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out, uint32_t bpp = 4);
    void CapStep(const Surface& rt);
    // a resource CapSave shrinks to w x h and writes, in state *state, colour times mul
    struct CapImage {
        ID3D12Resource* res;
        D3D12_RESOURCE_STATES* state;
        DXGI_FORMAT fmt;
        uint32_t w;
        uint32_t h;
        float mul = 1;
    };
    void CapSave(const CapImage& img, const char* name);
    void CapSave(Target& t, const char* name);
    // a surface's place in targets_: its key, console size and entry, end when it has none
    struct TargetSlot {
        uint32_t data;
        uint64_t key;
        uint32_t gw;
        uint32_t gh;
        std::unordered_map<uint64_t, Target>::iterator it;
        bool sized;  // the entry is there at the surface's size
    };
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    // EnsureTarget's steps, in call order
    TargetSlot FindTargetSlot(const Surface& s, bool depth, uint64_t alt);
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    bool TargetStale(uint32_t data) const;
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool CreateTargetResource(Target& t, const Surface& s);
    bool CreateTargetView(Target& t);
    // UploadTarget, then its step
    void UploadTarget(Target& t, const Surface& s);
    ComPtr<ID3D12Resource> CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs);
    void ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs);
    ID3D12PipelineState* EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask, uint32_t samples);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1, ky = 1;  // Copy's src_kx, src_ky
    };
    void CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                    const CopyList& l);
    void CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                      const CopyList& l);
    // the target as a guest sized BGRA copy source, and the shrunk copy that holds it when it is not one already
    struct CopySource {
        ID3D12Resource* res;
        ComPtr<ID3D12Resource> down;
    };
    CopySource PrepareCopySource(Target& t, const ShrinkOptions& o);
    // RecordLate's steps, under late_lock_
    struct Late;
    void ResetLate(Late& l, const Target& t);
    ID3D12Resource* PrepareLateSource(Target& t, Late& l);
    void RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src);

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    bool ready_ = false;  // Init got as far as ImGui's renderer
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    // texture view sets made since the descriptor ring last started over, by a hash of their resources and views, to
    // their first slot; resources freed in that time go to the frame's garbage, so no other one takes their address
    std::unordered_map<uint64_t, uint32_t> view_sets_;
    uint64_t view_sets_frame_ = UINT64_MAX;
    // the constants last uploaded in this command list, reused while a draw's are the same; 0 after a submit
    decltype(State::vsc) last_vsc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_vsc_gpu_ = 0;
    DrawConstants last_dc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_dc_gpu_ = 0;
    ComPtr<ID3D12GraphicsCommandList> cl_;
    ComPtr<ID3D12DescriptorHeap> srv_heap_;
    ComPtr<ID3D12DescriptorHeap> smp_heap_;
    ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    ComPtr<ID3D12DescriptorHeap> dsv_heap_;
    ComPtr<ID3D12DescriptorHeap> ui_heap_;
    uint32_t srv_inc_ = 0;
    uint32_t smp_inc_ = 0;
    uint32_t rtv_inc_ = 0;
    uint32_t dsv_inc_ = 0;
    std::vector<uint32_t> free_rtv_;
    std::vector<uint32_t> free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> blobs_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> psos_;
    // Pipelines of earlier sessions. A pipeline is made the first time a draw or a pass needs it, which is a hitch in
    // the middle of play. So what each one made is made of is kept in a list beside the compiled shaders (pso_list_
    // the draws', pass_list_ the passes'; the hashes of what they hold in pso_listed_ and pass_listed_), and the next
    // session makes the lists' pipelines again on threads of its own from its start (WarmStart), while the title
    // shows its first screens. warm_keys_ and warm_passes_ are fixed while the threads run; what they make and the
    // shaders they read reach psos_, warm_pass_ and blobs_ at Present (WarmTake).
    struct Warmed {
        uint64_t h;  // the key's hash as psos_ has it, or a pass's as warm_pass_ has it
        bool pass = false;
        bool late = false;      // asked by a draw of this session (LatePipeline): none when it can't be made
        bool only = false;      // with late: the shader vs alone, no pipeline was asked (AskPassShaders)
        uint32_t compiled = 0;  // and the shaders compiled for it
        ComPtr<ID3D12PipelineState> pso;
        uint64_t vs, ps;
        ComPtr<ID3DBlob> vs_code, ps_code;
    };
    // The same threads then stay for what no session has made. A draw of the world that needs such a shader or
    // pipeline (CanWait) asks them for it (LatePipeline) and is left out of the frames until a Present has taken what
    // they made: the surface shows a few frames late, where the frame would have stopped for the compiler. What a
    // draw asks comes before the lists' pipelines.
    struct LateJob {
        PsoKey k;
        uint64_t h = 0;
        bool only = false;  // no pipeline: the shader vs alone (AskPassShaders)
        ComPtr<ID3DBlob> vs_code, ps_code, gs;  // the shaders there are
        std::shared_ptr<LateShader> vs, ps;     // and those to compile
    };
    void MakeLate(LateJob& job);
    std::unordered_map<uint64_t, std::shared_ptr<LateShader>> late_shaders_;  // by hash, until blobs_ has the shader
    std::unordered_map<uint64_t, PsoKey> late_psos_;                          // asked of the threads, by the key's hash
    std::deque<LateJob> late_jobs_;                                           // under warm_lock_
    std::condition_variable late_wake_;
    uint32_t late_compiled_ = 0;  // for the log: shaders compiled and pipelines made this way
    uint32_t late_made_ = 0;
    std::vector<PsoKey> warm_keys_;
    std::vector<PassRecord> warm_passes_;
    ComPtr<ID3DBlob> warm_gs_[2];  // the points' geometry shaders, plain and sprite, when a key draws points
    std::vector<std::thread> warm_threads_;
    std::mutex warm_lock_;
    std::vector<Warmed> warm_done_;                              // under warm_lock_
    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> warm_blobs_;  // under warm_lock_: the shaders read so far
    std::atomic<uint32_t> warm_next_{0};
    std::atomic<uint32_t> warm_running_{0};  // threads still at work
    std::atomic<bool> warm_stop_{false};
    std::chrono::steady_clock::time_point warm_from_;
    uint32_t warm_count_ = 0;  // pipelines in the lists as the session found them
    uint32_t warm_made_ = 0;
    bool warm_on_ = false;  // threads were started and their work is not all taken yet
    // the passes' pipelines made by the threads, by PassHash, until the pass that needs one takes it
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> warm_pass_;
    FILE* pso_list_ = nullptr;
    FILE* pass_list_ = nullptr;
    std::unordered_set<uint64_t> pso_listed_;
    std::unordered_set<uint64_t> pass_listed_;
    bool lists_dirty_ = false;  // records written since the last flush
    // what had to be made in the middle of the frames all the same, for the log: compiled shaders and pipelines
    uint32_t new_shaders_ = 0;
    uint32_t new_psos_ = 0;
    uint64_t new_told_ = 0;  // presents_ when the log last had them
    std::unordered_map<uint64_t, uint32_t> samplers_;
    uint32_t smp_used_ = 0;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> target_used_;  // target address to the frame it was last used
    std::array<UsedTarget, 4> recent_used_{};
    uint32_t recent_used_next_ = 0;
    DrawBinds binds_;
    std::unordered_map<uint64_t, Tex> textures_;  // by data address, a P8 texture's with its palette's above
    std::unordered_map<uint64_t, Tex> pack_textures_;  // texture pack images by key, kept for the run
    // the title's own pictures (texture_override), until what it gives changes
    std::unordered_map<const texture_override::Picture*, std::pair<std::shared_ptr<const texture_override::Picture>, Tex>>
        override_textures_;
    // moves when the texture pack's settings or the title's pictures do: each texture is looked up again
    uint32_t latch_gen_ = 1;
    uint32_t dump_gen_ = 0;
    uint32_t override_ver_ = 0;
    float override_scale_ = 0;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> blit_psos_;
    Extension* ext_ = nullptr;
    // d3d::SunShadows: the depth kept beside each boosted colour target (the shadow picture), and this frame's values
    // The shadow picture's depth (d3d::SunShadows): what the world reads, and two of the part of it that does not
    // move: the one copied under what moves (kSunMoving), sun_k_[sun_kept_i_], and the other, which the frames that
    // draw that part (kSunStill) fill, a share each, to take its place when a frame asks for it by its number
    Target sun_w_, sun_k_[2];
    int sun_kept_i_ = 0;
    int sun_k_id_[2] = {-1, -1};  // the part each holds (d3d::SunPicture::id), -1 none
    bool sun_kept_ = false;   // a frame was made from the kept part, logged once
    // the picture the world reads holds only what moves and the kept part is read beside it (kTexSunTwo); false while
    // that picture holds everything
    bool sun_two_ = false;
    ID3D12Resource* SunKept();
    float sun_[4 * 5] = {};   // DrawConstants::sun
    int sun_keep_ = kSunWhole, sun_id_ = 0;  // d3d::SunPicture's, this frame
    bool sun_on_ = false;     // sent this frame
    bool sun_begun_ = false;  // this frame's picture was started: cleared, or brought from the kept part
    bool sun_drawn_ = false;  // a picture was cleared or drawn with its depth this frame
    bool sun_works_ = false;  // one was, in some frame
    bool sun_failed_ = false;  // no depth target, or its shaders did not compile: the picture's alpha as before
    bool sun_shade_failed_ = false;  // the ambient occlusion's pass that reads it did not compile: the plain one
    bool ao_near_failed_ = false;    // the pass for what is held near the eye did not compile: the plain one
    float sun_view_[4 * kSunViewRects] = {};  // d3d::SunOcclusion's
    bool sun_view_on_ = false;
    Target* SunDepth(Target& rt, bool clear = false);
    bool MakeSunDepth(Target& t, const Target& rt);
    void SunBegin();
    void DropSunDepth();
    // one frame capture: every draw in a text file, each target as the frame leaves it, the textures it read
    CaptureLog cap_;
    struct CapTex {
        ComPtr<ID3D12Resource> res;
        DXGI_FORMAT fmt;
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;
    ComPtr<ID3D12Resource> lut_;
    // Reflections (d3d::Reflections): a frame's view as the title sent it (p), with what a mirroring draw of the
    // frame then told of it, the view z's two values and the viewport in target pixels; this frame's and the last's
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
    ComPtr<ID3D12Resource> mirror_c_, mirror_z_;
    D3D12_RESOURCE_STATES mirror_c_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    D3D12_RESOURCE_STATES mirror_z_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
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
    // While all three stand nothing was drawn since: ao_[1] holds that scene's shade and the depth's copy still holds
    uint64_t ao_frame_ = UINT64_MAX;
    const Target* ao_ds_ = nullptr;
    uint32_t ao_draws_ = 0;
    int shade_said_ = 0;  // the log has said the clouds' shade is drawn (1) or could not be (2)
    ID3DBlob* sky_ps_ = nullptr;
    uint64_t sky_ph_ = 0;
    bool sky_failed_ = false;  // its shader did not compile: the title's sky is drawn as it is
    // depth of field: draws with a depth buffer since the last clear of depth alone, and how far the frame has come
    // (0 the world not seen yet, 1 the world is done and the gun's scene is next, 2 nothing more this frame)
    uint32_t dof_draws_ = 0;
    int dof_stage_ = 0;
    // SMAA: edges, blend weights and the blended frame, at the frame's size; its area and search lookups
    ComPtr<ID3D12Resource> smaa_[kSmaaTargets];
    ComPtr<ID3D12Resource> smaa_lut_[2];
    // the clouds' shadow pattern, made once on a thread of its own (BakeCloudShade) and read by the pass from then on
    ComPtr<ID3D12Resource> shade_lut_;
    std::future<std::vector<uint8_t>> shade_bake_;
    int shade_lut_state_ = 0;  // 1 being made, 2 there, 3 could not be made: the pass works the pattern out
    ID3D12Resource* ShadePattern();
    D3D12_RESOURCE_STATES smaa_state_[kSmaaTargets] = {};
    uint32_t smaa_w_ = 0;
    uint32_t smaa_h_ = 0;
    DXGI_FORMAT smaa_fmt_ = DXGI_FORMAT_UNKNOWN;
    // ambient occlusion: the raw pass and its first blur, each with view z beside it
    ComPtr<ID3D12Resource> ao_[kAoTargets];
    D3D12_RESOURCE_STATES ao_state_[kAoTargets] = {};
    uint32_t ao_w_ = 0;
    uint32_t ao_h_ = 0;
    // HDR10 output: the display the window is on and what it tells; what the swap chain was asked for and gives
    HMONITOR hdr_mon_ = nullptr;
    bool hdr_display_ = false;
    bool hdr_want_ = false;
    bool hdr_out_ = false;
    bool hdr_failed_ = false;  // its targets or its shader could not be made: SDR until the setting is switched again
    bool hdr_front_ = false;   // the window was the one in front at the last present
    uint64_t hdr_asked_ = 0;   // presents_ when the display was last asked
    float hdr_display_peak_ = 0;  // nits, 0 when the display does not tell
    float hdr_sdr_white_ = kDefaultPaperNits;
    ComPtr<ID3D12Resource> out_[kOutTargets];
    D3D12_RESOURCE_STATES out_state_[kOutTargets] = {};
    uint32_t out_w_[kOutTargets] = {};
    uint32_t out_h_[kOutTargets] = {};
    // the 3D scene before anything is drawn over it, kept at the depth of field's steps while the output is HDR10
    ComPtr<ID3D12Resource> hdr_scene_;
    D3D12_RESOURCE_STATES hdr_scene_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    uint32_t hdr_scene_w_ = 0, hdr_scene_h_ = 0;
    DXGI_FORMAT hdr_scene_fmt_ = DXGI_FORMAT_UNKNOWN;
    uint64_t hdr_scene_kept_ = UINT64_MAX;  // presents_ of the frame it is of
    bool hdr_scene_live_ = false;  // the frame being shown is that frame
    bool hdr_scene_late_ = false;  // the last frame had a gun's scene and its end: this frame's copy waits for that
    D3D12_RESOURCE_STATES lut_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's copy is drawn
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    float scale_ = 1.0f;
    uint32_t msaa_ = 1;      // samples in use
    uint32_t msaa_set_ = 0;  // the setting they came from
    float boost_set_ = 1;    // g_boost as the targets were made with it
    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        ComPtr<ID3D12Resource> rb[kFrames];
        ComPtr<ID3D12Resource> down;
        D3D12_RESOURCE_STATES down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t row_pitch = 0;
        uint32_t next = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                      // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};    // presents_ for DeliverLate
    std::atomic<uint64_t> present_fence_[kFrames + 1] = {};  // by presents_, for WaitGpuFrame
    Assembled asm_;  // kept between draws for its buffers
    // visibility tests: an occlusion query per counted draw, summed into report memory once the GPU is done
    struct Query {
        uint32_t index;
        float samples_per_pixel;  // host samples one console pixel covers
    };
    struct Report {
        uint32_t va;
        std::vector<Query> queries;
        uint64_t fence;
    };
    ComPtr<ID3D12QueryHeap> query_heap_;
    ComPtr<ID3D12Resource> query_rb_;
    const uint64_t* query_counts_ = nullptr;
    uint32_t query_next_ = 0;
    std::vector<Query> counted_;  // since the last ClearReport
    std::deque<Report> reports_;
    bool tearing_ = false;
    uint64_t presents_ = 0;
    // HoldFrame: drew_ marks a frame with a draw, clear or copy; shown_ is the guest frame buffer last presented
    bool drew_ = false, hold_ = false, hold_pending_ = false;
    uint64_t hold_from_ = 0;
    uint32_t shown_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!CreateDevice()) return false;
    if (!CreateSwapChain(hwnd)) return false;
    CreateHeaps();
    CreateBackBufferViews();
    if (!CreateRootSignature()) return false;
    CreateFrames();
    CreateGammaLut();
    WarmStart();
    ready_ = ImGui_ImplDX12_Init(dev_.Get(), kFrames, DXGI_FORMAT_B8G8R8A8_UNORM, ui_heap_.Get(),
                                 ui_heap_->GetCPUDescriptorHandleForHeapStart(),
                                 ui_heap_->GetGPUDescriptorHandleForHeapStart());
    LoadSettings();
    Begin();
    LOGI("d3d12: %ux%u guest, %ux%u window, render scale %.3f", width, height, bb_w_, bb_h_, scale_);
    return true;
}

// another renderer may take the window next: the GPU finishes and ImGui lets go first
D3D12Backend::~D3D12Backend() {
    // (the threads that make the lists' pipelines, and what the draws ask, use the device)
    {
        std::lock_guard lock(warm_lock_);
        warm_stop_.store(true);
    }
    late_wake_.notify_all();
    for (std::thread& t : warm_threads_) t.join();
    if (pso_list_) std::fclose(pso_list_);
    if (pass_list_) std::fclose(pass_list_);
    if (ready_) {
        Flush();
        std::lock_guard lock(app::UiLock());
        ImGui_ImplDX12_Shutdown();
    }
    if (event_) CloseHandle(event_);
}

bool D3D12Backend::CreateDevice() {
    if (GetEnvironmentVariableW(L"XBE_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_))) &&
        FAILED(D3D12CreateDevice((adapter = nullptr).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        LOGE("d3d12: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D12 adapter: %ls", adapter ? ad.Description : L"default");
    if (diag::Perf()) LOGR("perf logging: on");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D12Backend::CreateSwapChain(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    bb_w_ = std::max<LONG>(rc.right - rc.left, 1);
    bb_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    app::g_window_shape.store(float(bb_w_) / float(bb_h_), std::memory_order_relaxed);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = bb_w_;
    sd.Height = bb_h_;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        LOGE("d3d12: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    return true;
}

uint32_t D3D12Backend::CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible,
                                  ComPtr<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = t;
    hd.NumDescriptors = n;
    hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out));
    return dev_->GetDescriptorHandleIncrementSize(t);
}

void D3D12Backend::CreateBackBufferViews() {
    for (int i = 0; i < kFrames; i++) {
        swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
        dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), kRtvCount + i, rtv_inc_));
    }
}

void D3D12Backend::CreateHeaps() {
    srv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount, true, srv_heap_);
    smp_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, smp_heap_);
    rtv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvCount + kFrames + kSmaaTargets + kAoTargets + kOutTargets, false, rtv_heap_);
    dsv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true, ui_heap_);
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
}

bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 5;  // the stages' four, and the shadow picture's kept part (kTexSunTwo)
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    ranges[1].NumDescriptors = 4;
    D3D12_ROOT_PARAMETER params[4] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    for (int i = 0; i < 2; i++) {
        params[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[2 + i].DescriptorTable.pDescriptorRanges = &ranges[i];
        params[2 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 4;
    rsd.pParameters = params;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rs;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err))) return false;
    dev_->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(), IID_PPV_ARGS(&root_));
    return true;
}

void D3D12Backend::CreateFrames() {
    for (auto& f : frames_) {
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC bd = BufferDesc(kUploadSize);
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                      IID_PPV_ARGS(&f.upload));
        f.upload->Map(0, nullptr, reinterpret_cast<void**>(&f.map));
    }
    dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&cl_));
}

// gamma ramp as a 256 x 1 lookup
void D3D12Backend::CreateGammaLut() {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1);
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&lut_));
}

void D3D12Backend::LoadSettings() {
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    texturedumper::Update();
    ext_ = g_extension.get();
    if (ext_) {
        ext_->Settings();
        ext_->Reset(*this);
    }
}

void D3D12Backend::Begin() {
    ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
    cl_->SetDescriptorHeaps(2, heaps);
    cl_->SetGraphicsRootSignature(root_.Get());
    bound_rt_ = bound_ds_ = nullptr;
    binds_ = {};
}

void D3D12Backend::Submit(bool wait) {
    last_vsc_gpu_ = 0;
    last_dc_gpu_ = 0;
    cl_->Close();
    ID3D12CommandList* lists[] = {cl_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (wait) {
        WaitFence(fence_value_);
        f.alloc->Reset();
        f.garbage.clear();
        f.used = 0;
        f.srv = 0;
        view_sets_.clear();
        cl_->Reset(f.alloc.Get(), nullptr);
        Begin();
    }
}

// the GPU is idle after it: every report asked for so far is written, as a title waiting on one expects
void D3D12Backend::Flush() {
    Submit(true);
    DeliverReports();
}

void D3D12Backend::WaitFence(uint64_t value) {
    fence_->SetEventOnCompletion(value, event_);
    WaitForSingleObject(event_, INFINITE);
}

void D3D12Backend::SetFullViewport(uint32_t w, uint32_t h) {
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
}

// one w x h colour target for a Blit, the draw's bound targets forgotten
void D3D12Backend::SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h) {
    cl_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
}

D3D12Backend::Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    Frame& f = CurrentFrame();
    g_perf.upload += size;
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) {
        f.used = o + size;
        return {f.upload.Get(), o, f.map + o, f.upload->GetGPUVirtualAddress() + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    g_perf.overflow++;
    ComPtr<ID3D12Resource> r;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    constexpr uint64_t kOwnAlign = 0x10000;  // a committed buffer's size granularity
    D3D12_RESOURCE_DESC bd = BufferDesc((size + kOwnAlign - 1) & ~(kOwnAlign - 1));
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                  IID_PPV_ARGS(&r));
    uint8_t* p = nullptr;
    r->Map(0, nullptr, reinterpret_cast<void**>(&p));
    f.garbage.push_back(r);
    return {r.Get(), 0, p, r->GetGPUVirtualAddress()};
}

uint32_t D3D12Backend::AllocSrvSlots(uint32_t n) {
    Frame& f = CurrentFrame();
    const uint32_t per = kSrvCount / kFrames;
    if (f.srv + n > per) {
        LOG_FIRST(4, "d3d12: descriptor ring wrapped within a frame");
        f.srv = 0;
        view_sets_.clear();
    }
    uint32_t i = uint32_t(frame_ % kFrames) * per + f.srv;
    f.srv += n;
    return i;
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    cl_->ResourceBarrier(1, &b);
    cur = want;
}

// a resized target gives back its view and its resources
void D3D12Backend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (bound_rt_ == &it->second || bound_ds_ == &it->second) bound_rt_ = bound_ds_ = nullptr;
    (it->second.depth ? free_dsv_ : free_rtv_).push_back(it->second.view);
    CurrentFrame().garbage.push_back(it->second.res);
    if (it->second.fb) CurrentFrame().garbage.push_back(it->second.fb);
    targets_.erase(it);
}

// the host texture of a new target, at render scale or the extension's; the scene and its depth multisampled
bool D3D12Backend::CreateTargetResource(Target& t, const Surface& s) {
    float sc = scale_;
    // (the title's small maps and copies stay as they are)
    bool scene = t.gw == guest_w_ && t.gh == guest_h_;
    if (ext_) ext_->MakeTarget(s, t.depth, t.gw, t.gh, sc, t.fmt);
    float boost = boost_set_;
    if (boost > 1 && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed)) {
        constexpr float kMost = 8192.0f;
        float boosted = std::min(sc * boost, kMost / float(t.gw));
        if (boosted > sc) {
            sc = boosted;
            t.boosted = true;
            if (!t.depth) LOGR("d3d12: the %ux%u target is made %.0f pixels wide", t.gw, t.gh, t.gw * sc);
        }
    }
    t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_UNKNOWN, t.w, t.h);
    td.SampleDesc.Count = scene ? msaa_ : 1;
    D3D12_CLEAR_VALUE cv{};
    if (t.depth) {
        td.Format = kDepthTypeless;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        cv.Format = kDepthFormat;
        cv.DepthStencil.Depth = kDepthFar;
        t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    } else {
        td.Format = t.fmt;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        cv.Format = td.Format;
        t.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv, IID_PPV_ARGS(&t.res)))) {
        LOGE("d3d12: no %ux%u target with %u samples", t.w, t.h, td.SampleDesc.Count);
        return false;
    }
    return true;
}

// the title's shadow picture: a colour target of the size it names for g_boost, made larger or not
bool ShadowPicture(const Target& t) {
    return !t.depth && !t.sun && t.gw && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed);
}

constexpr uint32_t kSunSize = 4096;  // the most texels across the shadow picture's depth

// The shadow picture's depth (d3d::SunShadows): where a draw into the picture's colour target rt goes while the title
// asks for it, with no colour. Depth targets of the renderer's own, no larger than kSunSize across (the colour
// picture is made up to twice that, to be read sharp; a depth compared over a box of texels need not be). The
// frame's first use starts its picture (SunBegin), and a clear of the picture starts it again. Null while the title
// does not ask for it this frame, or it could not be made.
Target* D3D12Backend::SunDepth(Target& rt, bool clear) {
    if (!sun_on_ || sun_failed_ || !ShadowPicture(rt) || Ms(rt) > 1) return nullptr;
    if (!MakeSunDepth(sun_w_, rt) || (sun_keep_ == kSunStill && !MakeSunDepth(sun_k_[1 - sun_kept_i_], rt))) {
        sun_failed_ = true;
        LOGE("d3d12: no depth for the shadow picture: its shadows are its silhouettes");
        return nullptr;
    }
    if (clear || !sun_begun_) SunBegin();
    return sun_keep_ == kSunStill ? &sun_k_[1 - sun_kept_i_] : &sun_w_;
}

// t as the picture rt's depth, made if it is not or the picture has another size; false if it could not be
bool D3D12Backend::MakeSunDepth(Target& t, const Target& rt) {
    uint32_t w = std::min(rt.w, kSunSize), h = std::min(rt.h, kSunSize);
    if (t.res && t.w == w && t.h == h) return true;
    if (t.res) DropSunDepth();  // all of them: a kept part of another size is no use
    t = Target{};
    t.depth = true;
    t.sun = true;
    t.gw = rt.gw, t.gh = rt.gh, t.w = w, t.h = h, t.data = rt.data;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kSunDepthTypeless, t.w, t.h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = kSunDepthFormat;
    cv.DepthStencil.Depth = kDepthFar;
    t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    if (free_dsv_.empty() ||
        FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv, IID_PPV_ARGS(&t.res)))) {
        t = Target{};
        return false;
    }
    t.view = free_dsv_.back();
    free_dsv_.pop_back();
    D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = kSunDepthFormat;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), t.view, dsv_inc_);
    dev_->CreateDepthStencilView(t.res.Get(), &dv, dh);
    cl_->ClearDepthStencilView(dh, D3D12_CLEAR_FLAG_DEPTH, kDepthFar, 0, 0, nullptr);
    if (&t == &sun_w_) LOGR("d3d12: the shadow picture keeps its depth, %ux%u", t.w, t.h);
    return true;
}

// This frame's shadow picture started, by what the title said its draws will be (d3d::SunPicture::keep): all of it or
// only what moves, into the picture the world reads, cleared for all of it and for what moves a copy of the kept part;
// or what does not move, or a share of it, into the part being made, cleared when its number is new, the picture the
// world reads left as the last frame had it. The part being made becomes the kept one when a frame asks for it.
void D3D12Backend::SunBegin() {
    sun_begun_ = true;
    sun_drawn_ = true;
    auto clear = [&](Target& t) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_), D3D12_CLEAR_FLAG_DEPTH, kDepthFar, 0, 0, nullptr);
    };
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
                LOGR("d3d12: the shadow picture's still part is kept between frames, read beside what moves");
            }
            return;
        }
        g_sun_static_lost.fetch_add(1, std::memory_order_relaxed);  // the title draws that part again
    }
    clear(sun_w_);
    sun_two_ = false;
}

// The kept part to read beside the picture the world reads, ready to be read; null while that picture holds everything.
// (In a frame that only adds to the part being made, kSunStill, both are as the last frame left them.)
ID3D12Resource* D3D12Backend::SunKept() {
    Target& kept = sun_k_[sun_kept_i_];
    if (!sun_two_ || !kept.res) return nullptr;
    Transition(kept.res.Get(), kept.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return kept.res.Get();
}

void D3D12Backend::DropSunDepth() {
    for (Target* t : {&sun_w_, &sun_k_[0], &sun_k_[1]}) {
        if (!t->res) continue;
        if (bound_ds_ == t) bound_rt_ = bound_ds_ = nullptr;
        free_dsv_.push_back(t->view);
        CurrentFrame().garbage.push_back(t->res);
        *t = Target{};
    }
    sun_k_id_[0] = sun_k_id_[1] = -1;
    sun_two_ = false;
}

// a view from the free pool, cleared; false when the pool is empty
bool D3D12Backend::CreateTargetView(Target& t) {
    auto& pool = t.depth ? free_dsv_ : free_rtv_;
    if (pool.empty()) return false;
    t.view = pool.back();
    pool.pop_back();
    if (t.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = Ms(t) > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Cpu(dsv_heap_.Get(), t.view, dsv_inc_));
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_),
                                   D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, kDepthFar, 0, 0, nullptr);
    } else {
        dev_->CreateRenderTargetView(t.res.Get(), nullptr, Cpu(rtv_heap_.Get(), t.view, rtv_inc_));
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), black, 0, nullptr);
    }
    return true;
}

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t D3D12Backend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// alt: the extension's bits of the key
D3D12Backend::TargetSlot D3D12Backend::FindTargetSlot(const Surface& s, bool depth, uint64_t alt) {
    TargetSlot slot;
    slot.data = mem::VirtualFromPhysical(s.data);
    SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh) | alt;
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}

// the surface's target at its size, null when there is none
Target* D3D12Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    if (!slot.sized) return nullptr;
    UpdateTargetUsed(slot.data);
    return &slot.it->second;
}

// the surface's target, made again at its size when that changed
Target* D3D12Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    UpdateTargetUsed(slot.data);
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);
    Target t;
    t.depth = depth;
    t.gw = slot.gw;
    t.gh = slot.gh;
    if (!CreateTargetResource(t, s)) return nullptr;
    g_perf.targets++;
    // an empty pool drops the new resource with t
    if (!CreateTargetView(t)) return nullptr;
    t.data = slot.data;
    t.bytes = GuestPitch(slot.gw) * slot.gh;
    if (depth) t.bytes = slot.gw * slot.gh * 4;
    t.epoch = DirtyEpoch(slot.data);
    t.sig = MemSig(slot.data, t.bytes);
    auto& ref = targets_[slot.key] = std::move(t);
    return &ref;
}

void D3D12Backend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == frame_) return;
    }
    target_used_[data] = frame_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, frame_};
}

// the sample count the adapter has for the scene's formats, the one asked for or the next under it
uint32_t D3D12Backend::Samples(uint32_t want) {
    uint32_t n = std::clamp(want, 1u, 8u);
    auto has = [&](DXGI_FORMAT f) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{};
        q.Format = f;
        q.SampleCount = n;
        HRESULT hr = dev_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof(q));
        return SUCCEEDED(hr) && q.NumQualityLevels;
    };
    while (n > 1 && !(has(kBgra) && has(kDepthFormat))) n--;
    if (want > 1 || n > 1) LOGR("d3d12: MSAA %ux (asked %u)", n, want);
    return n;
}

bool D3D12Backend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h || Ms(*rt) != Ms(*ds))) ds = nullptr;
    if (rt && !ds) {
        // the shadow picture while its depth is kept: into that alone, no colour
        ds = SunDepth(*rt);
        if (ds) rt = nullptr;
    }
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        rt->drawn = true;
    }
    if (ds) {
        Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        ds->drawn = true;
    }
    if (rt != bound_rt_ || ds != bound_ds_) {
        D3D12_CPU_DESCRIPTOR_HANDLE rh = rt ? Cpu(rtv_heap_.Get(), rt->view, rtv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        D3D12_CPU_DESCRIPTOR_HANDLE dh = ds ? Cpu(dsv_heap_.Get(), ds->view, dsv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        cl_->OMSetRenderTargets(rt ? 1 : 0, rt ? &rh : nullptr, FALSE, ds ? &dh : nullptr);
        bound_rt_ = rt;
        bound_ds_ = ds;
    }
    return true;
}

// DepthPass's pipeline, kept in blit_psos_: writes depth only, always passing; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureDepthCopyPipeline(bool ms, uint32_t samples) {
    uint64_t key = ~(uint64_t(ms) | uint64_t(samples) << 1);
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    std::string hlsl = std::string(ms ? "#define MS\n" : "") + kDepthHlsl;
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(hlsl, "vs", "vs_5_0", vh);
    ID3DBlob* ps = Compile(hlsl, "psmain", "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = root_.Get();
    p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    p.SampleMask = UINT_MAX;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.RasterizerState.DepthClipEnable = TRUE;
    p.DepthStencilState.DepthEnable = TRUE;
    p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.DSVFormat = kDepthFormat;
    p.SampleDesc.Count = samples;
    if (!MakePassPipeline(key, p, vh, ph, pso)) return nullptr;
    return pso.Get();
}

// src's depth over the w x h depth target at dh, a multisampled src's first sample
bool D3D12Backend::DepthPass(ID3D12Resource* src, uint32_t src_samples, D3D12_CPU_DESCRIPTOR_HANDLE dh, uint32_t w,
                             uint32_t h, uint32_t samples) {
    bool ms = src_samples > 1;
    ID3D12PipelineState* pso = EnsureDepthCopyPipeline(ms, samples);
    if (!pso) return false;
    cl_->OMSetRenderTargets(0, nullptr, FALSE, &dh);
    SetFullViewport(w, h);
    uint32_t slot = AllocSrvSlots(1);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = kDepthRead;
    sv.ViewDimension = ms ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (!ms) sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    Alloc cb = Upload(256, 256);
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
    return true;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool D3D12Backend::DepthCopy(const State& s) {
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
    Target& dst = di->second;
    Target& src = si->second;
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* from = Flat(src, st);
    if (!from) return false;
    if (cap_.file) fprintf(cap_.file, "%04u depth copy %08X to %08X\n", cap_.i++, src.data, dst.data);
    Transition(from, *st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    if (!DepthPass(from, 1, Cpu(dsv_heap_.Get(), dst.view, dsv_inc_), dst.w, dst.h, Ms(dst))) return false;
    dst.drawn = true;
    return true;
}

// BGRA pixels into a new w x h texture, left as a shader resource
ComPtr<ID3D12Resource> D3D12Backend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w,
                                                        uint32_t h) {
    ComPtr<ID3D12Resource> tex;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&tex));
    uint32_t row = UploadPitch(w * 4);
    Alloc a = Upload(uint64_t(row) * h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * row, &px[size_t(y) * pitch], w * 4);
    D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, w, h, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tex.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return tex;
}

// CPU pixels of a color surface into its host target, scaled
void D3D12Backend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        LOG_FIRST(4, "d3d12: CPU pixels drawn over target %08X", t.data);
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    ComPtr<ID3D12Resource> tex = CreatePixelTexture(px, pitch, d.width, d.height);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    float uv[4] = {0, 0, 1, 1};
    float mul = 1 / t.range;
    Blit(tex.Get(), kBgra, uv, {.alpha = true, .mul = mul, .rtv = t.fmt, .over = over, .samples = Ms(t)});
    CurrentFrame().garbage.push_back(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// samplers_ key of the full screen passes' samplers, apart from the stage samplers' hashed keys
constexpr uint64_t kBlitSamplerKey = 0xB117;

// four clamp samplers: linear at slot 0, point at slots 1 to 3
uint32_t D3D12Backend::EnsureBlitSamplers() {
    uint64_t key = kBlitSamplerKey;
    auto it = samplers_.find(key);
    uint32_t si;
    if (it == samplers_.end()) {
        if (smp_used_ + 4 > kSamplerCount) {
            samplers_.clear();
            smp_used_ = 0;
        }
        si = smp_used_;
        smp_used_ += 4;
        for (int i = 0; i < 4; i++) {
            D3D12_SAMPLER_DESC sd{};
            sd.Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            sd.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&sd, Cpu(smp_heap_.Get(), si + i, smp_inc_));
        }
        samplers_[key] = si;
    } else {
        si = it->second;
    }
    return si;
}

// the full screen triangle: cb at b0 and b1, views at srv_slot; without a sampler slot EnsureBlitSamplers gives it
void D3D12Backend::DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                                  std::optional<uint32_t> sampler_slot) {
    binds_ = {};
    cl_->SetPipelineState(pso);
    cl_->SetGraphicsRootConstantBufferView(0, cb);
    cl_->SetGraphicsRootConstantBufferView(1, cb);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), srv_slot, srv_inc_));
    // without a slot the passes take the blit samplers, looked up at this point as they always were
    uint32_t si = sampler_slot ? *sampler_slot : EnsureBlitSamplers();
    cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), si, smp_inc_));
    cl_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl_->DrawInstanced(3, 1, 0, 0);
}

void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o) {
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    sv.Format = kBgra;
    dev_->CreateShaderResourceView(lut_.Get(), &sv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    uint32_t si = EnsureBlitSamplers();
    Alloc cb = Upload(256, 256);
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    std::memcpy(cb.cpu, c, sizeof(c));
    DrawFullScreen(EnsureBlitPipeline(o.rtv, o.over, o.samples), cb.gpu, slot, si);
}

namespace {

// compiled shaders kept beside the exe across sessions, by Compile's hash of source, entry point and profile; the
// version changes when the compile flags or the HLSL generators change in a way the source hash misses
constexpr uint32_t kShaderCacheVersion = 1;

std::filesystem::path ShaderCachePath(uint64_t hash) {
    char name[48];
    std::snprintf(name, sizeof(name), "%016llx_%u.dxbc", (unsigned long long)hash, kShaderCacheVersion);
    return app::ExeDir() / "shader_cache" / name;
}

bool LoadCachedShader(uint64_t hash, ComPtr<ID3DBlob>& code) {
    std::error_code ec;
    std::filesystem::path path = ShaderCachePath(hash);
    uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec || !size || size > (16u << 20)) return false;
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return false;
    bool ok = SUCCEEDED(D3DCreateBlob(SIZE_T(size), &code)) &&
              std::fread(code->GetBufferPointer(), 1, size_t(size), f) == size_t(size);
    std::fclose(f);
    if (!ok) code.Reset();
    return ok;
}

// The lists of the pipelines made from those shaders (D3D12Backend::WarmStart), in the same folder: records one after
// another behind a header that tells whether they are this build's (the record's size, and the cache's version).
constexpr uint32_t kPipelineListMagic = 0x314F5350;  // "PSO1": the draws' pipelines, a PsoKey each
constexpr uint32_t kPassListMagic = 0x31534150;      // "PAS1": the passes' pipelines, a PassRecord each
constexpr size_t kPipelineListMax = 32768;           // records in a list: no more are kept

struct PipelineListHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t record_size;
    uint32_t pad;
};

uint64_t PassHash(uint64_t key, uint64_t vs, uint64_t ps) {
    const uint64_t id[3] = {key, vs, ps};
    return Hash(id, sizeof(id));
}

// A list's records as earlier sessions left them, and the list opened for this session's to follow; null when it is
// full or can't be opened. A list of another build is started again.
template <typename T>
FILE* OpenPipelineList(const char* what, uint32_t magic, std::vector<T>& records) {
    char name[48];
    std::snprintf(name, sizeof(name), "%s_%u.bin", what, kShaderCacheVersion);
    std::filesystem::path path = app::ExeDir() / "shader_cache" / name;
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const PipelineListHeader want{magic, kShaderCacheVersion, uint32_t(sizeof(T)), 0};
    bool keep = false;
    if (FILE* f = _wfopen(path.c_str(), L"rb")) {
        PipelineListHeader got{};
        keep = std::fread(&got, 1, sizeof(got), f) == sizeof(got) && !std::memcmp(&got, &want, sizeof(want));
        uintmax_t read = sizeof(got);
        T r;
        while (keep && records.size() < kPipelineListMax && std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
            read += sizeof(r);
            records.push_back(r);
        }
        std::fclose(f);
        if (records.size() >= kPipelineListMax) return nullptr;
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

void SaveCachedShader(uint64_t hash, ID3DBlob* code) {
    std::error_code ec;
    std::filesystem::path path = ShaderCachePath(hash);
    std::filesystem::create_directories(path.parent_path(), ec);
    std::filesystem::path temp = path;
    temp += L".tmp";
    FILE* f = _wfopen(temp.c_str(), L"wb");
    if (!f) return;
    bool ok = std::fwrite(code->GetBufferPointer(), 1, code->GetBufferSize(), f) == code->GetBufferSize();
    ok = std::fclose(f) == 0 && ok;
    if (ok) std::filesystem::rename(temp, path, ec);
    if (!ok || ec) std::filesystem::remove(temp, ec);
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
    if (LoadCachedShader(s.hash, s.code)) return s.code;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(s.src.data(), s.src.size(), nullptr, nullptr, nullptr, s.entry, s.profile,
                            D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &s.code, &err);
    if (FAILED(hr)) {
        LOGE("d3d12: %s compile failed: %s", s.profile, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        LOGE("%s", s.src.c_str());
        s.code.Reset();
        return nullptr;
    }
    compiled = true;
    SaveCachedShader(s.hash, s.code.Get());
    return s.code;
}

}  // namespace

ID3DBlob* D3D12Backend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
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
ID3DBlob* D3D12Backend::KnownShader(uint64_t hash, bool late, bool& waits) {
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

// A draw's shader by its source, entry point main: Compile, but a draw that can wait (`late`) leaves a shader there is
// no code of to the threads, with `waits` set.
ID3DBlob* D3D12Backend::DrawShader(std::string src, const char* profile, bool late, uint64_t& hash, bool& waits) {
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
    }
    waits = true;
    return nullptr;
}

// a full screen pass's pipeline: solid, no culling, one target, writing all channels; callers set the blend
D3D12_GRAPHICS_PIPELINE_STATE_DESC D3D12Backend::FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv,
                                                                        uint32_t samples) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = samples;
    return d;
}

ID3D12PipelineState* D3D12Backend::EnsureBlitPipeline(DXGI_FORMAT rtv, bool over, uint32_t samples) {
    uint64_t key = uint64_t(rtv) | uint64_t(over) << 32 | uint64_t(samples) << 40;
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(kBlitHlsl, "vs", "vs_5_0", vh);
    ID3DBlob* ps = Compile(kBlitHlsl, "psmain", "ps_5_0", ph);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv, samples);
    if (over) {
        auto& blend = d.BlendState.RenderTarget[0];
        // premultiplied colour, the target keeps its alpha
        blend.BlendEnable = TRUE;
        blend.SrcBlend = D3D12_BLEND_ONE;
        blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        blend.SrcBlendAlpha = D3D12_BLEND_ZERO;
        blend.DestBlendAlpha = D3D12_BLEND_ONE;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    MakePassPipeline(key, d, vh, ph, pso);
    return pso.Get();
}

// Pass's pipeline for the shader, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const char* hlsl, const char* vs_entry, const char* entry,
                                                      DXGI_FORMAT rtv, float blend, uint32_t samples) {
    uint64_t seed = uint64_t(rtv) << 1 | (blend >= 0 ? 1 : 0) | uint64_t(samples > 1 ? samples : 0) << 40;
    uint64_t source_seed = Hash(hlsl, std::strlen(hlsl), seed);
    uint64_t entry_seed = Hash(entry, std::strlen(entry), source_seed);
    bool own_vs = std::strcmp(vs_entry, "vs") != 0;  // the usual one keeps the key it always had
    uint64_t key = own_vs ? Hash(vs_entry, std::strlen(vs_entry), entry_seed) : entry_seed;
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(hlsl, vs_entry, "vs_5_0", vh);
    ID3DBlob* ps = Compile(hlsl, entry, "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv, samples);
    if (blend >= 0) {
        auto& b = d.BlendState.RenderTarget[0];
        b.BlendEnable = TRUE;
        b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_BLEND_FACTOR;
        b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_INV_BLEND_FACTOR;
        b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    if (!MakePassPipeline(key, d, vh, ph, pso)) return nullptr;
    return pso.Get();
}

void D3D12Backend::Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh,
                        uint32_t w, uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3],
                        const float p[8], float blend) {
    Pass(hlsl, "vs", entry, rtv, rh, w, h, src, fmt, p, blend);
}

bool D3D12Backend::Pass(const char* hlsl, const char* vs_entry, const char* entry, DXGI_FORMAT rtv,
                        D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w, uint32_t h, ID3D12Resource* const src[3],
                        const DXGI_FORMAT fmt[3], const float p[8], float blend, uint32_t samples) {
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, vs_entry, entry, rtv, blend, samples);
    if (!pso) return false;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = i < 3 && src[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(i < 3 ? src[i] : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, p, 8 * sizeof(float));
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    SetFullViewport(w, h);
    if (blend >= 0) {
        float f[4] = {blend, blend, blend, blend};
        cl_->OMSetBlendFactor(f);
        binds_ = {};
    }
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
    return true;
}

// a single sample copy of the target to read: while drawing to it, or of a multisampled one
ID3D12Resource* D3D12Backend::Feedback(Target& t) {
    uint32_t samples = Ms(t);
    // every write takes a multisampled target out of this state: the last copy still holds
    D3D12_RESOURCE_STATES read = t.depth ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                                         : D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
    if (t.fb && samples > 1 && t.state == read) {
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        return t.fb.Get();
    }
    if (!t.fb) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = t.res->GetDesc();
        td.SampleDesc.Count = 1;
        td.Alignment = 0;
        if (!t.depth) td.Flags = D3D12_RESOURCE_FLAG_NONE;
        t.fb_state = t.depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.fb_state, nullptr,
                                                 IID_PPV_ARGS(&t.fb)))) {
            return nullptr;
        }
    }
    if (t.depth) {
        if (free_dsv_.empty()) return nullptr;
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        // borrows the next free view without taking it, only for this recording
        D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), free_dsv_.back(), dsv_inc_);
        dev_->CreateDepthStencilView(t.fb.Get(), &dv, dh);
        if (!DepthPass(t.res.Get(), samples, dh, t.w, t.h, 1)) {
            Release(std::move(t.fb));
            return nullptr;
        }
        Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        return t.fb.Get();
    }
    bool ms = samples > 1;
    Transition(t.res.Get(), t.state, ms ? D3D12_RESOURCE_STATE_RESOLVE_SOURCE : D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(t.fb.Get(), t.fb_state, ms ? D3D12_RESOURCE_STATE_RESOLVE_DEST : D3D12_RESOURCE_STATE_COPY_DEST);
    if (ms) {
        cl_->ResolveSubresource(t.fb.Get(), 0, t.res.Get(), 0, t.fmt);
    } else {
        cl_->CopyResource(t.fb.Get(), t.res.Get());
    }
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t.fb.Get();
}

// what a read of the target takes, in state st: the target itself, or a multisampled one's single sample copy
ID3D12Resource* D3D12Backend::Flat(Target& t, D3D12_RESOURCE_STATES*& st) {
    bool ms = Ms(t) > 1;
    st = ms ? &t.fb_state : &t.state;
    return ms ? Feedback(t) : t.res.Get();
}

// the key's vertex attributes, ATTR0 to ATTR15 in register order; returns how many
uint32_t FillInputLayout(const PsoKey& k, D3D12_INPUT_ELEMENT_DESC el[16]) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        el[n++] = {"ATTR", r, DXGI_FORMAT(e & 0xFF), (e >> 8) & 0xFF, e >> 16,
                   D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    }
    return n;
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(uint32_t topo) {
    switch (topo) {
        case 0: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        case 1: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        default: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
}

// a D3DCMP test on reversed depth: less and greater trade places
D3D12_COMPARISON_FUNC ReversedCmp(uint32_t v) {
    static const uint8_t mirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return D3D12_COMPARISON_FUNC(mirror[Cmp(v) - 1] + 1);
}

void FillDepthStencilDesc(const PsoKey& k, D3D12_DEPTH_STENCIL_DESC& ds) {
    ds.DepthEnable = k.zen;
    ds.DepthWriteMask = k.zwrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = ReversedCmp(k.zfunc);
    ds.StencilEnable = k.sten;
    ds.StencilReadMask = UINT8(k.smask);
    ds.StencilWriteMask = UINT8(k.swmask);
    D3D12_DEPTH_STENCILOP_DESC so{StencilOp(k.sfail), StencilOp(k.szfail), StencilOp(k.spass), Cmp(k.sfunc)};
    ds.FrontFace = ds.BackFace = so;
}

// everything of the pipeline but its input layout
void D3D12Backend::FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps,
                                    D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    if (ps) d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};  // none: depth only (the shadow picture's)
    auto& b = d.BlendState.RenderTarget[0];
    b.BlendEnable = k.blend;
    b.SrcBlend = Blend(k.src, false);
    b.DestBlend = Blend(k.dst, false);
    b.BlendOp = BlendOp(k.op);
    b.SrcBlendAlpha = Blend(k.src, true);
    b.DestBlendAlpha = Blend(k.dst, true);
    b.BlendOpAlpha = BlendOp(k.op);
    b.RenderTargetWriteMask = UINT8(k.wmask);
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = k.fill == kFillWireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = k.cull ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = k.ccw;
    d.RasterizerState.DepthBias = k.zbias;
    d.RasterizerState.SlopeScaledDepthBias = k.zslope;
    d.RasterizerState.DepthClipEnable = TRUE;
    FillDepthStencilDesc(k, d.DepthStencilState);
    d.PrimitiveTopologyType = TopologyType(k.topo);
    d.NumRenderTargets = k.has_rt ? 1 : 0;
    d.RTVFormats[0] = k.has_rt ? DXGI_FORMAT(k.rtfmt) : DXGI_FORMAT_UNKNOWN;
    d.DSVFormat = k.has_ds ? (k.sun ? kSunDepthFormat : kDepthFormat) : DXGI_FORMAT_UNKNOWN;
    d.RasterizerState.MultisampleEnable = k.msaa != 0;
    d.SampleDesc.Count = std::max(k.msaa, 1u);
}

// a point is drawn as its whole console pixel, or a sprite as its square, by a geometry shader, solid, front facing
// and never culled
ID3DBlob* D3D12Backend::PointShader(bool sprite) {
    uint64_t hash;
    return Compile(sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_5_0", hash);
}

void D3D12Backend::ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, ID3DBlob* gs) {
    if (!gs) return;
    d.GS = {gs->GetBufferPointer(), gs->GetBufferSize()};
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = FALSE;
}

float D3D12Backend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw) return 1;
    return float(t->w) / float(t->gw);
}

ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second.Get();
    D3D12_INPUT_ELEMENT_DESC el[16];
    uint32_t n = FillInputLayout(k, el);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.InputLayout = {el, n};
    FillPipelineDesc(k, vs, ps, d);
    if (k.topo == uint32_t(Topology::Points)) ExpandPoints(d, PointShader(k.sprite != 0));
    ComPtr<ID3D12PipelineState> pso;
    g_perf.psos++;
    new_psos_++;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) LOGE("d3d12: pipeline creation failed");
    psos_[h] = pso;
    if (pso) ListPipeline(h, k);
    return pso.Get();
}

// a draw's pipeline is kept in the list for the next session's start
void D3D12Backend::ListPipeline(uint64_t h, const PsoKey& k) {
    if (!pso_list_ || pso_listed_.size() >= kPipelineListMax || !pso_listed_.insert(h).second) return;
    std::fwrite(&k, sizeof(k), 1, pso_list_);
    lists_dirty_ = true;
}

// A draw that can be left out of some frames while other threads make its shaders and its pipeline: one of the world,
// tested against a depth buffer, which the title draws again every frame. What is laid over the screen untested (a
// menu, a loading picture, a copy into a texture) may be drawn once and looked at for long: it is made at once.
// What goes into the shadow picture's depth can wait too: a part of it that a title has kept between frames
// (d3d::SunKeep) lacks what was left out until the title draws that part again, so one that keeps a part is to draw it
// again from time to time.
bool D3D12Backend::CanWait(const State& s, const Assembled& a, bool into_sun) const {
    if (warm_threads_.empty() || !g_late_shaders.load(std::memory_order_relaxed)) return false;
    return bound_ds_ && (s.rs[kRsZEnable] || into_sun) && !a.pretransformed && !cap_.file && !ext_;
}

// EnsurePipeline for a draw that can wait: the pipeline there is, or none while the threads make it, of the draw's
// shaders (compiled ones, or the hashes' LateShaders). Asked once; a Present brings it (WarmTake).
ID3D12PipelineState* D3D12Backend::LatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second.Get();
    if (late_psos_.count(h)) return nullptr;
    LateJob job;
    job.k = k;
    job.h = h;
    job.vs_code = vs;
    job.ps_code = ps;
    if (!vs) {
        auto slot = late_shaders_.find(k.vs);
        if (slot == late_shaders_.end()) return nullptr;
        job.vs = slot->second;
    }
    if (!ps && k.ps) {  // (no hash: depth alone)
        auto slot = late_shaders_.find(k.ps);
        if (slot == late_shaders_.end()) return nullptr;
        job.ps = slot->second;
    }
    if (k.topo == uint32_t(Topology::Points)) job.gs = PointShader(k.sprite != 0);
    late_psos_.emplace(h, k);
    {
        std::lock_guard lock(warm_lock_);
        late_jobs_.push_back(std::move(job));
    }
    late_wake_.notify_one();
    return nullptr;
}

// one of the threads: a draw's pipeline, its shaders compiled first where there are none
void D3D12Backend::MakeLate(LateJob& job) {
    Warmed w;
    w.late = true;
    w.only = job.only;
    w.h = job.h;
    w.vs = job.k.vs;
    w.ps = job.k.ps;
    bool compiled = false;
    if (job.only) {
        w.vs_code = LateCode(*job.vs, compiled);
        w.compiled = compiled;
        std::lock_guard lock(warm_lock_);
        warm_done_.push_back(std::move(w));
        return;
    }
    w.vs_code = job.vs ? LateCode(*job.vs, compiled) : job.vs_code;
    w.compiled += compiled;
    compiled = false;
    if (job.k.ps) w.ps_code = job.ps ? LateCode(*job.ps, compiled) : job.ps_code;
    w.compiled += compiled;
    if (w.vs_code && (!job.k.ps || w.ps_code)) {
        D3D12_INPUT_ELEMENT_DESC el[16];
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        d.InputLayout = {el, FillInputLayout(job.k, el)};
        FillPipelineDesc(job.k, w.vs_code.Get(), w.ps_code.Get(), d);
        if (job.k.topo == uint32_t(Topology::Points)) ExpandPoints(d, job.gs.Get());
        if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&w.pso)))) LOGE("d3d12: pipeline creation failed");
    }
    std::lock_guard lock(warm_lock_);
    warm_done_.push_back(std::move(w));
}

// A pass's pipeline for the description, its shaders by Compile's hashes: the one the session's start made of the
// same key and shaders (the shaders are asked too: a key need not tell a build's shader from the last build's), or a
// new one, kept in the list for the next session's start. False when it can't be made.
bool D3D12Backend::MakePassPipeline(uint64_t key, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, uint64_t vs,
                                    uint64_t ps, ComPtr<ID3D12PipelineState>& pso) {
    uint64_t h = PassHash(key, vs, ps);
    auto it = warm_pass_.find(h);
    if (it != warm_pass_.end()) {
        pso = it->second;
        return true;
    }
    new_psos_++;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return false;
    if (pass_list_ && pass_listed_.size() < kPipelineListMax && pass_listed_.insert(h).second) {
        PassRecord r{};
        r.key = key;
        r.vs = vs;
        r.ps = ps;
        r.d = d;
        r.d.pRootSignature = nullptr;
        r.d.VS = {};
        r.d.PS = {};
        std::fwrite(&r, sizeof(r), 1, pass_list_);
        lists_dirty_ = true;
    }
    return true;
}

// The lists of pipelines are read, and threads are started that make them. Read once, at the start: what this
// session adds is for the next one.
void D3D12Backend::WarmStart() {
    if (pso_list_ || pass_list_ || warm_on_ || !warm_threads_.empty()) return;
    pso_list_ = OpenPipelineList("pipelines", kPipelineListMagic, warm_keys_);
    pass_list_ = OpenPipelineList("passes", kPassListMagic, warm_passes_);
    // (a list holds a pipeline once, unless two sessions wrote it at the same time)
    std::erase_if(warm_keys_, [this](const PsoKey& k) { return !pso_listed_.insert(Hash(&k, sizeof(k))).second; });
    std::erase_if(warm_passes_,
                  [this](const PassRecord& r) { return !pass_listed_.insert(PassHash(r.key, r.vs, r.ps)).second; });
    warm_count_ = uint32_t(warm_keys_.size() + warm_passes_.size());
    for (const PsoKey& k : warm_keys_) {
        if (k.topo != uint32_t(Topology::Points)) continue;
        ComPtr<ID3DBlob>& gs = warm_gs_[k.sprite != 0];
        if (!gs) gs = PointShader(k.sprite != 0);
    }
    // half the processor's threads, four at most: the title is starting on the others
    uint32_t threads = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 4u);
    warm_running_.store(threads);
    warm_from_ = std::chrono::steady_clock::now();
    warm_on_ = warm_count_ != 0;
    if (warm_on_) {
        LOGR("d3d12: %u pipelines from earlier sessions are being made ready on %u threads", warm_count_, threads);
    }
    AskPassShaders();
    // (with no list too: the threads stay for what the draws ask, LatePipeline)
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
void D3D12Backend::AskPassShaders() {
    struct Source {
        std::string hlsl;
        const char* entry;
        const char* profile;
    };
    const char* vs = "vs_5_0";
    const char* ps = "ps_5_0";
    const std::string depth = kDepthHlsl, depth_ms = std::string("#define MS\n") + kDepthHlsl;
    const Source sources[] = {
        {kBlitHlsl, "vs", vs}, {kBlitHlsl, "psmain", ps},
        {depth, "vs", vs}, {depth, "psmain", ps}, {depth_ms, "vs", vs}, {depth_ms, "psmain", ps},
        {kClearHlsl, "vs", vs}, {kClearHlsl, "psmain", ps},
        {kAoHlsl, "vs", vs}, {AoHlsl(false), "occlusion", ps}, {AoHlsl(false), "gtao", ps},
        {AoNearHlsl(), "occlusion_near", ps},
        {AoHlsl(false), "occlusion_blur", ps}, {AoHlsl(false), "occlusion_apply", ps},
        {AoHlsl(true, true), "occlusion_apply_sun", ps},
        {kGunBlurHlsl, "vs", vs}, {kGunBlurHlsl, "gun_blur", ps}, {kDofHlsl, "vs", vs}, {kDofHlsl, "dof", ps},
        {SmaaHlsl(), "vs_edges", vs}, {SmaaHlsl(), "smaa_edges", ps}, {SmaaHlsl(), "vs_weights", vs},
        {SmaaHlsl(), "smaa_weights", ps}, {SmaaHlsl(), "vs_blend", vs}, {SmaaHlsl(), "smaa_blend", ps},
        {kHdrHlsl, "vs", vs}, {kHdrHlsl, "hdr_mix", ps}, {kHdrHlsl, "hdr10", ps},
        {MirrorHlsl(), "main", ps}, {SkyHlsl(), "main", ps}, {CloudShadeHlsl(), "main", ps}, {CloudShadeHlsl(true), "main", ps},
        {PointHlsl(), "main", "gs_5_0"},
        {SpriteHlsl(), "main", "gs_5_0"},
    };
    std::lock_guard lock(warm_lock_);
    for (const Source& s : sources) {
        uint64_t hash = ShaderHash(s.hlsl, s.entry, s.profile);
        if (blobs_.count(hash) || late_shaders_.count(hash)) continue;
        auto slot = std::make_shared<LateShader>();
        slot->hash = hash;
        slot->src = s.hlsl;
        slot->entry = s.entry;
        slot->profile = s.profile;
        late_shaders_[hash] = slot;
        LateJob job{};
        job.only = true;
        job.k.vs = hash;
        job.vs = slot;
        late_jobs_.push_back(std::move(job));
    }
}

// one of the threads: what a draw asks first (MakeLate), else the lists' next pipeline not yet taken, its shaders from
// the cache, made; and with the lists done, it waits for what the draws ask until the renderer goes
void D3D12Backend::WarmRun() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    auto shader = [this](uint64_t hash) {
        {
            std::lock_guard lock(warm_lock_);
            auto it = warm_blobs_.find(hash);
            if (it != warm_blobs_.end()) return it->second;
        }
        ComPtr<ID3DBlob> code;
        LoadCachedShader(hash, code);
        std::lock_guard lock(warm_lock_);
        return warm_blobs_.try_emplace(hash, code).first->second;
    };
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
        Warmed w;
        w.pass = i >= warm_keys_.size();
        D3D12_INPUT_ELEMENT_DESC el[16];
        D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
        if (w.pass) {
            const PassRecord& r = warm_passes_[i - warm_keys_.size()];
            w.h = PassHash(r.key, r.vs, r.ps);
            w.vs = r.vs;
            w.ps = r.ps;
            w.vs_code = shader(r.vs);
            w.ps_code = shader(r.ps);
            // its shaders are gone from the cache: left to the pass that needs it
            if (!w.vs_code || !w.ps_code) continue;
            // (whatever a pointer's place in the file holds, only these are set)
            d = r.d;
            d.pRootSignature = root_.Get();
            d.VS = {w.vs_code->GetBufferPointer(), w.vs_code->GetBufferSize()};
            d.PS = {w.ps_code->GetBufferPointer(), w.ps_code->GetBufferSize()};
            d.DS = d.HS = d.GS = {};
            d.StreamOutput = {};
            d.InputLayout = {};
            d.CachedPSO = {};
        } else {
            const PsoKey& k = warm_keys_[i];
            w.h = Hash(&k, sizeof(k));
            w.vs = k.vs;
            w.ps = k.ps;
            w.vs_code = shader(k.vs);
            if (k.ps) w.ps_code = shader(k.ps);  // (none: depth alone)
            if (!w.vs_code || (k.ps && !w.ps_code)) continue;
            bool points = k.topo == uint32_t(Topology::Points);
            ID3DBlob* gs = points ? warm_gs_[k.sprite != 0].Get() : nullptr;
            if (points && !gs) continue;
            d.InputLayout = {el, FillInputLayout(k, el)};
            FillPipelineDesc(k, w.vs_code.Get(), w.ps_code.Get(), d);
            if (points) ExpandPoints(d, gs);
        }
        if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&w.pso)))) continue;
        std::lock_guard lock(warm_lock_);
        warm_done_.push_back(std::move(w));
    }
    if (listing) warm_running_.fetch_sub(1);
}

// Present: what the threads have made since the last one becomes the draws' and the passes', unless one was made
// for a draw meanwhile
void D3D12Backend::WarmTake() {
    if (lists_dirty_) {
        if (pso_list_) std::fflush(pso_list_);
        if (pass_list_) std::fflush(pass_list_);
        lists_dirty_ = false;
    }
    // what the lists did not have, every ten seconds or so of frames while there is any
    constexpr uint64_t kTellEvery = 600;
    if ((new_shaders_ || new_psos_ || late_compiled_ || late_made_) && presents_ - new_told_ >= kTellEvery) {
        LOGR("d3d12: %u shaders compiled and %u pipelines made during the frames, %u and %u on other threads (kept for "
             "the next start)",
             new_shaders_, new_psos_, late_compiled_, late_made_);
        new_shaders_ = new_psos_ = late_compiled_ = late_made_ = 0;
        new_told_ = presents_;
    }
    if (warm_threads_.empty()) return;
    // (asked before the taking: threads done with the lists have handed over all they made of them)
    bool ended = warm_on_ && warm_running_.load() == 0;
    std::vector<Warmed> done;
    {
        std::lock_guard lock(warm_lock_);
        done.swap(warm_done_);
    }
    for (Warmed& w : done) {
        if (w.late && w.only) {
            late_compiled_ += w.compiled;
        } else if (w.late) {
            // what a draw asked: a pipeline that can't be made, or a shader that does not compile, is kept as none, as
            // a draw that made its own keeps it (and one may have, meanwhile, when it could not wait)
            auto asked = late_psos_.find(w.h);
            if (psos_.try_emplace(w.h, w.pso).second && w.pso) {
                late_made_++;
                if (asked != late_psos_.end()) ListPipeline(w.h, asked->second);
            }
            if (asked != late_psos_.end()) late_psos_.erase(asked);
            late_compiled_ += w.compiled;
        } else if (w.pass ? warm_pass_.try_emplace(w.h, w.pso).second : psos_.try_emplace(w.h, w.pso).second) {
            warm_made_++;
        }
        blobs_.try_emplace(w.vs, w.vs_code);
        late_shaders_.erase(w.vs);
        if (w.ps) {
            blobs_.try_emplace(w.ps, w.ps_code);
            late_shaders_.erase(w.ps);
        }
    }
    if (!ended) return;
    warm_blobs_.clear();
    warm_keys_ = {};
    warm_passes_ = {};
    warm_on_ = false;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_from_).count();
    LOGR("d3d12: %u of %u pipelines from earlier sessions ready after %.1f s", warm_made_, warm_count_, secs);
}

ID3D12Resource* D3D12Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                                DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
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
        bool light = stage > 0 && stages.res[stage - 1] && stages.info[stage - 1].kind == kTex2D && !stages.rt[stage - 1];
        if (light) info.flags |= kTexSunLight;
        sv.Format = kSunDepthRead;
        Transition(sun_w_.res.Get(), sun_w_.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        return sun_w_.res.Get();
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
    if (!t.depth && box && k > kUpscaledMin && rt != &t && shrinks) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    if (ext_) ext_->Sampled(d, &t, 0, info);
    sv.Format = t.depth ? kDepthRead : t.fmt;
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return Feedback(t);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    info.kind = kTex2D;
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* r = Flat(t, st);
    if (r) Transition(r, *st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return r;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// false when the texture could not be made, its entry dropped
bool D3D12Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    if (tx.res) CurrentFrame().garbage.push_back(tx.res);
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    bool bc = fi.compressed;
    uint32_t w = d.width;
    uint32_t h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td{};
    td.Dimension = d.depth > 1 ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = UINT16(d.cube ? 6 : d.depth);
    td.MipLevels = UINT16(tx.levels);
    td.Format = tx.fmt;
    td.SampleDesc.Count = 1;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&tx.res)))) {
        textures_.erase(key);
        return false;
    }
    return true;
}

void CopyLevelRows(uint8_t* out, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, UINT rows, UINT64 row_size,
                   const std::vector<uint8_t>& px, uint32_t pitch) {
    uint32_t slices = fp.Footprint.Depth;
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * fp.Footprint.RowPitch;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, size_t(row_size));
            }
        }
    }
}

void D3D12Backend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                      uint32_t pitch) {
    D3D12_RESOURCE_DESC rd = tx.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    uint32_t sub = f * tx.levels + l;
    dev_->GetCopyableFootprints(&rd, sub, 1, 0, &fp, &rows, &row_size, &bytes);
    Alloc a = Upload(bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    CopyLevelRows(a.cpu, fp, rows, row_size, px, pitch);
    fp.Offset = a.off;
    D3D12_TEXTURE_COPY_LOCATION dl{tx.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dl.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint = fp;
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                 const uint32_t* colours, bool same) {
    D3D12_RESOURCE_STATES st = same ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            if (ext_) ext_->Decoded(d, fi, f, l, px, pitch, tx.flags);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

void FillTextureView(const Tex& tx, const TextureDesc& d, D3D12_SHADER_RESOURCE_VIEW_DESC& sv) {
    sv.Format = tx.fmt;
    if (d.cube) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = tx.levels;
    } else if (d.depth > 1) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        sv.Texture3D.MipLevels = tx.levels;
    } else {
        sv.Texture2D.MipLevels = tx.levels;
    }
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
ID3D12Resource* D3D12Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                               DrawTextures& stages) {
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
        auto perf_t = PerfStart();
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data) ^ palette.hash;
        if (diag::Perf()) g_perf.sig += PerfMs(perf_t);
        if (sig != tx.sig || !same) {
            PerfScope perf_up{g_perf.texup};
            g_perf.texups++;
            g_perf.texup_bytes += total;
            tx.sig = sig;
            UploadTexture(tx, d, fi, p, colours, same);
            tx.pack_gen = 0;
        }
    }
    if (tx.pack_gen != latch_gen_) LatchPackKey(tx, d, fi, colours);
    if (tx.pack_key) LatchPackImage(tx);
    if (stage == 0 && (tx.mark & texture_override::kMirror)) stages.mirror = true;
    if (stage == 0 && (tx.mark & texture_override::kSky)) stages.sky = true;
    if (stage == 0 && (tx.mark & texture_override::kSkyLayer)) stages.sky_layer = true;
    const Tex& drawn = tx.swap ? *tx.swap : tx;
    FillTextureView(drawn, d, stages.sv[stage]);
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    if (ext_) ext_->Sampled(d, nullptr, tx.flags, info);
    return drawn.res.Get();
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void D3D12Backend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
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
const Tex* D3D12Backend::OverrideTexture(std::shared_ptr<const texture_override::Picture> pic) {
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
    return it->second.second.res ? &it->second.second : nullptr;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void D3D12Backend::LatchPackImage(Tex& tx) {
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
    if (it->second.res) tx.swap = &it->second;
    tx.pack_key = 0;
}

void D3D12Backend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(r.fmt, img.width, img.height);
    td.MipLevels = UINT16(r.levels);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&r.res)))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(r.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets
// go of its old copy before it draws
void D3D12Backend::ReleasePackTextures() {
    for (auto& entry : pack_textures_) CurrentFrame().garbage.push_back(entry.second.res);
    pack_textures_.clear();
}

ID3D12Resource* D3D12Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    info = {};
    sv = {};
    stages.rt[stage] = false;
    stages.smooth[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sv.Texture2D.MipLevels = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return nullptr;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;

    // rendered by the GPU: sample the target itself; DXT data loaded over a target's memory is not it
    uint64_t alt = 0;
    bool box = true;
    if (ext_) ext_->Sample(d.data, fi.depth, stage, alt, stages.k[stage], box);
    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height) | alt);
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed) {
        return BindTargetTexture(s, stage, d, tit->second, box, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}

D3D12_SAMPLER_DESC StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, bool fixed,
                                uint32_t aniso) {
    D3D12_SAMPLER_DESC sd = {};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    D3D12_FILTER_TYPE fmin = lin(min) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmag = lin(mag) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmip = mip == kTexfLinear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    if (stages.smooth[i]) fmin = fmag = D3D12_FILTER_TYPE_LINEAR;
    sd.Filter = D3D12_FILTER(fmin << 4 | fmag << 2 | fmip);
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced only where the title filters across mip levels and the texture has them
    if (aniso && lin(min) && mip && stages.sv[i].Texture2D.MipLevels > 1 && !stages.info[i].shadow) an = aniso;
    if (an > 1) {
        sd.Filter = D3D12_FILTER_ANISOTROPIC;
        sd.MaxAnisotropy = std::min<uint32_t>(an, 16);
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp, unless the fixed
    // function moves this stage's out of that range with a texture matrix or generates them
    if (fixed && ((t[kTssTexCoordIndex] >> 16 & 7) || (t[kTssTextureTransformFlags] & 7))) clamp = false;
    sd.AddressU = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.AddressV = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.AddressW = Address(t[kTssAddressW]);
    // the title can ask past the range the hardware takes
    sd.MipLODBias = std::clamp(Bits(t[kTssMipLodBias]), D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    sd.MinLOD = float(t[kTssMaxMipLevel]);
    sd.MaxLOD = mip ? D3D12_FLOAT32_MAX : sd.MinLOD;
    Color(t[kTssBorderColor], sd.BorderColor);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, D3D12 tests r OP texel; with both reversed (g_reversed_depth) it is the same OP
        sd.Filter = lin(min) || lin(mag) ? D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                                         : D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
        sd.ComparisonFunc = Cmp(s.rs[kRsShadowFunc]);
        sd.MaxAnisotropy = 0;
    }
    return sd;
}

uint32_t D3D12Backend::EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp, bool fixed) {
    D3D12_SAMPLER_DESC sd[4];
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < 4; i++) sd[i] = StageSampler(s, i, stages, clamp, fixed, aniso);
    uint64_t key = Hash(sd, sizeof(sd));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (smp_used_ + 4 > kSamplerCount) {
        samplers_.clear();
        smp_used_ = 0;
    }
    uint32_t base = smp_used_;
    smp_used_ += 4;
    for (int i = 0; i < 4; i++) dev_->CreateSampler(&sd[i], Cpu(smp_heap_.Get(), base + i, smp_inc_));
    samplers_[key] = base;
    return base;
}

// sets sh.vh and sh.vs_code, compiling the shader on a cache miss
// (or, for a draw that can wait, `late`, leaving it to the threads with sh.vs_late set)
void D3D12Backend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) {
        sh.vh = vit->second;
        sh.vs_code = KnownShader(sh.vh, late, sh.vs_late);
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    if (sh.quad) src = QuadHlsl(std::move(src));
    sh.vs_code = DrawShader(std::move(src), "vs_5_0", late, sh.vh, sh.vs_late);
    shader_src_[sh.vkey] = sh.vh;
}

bool D3D12Backend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < 4; i++) stages.res[i] = BindTexture(s, i, stages);
    }
    // textures may have recorded copies that unbound the targets or moved them out of their target states
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    if (bound_rt_) Transition(bound_rt_->res.Get(), bound_rt_->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (bound_ds_) Transition(bound_ds_->res.Get(), bound_ds_->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    return true;
}

// sets sh.ph and sh.ps_code, compiling the shader on a cache miss
// (`late` as for the vertex shader, with sh.ps_late)
void D3D12Backend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(sh.pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) {
        sh.ph = pit->second;
        sh.ps_code = KnownShader(sh.ph, late, sh.ps_late);
        return;
    }
    sh.ps_code = DrawShader(PixelHlsl(pk), "ps_5_0", late, sh.ph, sh.ps_late);
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

void D3D12Backend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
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
    uint32_t samples = bound_rt_ || bound_ds_ ? Ms(bound_rt_ ? *bound_rt_ : *bound_ds_) : 1;
    k.msaa = samples > 1 ? samples : 0;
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
        k.blend = k.src = k.dst = k.op = k.wmask = 0;  // no colour: one pipeline whatever the title blends by
        k.zfunc = kLessEqual;
        k.sten = 0;
        k.zbias = kSunBias;
        k.zslope = kSunSlope;
    }
    KeyRasterizer(s, a, k);
}

// a fresh copy of the draw's vertex constants, kept as the last upload
uint8_t* D3D12Backend::UploadVertexConstants(const State& s) {
    Alloc vc = Upload(sizeof(s.vsc), 256);
    std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
    std::memcpy(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    last_vsc_gpu_ = vc.gpu;
    return vc.cpu;
}

void D3D12Backend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                                   GuestExtent size, DrawConstants& c) {
    // the extension edits the uploaded copy, so its draws always get their own
    bool same = !ext_ && last_vsc_gpu_ && !std::memcmp(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    uint8_t* vsc = same ? nullptr : UploadVertexConstants(s);
    FillSurfaceConstants(s, size, c);
    // points: host pixels per console pixel, also keeps them off the far edge pull out of screen passes
    if (k.topo == uint32_t(Topology::Points)) c.surf[3] = TargetScale();
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    if (ext_) ext_->Constants(reinterpret_cast<float(*)[4]>(vsc), c.ext, bound_rt_, k.blend ? k.src : 1);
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
    if (!last_dc_gpu_ || std::memcmp(&last_dc_, &c, sizeof(c))) {
        Alloc dc = Upload(sizeof(DrawConstants), 256);
        std::memcpy(dc.cpu, &c, sizeof(c));
        last_dc_ = c;
        last_dc_gpu_ = dc.gpu;
    }
    if (last_vsc_gpu_ != binds_.vsc) cl_->SetGraphicsRootConstantBufferView(0, last_vsc_gpu_);
    if (last_dc_gpu_ != binds_.dc) cl_->SetGraphicsRootConstantBufferView(1, last_dc_gpu_);
    binds_.vsc = last_vsc_gpu_;
    binds_.dc = last_dc_gpu_;
}

void D3D12Backend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        ID3D12Resource* res = stages.res[i];
        TextureDesc d;
        if (!s.textures[size_t(i)] || !Describe(s.textures[size_t(i)], d)) continue;
        bool tg = targets_.count(SizedTargetKey(d.data, Format(d.format).depth, d.width, d.height));
        fprintf(cap_.file, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height,
                tg ? " target" : "", res ? "" : " unbound");
        if (res && !tg && stages.info[i].kind == kTex2D && cap_.seen.insert(d.data).second) {
            cap_tex_.push_back({res, stages.sv[i].Format, d.data, d.width, d.height});
        }
    }
}

D3D12_SRV_DIMENSION NullViewDimension(uint8_t kind) {
    if (kind == kTexCube) return D3D12_SRV_DIMENSION_TEXTURECUBE;
    if (kind == kTex3D) return D3D12_SRV_DIMENSION_TEXTURE3D;
    return D3D12_SRV_DIMENSION_TEXTURE2D;
}

// the first slot of the stages' four views, made only when this frame has not made the same set yet
uint32_t D3D12Backend::EnsureViewSet(const DrawTextures& stages) {
    if (view_sets_frame_ != frame_) {
        view_sets_.clear();
        view_sets_frame_ = frame_;
    }
    uint64_t key = Hash(stages.sv, sizeof(stages.sv), Hash(stages.res, sizeof(stages.res)));
    if (stages.two) key = Hash(&stages.kept, sizeof(stages.kept), key ^ 0x9E3779B97F4A7C15ull);
    auto it = view_sets_.find(key);
    if (it != view_sets_.end()) return it->second;
    uint32_t slot = AllocSrvSlots(stages.two ? 5 : 4);
    for (int i = 0; i < 4; i++) {
        dev_->CreateShaderResourceView(stages.res[i], &stages.sv[i], Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    if (stages.two) {
        // (none: a view that reads 0, nothing nearer than the picture's far end)
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = kSunDepthRead;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(stages.kept, &sv, Cpu(srv_heap_.Get(), slot + 4, srv_inc_));
    }
    view_sets_[key] = slot;
    return slot;
}

// a stage without a texture gets a null view of its kind; the samplers read the views after
void D3D12Backend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        if (stages.res[i]) continue;
        stages.sv[i].ViewDimension = NullViewDimension(stages.info[i].kind);
        stages.sv[i].Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    }
    uint32_t views = EnsureViewSet(stages);
    if (views != binds_.views) cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), views, srv_inc_));
    binds_.views = views;
    bool fixed = !a.pretransformed && !((s.vs_handle & 1) && s.vs && !s.vs->program.empty());
    uint32_t samplers = EnsureStageSamplers(s, stages, ReadsUnitTexcoords(s, a) && UnitTexcoords(a), fixed);
    if (samplers != binds_.samplers) cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), samplers, smp_inc_));
    binds_.samplers = samplers;
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
void D3D12Backend::SetViewportScissor(const State& s, uint32_t gw) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    D3D12_VIEWPORT vp{0, 0, W, H, 0, 1};
    D3D12_RECT rect = ViewportScissorRect(s, gw, W, H);
    bool same = binds_.rasterizer && !std::memcmp(&vp, &binds_.viewport, sizeof(vp)) &&
                !std::memcmp(&rect, &binds_.scissor, sizeof(rect));
    if (same) return;
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &rect);
    binds_.rasterizer = true;
    binds_.viewport = vp;
    binds_.scissor = rect;
}

void D3D12Backend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    uint32_t ref = SimpleState(s, kMStencilRef) & 0xFF;
    if (binds_.output && !std::memcmp(bf, binds_.blend, sizeof(bf)) && ref == binds_.stencil) return;
    cl_->OMSetBlendFactor(bf);
    cl_->OMSetStencilRef(ref);
    binds_.output = true;
    std::memcpy(binds_.blend, bf, sizeof(bf));
    binds_.stencil = ref;
}

void D3D12Backend::UploadVertexBuffers(const Assembled& a) {
    D3D12_VERTEX_BUFFER_VIEW vbv[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        std::memcpy(vb.cpu, b.src, b.bytes);
        vbv[i] = {vb.gpu, b.bytes, b.stride};
    }
    cl_->IASetVertexBuffers(0, a.buffer_count, vbv);
}

void D3D12Backend::DrawGeometry(const Assembled& a) {
    UploadVertexBuffers(a);
    D3D_PRIMITIVE_TOPOLOGY topology = PrimitiveTopology(a);
    if (topology != binds_.topology) cl_->IASetPrimitiveTopology(topology);
    binds_.topology = topology;
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        Alloc ib = Upload(ibytes, 4);
        std::memcpy(ib.cpu, a.index_src, ibytes);
        D3D12_INDEX_BUFFER_VIEW ibv{ib.gpu, ibytes, a.index16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
        cl_->IASetIndexBuffer(&ibv);
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// calls the extension's EndDraw on every return from Draw once made
struct DrawEnd {
    Extension* e;
    ~DrawEnd() {
        if (e) e->EndDraw();
    }
};

// Assemble, timed and counted
bool D3D12Backend::AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count,
                                const uint8_t* indices, Assembled& a) {
    bool assembled;
    {
        PerfScope perf_assemble{g_perf.assemble};
        assembled = Assemble(s, prim, start, count, indices, a);
    }
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    return assembled;
}

bool D3D12Backend::EnsureQueries() {
    if (query_counts_) return true;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kQueries, 0};
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(uint64_t(kQueries) * sizeof(uint64_t));
    void* p = nullptr;
    bool made = SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&query_heap_))) &&
                SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                        nullptr, IID_PPV_ARGS(&query_rb_))) &&
                SUCCEEDED(query_rb_->Map(0, nullptr, &p));
    if (!made) {
        LOG_FIRST(1, "d3d12: no occlusion queries, visibility tests stay pending");
        return false;
    }
    query_counts_ = static_cast<const uint64_t*>(p);
    return true;
}

// a draw while the title counts visible pixels gets an occlusion query of its own, kNoQuery otherwise
uint32_t D3D12Backend::BeginCountedDraw(const State& s) {
    if (!s.simple[kMCountEnable >> 2] || !EnsureQueries()) return kNoQuery;
    uint32_t query = query_next_++ % kQueries;
    cl_->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    return query;
}

void D3D12Backend::EndCountedDraw(uint32_t query) {
    if (query == kNoQuery) return;
    cl_->EndQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    uint64_t at = uint64_t(query) * sizeof(uint64_t);
    cl_->ResolveQueryData(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query, 1, query_rb_.Get(), at);
    counted_.push_back({query, SamplesPerPixel()});
}

// the console counts its own pixels: the bound target's scale and multisampling come out
float D3D12Backend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1;
    float area = float(t->w) * float(t->h) / (float(t->gw) * float(t->gh));
    return area * float(t->res->GetDesc().SampleDesc.Count);
}

// reports whose draws the GPU has finished, written as the console's GPU writes them: time, count, then 0 for done
void D3D12Backend::DeliverReports() {
    constexpr uint32_t kTime = 0;
    constexpr uint32_t kTimeHigh = 4;
    constexpr uint32_t kCount = 8;
    constexpr uint32_t kStatus = 12;
    uint64_t done = fence_->GetCompletedValue();
    while (!reports_.empty() && reports_.front().fence <= done) {
        const Report& r = reports_.front();
        double pixels = 0;
        for (const Query& q : r.queries) pixels += double(query_counts_[q.index]) / q.samples_per_pixel;
        kernel::W32(r.va + kTime, uint32_t(presents_));
        kernel::W32(r.va + kTimeHigh, 0);
        kernel::W32(r.va + kCount, uint32_t(std::lround(pixels)));
        std::atomic_thread_fence(std::memory_order_release);
        kernel::W32(r.va + kStatus, 0);
        reports_.pop_front();
    }
}

void D3D12Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    drew_ = true;
    if (SpriteOnStage3(s, prim)) {
        Draw(SpriteStageZero(s), prim, start, count, indices);
        return;
    }
    PerfScope perf_draw{g_perf.draw};
    if (s.zs.data) dof_draws_++;
    g_perf.draws++;
    if (cap_.file) CapStep(s.rt);
    if (DepthCopy(s)) return;
    DrawEnd draw_end{ext_};
    if (ext_) ext_->BeginDraw(s);
    Assembled& a = asm_;
    if (!AssembleDraw(s, prim, start, count, indices, a)) return;
    // past the ring every upload is a buffer of its own: seconds lost on a frame that draws a whole level once
    if (CurrentFrame().used > kUploadSize - kUploadReserve) Submit(true);
    if (!BindTargets(s)) return;
    if (ext_ && ext_->Bound(*this, s, bound_rt_, bound_ds_, a.pretransformed) && !BindTargets(s)) return;
    // Into the shadow picture's depth. What is blended in with no alpha test is see-through all over (glass, water, a
    // mark laid on the ground): it casts nothing a depth test would make solid, and is not drawn.
    bool into_sun = bound_ds_ && bound_ds_->sun;
    if (into_sun && SimpleState(s, kMBlendEnable) && !SimpleState(s, kMAlphaTestEnable)) return;
    // And there a pixel shader is run only where it can leave a pixel out (a fence's or a tree's cut-out). The rest is
    // depth alone, from the vertex shader: no pixel shader, and none of the work on the stages' textures, which some
    // hundreds of pieces of a level would each have looked up for nothing.
    bool depth_only = into_sun && !bound_rt_ && !Discards(s);

    // vertex shader
    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    // (what no session has compiled or made is left to other threads where the draw can wait for it: not drawn then)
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
            LOGE("d3d12: the shadow picture's depth test did not compile: its shadows are its silhouettes");
        }
    }
    if ((!sh.vs_code && !sh.vs_late) || (!sh.ps_code && !sh.ps_late && !depth_only)) return;

    // pipeline
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite;
    ID3D12PipelineState* pso = late ? LatePipeline(k, sh.vs_code, sh.ps_code) : EnsurePipeline(k, sh.vs_code, sh.ps_code);
    if (!pso) return;
    // a solid surface with a mirroring texture: drawn again after, with the last frame's picture mirrored in it
    bool mirror = stages.mirror && !k.blend && k.zen && k.has_rt && k.topo == uint32_t(Topology::Triangles) &&
                  !sh.quad && !sh.sprite && MirrorReady(s);
    // a layer of the sky the renderer's clouds stand in for, in a frame whose dome got them: left out
    if (stages.sky_layer && sky_drawn_ == presents_ && sky_v_.sent == presents_ && bound_rt_ && !depth_only) return;
    // the dome of the sky: drawn again after, with the renderer's clouds over it
    bool sky = stages.sky && !k.blend && k.has_rt && !depth_only && k.topo == uint32_t(Topology::Triangles) && !sh.quad &&
               !sh.sprite && SkyReady(s);
    if (ext_) binds_ = {};  // the extension may set anything
    if (pso != binds_.pso) cl_->SetPipelineState(pso);
    binds_.pso = pso;

    // constants
    GuestExtent size;
    SurfaceSize(bound_rt_ || into_sun ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    UploadConstants(s, sh, k, stages, size, c);
    if (ext_) binds_ = {};

    if (cap_.file) {
        WriteDrawLine(cap_, s, {prim, count, bound_ds_ ? s.zs.data : 0}, k, c);
        CaptureTextures(s, stages);
        EndDrawLine(cap_, s, a, count, c);
        if (!depth_only) CaptureShaders(cap_, s, a, sh, pk);
    }

    // texture views and samplers, viewport and scissor, blend factor and stencil reference
    // (depth alone reads none: the tables are set, empty, only on a list that has none yet)
    if (!depth_only || binds_.views == UINT32_MAX || binds_.samplers == UINT32_MAX) SetTextureViewsAndSamplers(s, a, stages);
    SetViewportScissor(s, size.w);
    SetBlendFactorStencilRef(s);

    // geometry, counted while the title runs a visibility test
    uint32_t query = BeginCountedDraw(s);
    DrawGeometry(a);
    EndCountedDraw(query);
    if (mirror) DrawMirror(a, sh, k);
    if (sky) DrawSky(a, sh, k);
}

// A mirroring draw of the frame's scene (stage 0's texture marked, bound_rt_ and bound_ds_ its targets): whether it
// gets its second draw. The frame's first such draw says where the view lies in the target (the title's Reflections
// call comes before the scene has set its viewport) and fills the constants; the answer holds for the frame.
// It takes the last frame's view, the copies made of that frame and the same viewport in both; a water drawn whole
// (d3d::Water) is drawn without them too, with the sky's colour for its mirror.
bool D3D12Backend::MirrorReady(const State& s) {
    MirrorView& now = mirror_v_[0];
    if (now.sent != presents_ || mirror_failed_ || ext_) return false;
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
    bool copies = mirror_c_ && mirror_z_ && mirror_kept_ + 1 == presents_ && mirror_w_ == rt->w && mirror_h_ == rt->h &&
                  mirror_fmt_ == rt->fmt;
    bool whole = p[23] > 0;
    mirror_read_ = last && copies;
    if (!mirror_read_ && !whole) return false;
    if (!mirror_ps_) {
        mirror_ps_ = Compile(MirrorHlsl(), "main", "ps_5_0", mirror_ph_);
        if (!mirror_ps_) {
            mirror_failed_ = true;
            LOGE("d3d12: the reflections' shader did not compile: surfaces are drawn without");
            return false;
        }
        LOGR("d3d12: %s, from the last frame's picture, %ux%u", whole ? "new water on, its mirror" : "reflections on",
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

// The draw just made, again: the same geometry and vertex shader, the mirror's pixel shader blended over it by its
// alpha where the surface is the nearest thing (its own depth, drawn a moment ago, passes), writing no depth. A water
// drawn whole is the same draw: its alpha is 1 but far off and in the fog.
void D3D12Backend::DrawMirror(const Assembled& a, const DrawShaders& sh, const PsoKey& k) {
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
    // (a draw of the world: the surface is mirrored from the frame its pipeline is there)
    bool late = !warm_threads_.empty() && g_late_shaders.load(std::memory_order_relaxed) && !cap_.file && !ext_;
    ID3D12PipelineState* pso = late ? LatePipeline(mk, sh.vs_code, mirror_ps_) : EnsurePipeline(mk, sh.vs_code, mirror_ps_);
    if (!pso) return;
    DrawTextures from{};
    for (int i = 0; i < 4; i++) {
        from.sv[i].Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        from.sv[i].ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        from.sv[i].Format = kBgra;
        from.sv[i].Texture2D.MipLevels = 1;
        from.res[i] = nullptr;
    }
    // (not read: nothing behind the views, the shader loads none of them)
    if (mirror_read_) {
        from.res[0] = mirror_c_.Get();
        from.sv[0].Format = mirror_fmt_;
        from.res[1] = mirror_z_.Get();
    }
    from.sv[1].Format = kDepthRead;
    uint32_t views = EnsureViewSet(from);
    cl_->SetPipelineState(pso);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), views, srv_inc_));
    binds_.pso = pso;
    binds_.views = views;
    if (a.index_count) {
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// The dome of the title's sky is being drawn into the frame's scene (stage 0's texture marked, bound_rt_ its target):
// whether it gets its second draw. The frame's first such draw says where the scene lies in the target (the title's
// Clouds call comes before the scene has set its viewport) and fills the constants.
bool D3D12Backend::SkyReady(const State& s) {
    SkyView& now = sky_v_;
    if (now.sent != presents_ || sky_failed_ || ext_) return false;
    Target* rt = bound_rt_;
    if (!rt || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    if (!sky_ps_) {
        sky_ps_ = Compile(SkyHlsl(), "main", "ps_5_0", sky_ph_);
        if (!sky_ps_) {
            sky_failed_ = true;
            LOGE("d3d12: the sky's shader did not compile: the sky is drawn without its clouds");
            return false;
        }
        LOGR("d3d12: the sky's clouds are on, %ux%u", rt->w, rt->h);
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

// The dome's draw just made, again: the same geometry and vertex shader, the sky's pixel shader laid over it by
// (one, 1 - alpha), writing colour alone.
void D3D12Backend::DrawSky(const Assembled& a, const DrawShaders& sh, const PsoKey& k) {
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
    bool late = !warm_threads_.empty() && g_late_shaders.load(std::memory_order_relaxed) && !cap_.file && !ext_;
    ID3D12PipelineState* pso = late ? LatePipeline(sk, sh.vs_code, sky_ps_) : EnsurePipeline(sk, sh.vs_code, sky_ps_);
    if (!pso) {
        sky_drawn_ = UINT64_MAX;  // (its pipeline is still being made: this frame's sky is the title's own, whole)
        return;
    }
    cl_->SetPipelineState(pso);
    binds_.pso = pso;
    if (a.index_count) {
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// a single sample copy of t as it is now, made at t's size when there is none
bool D3D12Backend::MirrorCopy(Target& t, ComPtr<ID3D12Resource>& copy, D3D12_RESOURCE_STATES& state) {
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* src = Flat(t, st);
    if (!src) return false;
    if (!copy) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = src->GetDesc();
        td.Alignment = 0;
        if (!t.depth) td.Flags = D3D12_RESOURCE_FLAG_NONE;
        state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, state, nullptr, IID_PPV_ARGS(&copy)))) {
            return false;
        }
    }
    Transition(src, *st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(copy.Get(), state, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->CopyResource(copy.Get(), src);
    Transition(copy.Get(), state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return true;
}

// The world's scene is done (s its targets): its colour and depth are kept for the next frame's mirroring draws, in a
// frame the title sent Reflections and while such draws were seen in the last half second of frames.
void D3D12Backend::MirrorKeep(const State& s) {
    constexpr uint64_t kIdle = 30;
    if (mirror_v_[0].sent != presents_ || mirror_failed_ || mirror_seen_ == UINT64_MAX || presents_ - mirror_seen_ > kIdle) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    if (mirror_w_ != rt->w || mirror_h_ != rt->h || mirror_fmt_ != rt->fmt) {
        if (mirror_c_) Release(std::move(mirror_c_));
        if (mirror_z_) Release(std::move(mirror_z_));
        mirror_w_ = rt->w;
        mirror_h_ = rt->h;
        mirror_fmt_ = rt->fmt;
    }
    if (!MirrorCopy(*rt, mirror_c_, mirror_c_state_) || !MirrorCopy(*ds, mirror_z_, mirror_z_state_)) {
        mirror_failed_ = true;
        LOGE("d3d12: no copies of the frame for the reflections: surfaces are drawn without");
        return;
    }
    mirror_kept_ = presents_;
}

// rs: the rects buffer, reused across targets
void D3D12Backend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs) {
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
    if (t.depth) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        D3D12_CLEAR_FLAGS cf = D3D12_CLEAR_FLAGS(((c.flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                 ((c.flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        float reversed = 1 - std::clamp(c.z, 0.0f, 1.0f);
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_), cf, reversed, UINT8(c.stencil),
                                   UINT(rs.size()), rs.data());
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float col[4];
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, D3D12's write mask has the same order
        uint8_t mask = uint8_t((c.flags & kClearTarget) >> 4);
        if (mask == D3D12_COLOR_WRITE_ENABLE_ALL) {
            cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), col, UINT(rs.size()), rs.data());
        } else {
            ClearChannels(t, col, mask, rs);
        }
    }
    t.drawn = true;
}

// ClearChannels' pipeline for the target format and channel mask, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask, uint32_t samples) {
    uint64_t seed = uint64_t(rtv) << 8 | mask | uint64_t(samples) << 40;
    uint64_t key = Hash(kClearHlsl, std::strlen(kClearHlsl), seed);
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(kClearHlsl, "vs", "vs_5_0", vh);
    ID3DBlob* ps = Compile(kClearHlsl, "psmain", "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv, samples);
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = mask;
    if (!MakePassPipeline(key, d, vh, ph, pso)) return nullptr;
    return pso.Get();
}

// a clear of some colour channels: drawn over each rect writing only those
void D3D12Backend::ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs) {
    ID3D12PipelineState* pso = EnsureClearPipeline(t.fmt, mask, Ms(t));
    if (!pso) {
        LOG_FIRST(4, "d3d12: channel clear pipeline failed, mask %X", mask);
        return;
    }
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, col, 4 * sizeof(float));
    uint32_t slot = AllocSrvSlots(1);
    for (const D3D12_RECT& r : rs) {
        cl_->RSSetScissorRects(1, &r);
        binds_ = {};
        DrawFullScreen(pso, cb.gpu, slot);
    }
}

// multiplies occlusion from the scene's depth into its colour, p as d3d::Occlusion sends it. The frame's own scene
// only: views drawn to smaller targets are left
void D3D12Backend::Occlusion(const State& s, const float p[4 * kOcclusionRects]) {
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    D3D12_RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    if (!EnsureOcclusionTargets(rt->w, rt->h)) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u occlusion rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    LOG_FIRST(1, "d3d12: ambient occlusion %s %ux%u, radius %.1f, projection %.4f %.4f, view z %.6f / (depth - %.8f)",
              p[6] == 2 ? "near" : p[6] ? "GTAO" : "SSAO", rt->w, rt->h, p[7], 1 / p[0], 1 / p[1], p[4], p[5]);
    // b1 of kAoHlsl: proj, zp with the viewport's depth range and the stored depth reversed, vp, opt (its step written per pass), fog, fog colour
    float zr = v.max_z - v.min_z;
    float w = float(rect.right - rect.left);
    float h = float(rect.bottom - rect.top);
    // (the title's depth is 1 - the stored one: taken from the constant here, where the small difference is kept)
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, 0, 0,
                             float(rect.left), float(rect.top), w, h, p[7], kAoMaxSpan * h, 0, 0,
                             p[8], p[9], p[10], p[11] > 0 ? p[11] : 1.0f, p[12], p[13], p[14], 0};
    ID3D12Resource* depth = Feedback(*ds);  // a single sample copy to read
    if (!depth) return;
    // the shadow picture's depth, drawn this frame (d3d::SunShadows), and where this view lies in it
    // (d3d::SunOcclusion): the shade is lighter in the sun
    Target* sun = sun_view_on_ && sun_on_ && sun_begun_ && !sun_failed_ && !sun_shade_failed_ ? &sun_w_ : nullptr;
    sun_view_on_ = false;  // for this view only (the gun's scene is shaded after it)
    if (sun) {
        std::memcpy(c + 24, sun_view_, 12 * sizeof(float));
        c[36] = std::clamp(sun_view_[12], 0.0f, 1.0f);
        c[37] = sun_view_[13];
        c[39] = 1;
        Transition(sun->res.Get(), sun->state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    AoPass raw{.entry = p[6] ? "gtao" : "occlusion", .rtv = OcclusionView(0), .depth = depth};
    if (p[6] == 2) {
        // what is held near the eye (d3d::OcclusionNear) has a first pass of its own
        raw.entry = "occlusion";
        if (!ao_near_failed_) {
            AoPass held = raw;
            held.entry = "occlusion_near";
            held.held = true;
            if (EnsureOcclusionPipeline(held)) {
                raw = held;
            } else {
                ao_near_failed_ = true;  // the plain pass from here on
                LOGE("d3d12: ambient occlusion's pass for the gun and hands was not made: they are shaded as the world is");
            }
        }
    }
    AoPass across{.entry = "occlusion_blur", .rtv = OcclusionView(1), .src = ao_[0].Get(), .step_x = 1};
    AoPass down{.entry = "occlusion_apply", .out = rt->fmt, .samples = Ms(*rt), .blend = true,
                .rtv = Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), .src = ao_[1].Get(), .step_y = 1};
    if (sun) {
        AoPass lit = down;
        lit.entry = "occlusion_apply_sun";
        lit.depth = depth;
        lit.sun = sun->res.Get();
        lit.kept = SunKept();
        if (EnsureOcclusionPipeline(lit)) {
            down = lit;
        } else {
            sun_shade_failed_ = true;  // the plain pass from here on
            LOGE("d3d12: ambient occlusion cannot read the shadow picture's depth: it shades the same in sun and shade");
        }
    }
    bound_rt_ = bound_ds_ = nullptr;
    Transition(ao_[0].Get(), ao_state_[0], D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!OcclusionPass(raw, c, rect, rt->w, rt->h)) return;
    Transition(ao_[0].Get(), ao_state_[0], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(ao_[1].Get(), ao_state_[1], D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!OcclusionPass(across, c, rect, rt->w, rt->h)) return;
    Transition(ao_[1].Get(), ao_state_[1], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (OcclusionPass(down, c, rect, rt->w, rt->h)) {
        rt->drawn = true;
        ao_frame_ = presents_;
        ao_ds_ = ds;
        ao_draws_ = dof_draws_;
    }
}

// The clouds' shadows over the scene just drawn, and the sky's colour in its shade (d3d::CloudShade): one pass that
// multiplies the colour, from the scene's depth and, where the occlusion was laid just before, its picture. Only in a
// frame whose sky got the clouds: the shadows are those clouds'.
void D3D12Backend::CloudShade(const State& s, const float p[4 * kShadeRects]) {
    if (sky_drawn_ != presents_ || ext_) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    const Viewport& v = s.viewport;
    float sc = float(rt->w) / float(rt->gw);
    D3D12_RECT rect;
    rect.left = std::clamp<LONG>(LONG(float(v.x) * sc), 0, LONG(rt->w));
    rect.top = std::clamp<LONG>(LONG(float(v.y) * sc), 0, LONG(rt->h));
    rect.right = std::clamp<LONG>(LONG(float(v.x + v.w) * sc), 0, LONG(rt->w));
    rect.bottom = std::clamp<LONG>(LONG(float(v.y + v.h) * sc), 0, LONG(rt->h));
    if (rect.right <= rect.left || rect.bottom <= rect.top || v.max_z <= v.min_z) return;
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u cloud shade rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    // the occlusion was laid on this scene just before: its picture is this scene's and its copy of the depth holds
    bool after = ao_frame_ == presents_ && ao_ds_ == ds && ao_draws_ == dof_draws_;
    bool occluded = p[7] > 0.5f && after && ao_[1] && ao_w_ == rt->w && ao_h_ == rt->h;
    // b1 of CloudShadeHlsl: the depth as Occlusion gives it, the rest as sent
    float zr = v.max_z - v.min_z;
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, p[20], p[21],
                             float(rect.left), float(rect.top), float(rect.right - rect.left), float(rect.bottom - rect.top),
                             p[6], occluded ? 1.0f : 0.0f, 0, 0,
                             p[8], p[9], p[10], p[22], p[12], p[13], p[14], p[23], p[16], p[17], p[18], p[11],
                             p[28], p[29], p[30], p[15], p[27], p[31], p[32], p[33],
                             p[24], p[25], p[26], p[19]};
    ID3D12Resource* depth = after && ds->fb ? ds->fb.Get() : Feedback(*ds);  // a single sample copy to read
    if (!depth) return;
    Transition(ds->fb.Get(), ds->fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    AoPass pass{.entry = "main", .out = rt->fmt, .samples = Ms(*rt), .blend = true, .shade = true,
                .rtv = Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), .depth = depth,
                .src = occluded ? ao_[1].Get() : nullptr, .lut = ShadePattern()};
    bound_rt_ = bound_ds_ = nullptr;
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    bool drawn = OcclusionPass(pass, c, rect, rt->w, rt->h);
    if (drawn) rt->drawn = true;
    if (shade_said_ != (drawn ? 1 : 2)) {
        shade_said_ = drawn ? 1 : 2;
        if (drawn) {
            LOGR("d3d12: the clouds' shadows are on, %ux%u (the most %.2f, the sky's colour %.2f %.2f %.2f)", rt->w, rt->h,
                 p[11], p[24], p[25], p[26]);
        } else {
            LOGE("d3d12: the clouds' shadows could not be drawn: their shader was not made");
        }
    }
}

// The pattern's picture once it is made; until then, and if it cannot be made, none: the pass works the pattern out
// for every pixel as before.
ID3D12Resource* D3D12Backend::ShadePattern() {
    if (shade_lut_state_ == 0) {
        shade_bake_ = std::async(std::launch::async, BakeCloudShade);
        shade_lut_state_ = 1;
    }
    if (shade_lut_state_ == 1 && shade_bake_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        std::vector<uint8_t> data = shade_bake_.get();
        SmaaLookup l{DXGI_FORMAT_R8G8_UNORM, kCloudBakeSize, kCloudBakeSize, 2, data.data()};
        if (data.size() == size_t(l.w) * l.h * l.bpp && CreateLookupTexture(shade_lut_, l)) {
            shade_lut_state_ = 2;
            LOGR("d3d12: the clouds' shadow pattern is read from a picture made once, %ux%u", l.w, l.h);
        } else {
            shade_lut_.Reset();
            shade_lut_state_ = 3;
            LOGE("d3d12: no picture for the clouds' shadow pattern: it is worked out for every pixel");
        }
    }
    return shade_lut_state_ == 2 ? shade_lut_.Get() : nullptr;
}

bool D3D12Backend::EnsureOcclusionTargets(uint32_t w, uint32_t h) {
    if (ao_[kAoTargets - 1] && ao_w_ == w && ao_h_ == h) return true;
    ao_w_ = ao_h_ = 0;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kAoFormat, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    for (int i = 0; i < kAoTargets; i++) {
        if (ao_[i]) Release(std::move(ao_[i]));
        ao_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
        HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, ao_state_[i], nullptr,
                                                   IID_PPV_ARGS(&ao_[i]));
        if (FAILED(hr)) {
            LOGE("d3d12: no %ux%u ambient occlusion target", w, h);
            return false;
        }
        dev_->CreateRenderTargetView(ao_[i].Get(), nullptr, OcclusionView(i));
    }
    ao_w_ = w;
    ao_h_ = h;
    return true;
}

ID3D12PipelineState* D3D12Backend::EnsureOcclusionPipeline(const AoPass& a) {
    uint64_t bits = uint64_t(a.out) | uint64_t(a.blend) << 32 | uint64_t(a.samples) << 40 | uint64_t(a.shade) << 48 |
                    uint64_t(a.lut != nullptr) << 49;
    uint64_t key = Hash(a.entry, std::strlen(a.entry), Hash(kAoHlsl, std::strlen(kAoHlsl), bits));
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t vh, ph;
    ID3DBlob* vs = Compile(kAoHlsl, "vs", "vs_5_0", vh);
    ID3DBlob* ps = a.shade  ? Compile(CloudShadeHlsl(a.lut != nullptr), a.entry, "ps_5_0", ph)
                   : a.held ? Compile(AoNearHlsl(), a.entry, "ps_5_0", ph)
                            : Compile(AoHlsl(a.sun != nullptr, true), a.entry, "ps_5_0", ph);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, a.out, a.samples);
    if (a.blend) {
        // dst = dst * src.a + src; the alpha the title's blends read stays
        auto& b = d.BlendState.RenderTarget[0];
        b.BlendEnable = TRUE;
        b.SrcBlend = D3D12_BLEND_ONE;
        b.SrcBlendAlpha = D3D12_BLEND_ZERO;
        b.DestBlend = D3D12_BLEND_SRC_ALPHA;
        b.DestBlendAlpha = D3D12_BLEND_ONE;
        b.BlendOp = D3D12_BLEND_OP_ADD;
        b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        if (a.shade) {
            // dst = dst * src * 2: a half leaves the colour as it is, more lights it
            b.SrcBlend = D3D12_BLEND_DEST_COLOR;
            b.DestBlend = D3D12_BLEND_SRC_COLOR;
        }
    }
    if (!MakePassPipeline(key, d, vh, ph, pso)) return nullptr;
    return pso.Get();
}

// t0 the scene's depth, t1 the pass before
bool D3D12Backend::OcclusionPass(const AoPass& a, float c[kAoConstants], const D3D12_RECT& rect, uint32_t w,
                                 uint32_t h) {
    ID3D12PipelineState* pso = EnsureOcclusionPipeline(a);
    if (!pso) return false;
    uint32_t slot = AllocSrvSlots(4);
    ID3D12Resource* res[4] = {a.depth, a.src, a.sun, a.lut ? a.lut : a.kept};
    const DXGI_FORMAT fmt[4] = {kDepthRead, kAoFormat, kSunDepthRead, a.lut ? DXGI_FORMAT_R8G8_UNORM : kSunDepthRead};
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = res[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(res[i], &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    c[kAoStepX] = a.step_x;
    c[kAoStepY] = a.step_y;
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, c, kAoConstants * sizeof(float));
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    cl_->OMSetRenderTargets(1, &a.rtv, FALSE, nullptr);
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &rect);
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
    return true;
}

// A title that draws the world, clears depth alone, draws the gun and clears depth again (g_dof's): the clear that
// ends the gun's scene is where the frame goes out of focus, the gun's depth still there and the HUD not yet drawn.
void D3D12Backend::DepthOfFieldStep(const State& s, uint32_t flags) {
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

// HDR10 output: the 3D scene is done, the world or the world and the gun (s its targets), and nothing is drawn over
// it yet. A copy is kept for the frame's end, where what has changed since is the HUD (DrawHdrFrame).
void D3D12Backend::HdrKeep(const State& s) {
    if (!hdr_out_) return;
    Target* rt = FindTarget(s.rt, false);
    if (!rt) return;
    if (hdr_scene_w_ != rt->w || hdr_scene_h_ != rt->h || hdr_scene_fmt_ != rt->fmt) {
        if (hdr_scene_) Release(std::move(hdr_scene_));
        hdr_scene_w_ = rt->w;
        hdr_scene_h_ = rt->h;
        hdr_scene_fmt_ = rt->fmt;
    }
    if (MirrorCopy(*rt, hdr_scene_, hdr_scene_state_)) hdr_scene_kept_ = presents_;
}

void D3D12Backend::GunBlur(const State& s, float amount) {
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
    ID3D12Resource* colour = Feedback(*rt);
    ID3D12Resource* depth = Feedback(*ds);
    if (!colour || !depth) return;
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* const src[3] = {colour, depth, nullptr};
    const DXGI_FORMAT fmt[3] = {rt->fmt, kDepthRead, rt->fmt};
    float clear = g_gun_clear.load(std::memory_order_relaxed);
    clear = clear > 0 && std::isfinite(clear) ? std::min(clear, 2.0f) : 0.0f;
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, start, end,
                        float(rt->w) / float(rt->h), clear};
    Pass(kGunBlurHlsl, "vs", "gun_blur", rt->fmt, Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), rt->w, rt->h, src, fmt, p, -1, Ms(*rt));
    rt->drawn = true;
}

void D3D12Backend::DepthOfField(const State& s, float amount) {
    constexpr float kRadius = 0.014f;              // the widest blur, of the frame's height
    constexpr float kSharp = 0.30f, kWhole = 0.95f;  // half heights from the middle: sharp inside, all of the blur outside
    Target* rt = EnsureTarget(s.rt, false);
    if (!rt) return;
    ID3D12Resource* colour = Feedback(*rt);
    if (!colour) return;
    Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* const src[3] = {colour, nullptr, nullptr};
    const DXGI_FORMAT fmt[3] = {rt->fmt, rt->fmt, rt->fmt};
    // the frame is shown as a picture of this shape whatever the target's own
    float aspect = app::ShownShape();
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, aspect, kSharp, kWhole};
    Pass(kDofHlsl, "vs", "dof", rt->fmt, Cpu(rtv_heap_.Get(), rt->view, rtv_inc_), rt->w, rt->h, src, fmt, p, -1, Ms(*rt));
    rt->drawn = true;
}

void D3D12Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                         uint32_t stencil) {
    drew_ = true;
    PerfScope perf_clear{g_perf.clear};
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_.i++, s.rt.data, s.zs.data,
                flags, color, z);
    }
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
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(rt ? s.rt : s.zs, gw, gh);
    std::vector<D3D12_RECT> rs;
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    // the shadow picture while its depth is kept: that is started in the colour's place (SunBegin), which is not drawn
    if (rt && SunDepth(*rt, true)) rt = nullptr;
    for (Target* t : {rt, ds}) {
        if (t) ClearTarget(*t, s, c, rs);
    }
}

// one Blit per rect: for formats that differ
void D3D12Backend::CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                              Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), dst_t.view, rtv_inc_);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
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
        D3D12_VIEWPORT vp{r.dx * dst_scale, r.dy * dst_scale, (r.x1 - r.x0) * dst_scale, (r.y1 - r.y0) * dst_scale,
                          0, 1};
        LONG right = std::min(LONG(vp.TopLeftX + vp.Width), LONG(dst_t.w));
        LONG bottom = std::min(LONG(vp.TopLeftY + vp.Height), LONG(dst_t.h));
        D3D12_RECT scissor{LONG(vp.TopLeftX), LONG(vp.TopLeftY), right, bottom};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        binds_ = {};
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        float mul = 1 / dst_t.range;
        BlitOptions o{.alpha = true, .taps = taps, .mul = mul, .rtv = dst_t.fmt, .samples = Ms(dst_t)};
        Blit(src_res, src_t.fmt, uv, o);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// one CopyTextureRegion per rect, clamped to both targets
void D3D12Backend::CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                                Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{dst_t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{src_res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        D3D12_BOX b{0, 0, 0, std::min(src_t.w, dst_t.w), std::min(src_t.h, dst_t.h), 1};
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
        cl_->CopyTextureRegion(&dl, dx, dy, 0, &sl, &b);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points, float src_kx, float src_ky) {
    drew_ = true;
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
            LOG_FIRST(8, "d3d12: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Resolve(*src_t);
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* from = Flat(*src_t, st);
    if (!from) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points, .kx = src_kx, .ky = src_ky};
    if (src_t->fmt != dst_t->fmt || src_kx != 1 || src_ky != 1 || Ms(*dst_t) > 1) {
        // formats or scales differ, or a multisampled target takes no copy: drawn across
        CopyByDraw(*src_t, from, *st, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, from, *st, *dst_t, l);
    if (cap_.file) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_.i, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void D3D12Backend::ResizeSwap() {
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
    Flush();
    for (auto& f : frames_) {
        if (f.fence) WaitFence(f.fence);
    }
    for (auto& b : bb_) b.Reset();
    bool was = hdr_out_;
    hdr_want_ = hdr;
    hdr_out_ = hdr && ResizeBackBuffers(w, h, kHdr10Format, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
    if (!hdr_out_) {
        swap_->ResizeBuffers(kFrames, w, h, kBgra, tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
        // (a swap chain that never left SDR is not told anything: it is as it always was)
        if (was || hdr) swap_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
    }
    if (hdr && !hdr_out_) LOGR("d3d12: HDR is on but the swap chain can't show HDR10: the picture is the SDR one");
    if (hdr_out_ != was) {
        LOGR("d3d12: HDR10 output %s", hdr_out_ ? "on" : "off");
        if (!hdr_out_) DropHdrTargets();
    }
    app::g_hdr_out.store(hdr_out_, std::memory_order_relaxed);
    CreateBackBufferViews();
    bb_w_ = w;
    bb_h_ = h;
    if (w && h) app::g_window_shape.store(float(w) / float(h), std::memory_order_relaxed);
}

// false when the swap chain can't present in that colour space
bool D3D12Backend::ResizeBackBuffers(uint32_t w, uint32_t h, DXGI_FORMAT fmt, DXGI_COLOR_SPACE_TYPE space) {
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    if (FAILED(swap_->ResizeBuffers(kFrames, w, h, fmt, flags))) return false;
    UINT support = 0;
    swap_->CheckColorSpaceSupport(space, &support);
    if (!(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) return false;
    return SUCCEEDED(swap_->SetColorSpace1(space));
}

void D3D12Backend::DropHdrTargets() {
    for (int i = 0; i < kOutTargets; i++) {
        if (out_[i]) Release(std::move(out_[i]));
        out_w_[i] = out_h_[i] = 0;
    }
    if (hdr_scene_) Release(std::move(hdr_scene_));
    hdr_scene_w_ = hdr_scene_h_ = 0;
    hdr_scene_kept_ = UINT64_MAX;
    hdr_scene_live_ = false;
}

// What the window's display tells: whether Windows has HDR on for it, its peak, and Windows' SDR content brightness.
// Asked again when the window is on another display or the displays changed (a factory made before Windows HDR was
// switched no longer tells, hence the new one), and the brightness when the window comes back to the front, which is
// when its slider in Windows' settings may have been moved.
void D3D12Backend::UpdateHdrDisplay() {
    HWND hwnd = static_cast<HWND>(app::Window());
    HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    bool front = GetForegroundWindow() == hwnd;
    bool back = front && !hdr_front_;
    hdr_front_ = front;
    bool current = factory_->IsCurrent();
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
    if (!current && SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fresh)))) factory_ = fresh;
    DXGI_OUTPUT_DESC1 desc{};
    bool found = FindOutput(factory_.Get(), mon, desc);
    bool was = hdr_display_;
    float peak = hdr_display_peak_;
    hdr_display_ = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    hdr_display_peak_ = found && desc.MaxLuminance > 0 && desc.MaxLuminance <= kMaxDisplayPeak ? desc.MaxLuminance : 0;
    hdr_sdr_white_ = hdr_display_ ? SdrWhiteNits(mon) : kDefaultPaperNits;
    app::g_hdr_display.store(hdr_display_, std::memory_order_relaxed);
    app::g_hdr_display_peak.store(hdr_display_peak_, std::memory_order_relaxed);
    app::g_hdr_sdr_white.store(hdr_sdr_white_, std::memory_order_relaxed);
    static bool told = false;
    if (told && was == hdr_display_ && peak == hdr_display_peak_) return;
    told = true;
    if (hdr_display_) {
        LOGR("d3d12: the display has HDR on, peak %.0f nits%s, SDR content brightness %.0f nits; the HDR setting is %s",
             hdr_display_peak_ > 0 ? hdr_display_peak_ : kDefaultPeakNits, hdr_display_peak_ > 0 ? "" : " (not told)",
             hdr_sdr_white_, app::Get().hdr ? "on" : "off");
    } else {
        LOGR("d3d12: the display has HDR off%s", found ? "" : " (no output found for the window)");
    }
}

void D3D12Backend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    for (auto& t : cap_tex_) {
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        CapSave({.res = t.res.Get(), .state = &st, .fmt = t.fmt, .w = t.w, .h = t.h}, name);
    }
    fclose(cap_.file);
    cap_.file = nullptr;
    cap_tex_.clear();
    LOGI("d3d12: frame captured to %s", cap_.dir.string().c_str());
}

void D3D12Backend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    Alloc a = Upload(kRampBytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        p[0] = ramp_[kRampBlue + i];
        p[1] = ramp_[kRampGreen + i];
        p[2] = ramp_[kRampRed + i];
        p[3] = 255;
        identity &= ramp_[kRampRed + i] == i && ramp_[kRampGreen + i] == i && ramp_[kRampBlue + i] == i;
    }
    gamma_ = !identity;
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{lut_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint.Offset = a.off;
    sl.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1, 1, kRampBytes};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

// shown (of format fmt) into the bound target of format rtv, as the picture in the window; with alpha, shown's own
void D3D12Backend::BlitFrame(ID3D12Resource* shown, DXGI_FORMAT fmt, DXGI_FORMAT rtv, bool alpha) {
    // 16:9 when the console reports a widescreen display, else 4:3; wider when the title draws its frame for that
    FramePlace at = PlaceFrame(float(bb_w_), float(bb_h_));
    D3D12_VIEWPORT vp{at.x, at.y, at.w, at.h, 0, 1};
    D3D12_RECT scissor{0, 0, LONG(bb_w_), LONG(bb_h_)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
    Blit(shown, fmt, at.uv, {.gamma = gamma_, .alpha = alpha, .rtv = rtv});
}

// what the frame shows: the target made readable, SMAA's blend of it when that is on
ID3D12Resource* D3D12Backend::PrepareShownFrame(Target* t) {
    if (!t) return nullptr;
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* r = Flat(*t, st);
    if (!r) return nullptr;
    Transition(r, *st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    if (app::Get().smaa && !g_smaa_off.load(std::memory_order_relaxed)) {
        if (ID3D12Resource* aa = Smaa(r, t->fmt, t->w, t->h)) r = aa;
    }
    return r;
}

// src in the pixel shader resource state: SMAA's blend of it, null when it can't run
ID3D12Resource* D3D12Backend::Smaa(ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (EnsureSmaaLookups() && EnsureSmaaTargets(fmt, w, h) && DrawSmaaPasses(src, fmt, w, h, SmaaHlsl().c_str())) {
        return smaa_[2].Get();
    }
    static bool told = false;  // report level: a release log drops LOG_FIRST's lines
    if (!told) LOGR("d3d12: SMAA is on but could not run: the frame is shown without it");
    told = true;
    return nullptr;
}

bool D3D12Backend::EnsureSmaaLookups() {
    // smaa_textures.h: area 160 x 560 in two channels, search 64 x 16 in one
    constexpr SmaaLookup area{DXGI_FORMAT_R8G8_UNORM, 160, 560, 2, kSmaaArea};
    constexpr SmaaLookup search{DXGI_FORMAT_R8_UNORM, 64, 16, 1, kSmaaSearch};
    static_assert(sizeof(kSmaaArea) == area.w * area.h * area.bpp);
    static_assert(sizeof(kSmaaSearch) == search.w * search.h * search.bpp);
    if (smaa_lut_[1]) return true;
    if (!CreateLookupTexture(smaa_lut_[0], area) || !CreateLookupTexture(smaa_lut_[1], search)) {
        smaa_lut_[0].Reset();
        smaa_lut_[1].Reset();
        return false;
    }
    return true;
}

// a lookup texture filled from l's data, left in the pixel shader resource state
bool D3D12Backend::CreateLookupTexture(ComPtr<ID3D12Resource>& r, const SmaaLookup& l) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(l.fmt, l.w, l.h);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, st, nullptr, IID_PPV_ARGS(&r)))) {
        return false;
    }
    uint32_t row = l.w * l.bpp;
    uint32_t pitch = UploadPitch(row);
    Alloc a = Upload(uint64_t(pitch) * l.h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    for (uint32_t y = 0; y < l.h; y++) std::memcpy(a.cpu + size_t(y) * pitch, l.data + size_t(y) * row, row);
    D3D12_TEXTURE_COPY_LOCATION dl{r.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint.Offset = a.off;
    sl.PlacedFootprint.Footprint = {l.fmt, l.w, l.h, 1, pitch};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    Transition(r.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return true;
}

// SMAA's own targets: edges, then blend weights, then the blended frame in the frame's format
constexpr DXGI_FORMAT kSmaaEdgeFormat = DXGI_FORMAT_R8G8_UNORM;
constexpr DXGI_FORMAT kSmaaWeightFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

bool D3D12Backend::EnsureSmaaTargets(DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (smaa_[2] && smaa_w_ == w && smaa_h_ == h && smaa_fmt_ == fmt) return true;
    smaa_w_ = smaa_h_ = 0;
    const DXGI_FORMAT f[kSmaaTargets] = {kSmaaEdgeFormat, kSmaaWeightFormat, fmt};
    for (int i = 0; i < kSmaaTargets; i++) {
        if (!CreateSmaaTarget(i, f[i], w, h)) {
            for (auto& r : smaa_) {
                if (r) Release(std::move(r));
            }
            return false;
        }
    }
    smaa_w_ = w;
    smaa_h_ = h;
    smaa_fmt_ = fmt;
    LOGR("d3d12: SMAA on, %ux%u", w, h);
    return true;
}

bool D3D12Backend::CreateSmaaTarget(int i, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (smaa_[i]) Release(std::move(smaa_[i]));
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(fmt, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    smaa_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, smaa_state_[i], nullptr,
                                               IID_PPV_ARGS(&smaa_[i]));
    if (FAILED(hr)) return false;
    dev_->CreateRenderTargetView(smaa_[i].Get(), nullptr, SmaaView(i));
    return true;
}

// edges, blend weights, then the blend of src into smaa_[2], left readable
bool D3D12Backend::DrawSmaaPasses(ID3D12Resource* src, DXGI_FORMAT fmt, uint32_t w, uint32_t h, const char* hlsl) {
    // edge detection discards where there is no edge, so the edges start clear each frame
    const float clear[4] = {};
    float p[8] = {1.0f / w, 1.0f / h, float(w), float(h)};
    Transition(smaa_[0].Get(), smaa_state_[0], D3D12_RESOURCE_STATE_RENDER_TARGET);
    cl_->ClearRenderTargetView(SmaaView(0), clear, 0, nullptr);
    ID3D12Resource* const edges[3] = {src, nullptr, nullptr};
    const DXGI_FORMAT edges_fmt[3] = {fmt, fmt, fmt};
    if (!Pass(hlsl, "vs_edges", "smaa_edges", kSmaaEdgeFormat, SmaaView(0), w, h, edges, edges_fmt, p, -1)) {
        return false;
    }
    Transition(smaa_[0].Get(), smaa_state_[0], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(smaa_[1].Get(), smaa_state_[1], D3D12_RESOURCE_STATE_RENDER_TARGET);
    cl_->ClearRenderTargetView(SmaaView(1), clear, 0, nullptr);
    ID3D12Resource* const weights[3] = {smaa_[0].Get(), smaa_lut_[0].Get(), smaa_lut_[1].Get()};
    const DXGI_FORMAT weights_fmt[3] = {kSmaaEdgeFormat, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8_UNORM};
    if (!Pass(hlsl, "vs_weights", "smaa_weights", kSmaaWeightFormat, SmaaView(1), w, h, weights, weights_fmt, p, -1)) {
        return false;
    }
    Transition(smaa_[1].Get(), smaa_state_[1], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(smaa_[2].Get(), smaa_state_[2], D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* const blend[3] = {src, smaa_[1].Get(), nullptr};
    const DXGI_FORMAT blend_fmt[3] = {fmt, kSmaaWeightFormat, fmt};
    if (!Pass(hlsl, "vs_blend", "smaa_blend", fmt, SmaaView(2), w, h, blend, blend_fmt, p, -1)) return false;
    Transition(smaa_[2].Get(), smaa_state_[2], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return true;
}


void D3D12Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    cl_->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cl_.Get());
}

void D3D12Backend::DrawFrame(Target* t, uint32_t bi) {
    ID3D12Resource* shown = PrepareShownFrame(t);
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), kRtvCount + bi, rtv_inc_);
    float black[4] = {0, 0, 0, 1};
    cl_->ClearRenderTargetView(rh, black, 0, nullptr);
    bool shot = g_screenshot.exchange(false);
    if (hdr_out_) {
        // the SDR pipelines do not fit an HDR10 back buffer: when its own cannot be made this frame stays black, and
        // the next one is an SDR frame again (ResizeSwap)
        if (!DrawHdrFrame(t, shown, rh)) {
            hdr_failed_ = true;
            LOGR("d3d12: the HDR picture could not be drawn: back to the SDR one");
        } else if (shot) {
            SaveHdrScreenshot();
        }
    } else {
        cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
        bound_rt_ = bound_ds_ = nullptr;
        if (t && shown) BlitFrame(shown, t->fmt);
        RenderUi();
        if (shot) {
            Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_COPY_SOURCE);
            SaveScreenshot(bb_[bi].Get());
        }
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
}

// out_[i] as a target of that format and size, made when it is not; false when it can't be
bool D3D12Backend::EnsureOutTarget(int i, DXGI_FORMAT fmt, uint32_t w, uint32_t h) {
    if (out_[i] && out_w_[i] == w && out_h_[i] == h) return true;
    if (out_[i]) Release(std::move(out_[i]));
    out_w_[i] = out_h_[i] = 0;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(fmt, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    out_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, out_state_[i], nullptr,
                                               IID_PPV_ARGS(&out_[i]));
    if (FAILED(hr)) {
        LOGE("d3d12: no %ux%u target for the HDR picture", w, h);
        return false;
    }
    dev_->CreateRenderTargetView(out_[i].Get(), nullptr, OutView(i));
    out_w_[i] = w;
    out_h_[i] = h;
    return true;
}

// The frame and the panel into targets of their own, then both into the back buffer (bb) as HDR10. Where the frame
// still is the 3D scene kept by HdrKeep, its highlights are stretched towards the peak; what was drawn over the scene
// since (the HUD), a frame with no scene (a menu, a movie, a loading screen) and the panel are at paper white.
bool D3D12Backend::DrawHdrFrame(Target* t, ID3D12Resource* shown, D3D12_CPU_DESCRIPTOR_HANDLE bb) {
    constexpr float kSame = 2.0f / 255, kSoft = 14.0f / 255;  // hdr_mix's: still the scene, and no longer
    if (!EnsureOutTarget(kOutFrame, kOutFrameFormat, bb_w_, bb_h_) || !EnsureOutTarget(kOutPanel, kBgra, bb_w_, bb_h_)) {
        return false;
    }
    DXGI_FORMAT fmt = t ? t->fmt : kBgra;
    bool mixed = false;
    if (t && shown && hdr_scene_live_ && hdr_scene_ && hdr_scene_w_ == t->w && hdr_scene_h_ == t->h &&
        EnsureOutTarget(kOutMix, kBgra, t->w, t->h)) {
        Transition(out_[kOutMix].Get(), out_state_[kOutMix], D3D12_RESOURCE_STATE_RENDER_TARGET);
        Transition(hdr_scene_.Get(), hdr_scene_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        ID3D12Resource* const src[3] = {shown, hdr_scene_.Get(), nullptr};
        const DXGI_FORMAT src_fmt[3] = {t->fmt, hdr_scene_fmt_, kBgra};
        const float p[8] = {kSame, kSoft, float(t->w), float(t->h)};
        mixed = Pass(kHdrHlsl, "vs", "hdr_mix", kBgra, OutView(kOutMix), t->w, t->h, src, src_fmt, p, -1);
        Transition(out_[kOutMix].Get(), out_state_[kOutMix], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        if (mixed) {
            shown = out_[kOutMix].Get();
            fmt = kBgra;
        }
    }
    D3D12_CPU_DESCRIPTOR_HANDLE frame = OutView(kOutFrame);
    D3D12_CPU_DESCRIPTOR_HANDLE panel = OutView(kOutPanel);
    float clear[4] = {0, 0, 0, 0};
    for (int i : {kOutFrame, kOutPanel}) Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_RENDER_TARGET);
    cl_->ClearRenderTargetView(frame, clear, 0, nullptr);
    cl_->ClearRenderTargetView(panel, clear, 0, nullptr);
    cl_->OMSetRenderTargets(1, &frame, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    // (without hdr_mix's alpha the blit writes 1: all of the frame is at paper white)
    if (t && shown) BlitFrame(shown, fmt, kOutFrameFormat, mixed);
    cl_->OMSetRenderTargets(1, &panel, FALSE, nullptr);
    RenderUi();
    Begin();  // RenderUi left ImGui's heap and root signature bound
    for (int i : {kOutFrame, kOutPanel}) {
        Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    // paper white: the setting, else Windows' SDR content brightness; the peak: the setting, else the display's own
    HdrLevels l = HdrSettingLevels(hdr_sdr_white_, hdr_display_peak_);
    ID3D12Resource* const src[3] = {out_[kOutFrame].Get(), out_[kOutPanel].Get(), nullptr};
    const DXGI_FORMAT src_fmt[3] = {kOutFrameFormat, kBgra, kBgra};
    const float p[8] = {l.paper, l.peak, l.power, 0};
    return Pass(kHdrHlsl, "vs", "hdr10", kHdr10Format, bb, bb_w_, bb_h_, src, src_fmt, p, -1);
}

// gpu::g_screenshot: the back buffer as it is about to be shown
void D3D12Backend::SaveScreenshot(ID3D12Resource* back) {
    std::vector<uint8_t> px;
    if (!bb_w_ || !bb_h_ || !ReadBack(back, bb_w_, bb_h_, px)) {
        LOGW("d3d12: no picture of the window for a screenshot");
        return;
    }
    SaveWindowPicture(px, bb_w_, bb_h_);
}

// gpu::g_screenshot while the output is HDR10: a PNG holds an SDR picture, so it is put together from what
// DrawHdrFrame's last pass read, the frame before its highlights were stretched and the panel over it
void D3D12Backend::SaveHdrScreenshot() {
    constexpr uint32_t kFramePixel = 8;  // bytes: four channels of 16 bits, red first
    std::vector<uint8_t> frame, panel;
    for (int i : {kOutFrame, kOutPanel}) Transition(out_[i].Get(), out_state_[i], D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (!bb_w_ || !bb_h_ || !ReadBack(out_[kOutFrame].Get(), bb_w_, bb_h_, frame, kFramePixel) ||
        !ReadBack(out_[kOutPanel].Get(), bb_w_, bb_h_, panel)) {
        LOGW("d3d12: no picture of the window for a screenshot");
        return;
    }
    // the panel's colour is multiplied by its alpha already; the frame's most significant bytes are its 8 bits
    for (size_t i = 0, n = size_t(bb_w_) * bb_h_; i < n; i++) {
        const uint8_t* f = &frame[i * kFramePixel];
        uint8_t* u = &panel[i * 4];
        uint32_t rest = 255 - u[3];
        const uint8_t bgr[3] = {f[5], f[3], f[1]};
        for (int c = 0; c < 3; c++) u[c] = uint8_t(std::min<uint32_t>(u[c] + (bgr[c] * rest + 127) / 255, 255));
    }
    SaveWindowPicture(panel, bb_w_, bb_h_);
}

void D3D12Backend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            CurrentFrame().garbage.push_back(it->second.res);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void D3D12Backend::ResetFrame() {
    Frame& f = CurrentFrame();
    if (f.fence && fence_->GetCompletedValue() < f.fence) {
        auto perf_wait = PerfStart();
        WaitFence(f.fence);
        if (diag::Perf()) g_perf.wait += PerfMs(perf_wait);
    }
    f.alloc->Reset();
    f.garbage.clear();
    f.used = 0;
    f.srv = 0;
    cl_->Reset(f.alloc.Get(), nullptr);
    Begin();
}

void D3D12Backend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void D3D12Backend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    if (cap_.file) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture(cap_);
    }
    if (auto save = TakeFrameSave()) SaveFrame(front, *save);
    UpdateHdrDisplay();
    ResizeSwap();
    // a hold lasts until a frame draws again, ten seconds at most
    constexpr uint64_t kHoldPresents = 600;
    bool start = hold_pending_;
    hold_pending_ = false;
    if (start) {
        hold_ = true;
        hold_from_ = presents_;
    } else if (hold_ && (drew_ || presents_ - hold_from_ > kHoldPresents)) {
        hold_ = false;
    }
    Target* t = nullptr;
    if (hold_ && !drew_ && shown_) {
        for (auto& [key, target] : targets_)
            if (!target.depth && target.data == shown_) t = &target;
    }
    if (!t) {
        t = EnsureTarget(front, false);
        if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
        if (t) Resolve(*t);
        shown_ = t ? t->data : 0;
    }
    // the scene kept for the HDR picture is this frame's when the title drew it; a frame shown again keeps what it had
    if (drew_) hdr_scene_live_ = hdr_scene_kept_ == presents_;
    hdr_scene_late_ = dof_stage_ == 2;
    drew_ = false;
    // the title asks for the picture's depth each frame. It works once a picture was cleared or drawn with its depth,
    // and from then on (a frame without a picture, a pause, does not take it back) unless something failed
    if (sun_on_ && sun_drawn_ && !sun_failed_ && !sun_works_) {
        sun_works_ = true;
        LOGR("d3d12: shadows from the picture's depth");
    }
    g_sun_depth_ok.store(sun_works_ && !sun_failed_, std::memory_order_relaxed);
    sun_on_ = sun_drawn_ = sun_view_on_ = sun_begun_ = false;
    dof_draws_ = 0;
    dof_stage_ = 0;
    if (ramp_dirty_) UploadGammaRamp();
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    DrawFrame(t, bi);
    Submit(false);
    present_fence_[presents_ % (kFrames + 1)].store(fence_value_);
    DeliverReports();
    bool vsync = app::Get().vsync;
    auto perf_swap = PerfStart();
    swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
    if (diag::Perf()) g_perf.swap += PerfMs(perf_swap);

    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    ReleaseOldTextures();
    ResetFrame();
    WarmTake();
    CountFps();
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void D3D12Backend::WaitGpuFrame(uint64_t n) {
    uint64_t fence = present_fence_[n % (kFrames + 1)].load();
    if (fence > fence_->GetCompletedValue()) fence_->SetEventOnCompletion(fence, nullptr);
}

void D3D12Backend::ApplySettings() {
    if (texturedumper::Update()) ReleasePackTextures();
    float want = app::RenderScale(guest_h_);
    // a new pack setting, new pictures from the title or a new output size: every texture lets go of its old copy and
    // looks again before it draws
    uint32_t dump_gen = texturedumper::Generation(), override_ver = texture_override::Version();
    if (dump_gen != dump_gen_ || override_ver != override_ver_ || want != override_scale_) {
        if (override_ver != override_ver_ || want != override_scale_) {
            for (auto& entry : override_textures_) CurrentFrame().garbage.push_back(entry.second.second.res);
            override_textures_.clear();
        }
        dump_gen_ = dump_gen;
        override_ver_ = override_ver;
        override_scale_ = want;
        latch_gen_++;
    }
    bool remake = ext_ && ext_->Settings();
    uint32_t msaa = app::Get().msaa;
    float boost = g_boost.load(std::memory_order_relaxed);
    if (boost != boost_set_) {
        boost_set_ = boost;
        remake = true;
    }
    if (std::fabs(want - scale_) > 1e-4f || remake || msaa != msaa_set_) {
        Flush();
        for (auto& [key, tg] : targets_) (tg.depth ? free_dsv_ : free_rtv_).push_back(tg.view);
        targets_.clear();
        DropSunDepth();
        scale_ = want;
        if (msaa != msaa_set_) {
            msaa_set_ = msaa;
            msaa_ = Samples(msaa_set_);
        }
        if (ext_) ext_->Reset(*this);
        bound_rt_ = bound_ds_ = nullptr;
    }
}

// the target resolved, then shrunk with o when it is not guest sized BGRA; res null on failure
D3D12Backend::CopySource D3D12Backend::PrepareCopySource(Target& t, const ShrinkOptions& o) {
    Resolve(t);
    D3D12_RESOURCE_STATES* st;
    CopySource out{Flat(t, st), nullptr};
    if (!out.res) return out;
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) {
        out.down = Shrink(out.res, *st, t.fmt, t.gw, t.gh, o);
        out.res = out.down.Get();
    } else {
        Transition(out.res, *st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    return out;
}

// long unused: the title freed it and other data is at this address now
bool D3D12Backend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void D3D12Backend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    if (diag::Perf()) {
        LOG_FIRST(16, "perf: read-back of %08X (%ux%u guest, %ux%u host)", data, it->second.gw, it->second.gh,
                  it->second.w, it->second.h);
    }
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
void D3D12Backend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool D3D12Backend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = fence_->GetCompletedValue();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) {
        if (diag::Perf()) {
            LOG_FIRST(16, "perf: late %08X nothing finished: done %llu now %llu, slots %llu/%llu %llu/%llu %llu/%llu",
                      data, (unsigned long long)done, (unsigned long long)now, (unsigned long long)l.fence[0],
                      (unsigned long long)l.frame[0], (unsigned long long)l.fence[1], (unsigned long long)l.frame[1],
                      (unsigned long long)l.fence[2], (unsigned long long)l.frame[2]);
        }
        return false;
    }
    if (l.fence[best] > l.delivered) {
        uint8_t* p = nullptr;
        // the last row is not padded to the pitch: a range to the end of the pitch fails to map
        D3D12_RANGE rr{0, size_t(l.row_pitch) * (l.gh - 1) + l.gw * 4};
        if (FAILED(l.rb[best]->Map(0, &rr, reinterpret_cast<void**>(&p)))) return false;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.row_pitch, l.gw * 4);
        D3D12_RANGE none{0, 0};
        l.rb[best]->Unmap(0, &none);
        l.delivered = l.fence[best];
    }
    return true;
}

// a slot set for another size: its buffers go with the frame
void D3D12Backend::ResetLate(Late& l, const Target& t) {
    auto& garbage = CurrentFrame().garbage;
    for (auto& r : l.rb) {
        if (r) garbage.push_back(r);
    }
    if (l.down) garbage.push_back(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// the target as a guest sized BGRA copy source, shrunk into l.down when it is not one already
ID3D12Resource* D3D12Backend::PrepareLateSource(Target& t, Late& l) {
    ShrinkOptions reuse{.into = l.down.Get(), .into_state = l.down_state};
    CopySource src = PrepareCopySource(t, reuse);
    if (src.down) {
        l.down = src.down;
        l.down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    }
    return src.res;
}

// src into the readback buffer of the slot, made on first use
void D3D12Backend::RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src) {
    D3D12_RESOURCE_DESC rd = src->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    if (!l.rb[slot]) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&l.rb[slot])))) {
            return;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dl{l.rb[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    l.row_pitch = fp.Footprint.RowPitch;
    l.fence[slot] = fence_value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void D3D12Backend::RecordLate(uint32_t data) {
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
    if (l.gw != t.gw || l.gh != t.gh) {
        if (diag::Perf()) LOG_FIRST(16, "perf: late %08X ring reset, %ux%u -> %ux%u", data, l.gw, l.gh, t.gw, t.gh);
        ResetLate(l, t);
    }
    // a copy for a later lock, unless the GPU is a whole ring behind
    uint32_t slot = l.next;
    if (l.fence[slot] > fence_->GetCompletedValue()) return;
    ID3D12Resource* src = PrepareLateSource(t, l);
    if (!src) return;
    RecordLateCopy(l, slot, src);
}

// filters src into a new w x h target, left as a copy source
ComPtr<ID3D12Resource> D3D12Backend::Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt,
                                            uint32_t w, uint32_t h, const ShrinkOptions& o) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = td.Format;
    ComPtr<ID3D12Resource> down = o.into;
    D3D12_RESOURCE_STATES down_state = o.into ? o.into_state : D3D12_RESOURCE_STATE_RENDER_TARGET;
    g_perf.shrinks++;
    if (free_rtv_.empty()) return nullptr;
    if (down) {
        Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    } else if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                    D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&down)))) {
        return nullptr;
    }
    // borrows the next free view without taking it, only for this recording
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), free_rtv_.back(), rtv_inc_);
    dev_->CreateRenderTargetView(down.Get(), nullptr, rh);
    Transition(src, st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    SetBlitTarget(rh, w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src, fmt, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    return down;
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
// res read into out, bpp bytes a pixel
bool D3D12Backend::ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out, uint32_t bpp) {
    D3D12_RESOURCE_DESC rd = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    ComPtr<ID3D12Resource> rb;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&rb)))) {
        return false;
    }
    D3D12_TEXTURE_COPY_LOCATION dl{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    Flush();
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, reinterpret_cast<void**>(&p));
    out.resize(size_t(w) * h * bpp);
    for (uint32_t y = 0; y < h; y++) {
        std::memcpy(&out[size_t(y) * w * bpp], p + size_t(y) * fp.Footprint.RowPitch, size_t(w) * bpp);
    }
    rb->Unmap(0, nullptr);
    return true;
}

void D3D12Backend::CapSave(const CapImage& img, const char* name) {
    ComPtr<ID3D12Resource> down = Shrink(img.res, *img.state, img.fmt, img.w, img.h, {.mul = img.mul});
    std::vector<uint8_t> px;
    if (down && ReadBack(down.Get(), img.w, img.h, px)) WriteBmp(cap_, name, px, img.w, img.h);
}

// gpu::SaveFrame: the frame about to be presented, filtered to the asked width, its rows cut out and made opaque
void D3D12Backend::SaveFrame(const Surface& front, const FrameSave& save) {
    Target* t = FindTarget(front, false);
    FrameSaveSize size = SaveSize(save);
    std::vector<uint8_t> px;
    D3D12_RESOURCE_STATES* st = nullptr;
    ID3D12Resource* flat = t ? Flat(*t, st) : nullptr;
    ComPtr<ID3D12Resource> down = flat ? Shrink(flat, *st, t->fmt, size.w, size.h, {.mul = t->range}) : nullptr;
    if (!down || !ReadBack(down.Get(), size.w, size.h, px)) {
        LOGW("d3d12: no picture of the frame for %s", save.path.filename().string().c_str());
        return;
    }
    WriteFrameSave(save, px, "d3d12");
}

void D3D12Backend::CapSave(Target& t, const char* name) {
    DXGI_FORMAT fmt = t.depth ? kDepthRead : t.fmt;
    float mul = t.depth ? 1 : t.range;
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* r = Flat(t, st);
    if (!r) return;
    CapSave({.res = r, .state = st, .fmt = fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

// the frame moves to another target: save the one it leaves
void D3D12Backend::CapStep(const Surface& rt) {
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

void D3D12Backend::Capture(Target& t, const char* tag, float mul) {
    if (!cap_.file) return;
    char name[32];
    snprintf(name, sizeof(name), "%04u_%s_%08X", cap_.i, tag, t.data);
    D3D12_RESOURCE_STATES* st;
    ID3D12Resource* r = Flat(t, st);
    if (!r) return;
    CapSave({.res = r, .state = st, .fmt = t.fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

void D3D12Backend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<D3D12Backend>(); }

}  // namespace gpu
