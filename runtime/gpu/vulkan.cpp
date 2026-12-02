// The title's Direct3D 8 calls drawn with Vulkan
#include "gpu/vulkan_api.h"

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
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend_common.h"
#include "gpu/effect_hlsl.h"
#include "gpu/smaa_shader.h"
#include "gpu/smaa_textures.h"
#include "gpu/spirv.h"
#include "gpu/texture_override.h"
#include "gpu/texturedumper.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kUploadSize = 64ull << 20;
// a draw with less than this left in the ring submits first
constexpr uint64_t kUploadReserve = 8ull << 20;
constexpr VkDeviceSize kBlockBytes = 64ull << 20;  // device memory taken at a time
constexpr size_t kSamplersMax = 2048;
constexpr uint32_t kPassConstantBytes = 256;
constexpr uint32_t kStages = 4;
constexpr uint64_t kStaleFrames = 8;  // frames a target may go unused and still be read back
constexpr uint32_t kQueries = 8192;  // occlusion queries in flight, several frames of counted draws
constexpr uint32_t kNoQuery = ~0u;
constexpr VkFormat kSwapFormat = VK_FORMAT_B8G8R8A8_UNORM;
// the HDR setting's frame before PQ: more than 8 bits, and a format every device can draw into
constexpr DXGI_FORMAT kOutFrameFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
constexpr VkFormat kDepthVk = VK_FORMAT_D32_SFLOAT_S8_UINT;  // kDepthFormat
constexpr VkFormat kSunDepthVk = VK_FORMAT_D16_UNORM;        // the shadow picture's depth (d3d::SunShadows)
constexpr uint32_t kSunSize = 4096;                          // the most texels across it
constexpr VkImageLayout kAttachment = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout kReadOnly = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
constexpr VkImageLayout kCopySource = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr VkImageLayout kCopyDest = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr VkMemoryPropertyFlags kHostWrite = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kHostRead = kHostWrite | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr VkBufferUsageFlags kRingUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
constexpr VkImageUsageFlags kTextureUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kColorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kDepthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkColorComponentFlags kAllChannels =
    VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

// Vulkan renderers started and not yet gone: VulkanSupported leaves the loaded functions to them
std::atomic<int> g_started{0};

VkFormat Vk(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_BC1_UNORM: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DXGI_FORMAT_BC2_UNORM: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DXGI_FORMAT_BC3_UNORM: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DXGI_FORMAT_BC7_UNORM: return VK_FORMAT_BC7_UNORM_BLOCK;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16_SINT: return VK_FORMAT_R16_SINT;
        case DXGI_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
        case DXGI_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
        default: return VK_FORMAT_UNDEFINED;
    }
}

VkBlendFactor Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case kBlendDestColor: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: case 0x8003: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// CmpFunc counts from 1 as Direct3D does, Vulkan from 0
VkCompareOp Cmp(uint32_t v) { return VkCompareOp(CmpFunc(v) - 1); }

// a D3DCMP test on reversed depth: less and greater trade places
VkCompareOp ReversedCmp(uint32_t v) {
    static const uint8_t mirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return VkCompareOp(mirror[CmpFunc(v) - 1]);
}

VkStencilOp StencilOp(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkSamplerAddressMode Address(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

VkPrimitiveTopology Topology(const Assembled& a) {
    if (a.topology == Topology::Points) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    if (a.topology == Topology::Lines) {
        return a.strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    }
    return a.strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

// a pipeline's topology class, PsoKey::topo; draws set the strip or list kind
VkPrimitiveTopology TopologyClass(uint32_t topo) {
    if (topo == uint32_t(Topology::Points)) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    return topo == uint32_t(Topology::Lines) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

bool Compressed(DXGI_FORMAT f) {
    return f == DXGI_FORMAT_BC1_UNORM || f == DXGI_FORMAT_BC2_UNORM || f == DXGI_FORMAT_BC3_UNORM ||
           f == DXGI_FORMAT_BC7_UNORM;
}

// bytes of a 4x4 block for the compressed formats, else of a texel
uint32_t FormatBytes(DXGI_FORMAT f) {
    if (f == DXGI_FORMAT_BC1_UNORM) return 8;
    return Compressed(f) ? 16 : 4;
}

VkRect2D Rect(const RECT& r) {
    uint32_t w = uint32_t(std::max<LONG>(r.right - r.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(r.bottom - r.top, 0));
    return {{r.left, r.top}, {w, h}};
}

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    auto named = [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; };
    return std::any_of(list.begin(), list.end(), named);
}

// a piece of a block of device memory, and where the CPU sees it when the block is mapped
struct Allocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint8_t* map = nullptr;
    int block = -1;
};

// device memory in kBlockBytes blocks handed out first fit, buffers and images in blocks of their own kind (their
// granularity); a resource over half a block takes a block of its own
class Memory {
public:
    void Init(VkPhysicalDevice pd, VkDevice dev) {
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
        dev_ = dev;
    }
    bool Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out);
    void Free(Allocation& a);
    void Release();

private:
    struct Block {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        uint32_t type = 0;
        bool linear = false;
        bool own = false;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset to size
    };
    int Type(uint32_t bits, VkMemoryPropertyFlags want) const;
    int NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own);
    static bool Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at);

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
};

int Memory::Type(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < props_.memoryTypeCount; i++) {
        if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
    }
    return -1;
}

// an empty slot is used again
int Memory::NewBlock(uint32_t type, VkDeviceSize size, bool linear, bool own) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    Block b;
    if (vkAllocateMemory(dev_, &ai, nullptr, &b.memory) != VK_SUCCESS) return -1;
    if (props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* p = nullptr;
        vkMapMemory(dev_, b.memory, 0, VK_WHOLE_SIZE, 0, &p);
        b.map = static_cast<uint8_t*>(p);
    }
    b.type = type;
    b.linear = linear;
    b.own = own;
    if (!own) b.free[0] = size;
    auto empty = std::find_if(blocks_.begin(), blocks_.end(), [](const Block& o) { return !o.memory; });
    if (empty != blocks_.end()) {
        *empty = std::move(b);
        return int(empty - blocks_.begin());
    }
    blocks_.push_back(std::move(b));
    return int(blocks_.size() - 1);
}

// first fit of r in b's free ranges, the rest of the range kept free
bool Memory::Carve(Block& b, const VkMemoryRequirements& r, VkDeviceSize& at) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        VkDeviceSize first = it->first;
        VkDeviceSize end = first + it->second;
        VkDeviceSize start = (first + r.alignment - 1) & ~(r.alignment - 1);
        if (start + r.size > end) continue;
        b.free.erase(it);
        if (start > first) b.free[first] = start - first;
        if (start + r.size < end) b.free[start + r.size] = end - start - r.size;
        at = start;
        return true;
    }
    return false;
}

bool Memory::Allocate(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, bool linear, Allocation& out) {
    int type = Type(r.memoryTypeBits, want);
    if (type < 0) return false;
    bool own = r.size > kBlockBytes / 2;
    VkDeviceSize at = 0;
    int index = -1;
    for (size_t i = 0; !own && i < blocks_.size(); i++) {
        Block& b = blocks_[i];
        bool fits = b.memory && !b.own && b.type == uint32_t(type) && b.linear == linear;
        if (fits && Carve(b, r, at)) {
            index = int(i);
            break;
        }
    }
    if (index < 0) {
        index = NewBlock(uint32_t(type), own ? r.size : kBlockBytes, linear, own);
        if (index < 0) return false;
        if (!own && !Carve(blocks_[size_t(index)], r, at)) return false;
    }
    Block& b = blocks_[size_t(index)];
    out = {b.memory, at, r.size, b.map ? b.map + at : nullptr, index};
    return true;
}

// the range goes back, joined to its free neighbours; a block of its own goes whole
void Memory::Free(Allocation& a) {
    if (a.block < 0) return;
    Block& b = blocks_[size_t(a.block)];
    if (b.own) {
        vkFreeMemory(dev_, b.memory, nullptr);
        b = Block{};
        a = {};
        return;
    }
    VkDeviceSize start = a.offset;
    VkDeviceSize size = a.size;
    auto next = b.free.lower_bound(start);
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start) {
            start = prev->first;
            size += prev->second;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && start + size == next->first) {
        size += next->second;
        b.free.erase(next);
    }
    b.free[start] = size;
    a = {};
}

void Memory::Release() {
    for (Block& b : blocks_) {
        if (b.memory) vkFreeMemory(dev_, b.memory, nullptr);
    }
    blocks_.clear();
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    Allocation mem;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // what shaders read: the colour, or a depth image's depth
    VkImageView attach = VK_NULL_HANDLE;  // a depth image's depth and stencil as an attachment
    Allocation mem;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t samples = 1;
    uint32_t writes = 0;  // times it was made a copy's destination or a pass's target (Target::ms_seen)
};

// what CreateImage makes: 3D with depth over 1, a cube with six faces
struct ImageDesc {
    VkFormat format;
    uint32_t w;
    uint32_t h;
    VkImageUsageFlags usage;
    uint32_t depth = 1;
    uint32_t levels = 1;
    bool cube = false;
    uint32_t samples = 1;
};

// what a frame lets go of once the GPU is past it
struct Garbage {
    std::vector<Image> images;
    std::vector<Buffer> buffers;
    std::vector<VkSampler> samplers;
};

// a piece of the frame's upload ring, or of a buffer of its own for what does not fit
struct Alloc {
    VkBuffer buffer;
    VkDeviceSize offset;
    uint8_t* cpu;
};

struct Target : TargetBase {
    Image img;
    Image fb;  // a copy read by draws that sample the target they render to
    // MSAA (app::Settings::msaa): the scene and its depth are drawn into ms, and img is resolved from it as each
    // rendering instance ends, so img stays what is read. A pass, a copy or an upload writes img alone: ms_seen is
    // img.writes when ms last matched it, and BeginTargets draws img into ms again when it has moved on
    Image ms;
    uint32_t ms_seen = 0;
    bool boosted = false;  // made larger than the render scale makes it (g_boost)
    bool sun = false;      // the depth kept beside the shadow picture (d3d::SunShadows)
};

// the title's shadow picture: a colour target of the size it names for g_boost, made larger or not
bool ShadowPicture(const Target& t) {
    return !t.depth && !t.sun && t.gw && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed);
}

struct Tex {
    Image img;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint32_t w = 0;  // as created, BC sizes rounded up to whole blocks
    uint32_t h = 0;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    Tex* swap = nullptr;        // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // latch_gen_ the key was taken at, 0 after new bytes
    uint8_t mark = 0;           // texture_override::Marks of its bytes, taken with the key
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures : StageInfo {
    VkImageView view[kStages];
    uint32_t levels[kStages];  // mip levels of the view
    VkImageView kept = VK_NULL_HANDLE;  // a stage reads the shadow picture in two (kTexSunTwo): its kept part, if any
};

// what a draw or a pass binds: the constants at b0 and b1, views at t0 to t3, samplers at s0 to s3
struct Bindings {
    VkDescriptorBufferInfo cb[2];
    VkImageView views[kStages];
    VkSampler samplers[kStages];
    VkImageView kept;  // the shadow picture's kept part at kSpirvSunKeptBinding, or none
};

// a sampler as a stage asks for it: filters, address modes, anisotropy, the comparison (+1, 0 for none), level range
// and the border colour, which is left zero unless an address mode reads it
struct SamplerDesc {
    uint32_t min;
    uint32_t mag;
    uint32_t mip;
    uint32_t u;
    uint32_t v;
    uint32_t w;
    uint32_t aniso;
    uint32_t compare;
    float bias;
    float min_lod;
    float max_lod;
    float border[4];
};

// a full screen pass's pipeline: its source and entry points, the target's format, its blend and the channels it
// writes; an undefined format writes depth alone
struct PassKey {
    const char* hlsl;
    const char* vs;
    const char* ps;
    VkFormat format;
    bool over = false;  // premultiplied colour over the target, which keeps its alpha
    VkColorComponentFlags mask = kAllChannels;
    bool shade = false;  // the target's colour * a + rgb, its alpha kept
    bool twice = false;  // the target's colour * rgb * 2, its alpha kept (a PassRecord's shade 2)
    uint32_t samples = 1;  // the target's
};

// what DrawPass draws: hlsl's two entry points over all of target, up to four images at t0 to t3, count floats of
// constants at b1. hlsl is the pass's name too: one pointer for one text. shade lays the result on as colour * a +
// rgb with the target's alpha kept, scissor keeps the draw inside it
struct PassDraw {
    const char* hlsl;
    const char* vs_entry;
    const char* ps_entry;
    Image* target;
    Image* src[4];
    const float* constants;
    size_t count;
    bool shade = false;
    bool twice = false;  // colour * rgb * 2, alpha kept
    const RECT* scissor = nullptr;
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    float mul = 1;
};

// what a pipeline is made of past its shaders, the parts draws and passes differ in; gs: points drawn as quads
// A full screen pass's pipeline as the list of them keeps it for the next session (VulkanBackend::WarmStart): its
// shaders by Compile's hash, and what of its PassKey the pipeline is made from.
struct PassRecord {
    uint64_t vs;
    uint64_t ps;
    uint32_t format;
    uint32_t over;
    uint32_t mask;
    uint32_t shade;
    uint32_t samples;
    uint32_t pad;
};
constexpr uint32_t kPipelineListMagic = 0x31565350;  // "PSV1": the draws' pipelines, a sealed PsoKey each
constexpr uint32_t kPassListMagic = 0x31564150;      // "PAV1": the passes' pipelines, a sealed PassRecord each

// A list's record with a sum of its bytes. Vulkan does not look over what it is given before it trusts it, so a record
// the disk has spoiled must not reach it: one whose sum does not hold is left out.
template <typename T>
struct Sealed {
    T r;
    uint64_t seal;
};
template <typename T>
uint64_t Seal(const T& r) {
    constexpr uint64_t kSealSeed = 0x5EA1ED5EA1ED5EA1ull;
    return Hash(&r, sizeof(r), kSealSeed);
}

// SPIR-V as a file of the cache may be trusted to hold it: whole words behind the magic number
bool SpirvWhole(ID3DBlob* code) {
    constexpr uint32_t kSpirvMagic = 0x07230203;
    uint32_t first = 0;
    if (!code || code->GetBufferSize() < 20 || code->GetBufferSize() % 4) return false;
    std::memcpy(&first, code->GetBufferPointer(), sizeof(first));
    return first == kSpirvMagic;
}

struct PipelineParts {
    VkShaderModule vs;
    VkShaderModule gs;
    VkShaderModule ps;
    const VkPipelineVertexInputStateCreateInfo* input;
    VkPrimitiveTopology topology;
    const VkPipelineRasterizationStateCreateInfo* raster;
    const VkPipelineDepthStencilStateCreateInfo* depth;
    const VkPipelineColorBlendAttachmentState* blend;  // null without a colour target
    VkFormat color;
    VkFormat depth_format;  // undefined without a depth target
    std::span<const VkDynamicState> dynamic;
    uint32_t samples = 1;  // the targets'
};

// the core feature structs, chained; never copied, as they point at each other
struct CoreFeatures {
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
};

// the acquire and present semaphores of a frame that is shown
struct Presenting {
    VkSemaphore acquired;
    VkSemaphore rendered;
};

constexpr VkDynamicState kPassDynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
// a draw sets its strip or list kind and, with vertex buffers, their strides
constexpr VkDynamicState kDrawDynamic[] = {
    VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS,    VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
constexpr uint32_t kDrawDynamicNoVertices = uint32_t(std::size(kDrawDynamic)) - 1;

// the stages and accesses an image's layout stands for, on either side of a barrier
struct Use {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

Use UseOf(VkImageLayout l, bool depth) {
    switch (l) {
        case kAttachment:
            if (depth) {
                return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
            }
            return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case kReadOnly: return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case kCopySource: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case kCopyDest: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        // undefined and present: a swap chain image's acquire semaphore is waited at colour output
        default: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE};
    }
}

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override;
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
    // the GPU is idle after it: every report asked for so far is written, as a title waiting on one expects
    void Flush() override {
        Submit(true);
        DeliverReports();
    }
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_}); }
    void WaitGpuFrame(uint64_t n) override;
    bool Lost() override { return lost_; }
    void HoldFrame() override { hold_.pending = true; }

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer upload = VK_NULL_HANDLE;  // texture uploads, run before cmd
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        Buffer ring;
        uint64_t used = 0;
        uint64_t value = 0;  // the timeline value its last submit signals
        VkSemaphore acquired = VK_NULL_HANDLE;
        Garbage garbage;
    };

    // Init, in order, each callee right after its caller
    bool CreateInstance();
    bool CreateSurface(HWND hwnd);
    bool PickDevice();
    bool CreateDevice();
    bool CreateLayouts();
    bool CreateFrames();
    void CreateQueries();
    void CreateDummies();
    void CreateSamplers();
    bool InitUi();
    static PFN_vkVoidFunction UiFunction(const char* name, void* self);

    // resources
    bool CreateImage(const ImageDesc& d, Image& out);
    void DestroyImage(Image& i);
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Buffer& out);
    void DestroyBuffer(Buffer& b);
    void Retire(Image& i);
    void Retire(Buffer& b);
    void DestroyGarbage(Garbage& g);
    Alloc Upload(uint64_t size, uint64_t align);

    // recording
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cmd() { return CurrentFrame().cmd; }
    void Begin();
    void Submit(bool wait, const Presenting* p = nullptr);
    void RecycleFrame(Frame& f);
    uint64_t Completed();
    void WaitValue(uint64_t v);
    void Transition(Image& img, VkImageLayout to);
    void UploadTransition(Image& img, VkImageLayout to);
    void BeginRendering(Image* color, Image* depth, Image* color_ms = nullptr, Image* depth_ms = nullptr);
    void BeginTargets(Target* rt, Target* ds);
    void Spread(Target& t);
    uint32_t Samples(uint32_t want);
    void EndRendering();
    void SetViewport(float x, float y, float w, float h);
    void SetScissor(const RECT& r);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(Image& dst);
    void PushBindings(const Bindings& b);

    // shaders and pipelines
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    VkShaderModule EnsureModule(uint64_t hash, ID3DBlob* code);
    VkPipeline CreateGraphicsPipeline(const PipelineParts& p);
    VkPipeline EnsurePassPipeline(const PassKey& k);
    void DrawFullScreen(VkPipeline p, const void* constants, size_t bytes, const VkImageView views[kStages]);
    void Blit(VkImageView src, const float uvrect[4], const BlitOptions& o = {});
    bool DrawPass(const PassDraw& d);
    bool CreateLookupImage(Image& img, VkFormat fmt, uint32_t w, uint32_t h, uint32_t bpp, const uint8_t* data);
    void ClearImage(Image& img);

    // targets
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool CreateTargetResource(Target& t);
    void ClearWhole(Image& img, bool depth);
    void ReleaseTargets();
    void UpdateTargetUsed(uint32_t data);
    bool TargetStale(uint32_t data) const;
    void UploadTarget(Target& t, const Surface& s);
    bool CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h, Image& out);
    VkImageView Feedback(Target& t);
    float TargetScale() const;  // host pixels per console pixel of the bound target

    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, DrawTextures& stages);
    VkImageView BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                 DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const uint8_t* p, const uint32_t* colours);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    Tex* OverrideTexture(std::shared_ptr<const texture_override::Picture> pic);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    VkPipeline EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    VkPipeline CreatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    VkPipeline MakePipeline(const PsoKey& k, VkShaderModule vm, VkShaderModule pm, VkShaderModule gm);
    VkPipeline MakePassPipeline(const PassRecord& r, VkShaderModule vm, VkShaderModule pm);
    void WarmStart();
    void AskPassShaders();
    void WarmRun();
    void WarmTake(bool end = false);
    bool CanWait(const State& s, const Assembled& a, bool into_sun) const;
    ID3DBlob* KnownShader(uint64_t hash, bool late, bool& waits);
    ID3DBlob* DrawShader(std::string src, const char* profile, bool late, uint64_t& hash, bool& waits);
    VkPipeline LatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    void ListPipeline(uint64_t h, const PsoKey& k);
    VkShaderModule EnsurePointShader(bool sprite);
    bool UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestExtent size, DrawConstants& c, Bindings& b);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawTextures& stages, Bindings& b);
    VkSampler EnsureSampler(const SamplerDesc& d);
    void SetViewportScissor(const State& s, uint32_t gw);
    void SetBlendFactorStencilRef(const State& s);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    bool DrawGeometry(const Assembled& a);
    bool MirrorReady(const State& s);
    void MirrorKeep(const State& s);
    void DrawMirror(const Assembled& a, const DrawShaders& sh, const PsoKey& k, Bindings b);
    bool SkyReady(const State& s);
    void DrawSky(const Assembled& a, const DrawShaders& sh, const PsoKey& k, Bindings b);

    // visibility tests
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();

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
    void DepthOfFieldStep(const State& s, uint32_t flags);
    void GunBlur(const State& s, float amount);
    void DepthOfField(const State& s, float amount);
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs);
    void ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<VkClearRect>& cr);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1, ky = 1;  // Copy's src_kx, src_ky
    };
    void CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l);
    void CopyByRegion(Target& src_t, Target& dst_t, const CopyList& l);

    // Present, in call order, each callee right after its caller
    void FinishCapture(const Surface& front);
    void SaveFrame(const Surface& front, const FrameSave& save);
    void FinishScreenshot();
    void DetectHdr();
    void ResizeSwap();
    bool CreateSwapChain(uint32_t w, uint32_t h, bool vsync, bool hdr);
    VkPresentModeKHR PresentMode(bool vsync);
    void DestroySwapImages();
    void UploadGammaRamp();
    bool Acquire(VkSemaphore acquired, uint32_t& index);
    void DrawFrame(Target* t, uint32_t index);
    bool EnsureOutTargets();
    Image* PrepareShownFrame(Target& t);
    Image* Smaa(Image& src, VkFormat fmt, uint32_t w, uint32_t h);
    bool EnsureSmaaImages(VkFormat fmt, uint32_t w, uint32_t h);
    bool DrawSmaaPasses(Image& src, const char* hlsl);
    void DrawHdr10Frame(Image* shown, Image& bb, bool shot);
    bool DrawHdrFrame(Target* t, Image* shown, Image& bb, bool shot);
    void TakeShot();
    void HdrKeep(const State& s);
    void DropHdrImages();
    void DrawShotFrame(Image* shown, Image& bb);
    void BlitFrame(Image& shown, bool alpha = false, DXGI_FORMAT rtv = kBgra);
    void RenderUi();
    void PresentImage(uint32_t index);
    void ResetFrame();
    void ReleaseOldTextures();
    void CountFps();
    void ApplySettings();

    // reading targets back
    bool Shrink(Image& src, Image& down, uint32_t w, uint32_t h, const ShrinkOptions& o);
    Image* PrepareCopySource(Target& t, Image& down);
    void CopyToBuffer(Image& src, const Buffer& b, uint32_t w, uint32_t h);
    bool ReadBack(Image& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    struct Late;
    void ResetLate(Late& l, const Target& t);
    void RecordLateCopy(Late& l, uint32_t slot, Image& src);

    // F3 capture: an image CapSave shrinks to w x h and writes, colour times mul
    void CapSave(Image& src, uint32_t w, uint32_t h, float mul, const char* name);
    void CapSave(Target& t, const char* name);
    void CapStep(const Surface& rt);

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    uint32_t family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    bool device_ready_ = false;  // every device function loaded
    bool started_ = false;       // Init succeeded
    VkQueue queue_ = VK_NULL_HANDLE;
    Memory memory_;
    // optional features the device has
    bool aniso_ = false;
    bool wireframe_ = false;
    bool robust_ = false;
    bool custom_border_ = false;
    bool precise_ = false;  // occlusion queries count samples, not just whether any passed
    uint32_t custom_borders_ = 0;
    uint32_t custom_borders_max_ = 0;
    bool depth_linear_ = false;  // depth compares filter
    VkDeviceSize ubo_align_ = 256;

    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;

    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    uint64_t value_ = 0;  // the last value a submit signals
    std::atomic<bool> lost_{false};
    std::atomic<uint64_t> present_value_[kFrames + 1] = {};  // by presents_, for WaitGpuFrame

    // the open render pass instance
    bool rendering_ = false;
    bool open_twin_ = false;  // the open instance draws into multisampled images that resolve into its targets
    Image* open_color_ = nullptr;
    Image* open_depth_ = nullptr;
    bool attachments_written_ = false;  // an instance ended since the last barrier over attachment writes

    bool colorspace_ext_ = false;  // the instance can ask swap chains for HDR10
    // Windows HDR on the window's display: the swap chain is HDR10, SDR encoded as Windows shows it, rather than left
    // to the driver, whose SDR shows darker than Direct3D's
    ComPtr<IDXGIFactory4> factory_;
    HMONITOR hdr_mon_ = nullptr;
    bool hdr_display_ = false;
    bool hdr_want_ = false;  // the swap chain was made for a display with Windows HDR on
    bool hdr_out_ = false;   // the swap chain is HDR10
    float paper_nits_ = kDefaultPaperNits;
    Image out_[2];  // the frame and the panel, each drawn alone before they go out together
    // the HDR setting (app::Settings::hdr) on an HDR10 swap chain: the scene's highlights go past SDR white
    // (DrawHdrFrame). The frame before PQ, what tells the 3D scene from what is drawn over it, and the 3D scene
    // before anything is drawn over it, kept at the depth of field's steps
    Image out_frame_;
    Image out_mix_;
    Image hdr_scene_;
    uint64_t hdr_scene_kept_ = UINT64_MAX;  // presents_ of the frame it is of
    bool hdr_scene_live_ = false;  // the frame being shown is that frame
    bool hdr_scene_late_ = false;  // the last frame had a gun's scene and its end: this frame's copy waits for that
    bool hdr_failed_ = false;  // its targets or its shaders could not be made: SDR white until the setting is switched
    bool hdr_front_ = false;   // the window was the one in front at the last present
    float hdr_display_peak_ = 0;  // nits, 0 when the display does not tell
    // SMAA (app::Settings::smaa): its edges, its blend weights and the blended frame, and its two lookups
    Image smaa_[kSmaaTargets];
    Image ao_[kAoTargets];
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
    Image* SunKept();
    // the clouds' shadow pattern, made once on a thread of its own (BakeCloudShade) and read by the pass from then on
    Image shade_lut_;
    std::future<std::vector<uint8_t>> shade_bake_;
    int shade_lut_state_ = 0;  // 1 being made, 2 there, 3 could not be made: the pass works the pattern out
    Image* ShadePattern();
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
    // copies of the scene's colour and depth as the last frame's world left them, made while mirroring draws are about
    Image mirror_c_, mirror_z_;
    uint32_t mirror_w_ = 0, mirror_h_ = 0;
    VkFormat mirror_fmt_ = VK_FORMAT_UNDEFINED;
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
    Image smaa_lut_[2];

    // gpu::g_screenshot: the window's picture copied to the CPU's side by the frame that drew it, saved once the GPU
    // is past that frame. On an HDR10 swap chain the frame and the panel apart, put together when saved
    struct Shot {
        Buffer picture, panel;
        uint32_t w = 0, h = 0;
        uint64_t value = 0;  // the submit the copies are in, 0 until it is known
        bool taken = false;  // this frame recorded the copies
    };
    Shot shot_;
    FrameHold hold_;
    // DepthOfFieldStep: draws with a depth buffer since the last clear of depth alone, and how far the frame has come
    // (0 the world, 1 the gun, 2 past the gun)
    uint32_t dof_draws_ = 0;
    int dof_stage_ = 0;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<Image> swap_images_;
    std::vector<VkSemaphore> rendered_;  // per swap chain image, waited by its present
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    bool vsync_ = true;
    bool swap_stale_ = false;  // out of date or suboptimal: made again at the next present
    bool minimized_ = false;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ready_ = false;

    // a stage without a texture reads zero from one of its kind
    Image dummy_[4];  // by TexKind, none as 2D
    VkSampler linear_ = VK_NULL_HANDLE;
    VkSampler point_ = VK_NULL_HANDLE;
    Image lut_;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;

    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> blobs_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, VkShaderModule> modules_;  // by source hash
    VkShaderModule point_gs_[2] = {};  // PointHlsl, SpriteHlsl
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
    std::unordered_map<uint64_t, VkPipeline> pass_pipelines_;  // null when a pass's shaders failed
    // Pipelines of earlier sessions. Compiled shaders are kept on disk (shader_cache), and a pipeline is made the
    // first time a draw or a pass needs it, a hitch in the middle of play. So what each one made is made of is kept
    // in a list beside the shaders (pso_list_ the draws', pass_list_ the passes'; the hashes of what they hold in
    // pso_listed_ and pass_listed_), and the next session makes the lists' pipelines again on threads of its own
    // from its start (WarmStart), while the title shows its first screens. warm_keys_ and warm_passes_ are fixed
    // while the threads run. What they make reaches pipelines_ and warm_pass_, and the shaders they read blobs_, at
    // Present (WarmTake); their modules reach modules_ once all have ended.
    struct WarmShader {
        ComPtr<ID3DBlob> code;
        VkShaderModule module = VK_NULL_HANDLE;
    };
    struct Warmed {
        uint64_t h;  // the key's hash as pipelines_ has it, or a pass's record's
        bool pass = false;
        bool late = false;      // asked by a draw of this session (LatePipeline): none when it can't be made
        bool only = false;      // with late: the shader vs alone, no pipeline was asked (AskPassShaders)
        uint32_t compiled = 0;  // and the shaders compiled for it
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint64_t vs, ps;
        ComPtr<ID3DBlob> vs_code, ps_code;
        VkShaderModule vm = VK_NULL_HANDLE, pm = VK_NULL_HANDLE;  // with late: the modules made for it, handed over
    };
    // The same threads then stay for what no session has made. A draw of the world that needs such a shader or
    // pipeline (CanWait) asks them for it (LatePipeline) and is left out of the frames until a Present has taken what
    // they made: the surface shows a few frames late, where the frame would have stopped for the compiler. What a
    // draw asks comes before the lists' pipelines.
    struct LateJob {
        PsoKey k;
        uint64_t h = 0;
        bool only = false;  // no pipeline: the shader vs alone (AskPassShaders)
        ComPtr<ID3DBlob> vs_code, ps_code;   // the shaders there are
        std::shared_ptr<LateShader> vs, ps;  // and those to compile
        VkShaderModule gs = VK_NULL_HANDLE;  // points: the renderer's, there for the session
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
    VkShaderModule warm_gs_[2] = {};  // the points' geometry shaders, plain and sprite, when a key draws points
    std::vector<std::thread> warm_threads_;
    std::mutex warm_lock_;
    std::vector<Warmed> warm_done_;                          // under warm_lock_
    std::unordered_map<uint64_t, WarmShader> warm_shaders_;  // under warm_lock_: the shaders read so far
    std::atomic<uint32_t> warm_next_{0};
    std::atomic<uint32_t> warm_running_{0};  // threads still at work
    std::atomic<bool> warm_stop_{false};
    std::chrono::steady_clock::time_point warm_from_;
    uint32_t warm_count_ = 0;  // pipelines in the lists as the session found them
    uint32_t warm_made_ = 0;
    bool warm_on_ = false;  // threads were started and their work is not all taken yet
    // the passes' pipelines made by the threads, by their record's hash, until the pass that needs one takes it
    std::unordered_map<uint64_t, VkPipeline> warm_pass_;
    FILE* pso_list_ = nullptr;
    FILE* pass_list_ = nullptr;
    std::unordered_set<uint64_t> pso_listed_;
    std::unordered_set<uint64_t> pass_listed_;
    bool lists_dirty_ = false;  // records written since the last flush
    // what had to be made in the middle of the frames all the same, for the log: compiled shaders and pipelines
    uint32_t new_shaders_ = 0;
    uint32_t new_pipelines_ = 0;
    uint64_t new_told_ = 0;  // presents_ when the log last had them
    std::unordered_map<uint64_t, VkSampler> samplers_;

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
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's target is made again
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    float scale_ = 1.0f;
    uint32_t msaa_ = 1;      // samples in use
    uint32_t msaa_set_ = 0;  // the setting they came from
    float boost_set_ = 1;    // g_boost as the targets were made with it

    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        Buffer rb[kFrames];
        uint64_t value[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        Image down;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t next = 0;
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
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    std::vector<uint64_t> query_value_ = std::vector<uint64_t>(kQueries);  // the submit that last ran each
    uint32_t query_next_ = 0;
    std::vector<Query> counted_;  // since the last ClearReport
    std::deque<Report> reports_;

    CaptureLog cap_;
    // a texture a captured draw read, by its textures_ key: saved as the frame ends
    struct CapTex {
        uint64_t key;
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;

    Assembled asm_;  // kept between draws for its buffers
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!LoadVulkan()) {
        LOGE("vulkan: vulkan-1.dll not found");
        return false;
    }
    if (!CreateInstance() || !CreateSurface(hwnd) || !PickDevice() || !CreateDevice()) return false;
    memory_.Init(physical_, device_);
    if (!CreateLayouts() || !CreateFrames()) return false;
    // a minimized window gets its swap chain once it is back
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 1));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 1));
    DetectHdr();
    if (!CreateSwapChain(w, h, app::Get().vsync, hdr_display_) && !minimized_) return false;
    Begin();
    CreateQueries();
    CreateDummies();
    CreateSamplers();
    if (!InitUi()) return false;
    scale_ = app::RenderScale(guest_h_);
    msaa_set_ = app::Get().msaa;
    msaa_ = Samples(msaa_set_);
    boost_set_ = g_boost.load(std::memory_order_relaxed);
    // (said again at each Present, once a picture was drawn with its depth)
    g_sun_depth_ok.store(false, std::memory_order_relaxed);
    texturedumper::Update();
    WarmStart();
    LOGR("vulkan: %ux%u guest, %ux%u window, render scale %.3f", width, height, bb_w_, bb_h_, scale_);
    started_ = true;
    g_started++;
    return true;
}

// another renderer may take the window next: the GPU finishes, the swap chain and the surface go
VulkanBackend::~VulkanBackend() {
    if (started_) g_started--;
    // (the threads that make the lists' pipelines, and what the draws ask, use the device; what they made goes with
    // the rest)
    {
        std::lock_guard lock(warm_lock_);
        warm_stop_.store(true);
    }
    late_wake_.notify_all();
    WarmTake(true);
    if (pso_list_) std::fclose(pso_list_);
    if (pass_list_) std::fclose(pass_list_);
    if (device_ && device_ready_) {
        vkDeviceWaitIdle(device_);
        for (auto& [h, p] : warm_pass_) vkDestroyPipeline(device_, p, nullptr);
        if (ui_ready_) {
            std::lock_guard lock(app::UiLock());
            ImGui_ImplVulkan_Shutdown();
        }
        DestroySwapImages();
        if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        for (auto& [key, t] : targets_) {
            DestroyImage(t.img);
            DestroyImage(t.fb);
            DestroyImage(t.ms);
        }
        for (auto& [key, tx] : textures_) DestroyImage(tx.img);
        for (auto& [key, tx] : pack_textures_) DestroyImage(tx.img);
        for (auto& entry : override_textures_) DestroyImage(entry.second.second.img);
        for (auto& [data, l] : late_) {
            for (Buffer& b : l.rb) DestroyBuffer(b);
            DestroyImage(l.down);
        }
        for (Frame& f : frames_) {
            DestroyGarbage(f.garbage);
            DestroyBuffer(f.ring);
            vkDestroyCommandPool(device_, f.pool, nullptr);
            vkDestroySemaphore(device_, f.acquired, nullptr);
        }
        vkDestroySemaphore(device_, timeline_, nullptr);
        vkDestroyQueryPool(device_, query_pool_, nullptr);
        for (auto& [h, p] : pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [h, p] : pass_pipelines_) vkDestroyPipeline(device_, p, nullptr);
        for (auto& [h, m] : modules_) vkDestroyShaderModule(device_, m, nullptr);
        for (auto& [h, s] : samplers_) vkDestroySampler(device_, s, nullptr);
        vkDestroySampler(device_, linear_, nullptr);
        vkDestroySampler(device_, point_, nullptr);
        for (Image& d : dummy_) DestroyImage(d);
        DestroyImage(lut_);
        for (Image& i : out_) DestroyImage(i);
        for (Image* i : {&out_frame_, &out_mix_, &hdr_scene_, &mirror_c_, &mirror_z_}) DestroyImage(*i);
        for (Image& i : smaa_) DestroyImage(i);
        for (Target* t : {&sun_w_, &sun_k_[0], &sun_k_[1]}) DestroyImage(t->img);
        for (Image& i : ao_) DestroyImage(i);
        for (Image& i : smaa_lut_) DestroyImage(i);
        DestroyImage(shade_lut_);
        DestroyBuffer(shot_.picture);
        DestroyBuffer(shot_.panel);
        vkDestroyDescriptorPool(device_, ui_pool_, nullptr);
        vkDestroyPipelineLayout(device_, layout_, nullptr);
        vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
        memory_.Release();
    }
    if (device_ && vkDestroyDevice) vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

bool VulkanBackend::CreateInstance() {
    uint32_t version = 0;
    vkEnumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_3) {
        LOGE("vulkan: version %u.%u, 1.3 is needed", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
        return false;
    }
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = app::kGame.log;
    ai.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> available(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, available.data());
    colorspace_ext_ = HasExtension(available, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (colorspace_ext_) extensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = uint32_t(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
        instance_ = VK_NULL_HANDLE;
        LOGE("vulkan: no instance");
        return false;
    }
    LoadInstanceFunctions(instance_);
    return true;
}

bool VulkanBackend::CreateSurface(HWND hwnd) {
    VkWin32SurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    si.hinstance = GetModuleHandleW(nullptr);
    si.hwnd = hwnd;
    if (vkCreateWin32SurfaceKHR(instance_, &si, nullptr, &surface_) != VK_SUCCESS) {
        surface_ = VK_NULL_HANDLE;
        LOGE("vulkan: no surface for the window");
        return false;
    }
    return true;
}

// a graphics queue family that presents to the surface, -1 without one
int PresentingFamily(VkPhysicalDevice pd, VkSurfaceKHR surface) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, families.data());
    for (uint32_t i = 0; i < n; i++) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &present);
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) return int(i);
    }
    return -1;
}

// what the renderer cannot draw without: Vulkan 1.3's dynamic rendering, synchronization 2 and timeline semaphores,
// BC textures, geometry shaders for points, push descriptors, a swap chain and a sampled, stencilled float depth
bool Usable(VkPhysicalDevice pd, const VkPhysicalDeviceProperties& p) {
    if (p.apiVersion < VK_API_VERSION_1_3) return false;
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
    bool swapchain = HasExtension(ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (!swapchain || !HasExtension(ext, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) return false;
    constexpr VkFormatFeatureFlags depth_need =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(pd, kDepthVk, &fp);
    if ((fp.optimalTilingFeatures & depth_need) != depth_need) return false;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(pd, &f);
    return f.features.textureCompressionBC && f.features.geometryShader && f12.timelineSemaphore &&
           f13.dynamicRendering && f13.synchronization2;
}

// the dedicated GPU first on hybrid laptops, as Direct3D asks for the high performance one
int DeviceRank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
        default: return 0;
    }
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance_, &n, devices.data());
    int best_rank = -1;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        int family = PresentingFamily(pd, surface_);
        bool usable = family >= 0 && Usable(pd, p);
        LOGR("Vulkan device: %s, Vulkan %u.%u%s", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), usable ? "" : ", lacks what the renderer needs");
        if (!usable || DeviceRank(p.deviceType) <= best_rank) continue;
        best_rank = DeviceRank(p.deviceType);
        physical_ = pd;
        props_ = p;
        family_ = uint32_t(family);
    }
    if (!physical_) {
        LOGE("vulkan: no device with Vulkan 1.3, push descriptors, geometry shaders and BC textures");
        return false;
    }
    LOGR("Vulkan adapter: %s, driver %08X", props_.deviceName, props_.driverVersion);
    ubo_align_ = std::max<VkDeviceSize>(props_.limits.minUniformBufferOffsetAlignment, 16);
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(physical_, kDepthVk, &fp);
    depth_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return true;
}

bool VulkanBackend::CreateDevice() {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &n, ext.data());
    // Direct3D's border colours are any colour: the extension where the device has it
    bool has_border = HasExtension(ext, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 has{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (has_border) has.pNext = &border;
    vkGetPhysicalDeviceFeatures2(physical_, &has);
    custom_border_ = has_border && border.customBorderColors && border.customBorderColorWithoutFormat;
    if (custom_border_) {
        VkPhysicalDeviceCustomBorderColorPropertiesEXT bp{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &bp};
        vkGetPhysicalDeviceProperties2(physical_, &p2);
        custom_borders_max_ = bp.maxCustomBorderColorSamplers;
    }
    aniso_ = has.features.samplerAnisotropy;
    wireframe_ = has.features.fillModeNonSolid;
    robust_ = has.features.robustBufferAccess;
    precise_ = has.features.occlusionQueryPrecise;

    std::vector<const char*> names = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (custom_border_) names.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    VkPhysicalDeviceCustomBorderColorFeaturesEXT want_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    want_border.customBorderColors = want_border.customBorderColorWithoutFormat = VK_TRUE;
    CoreFeatures want;
    want.f13.dynamicRendering = want.f13.synchronization2 = VK_TRUE;
    want.f12.timelineSemaphore = VK_TRUE;
    if (custom_border_) want.f13.pNext = &want_border;
    VkPhysicalDeviceFeatures& f = want.f.features;
    f.textureCompressionBC = VK_TRUE;
    f.geometryShader = VK_TRUE;
    f.samplerAnisotropy = aniso_;
    f.fillModeNonSolid = wireframe_;
    // vertices past a buffer's end read zero, as Direct3D's do
    f.robustBufferAccess = robust_;
    f.occlusionQueryPrecise = precise_;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &want.f};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = uint32_t(names.size());
    di.ppEnabledExtensionNames = names.data();
    if (vkCreateDevice(physical_, &di, nullptr, &device_) != VK_SUCCESS) {
        device_ = VK_NULL_HANDLE;
        LOGE("vulkan: no device");
        return false;
    }
    if (const char* missing = LoadDeviceFunctions(device_)) {
        LOGE("vulkan: the driver lacks %s", missing);
        return false;
    }
    device_ready_ = true;
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    LOGR("Vulkan features: anisotropy %d, wireframe %d, robust buffers %d, border colours %d, depth filter %d, "
         "precise queries %d", aniso_, wireframe_, robust_, custom_border_, depth_linear_, precise_);
    return true;
}

// one push descriptor set: the constants at b0 and b1, then the views and the samplers at their shifted bindings
bool VulkanBackend::CreateLayouts() {
    VkDescriptorSetLayoutBinding b[2 + 2 * kStages + 1] = {};
    constexpr VkShaderStageFlags all = VK_SHADER_STAGE_ALL_GRAPHICS;
    for (uint32_t i = 0; i < 2; i++) b[i] = {i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, all, nullptr};
    for (uint32_t i = 0; i < kStages; i++) {
        b[2 + i] = {kSpirvTextureBinding + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, all, nullptr};
        b[2 + kStages + i] = {kSpirvSamplerBinding + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, all, nullptr};
    }
    b[2 + 2 * kStages] = {kSpirvSunKeptBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    si.bindingCount = uint32_t(std::size(b));
    si.pBindings = b;
    if (vkCreateDescriptorSetLayout(device_, &si, nullptr, &set_layout_) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &set_layout_;
    return vkCreatePipelineLayout(device_, &li, nullptr, &layout_) == VK_SUCCESS;
}

bool VulkanBackend::CreateFrames() {
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = family_;
        if (vkCreateCommandPool(device_, &pi, nullptr, &f.pool) != VK_SUCCESS) return false;
        VkCommandBuffer cbs[2];
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        if (vkAllocateCommandBuffers(device_, &ai, cbs) != VK_SUCCESS) return false;
        f.upload = cbs[0];
        f.cmd = cbs[1];
        if (!CreateBuffer(kUploadSize, kRingUsage, kHostWrite, f.ring)) return false;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &si, nullptr, &f.acquired) != VK_SUCCESS) return false;
    }
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    return vkCreateSemaphore(device_, &si, nullptr, &timeline_) == VK_SUCCESS;
}

// without one visibility tests stay pending, as they do on a renderer that has none
void VulkanBackend::CreateQueries() {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_OCCLUSION;
    qi.queryCount = kQueries;
    if (vkCreateQueryPool(device_, &qi, nullptr, &query_pool_) == VK_SUCCESS) return;
    query_pool_ = VK_NULL_HANDLE;
    LOGE("vulkan: no occlusion queries, visibility tests stay pending");
}

// zero filled stand ins for missing stages, and the gamma lookup, cleared until the first ramp
void VulkanBackend::CreateDummies() {
    ImageDesc d2{VK_FORMAT_B8G8R8A8_UNORM, 1, 1, kTextureUsage};
    ImageDesc d3 = d2;
    d3.depth = 2;
    ImageDesc cube = d2;
    cube.cube = true;
    ImageDesc lut{VK_FORMAT_B8G8R8A8_UNORM, 256, 1, kTextureUsage};
    CreateImage(d2, dummy_[kTexNone]);
    CreateImage(d2, dummy_[kTex2D]);
    CreateImage(d3, dummy_[kTex3D]);
    CreateImage(cube, dummy_[kTexCube]);
    CreateImage(lut, lut_);
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    for (Image* img : {&dummy_[0], &dummy_[1], &dummy_[2], &dummy_[3], &lut_}) {
        if (!img->image) continue;
        UploadTransition(*img, kCopyDest);
        vkCmdClearColorImage(CurrentFrame().upload, img->image, kCopyDest, &zero, 1, &all);
        UploadTransition(*img, kReadOnly);
    }
}

// the full screen passes' clamp samplers: linear at slot 0, point after
void VulkanBackend::CreateSamplers() {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(device_, &si, nullptr, &linear_);
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    vkCreateSampler(device_, &si, nullptr, &point_);
}

// Vulkan 1.3 names the KHR dynamic rendering functions ImGui asks for without their suffix
PFN_vkVoidFunction VulkanBackend::UiFunction(const char* name, void* self) {
    auto* b = static_cast<VulkanBackend*>(self);
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(b->device_, name);
    if (!f) f = vkGetInstanceProcAddr(b->instance_, name);
    std::string_view n(name);
    if (!f && n.ends_with("KHR")) f = vkGetDeviceProcAddr(b->device_, std::string(n.substr(0, n.size() - 3)).c_str());
    return f;
}

bool VulkanBackend::InitUi() {
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 8;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device_, &pi, nullptr, &ui_pool_) != VK_SUCCESS) return false;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.Instance = instance_;
    ii.PhysicalDevice = physical_;
    ii.Device = device_;
    ii.QueueFamily = family_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.MinImageCount = 2;
    ii.ImageCount = kFrames;
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &kSwapFormat;
    std::lock_guard lock(app::UiLock());
    if (!ImGui_ImplVulkan_LoadFunctions(UiFunction, this) || !ImGui_ImplVulkan_Init(&ii)) {
        LOGE("vulkan: the overlay could not be set up");
        return false;
    }
    ui_ready_ = true;
    return true;
}

bool VulkanBackend::CreateImage(const ImageDesc& d, Image& out) {
    out = {};
    bool depth = d.format == kDepthVk || d.format == kSunDepthVk;
    bool stencil = d.format == kDepthVk;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = d.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ci.imageType = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = d.format;
    ci.extent = {d.w, d.h, d.depth};
    ci.mipLevels = d.levels;
    ci.arrayLayers = d.cube ? 6 : 1;
    ci.samples = VkSampleCountFlagBits(d.samples);
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = d.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ci, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, out.image, &req);
    bool bound = memory_.Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, out.mem) &&
                 vkBindImageMemory(device_, out.image, out.mem.memory, out.mem.offset) == VK_SUCCESS;
    out.format = d.format;
    out.aspect = stencil ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                 : depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    out.w = d.w;
    out.h = d.h;
    out.samples = d.samples;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (d.cube) vi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    vi.format = d.format;
    VkImageAspectFlags read = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange = {read, 0, d.levels, 0, ci.arrayLayers};
    bool viewed = bound && vkCreateImageView(device_, &vi, nullptr, &out.view) == VK_SUCCESS;
    if (viewed && depth) {
        vi.subresourceRange.aspectMask = out.aspect;
        viewed = vkCreateImageView(device_, &vi, nullptr, &out.attach) == VK_SUCCESS;
    }
    if (!viewed) {
        DestroyImage(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyImage(Image& i) {
    if (i.view) vkDestroyImageView(device_, i.view, nullptr);
    if (i.attach) vkDestroyImageView(device_, i.attach, nullptr);
    if (i.image) vkDestroyImage(device_, i.image, nullptr);
    memory_.Free(i.mem);
    i = {};
}

// host memory that reads back prefers the CPU's cache
bool VulkanBackend::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
                                 Buffer& out) {
    out = {};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 4);
    bi.usage = usage;
    if (vkCreateBuffer(device_, &bi, nullptr, &out.buffer) != VK_SUCCESS) {
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    bool allocated = memory_.Allocate(req, want, true, out.mem) ||
                     ((want & cached) && memory_.Allocate(req, want & ~cached, true, out.mem));
    if (!allocated || vkBindBufferMemory(device_, out.buffer, out.mem.memory, out.mem.offset) != VK_SUCCESS) {
        DestroyBuffer(out);
        return false;
    }
    return true;
}

void VulkanBackend::DestroyBuffer(Buffer& b) {
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    memory_.Free(b.mem);
    b = {};
}

// freed once the GPU is past the frame that may still use it; an instance drawing to it ends first, as the Image
// that held it may hold another next
void VulkanBackend::Retire(Image& i) {
    if (open_color_ == &i || open_depth_ == &i) EndRendering();
    if (i.image) CurrentFrame().garbage.images.push_back(i);
    i = {};
}

void VulkanBackend::Retire(Buffer& b) {
    if (b.buffer) CurrentFrame().garbage.buffers.push_back(b);
    b = {};
}

void VulkanBackend::DestroyGarbage(Garbage& g) {
    for (Image& i : g.images) DestroyImage(i);
    for (Buffer& b : g.buffers) DestroyBuffer(b);
    for (VkSampler s : g.samplers) vkDestroySampler(device_, s, nullptr);
    g = {};
}

Alloc VulkanBackend::Upload(uint64_t size, uint64_t align) {
    g_perf.upload += size;
    Frame& f = CurrentFrame();
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) {
        f.used = o + size;
        return {f.ring.buffer, o, f.ring.mem.map + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    g_perf.overflow++;
    Buffer b;
    if (!CreateBuffer(size, kRingUsage, kHostWrite, b)) {
        LOGE("vulkan: no %llu byte upload buffer", (unsigned long long)size);
        return {VK_NULL_HANDLE, 0, nullptr};
    }
    f.garbage.buffers.push_back(b);
    return {b.buffer, 0, b.mem.map};
}

void VulkanBackend::Begin() {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(CurrentFrame().upload, &bi);
    vkBeginCommandBuffer(CurrentFrame().cmd, &bi);
}

// the uploads, then the frame's commands; p: the frame goes to the swap chain image it acquired
void VulkanBackend::Submit(bool wait, const Presenting* p) {
    EndRendering();
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.upload);
    vkEndCommandBuffer(f.cmd);
    VkCommandBufferSubmitInfo cbs[2] = {{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.upload, 0},
                                        {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, f.cmd, 0}};
    VkSemaphoreSubmitInfo signals[2] = {};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, ++value_,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo acquired{};
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 2;
    si.pCommandBufferInfos = cbs;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = signals;
    if (p) {
        acquired = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->acquired, 0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
        signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p->rendered, 0,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &acquired;
        si.signalSemaphoreInfoCount = 2;
    }
    VkResult r = vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS && !lost_.exchange(true)) LOGE("vulkan: submit failed (%d), the GPU is lost", int(r));
    f.value = value_;
    if (!wait) return;
    WaitValue(value_);
    RecycleFrame(f);
}

void VulkanBackend::RecycleFrame(Frame& f) {
    vkResetCommandPool(device_, f.pool, 0);
    DestroyGarbage(f.garbage);
    f.used = 0;
    Begin();
}

uint64_t VulkanBackend::Completed() {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(device_, timeline_, &v);
    return v;
}

// after a lost GPU nothing it was given finishes
void VulkanBackend::WaitValue(uint64_t v) {
    if (lost_ || v <= Completed()) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    if (vkWaitSemaphores(device_, &wi, UINT64_MAX) == VK_ERROR_DEVICE_LOST) lost_ = true;
}

// barriers stop the open render pass instance
void VulkanBackend::Transition(Image& img, VkImageLayout to) {
    if (to == kCopyDest) img.writes++;
    if (img.layout == to || !img.image) return;
    EndRendering();
    bool depth = img.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
    Use src = UseOf(img.layout, depth);
    Use dst = UseOf(to, depth);
    // presenting waits on the submit's semaphore, nothing in the queue after it
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) dst = {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(Cmd(), &di);
    img.layout = to;
}

// on the upload commands, which run before the frame's: only images the frame reads, which end up readable
void VulkanBackend::UploadTransition(Image& img, VkImageLayout to) {
    Use src = UseOf(img.layout, false);
    Use dst = UseOf(to, false);
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src.stage;
    b.srcAccessMask = src.access;
    b.dstStageMask = dst.stage;
    b.dstAccessMask = dst.access;
    b.oldLayout = img.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(CurrentFrame().upload, &di);
    img.layout = to;
}

// the instance stays open while the draws keep these targets; a new one waits for the attachment writes before it
// color_ms, depth_ms: the multisampled images drawn into in their place, resolved into them as the instance ends
void VulkanBackend::BeginRendering(Image* color, Image* depth, Image* color_ms, Image* depth_ms) {
    bool twin = color_ms || depth_ms;
    if (rendering_ && open_color_ == color && open_depth_ == depth && open_twin_ == twin) return;
    EndRendering();
    if (color) Transition(*color, kAttachment);
    if (depth) Transition(*depth, kAttachment);
    if (color_ms) Transition(*color_ms, kAttachment);
    if (depth_ms) Transition(*depth_ms, kAttachment);
    if (!twin) {
        if (color) color->writes++;
        if (depth) depth->writes++;
    }
    if (attachments_written_) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(Cmd(), &di);
        attachments_written_ = false;
    }
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    for (VkRenderingAttachmentInfo* a : {&ca, &da}) {
        a->imageLayout = kAttachment;
        a->loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    const Image* sized = color ? color : depth;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {sized->w, sized->h}};
    ri.layerCount = 1;
    if (color) {
        ca.imageView = color->view;
        if (color_ms) {
            ca.imageView = color_ms->view;
            ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            ca.resolveImageView = color->view;
            ca.resolveImageLayout = kAttachment;
        }
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
    }
    if (depth) {
        da.imageView = depth->attach;
        if (depth_ms) {
            // the first sample: the one mode every device has, for depth and for stencil
            da.imageView = depth_ms->attach;
            da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            da.resolveImageView = depth->attach;
            da.resolveImageLayout = kAttachment;
        }
        ri.pDepthAttachment = &da;
        if (depth->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &da;
    }
    vkCmdBeginRendering(Cmd(), &ri);
    open_twin_ = twin;
    rendering_ = true;
    open_color_ = color;
    open_depth_ = depth;
}

void VulkanBackend::EndRendering() {
    if (!rendering_) return;
    vkCmdEndRendering(Cmd());
    open_twin_ = false;
    rendering_ = false;
    open_color_ = open_depth_ = nullptr;
    attachments_written_ = true;
}

// y flipped: Vulkan's clip space points down, Direct3D's up
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cmd(), 0, 1, &vp);
}

void VulkanBackend::SetScissor(const RECT& r) {
    VkRect2D s = Rect(r);
    vkCmdSetScissor(Cmd(), 0, 1, &s);
}

void VulkanBackend::SetFullViewport(uint32_t w, uint32_t h) {
    SetViewport(0, 0, float(w), float(h));
    SetScissor({0, 0, LONG(w), LONG(h)});
}

// dst alone as the open target for a Blit, over all of it
void VulkanBackend::SetBlitTarget(Image& dst) {
    BeginRendering(&dst, nullptr);
    SetFullViewport(dst.w, dst.h);
}

// views left null read zero, samplers left null filter by point
void VulkanBackend::PushBindings(const Bindings& b) {
    VkDescriptorImageInfo views[kStages];
    VkDescriptorImageInfo samplers[kStages];
    for (uint32_t i = 0; i < kStages; i++) {
        views[i] = {VK_NULL_HANDLE, b.views[i] ? b.views[i] : dummy_[kTex2D].view, kReadOnly};
        samplers[i] = {b.samplers[i] ? b.samplers[i] : point_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }
    // (none: the stand in, which reads zero, nothing nearer than the picture's far end)
    VkDescriptorImageInfo kept{VK_NULL_HANDLE, b.kept ? b.kept : dummy_[kTex2D].view, kReadOnly};
    VkWriteDescriptorSet w[5] = {};
    for (VkWriteDescriptorSet& x : w) x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    for (uint32_t i = 0; i < 2; i++) {
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[i].pBufferInfo = &b.cb[i];
    }
    // one write each fills the four consecutive bindings
    w[2].dstBinding = kSpirvTextureBinding;
    w[2].descriptorCount = kStages;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[2].pImageInfo = views;
    w[3].dstBinding = kSpirvSamplerBinding;
    w[3].descriptorCount = kStages;
    w[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[3].pImageInfo = samplers;
    w[4].dstBinding = kSpirvSunKeptBinding;
    w[4].descriptorCount = 1;
    w[4].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[4].pImageInfo = &kept;
    vkCmdPushDescriptorSetKHR(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 5, w);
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
    // the compile is what makes a new effect's first frame hitch
    if (shader_cache::Load(s.hash, "spv", &s.code) && SpirvWhole(s.code.Get())) return s.code;
    std::string errors;
    s.code = CompileSpirv(s.src, s.entry, s.profile, errors);
    if (!s.code) {
        LOGE("vulkan: %s compile failed: %s", s.profile, errors.c_str());
        LOGE("%s", s.src.c_str());
        return nullptr;
    }
    compiled = true;
    shader_cache::Save(s.hash, "spv", s.code.Get());
    return s.code;
}

ID3DBlob* VulkanBackend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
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
ID3DBlob* VulkanBackend::KnownShader(uint64_t hash, bool late, bool& waits) {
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
ID3DBlob* VulkanBackend::DrawShader(std::string src, const char* profile, bool late, uint64_t& hash, bool& waits) {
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

VkShaderModule VulkanBackend::EnsureModule(uint64_t hash, ID3DBlob* code) {
    VkShaderModule& m = modules_[hash];
    if (m) return m;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code->GetBufferSize();
    ci.pCode = static_cast<const uint32_t*>(code->GetBufferPointer());
    if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
    return m;
}

// null when the driver refuses it
VkPipeline VulkanBackend::CreateGraphicsPipeline(const PipelineParts& p) {
    VkPipelineShaderStageCreateInfo stages[3] = {};
    uint32_t n = 0;
    auto stage = [&](VkShaderStageFlagBits bit, VkShaderModule m) {
        stages[n++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, bit, m, "main"};
    };
    stage(VK_SHADER_STAGE_VERTEX_BIT, p.vs);
    if (p.gs) stage(VK_SHADER_STAGE_GEOMETRY_BIT, p.gs);
    if (p.ps) stage(VK_SHADER_STAGE_FRAGMENT_BIT, p.ps);  // none: depth alone
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VkSampleCountFlagBits(std::max(p.samples, 1u));
    uint32_t colors = p.blend ? 1 : 0;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = colors;
    cb.pAttachments = p.blend;
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = uint32_t(p.dynamic.size());
    dy.pDynamicStates = p.dynamic.data();
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = colors;
    ri.pColorAttachmentFormats = &p.color;
    ri.depthAttachmentFormat = p.depth_format;
    ri.stencilAttachmentFormat = p.depth_format == kDepthVk ? p.depth_format : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    gi.stageCount = n;
    gi.pStages = stages;
    gi.pVertexInputState = p.input;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = p.raster;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = p.depth;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dy;
    gi.layout = layout_;
    VkPipeline out = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gi, nullptr, &out) != VK_SUCCESS) out = VK_NULL_HANDLE;
    return out;
}

uint64_t PassHash(const PassKey& k) {
    uint64_t h = Hash(&k.hlsl, sizeof(k.hlsl));
    h = Hash(k.vs, std::strlen(k.vs), h);
    h = Hash(k.ps, std::strlen(k.ps), h);
    const uint32_t tail[5] = {uint32_t(k.format), uint32_t(k.over), uint32_t(k.mask), k.twice ? 2u : uint32_t(k.shade),
                              k.samples};
    return Hash(tail, sizeof(tail), h);
}

// a full screen pass's pipeline, made once; null when its shaders can't be made
VkPipeline VulkanBackend::EnsurePassPipeline(const PassKey& k) {
    uint64_t h = PassHash(k);
    auto it = pass_pipelines_.find(h);
    if (it != pass_pipelines_.end()) return it->second;
    VkPipeline& p = pass_pipelines_[h];
    uint64_t vh;
    uint64_t ph;
    ID3DBlob* vs = Compile(k.hlsl, k.vs, "vs_6_0", vh);
    ID3DBlob* ps = Compile(k.hlsl, k.ps, "ps_6_0", ph);
    if (!vs || !ps) return VK_NULL_HANDLE;
    // the one the session's start made of the same shaders and settings
    const PassRecord r{vh, ph, uint32_t(k.format), k.over, uint32_t(k.mask), k.twice ? 2u : uint32_t(k.shade), k.samples, 0};
    uint64_t rh = Hash(&r, sizeof(r));
    auto warm = warm_pass_.find(rh);
    if (warm != warm_pass_.end()) {
        p = warm->second;
        warm_pass_.erase(warm);
        return p;
    }
    VkShaderModule vm = EnsureModule(vh, vs);
    VkShaderModule pm = EnsureModule(ph, ps);
    if (!vm || !pm) return VK_NULL_HANDLE;
    new_pipelines_++;
    p = MakePassPipeline(r, vm, pm);
    if (!p) {
        LOGE("vulkan: the %s pass's pipeline failed", k.ps);
        return p;
    }
    // kept for the next session's start
    if (pass_list_ && pass_listed_.size() < shader_cache::kListMax && pass_listed_.insert(rh).second) {
        const Sealed<PassRecord> sealed{r, Seal(r)};
        std::fwrite(&sealed, sizeof(sealed), 1, pass_list_);
        lists_dirty_ = true;
    }
    return p;
}

// (run by the session's start too, on its threads: nothing here but the device is the renderer's)
VkPipeline VulkanBackend::MakePassPipeline(const PassRecord& r, VkShaderModule vm, VkShaderModule pm) {
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = r.mask;
    if (r.over) {
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    if (r.shade) {
        // 1: colour * a + rgb; 2: colour * rgb * 2
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = r.shade == 2 ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = r.shade == 2 ? VK_BLEND_FACTOR_SRC_COLOR : VK_BLEND_FACTOR_SRC_ALPHA;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    bool depth_only = VkFormat(r.format) == VK_FORMAT_UNDEFINED;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = ds.depthWriteEnable = depth_only;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    PipelineParts parts{.vs = vm, .gs = VK_NULL_HANDLE, .ps = pm, .input = &input,
                        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, .raster = &rs, .depth = &ds,
                        .blend = depth_only ? nullptr : &blend, .color = VkFormat(r.format),
                        .depth_format = depth_only ? kDepthVk : VK_FORMAT_UNDEFINED, .dynamic = kPassDynamic,
                        .samples = r.samples};
    return CreateGraphicsPipeline(parts);
}

// the full screen triangle into the open target: constants at b0 and b1, views at t0 to t3, the clamp samplers
void VulkanBackend::DrawFullScreen(VkPipeline p, const void* constants, size_t bytes,
                                   const VkImageView views[kStages]) {
    Alloc cb = Upload(kPassConstantBytes, ubo_align_);
    if (!cb.cpu) return;
    std::memcpy(cb.cpu, constants, bytes);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    Bindings b{};
    b.cb[0] = b.cb[1] = {cb.buffer, cb.offset, kPassConstantBytes};
    for (uint32_t i = 0; i < kStages; i++) b.views[i] = views[i];
    b.samplers[0] = linear_;
    PushBindings(b);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
}

// into the open target, which SetBlitTarget or the caller set with its viewport; src readable
void VulkanBackend::Blit(VkImageView src, const float uvrect[4], const BlitOptions& o) {
    PassKey key{kBlitHlsl, "vs", "psmain", Vk(o.rtv), o.over};
    key.samples = o.samples;
    VkPipeline p = EnsurePassPipeline(key);
    if (!p) return;
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    const VkImageView views[kStages] = {src, lut_.view};
    DrawFullScreen(p, c, sizeof(c), views);
}

// false when the pass's pipeline can't be made: nothing is drawn. The images read are made readable first
bool VulkanBackend::DrawPass(const PassDraw& d) {
    PassKey key{d.hlsl, d.vs_entry, d.ps_entry, d.target->format};
    key.shade = d.shade;
    key.twice = d.twice;
    VkPipeline p = EnsurePassPipeline(key);
    if (!p) return false;
    VkImageView views[kStages] = {};
    for (int i = 0; i < 4; i++) {
        if (!d.src[i]) continue;
        Transition(*d.src[i], kReadOnly);
        views[i] = d.src[i]->view;
    }
    SetBlitTarget(*d.target);
    if (d.scissor) SetScissor(*d.scissor);
    DrawFullScreen(p, d.constants, d.count * sizeof(float), views);
    return true;
}

// an image the passes look values up in, filled from data: rows of w texels, bpp bytes each
bool VulkanBackend::CreateLookupImage(Image& img, VkFormat fmt, uint32_t w, uint32_t h, uint32_t bpp,
                                      const uint8_t* data) {
    uint64_t bytes = uint64_t(w) * h * bpp;
    Alloc a = Upload(bytes, 16);
    if (!a.cpu || !CreateImage({fmt, w, h, kTextureUsage}, img)) return false;
    std::memcpy(a.cpu, data, bytes);
    UploadTransition(img, kCopyDest);
    VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, img.image, kCopyDest, 1, &c);
    UploadTransition(img, kReadOnly);
    return true;
}

void VulkanBackend::ClearImage(Image& img) {
    Transition(img, kCopyDest);
    EndRendering();
    VkClearColorValue zero{};
    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(Cmd(), img.image, kCopyDest, &zero, 1, &all);
}

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t VulkanBackend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// the surface's target at its size, null when there is none
Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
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
Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data);
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = SizedTargetKey(data, depth, gw, gh);
    UpdateTargetUsed(data);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) ReleaseTarget(it);
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
    if (!CreateTargetResource(t)) return nullptr;
    g_perf.targets++;
    t.data = data;
    t.bytes = depth ? gw * gh * 4 : GuestPitch(gw) * gh;
    t.epoch = DirtyEpoch(data);
    t.sig = MemSig(data, t.bytes);
    auto& ref = targets_[key] = std::move(t);
    return &ref;
}

// a resized target goes, after the instance drawing to it
void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    Target& t = it->second;
    if (bound_rt_ == &t || bound_ds_ == &t) bound_rt_ = bound_ds_ = nullptr;
    Retire(t.img);
    Retire(t.fb);
    Retire(t.ms);
    targets_.erase(it);
}

// the host image of a new target at render scale, cleared as a new Direct3D target starts
bool VulkanBackend::CreateTargetResource(Target& t) {
    float sc = scale_;
    // the title's shadow picture and its depth, made larger (g_boost)
    if (boost_set_ > 1 && t.gw == t.gh && t.gw == g_boost_size.load(std::memory_order_relaxed)) {
        float most = float(std::min<uint32_t>(props_.limits.maxImageDimension2D, 8192));
        float boosted = std::min(sc * boost_set_, most / float(t.gw));
        if (boosted > sc) {
            sc = boosted;
            t.boosted = true;
            if (!t.depth) LOGR("vulkan: the %ux%u target is made %.0f pixels wide", t.gw, t.gh, t.gw * sc);
        }
    }
    t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    ImageDesc d{t.depth ? kDepthVk : Vk(t.fmt), t.w, t.h, t.depth ? kDepthUsage : kColorUsage};
    if (!CreateImage(d, t.img)) return false;
    ClearWhole(t.img, t.depth);
    // the scene and its depth multisampled (the title's small maps and copies stay as they are); the samples start as
    // the image, which BeginTargets sees to
    if (msaa_ > 1 && t.gw == guest_w_ && t.gh == guest_h_) {
        ImageDesc m{d.format, t.w, t.h,
                    VkImageUsageFlags(t.depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                              : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)};
        m.samples = msaa_;
        if (!CreateImage(m, t.ms)) LOGE("vulkan: no %ux%u target with %u samples", t.w, t.h, msaa_);
        t.ms_seen = t.img.writes - 1;
    }
    return true;
}

// The shadow picture's depth (d3d::SunShadows): where a draw into the picture's colour target rt goes while the title
// asks for it, with no colour. Depth targets of the renderer's own, no larger than kSunSize across (the colour
// picture is made up to twice that, to be read sharp; a depth compared over a box of texels need not be). The
// frame's first use starts its picture (SunBegin), and a clear of the picture starts it again. Null while the title
// does not ask for it this frame, or it could not be made.
Target* VulkanBackend::SunDepth(Target& rt, bool clear) {
    if (!sun_on_ || sun_failed_ || !ShadowPicture(rt) || rt.ms.samples > 1) return nullptr;
    if (!MakeSunDepth(sun_w_, rt) || (sun_keep_ == kSunStill && !MakeSunDepth(sun_k_[1 - sun_kept_i_], rt))) {
        sun_failed_ = true;
        LOGE("vulkan: no depth for the shadow picture: its shadows are its silhouettes");
        return nullptr;
    }
    if (clear || !sun_begun_) SunBegin();
    return sun_keep_ == kSunStill ? &sun_k_[1 - sun_kept_i_] : &sun_w_;
}

// t as the picture rt's depth, made if it is not or the picture has another size; false if it could not be
bool VulkanBackend::MakeSunDepth(Target& t, const Target& rt) {
    uint32_t w = std::min(rt.w, kSunSize), h = std::min(rt.h, kSunSize);
    if (t.img.image && t.w == w && t.h == h) return true;
    if (t.img.image) DropSunDepth();  // all of them: a kept part of another size is no use
    t = Target{};
    t.depth = true;
    t.sun = true;
    t.gw = rt.gw, t.gh = rt.gh, t.w = w, t.h = h, t.data = rt.data;
    // (a kept part is copied from)
    if (!CreateImage({kSunDepthVk, t.w, t.h, kDepthUsage}, t.img)) {
        t = Target{};
        return false;
    }
    ClearWhole(t.img, true);
    if (&t == &sun_w_) LOGR("vulkan: the shadow picture keeps its depth, %ux%u", t.w, t.h);
    return true;
}

// This frame's shadow picture started, by what the title said its draws will be (d3d::SunPicture::keep): all of it or
// only what moves, into the picture the world reads, cleared for all of it and for what moves a copy of the kept part;
// or what does not move, or a share of it, into the part being made, cleared when its number is new, the picture the
// world reads left as the last frame had it. The part being made becomes the kept one when a frame asks for it.
void VulkanBackend::SunBegin() {
    sun_begun_ = true;
    sun_drawn_ = true;
    if (sun_keep_ == kSunStill) {
        int made = 1 - sun_kept_i_;
        if (sun_k_id_[made] != sun_id_) {
            ClearWhole(sun_k_[made].img, true);
            sun_k_id_[made] = sun_id_;
        }
        return;
    }
    if (sun_keep_ == kSunMoving) {
        if (sun_k_id_[sun_kept_i_] != sun_id_ && sun_k_id_[1 - sun_kept_i_] == sun_id_) sun_kept_i_ = 1 - sun_kept_i_;
        Target& kept = sun_k_[sun_kept_i_];
        if (kept.img.image && sun_k_id_[sun_kept_i_] == sun_id_) {
            // what moves alone in the picture the world reads, the kept part read beside it: no copy of it
            ClearWhole(sun_w_.img, true);
            sun_two_ = true;
            if (!sun_kept_) {
                sun_kept_ = true;
                LOGR("vulkan: the shadow picture's still part is kept between frames, read beside what moves");
            }
            return;
        }
        g_sun_static_lost.fetch_add(1, std::memory_order_relaxed);  // the title draws that part again
    }
    ClearWhole(sun_w_.img, true);
    sun_two_ = false;
}

// The kept part to read beside the picture the world reads, in the layout it is read in; null while that picture
// holds everything. (In a frame that only adds to the part being made, kSunStill, both are as the last frame left
// them.)
Image* VulkanBackend::SunKept() {
    Target& kept = sun_k_[sun_kept_i_];
    if (!sun_two_ || !kept.img.image) return nullptr;
    Transition(kept.img, kReadOnly);
    return &kept.img;
}

void VulkanBackend::DropSunDepth() {
    EndRendering();
    for (Target* t : {&sun_w_, &sun_k_[0], &sun_k_[1]}) {
        if (!t->img.image) continue;
        if (bound_ds_ == t) bound_rt_ = bound_ds_ = nullptr;
        Retire(t->img);
        *t = Target{};
    }
    sun_k_id_[0] = sun_k_id_[1] = -1;
    sun_two_ = false;
}

// the most samples up to want that colour, depth and stencil attachments all take
uint32_t VulkanBackend::Samples(uint32_t want) {
    const VkPhysicalDeviceLimits& l = props_.limits;
    VkSampleCountFlags has = l.framebufferColorSampleCounts & l.framebufferDepthSampleCounts &
                             l.framebufferStencilSampleCounts;
    uint32_t n = 1;
    for (uint32_t s = 2; s <= std::min(want, 8u); s *= 2) {
        if (has & s) n = s;
    }
    if (want > 1 || n > 1) LOGR("vulkan: MSAA %ux (asked %u)", n, want);
    return n;
}

// The targets as a draw's or a clear's attachments. A multisampled one is drawn into by its samples, and its image
// is resolved from them as the instance ends; what was written to the image alone since goes into the samples first
void VulkanBackend::BeginTargets(Target* rt, Target* ds) {
    bool twin = (rt && rt->ms.image) || (ds && ds->ms.image);
    if (!twin) {
        BeginRendering(rt ? &rt->img : nullptr, ds ? &ds->img : nullptr);
        return;
    }
    for (Target* t : {rt, ds}) {
        if (t && t->img.writes != t->ms_seen) Spread(*t);
    }
    BeginRendering(rt ? &rt->img : nullptr, ds ? &ds->img : nullptr, rt ? &rt->ms : nullptr, ds ? &ds->ms : nullptr);
    for (Target* t : {rt, ds}) {
        if (t) t->ms_seen = t->img.writes;
    }
}

// a multisampled target's image drawn into every one of its samples (a depth's stencil is not carried over)
void VulkanBackend::Spread(Target& t) {
    Transition(t.img, kReadOnly);
    if (!t.depth) {
        SetBlitTarget(t.ms);
        float uv[4] = {0, 0, 1, 1};
        Blit(t.img.view, uv, {.alpha = true, .rtv = t.fmt, .samples = t.ms.samples});
        EndRendering();
        return;
    }
    PassKey key{kDepthHlsl, "vs", "psmain", VK_FORMAT_UNDEFINED};
    key.samples = t.ms.samples;
    VkPipeline p = EnsurePassPipeline(key);
    if (!p) return;
    BeginRendering(nullptr, &t.ms);
    SetFullViewport(t.w, t.h);
    const VkImageView views[kStages] = {t.img.view};
    float none[4] = {};
    DrawFullScreen(p, none, sizeof(none), views);
    EndRendering();
}

// depth to the far plane, colour to transparent black
void VulkanBackend::ClearWhole(Image& img, bool depth) {
    EndRendering();
    Transition(img, kCopyDest);
    VkImageSubresourceRange all{img.aspect, 0, 1, 0, 1};
    if (depth) {
        VkClearDepthStencilValue cleared{kDepthFar, 0};
        vkCmdClearDepthStencilImage(Cmd(), img.image, kCopyDest, &cleared, 1, &all);
        return;
    }
    VkClearColorValue black{};
    vkCmdClearColorImage(Cmd(), img.image, kCopyDest, &black, 1, &all);
}

void VulkanBackend::ReleaseTargets() {
    EndRendering();
    for (auto& [key, t] : targets_) {
        Retire(t.img);
        Retire(t.fb);
        Retire(t.ms);
    }
    targets_.clear();
    DropSunDepth();
    bound_rt_ = bound_ds_ = nullptr;
}

void VulkanBackend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == presents_) return;
    }
    target_used_[data] = presents_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, presents_};
}

// long unused: the title freed it and other data is at this address now
bool VulkanBackend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return presents_ - used > kStaleFrames;
}

// BGRA pixels into a new w x h image, readable once the uploads have run
bool VulkanBackend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h,
                                       Image& out) {
    if (!CreateImage({VK_FORMAT_B8G8R8A8_UNORM, w, h, kTextureUsage}, out)) return false;
    Alloc a = Upload(uint64_t(w) * h * 4, 16);
    if (!a.cpu) {
        Retire(out);
        return false;
    }
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * w * 4, &px[size_t(y) * pitch], w * 4);
    UploadTransition(out, kCopyDest);
    VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, out.image, kCopyDest, 1, &c);
    UploadTransition(out, kReadOnly);
    return true;
}

// CPU pixels of a color surface into its host target, scaled
void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    Image tex;
    if (!CreatePixelTexture(px, pitch, d.width, d.height, tex)) return;
    SetBlitTarget(t.img);
    float uv[4] = {0, 0, 1, 1};
    Blit(tex.view, uv, {.alpha = true, .mul = 1 / t.range, .rtv = t.fmt, .over = over});
    Retire(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// a copy of the target to read while drawing to it
VkImageView VulkanBackend::Feedback(Target& t) {
    if (!t.fb.image && !CreateImage({Vk(t.fmt), t.w, t.h, kTextureUsage}, t.fb)) return VK_NULL_HANDLE;
    Transition(t.img, kCopySource);
    Transition(t.fb, kCopyDest);
    EndRendering();
    VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageCopy c{layer, {0, 0, 0}, layer, {0, 0, 0}, {t.w, t.h, 1}};
    vkCmdCopyImage(Cmd(), t.img.image, kCopySource, t.fb.image, kCopyDest, 1, &c);
    Transition(t.fb, kReadOnly);
    return t.fb.view;
}

float VulkanBackend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw) return 1;
    return float(t->w) / float(t->gw);
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool VulkanBackend::DepthCopy(const State& s) {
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
    VkPipeline p = EnsurePassPipeline({kDepthHlsl, "vs", "psmain", VK_FORMAT_UNDEFINED});
    if (!p) return false;
    Target& dst = di->second;
    Target& src = si->second;
    if (cap_.file) fprintf(cap_.file, "%04u depth copy %08X to %08X\n", cap_.i++, src.data, dst.data);
    Transition(src.img, kReadOnly);
    BeginRendering(nullptr, &dst.img);
    SetFullViewport(dst.w, dst.h);
    const VkImageView views[kStages] = {src.img.view};
    float none[4] = {};
    DrawFullScreen(p, none, sizeof(none), views);
    dst.drawn = true;
    return true;
}

bool VulkanBackend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h || rt->ms.samples != ds->ms.samples)) ds = nullptr;
    if (rt && !ds) {
        // the shadow picture while its depth is kept: into that alone, no colour
        ds = SunDepth(*rt);
        if (ds) rt = nullptr;
    }
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        rt->drawn = true;
    }
    if (ds) ds->drawn = true;
    bound_rt_ = rt;
    bound_ds_ = ds;
    return true;
}

// sets sh.vh and sh.vs_code, compiling the shader on a cache miss
// (or, for a draw that can wait, `late`, leaving it to the threads with sh.vs_late set)
void VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh, bool late) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) {
        sh.vh = vit->second;
        sh.vs_code = KnownShader(sh.vh, late, sh.vs_late);
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    if (sh.quad) src = QuadHlsl(std::move(src));
    sh.vs_code = DrawShader(std::move(src), "vs_6_0", late, sh.vh, sh.vs_late);
    shader_src_[sh.vkey] = sh.vh;
}

bool VulkanBackend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < int(kStages); i++) stages.view[i] = BindTexture(s, i, stages);
    }
    // a texture's target may have been made again under the bound ones
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    return true;
}

VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    stages.levels[stage] = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return VK_NULL_HANDLE;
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

VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                             DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return VK_NULL_HANDLE;
    bool feedback = &t == draw_rt_;
    bool sun = sun_on_ && !sun_failed_ && sun_w_.img.image && !feedback && ShadowPicture(t);
    // Into the shadow picture's depth nothing reads the picture: the level's meshes are drawn into it with it still on
    // their stages, as the world reads it.
    if (sun && draw_ds_ && draw_ds_->sun) return VK_NULL_HANDLE;
    // the shadow picture read by its depth (d3d::SunShadows). Read before anything cleared or drew it this frame (a
    // frame with nothing to put in it), it is started here: what moved in the last frame is not left in it.
    if (sun) {
        if (!sun_begun_ && sun_keep_ != kSunStill) SunBegin();
        stages.rt[stage] = true;
        info.kind = kTex2D;
        info.flags |= kTexTarget | kTexSun | kTexSunTwo;
        if (Image* kept = SunKept()) stages.kept = kept->view;
        bool light = stage > 0 && stages.view[stage - 1] && stages.info[stage - 1].kind == kTex2D && !stages.rt[stage - 1];
        if (light) info.flags |= kTexSunLight;
        Transition(sun_w_.img, kReadOnly);
        return sun_w_.img.view;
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
    Transition(t.img, kReadOnly);
    return t.img.view;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.img.image && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
VkImageView VulkanBackend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                            DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    const uint32_t* colours = palette.va ? palette.colours : nullptr;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return VK_NULL_HANDLE;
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
    return drawn.img.view;
}

// false when the texture could not be made, its entry dropped
bool VulkanBackend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    Retire(tx.img);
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
    ImageDesc id{Vk(tx.fmt), tx.w, tx.h, kTextureUsage};
    id.depth = d.depth;
    id.levels = tx.levels;
    id.cube = d.cube;
    if (!CreateImage(id, tx.img)) {
        textures_.erase(key);
        return false;
    }
    return true;
}

// rows of row_size bytes into out, rows apart by row_size, slices of rows each; rows px lacks are zero
void FillLevelRows(uint8_t* out, uint32_t row_size, uint32_t rows, uint32_t slices, const std::vector<uint8_t>& px,
                   uint32_t pitch) {
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * row_size;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, row_size);
            }
        }
    }
}

// on the upload commands, the image already a copy destination
void VulkanBackend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                       uint32_t pitch) {
    uint32_t w = std::max(1u, tx.w >> l);
    uint32_t h = std::max(1u, tx.h >> l);
    uint32_t slices = std::max(1u, tx.d.depth >> l);
    bool bc = Compressed(tx.fmt);
    uint32_t blocks_w = bc ? (w + 3) / 4 : w;
    uint32_t rows = bc ? (h + 3) / 4 : h;
    uint32_t row_size = blocks_w * FormatBytes(tx.fmt);
    Alloc a = Upload(uint64_t(row_size) * rows * slices, 16);
    if (!a.cpu) return;
    FillLevelRows(a.cpu, row_size, rows, slices, px, pitch);
    // the buffer's rows in texels: whole blocks for BC
    VkBufferImageCopy c{a.offset, bc ? blocks_w * 4 : w, bc ? rows * 4 : h, {VK_IMAGE_ASPECT_COLOR_BIT, l, f, 1},
                        {0, 0, 0}, {w, h, slices}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, tx.img.image, kCopyDest, 1, &c);
}

void VulkanBackend::UploadTexture(Tex& tx, const TextureDesc& d, const uint8_t* p, const uint32_t* colours) {
    UploadTransition(tx.img, kCopyDest);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
    UploadTransition(tx.img, kReadOnly);
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void VulkanBackend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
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
Tex* VulkanBackend::OverrideTexture(std::shared_ptr<const texture_override::Picture> pic) {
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
    return it->second.second.img.image ? &it->second.second : nullptr;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void VulkanBackend::LatchPackImage(Tex& tx) {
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
    if (it->second.img.view) tx.swap = &it->second;
    tx.pack_key = 0;
}

void VulkanBackend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    r.w = img.width;
    r.h = img.height;
    ImageDesc d{Vk(r.fmt), r.w, r.h, kTextureUsage};
    d.levels = r.levels;
    if (!CreateImage(d, r.img)) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    UploadTransition(r.img, kCopyDest);
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    UploadTransition(r.img, kReadOnly);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets
// go of its old copy before it draws
void VulkanBackend::ReleasePackTextures() {
    for (auto& [key, tx] : pack_textures_) Retire(tx.img);
    pack_textures_.clear();
}

// sets sh.ph and sh.ps_code, compiling the shader on a cache miss
// (`late` as for the vertex shader, with sh.ps_late)
void VulkanBackend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh, bool late) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(sh.pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) {
        sh.ph = pit->second;
        sh.ps_code = KnownShader(sh.ph, late, sh.ps_late);
        return;
    }
    sh.ps_code = DrawShader(PixelHlsl(pk), "ps_6_0", late, sh.ph, sh.ps_late);
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

void VulkanBackend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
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
    uint32_t samples = bound_rt_ ? bound_rt_->ms.samples : bound_ds_ ? bound_ds_->ms.samples : 1;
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

// the pipeline for the key, made once; null when it can't be
VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = pipelines_.find(h);
    if (it != pipelines_.end()) return it->second;
    g_perf.psos++;
    new_pipelines_++;
    VkPipeline p = CreatePipeline(k, vs, ps);
    pipelines_[h] = p;
    if (p) ListPipeline(h, k);
    return p;
}

// a draw's pipeline is kept in the list for the next session's start
void VulkanBackend::ListPipeline(uint64_t h, const PsoKey& k) {
    if (!pso_list_ || pso_listed_.size() >= shader_cache::kListMax || !pso_listed_.insert(h).second) return;
    const Sealed<PsoKey> sealed{k, Seal(k)};
    std::fwrite(&sealed, sizeof(sealed), 1, pso_list_);
    lists_dirty_ = true;
}

// A draw that can be left out of some frames while other threads make its shaders and its pipeline: one of the world,
// tested against a depth buffer, which the title draws again every frame. What is laid over the screen untested (a
// menu, a loading picture, a copy into a texture) may be drawn once and looked at for long: it is made at once.
// What goes into the shadow picture's depth can wait too: a part of it that a title has kept between frames
// (d3d::SunKeep) lacks what was left out until the title draws that part again, so one that keeps a part is to draw it
// again from time to time.
bool VulkanBackend::CanWait(const State& s, const Assembled& a, bool into_sun) const {
    if (warm_threads_.empty() || !g_late_shaders.load(std::memory_order_relaxed)) return false;
    return bound_ds_ && (s.rs[kRsZEnable] || into_sun) && !a.pretransformed && !cap_.file;
}

// EnsurePipeline for a draw that can wait: the pipeline there is, or none while the threads make it, of the draw's
// shaders (compiled ones, or the hashes' LateShaders). Asked once; a Present brings it (WarmTake).
VkPipeline VulkanBackend::LatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = pipelines_.find(h);
    if (it != pipelines_.end()) return it->second;
    if (late_psos_.count(h)) return VK_NULL_HANDLE;
    LateJob job;
    job.k = k;
    job.h = h;
    job.vs_code = vs;
    job.ps_code = ps;
    if (!vs) {
        auto slot = late_shaders_.find(k.vs);
        if (slot == late_shaders_.end()) return VK_NULL_HANDLE;
        job.vs = slot->second;
    }
    if (!ps && k.ps) {  // (no hash: depth alone)
        auto slot = late_shaders_.find(k.ps);
        if (slot == late_shaders_.end()) return VK_NULL_HANDLE;
        job.ps = slot->second;
    }
    if (k.topo == uint32_t(Topology::Points)) {
        job.gs = EnsurePointShader(k.sprite != 0);
        if (!job.gs) return VK_NULL_HANDLE;
    }
    late_psos_.emplace(h, k);
    {
        std::lock_guard lock(warm_lock_);
        late_jobs_.push_back(std::move(job));
    }
    late_wake_.notify_one();
    return VK_NULL_HANDLE;
}

// one of the threads: a draw's pipeline, its shaders compiled first where there are none, of modules of its own
// (handed over with it: no thread uses another's)
void VulkanBackend::MakeLate(LateJob& job) {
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
    auto module = [this](ID3DBlob* code) {
        VkShaderModule m = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = code->GetBufferSize();
        ci.pCode = static_cast<const uint32_t*>(code->GetBufferPointer());
        if (vkCreateShaderModule(device_, &ci, nullptr, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
        return m;
    };
    if (w.vs_code && (!job.k.ps || w.ps_code)) {
        w.vm = module(w.vs_code.Get());
        if (job.k.ps) w.pm = module(w.ps_code.Get());
        if (w.vm && (!job.k.ps || w.pm)) w.pipeline = MakePipeline(job.k, w.vm, w.pm, job.gs);
        if (!w.pipeline) LOGE("vulkan: pipeline creation failed");
    }
    std::lock_guard lock(warm_lock_);
    warm_done_.push_back(std::move(w));
}

// The lists of pipelines are read, and threads are started that make them. Read once, at the start: what this
// session adds is for the next one.
void VulkanBackend::WarmStart() {
    if (pso_list_ || pass_list_ || warm_on_ || !warm_threads_.empty()) return;
    std::vector<Sealed<PsoKey>> keys;
    std::vector<Sealed<PassRecord>> passes;
    pso_list_ = shader_cache::OpenList("vulkan_pipelines", kPipelineListMagic, keys);
    pass_list_ = shader_cache::OpenList("vulkan_passes", kPassListMagic, passes);
    // (a list holds a pipeline once, unless two sessions wrote it at the same time)
    for (const Sealed<PsoKey>& s : keys) {
        if (s.seal == Seal(s.r) && pso_listed_.insert(Hash(&s.r, sizeof(s.r))).second) warm_keys_.push_back(s.r);
    }
    for (const Sealed<PassRecord>& s : passes) {
        if (s.seal == Seal(s.r) && pass_listed_.insert(Hash(&s.r, sizeof(s.r))).second) warm_passes_.push_back(s.r);
    }
    warm_count_ = uint32_t(warm_keys_.size() + warm_passes_.size());
    for (const PsoKey& k : warm_keys_) {
        if (k.topo == uint32_t(Topology::Points)) warm_gs_[k.sprite != 0] = EnsurePointShader(k.sprite != 0);
    }
    // half the processor's threads, four at most: the title is starting on the others
    uint32_t threads = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 4u);
    warm_running_.store(threads);
    warm_from_ = std::chrono::steady_clock::now();
    warm_on_ = warm_count_ != 0;
    if (warm_on_) {
        LOGR("vulkan: %u pipelines from earlier sessions are being made ready on %u threads", warm_count_, threads);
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
void VulkanBackend::AskPassShaders() {
    struct Source {
        std::string hlsl;
        const char* entry;
        const char* profile;
    };
    const char* vs = "vs_6_0";
    const char* ps = "ps_6_0";
    const Source sources[] = {
        {kBlitHlsl, "vs", vs}, {kBlitHlsl, "psmain", ps}, {kDepthHlsl, "vs", vs}, {kDepthHlsl, "psmain", ps},
        {kClearHlsl, "vs", vs}, {kClearHlsl, "psmain", ps},
        {kAoHlsl, "vs", vs}, {kAoHlsl, "occlusion", ps}, {kAoHlsl, "gtao", ps},
        {AoNearHlsl(), "vs", vs}, {AoNearHlsl(), "occlusion_near", ps},
        {kAoHlsl, "occlusion_blur", ps}, {kAoHlsl, "occlusion_apply", ps},
        {AoHlsl(true, true), "vs", vs}, {AoHlsl(true, true), "occlusion_apply_sun", ps},
        {kGunBlurHlsl, "vs", vs}, {kGunBlurHlsl, "gun_blur", ps}, {kDofHlsl, "vs", vs}, {kDofHlsl, "dof", ps},
        {SmaaHlsl(), "vs_edges", vs}, {SmaaHlsl(), "smaa_edges", ps}, {SmaaHlsl(), "vs_weights", vs},
        {SmaaHlsl(), "smaa_weights", ps}, {SmaaHlsl(), "vs_blend", vs}, {SmaaHlsl(), "smaa_blend", ps},
        {kSdrHdr10Hlsl, "vs", vs}, {kSdrHdr10Hlsl, "psmain", ps},
        {kHdrHlsl, "vs", vs}, {kHdrHlsl, "hdr_mix", ps}, {kHdrHlsl, "hdr10", ps},
        {MirrorHlsl(), "main", ps}, {SkyHlsl(), "main", ps}, {CloudShadeHlsl(), "vs", vs},
        {CloudShadeHlsl(), "main", ps}, {CloudShadeHlsl(true), "vs", vs}, {CloudShadeHlsl(true), "main", ps},
        {PointHlsl(), "main", "gs_6_0"},
        {SpriteHlsl(), "main", "gs_6_0"},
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
void VulkanBackend::WarmRun() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    // a shader of the cache and its module: read and made once between the threads
    auto shader = [this](uint64_t hash) {
        {
            std::lock_guard lock(warm_lock_);
            auto it = warm_shaders_.find(hash);
            if (it != warm_shaders_.end()) return it->second;
        }
        WarmShader s;
        if (shader_cache::Load(hash, "spv", &s.code) && SpirvWhole(s.code.Get())) {
            VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            ci.codeSize = s.code->GetBufferSize();
            ci.pCode = static_cast<const uint32_t*>(s.code->GetBufferPointer());
            if (vkCreateShaderModule(device_, &ci, nullptr, &s.module) != VK_SUCCESS) s.module = VK_NULL_HANDLE;
        }
        std::lock_guard lock(warm_lock_);
        auto [it, added] = warm_shaders_.try_emplace(hash, s);
        // (another thread was first: its module is the one used)
        if (!added && s.module) vkDestroyShaderModule(device_, s.module, nullptr);
        return it->second;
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
        w.pipeline = VK_NULL_HANDLE;
        if (w.pass) {
            const PassRecord& r = warm_passes_[i - warm_keys_.size()];
            w.h = Hash(&r, sizeof(r));
            w.vs = r.vs;
            w.ps = r.ps;
            WarmShader vs = shader(r.vs);
            WarmShader ps = shader(r.ps);
            // its shaders are gone from the cache: left to the pass that needs it
            if (!vs.module || !ps.module) continue;
            w.vs_code = vs.code;
            w.ps_code = ps.code;
            w.pipeline = MakePassPipeline(r, vs.module, ps.module);
        } else {
            const PsoKey& k = warm_keys_[i];
            w.h = Hash(&k, sizeof(k));
            w.vs = k.vs;
            w.ps = k.ps;
            WarmShader vs = shader(k.vs);
            WarmShader ps = k.ps ? shader(k.ps) : WarmShader{};  // (none: depth alone)
            if (!vs.module || (k.ps && !ps.module)) continue;
            bool points = k.topo == uint32_t(Topology::Points);
            VkShaderModule gs = points ? warm_gs_[k.sprite != 0] : VK_NULL_HANDLE;
            if (points && !gs) continue;
            w.vs_code = vs.code;
            w.ps_code = ps.code;
            w.pipeline = MakePipeline(k, vs.module, ps.module, gs);
        }
        if (!w.pipeline) continue;
        std::lock_guard lock(warm_lock_);
        warm_done_.push_back(std::move(w));
    }
    if (listing) warm_running_.fetch_sub(1);
}

// Present: what the threads have made since the last one becomes the draws' and the passes', unless one was made
// for a draw meanwhile. end: the renderer is going, the threads are waited for.
void VulkanBackend::WarmTake(bool end) {
    if (lists_dirty_) {
        if (pso_list_) std::fflush(pso_list_);
        if (pass_list_) std::fflush(pass_list_);
        lists_dirty_ = false;
    }
    // what the lists did not have, every ten seconds or so of frames while there is any
    constexpr uint64_t kTellEvery = 600;
    if ((new_shaders_ || new_pipelines_ || late_compiled_ || late_made_) && presents_ - new_told_ >= kTellEvery) {
        LOGR("vulkan: %u shaders compiled and %u pipelines made during the frames, %u and %u on other threads (kept for "
             "the next start)",
             new_shaders_, new_pipelines_, late_compiled_, late_made_);
        new_shaders_ = new_pipelines_ = late_compiled_ = late_made_ = 0;
        new_told_ = presents_;
    }
    if (warm_threads_.empty()) return;
    if (end) {
        for (std::thread& t : warm_threads_) t.join();
    }
    // (asked before the taking: threads done with the lists have handed over all they made of them)
    bool ended = warm_on_ && warm_running_.load() == 0;
    std::vector<Warmed> done;
    {
        std::lock_guard lock(warm_lock_);
        done.swap(warm_done_);
    }
    // a module the threads made becomes the draws', but where a draw made its own meanwhile
    auto keep_module = [this](uint64_t hash, VkShaderModule m) {
        if (!m) return;
        VkShaderModule& have = modules_[hash];
        if (!have) {
            have = m;
        } else if (have != m) {
            vkDestroyShaderModule(device_, m, nullptr);
        }
    };
    for (Warmed& w : done) {
        if (w.only) {
            late_compiled_ += w.compiled;  // (a shader alone: no pipeline)
            blobs_.try_emplace(w.vs, w.vs_code);
            late_shaders_.erase(w.vs);
            continue;
        }
        VkPipeline& slot = w.pass ? warm_pass_[w.h] : pipelines_[w.h];
        if (slot) {
            vkDestroyPipeline(device_, w.pipeline, nullptr);  // (never bound)
        } else {
            slot = w.pipeline;
            if (!w.late) warm_made_++;
        }
        if (w.late) {
            // what a draw asked: a pipeline that can't be made, or a shader that does not compile, is kept as none, as
            // a draw that made its own keeps it (and one may have, meanwhile, when it could not wait)
            auto asked = late_psos_.find(w.h);
            if (slot == w.pipeline && w.pipeline) {
                late_made_++;
                if (asked != late_psos_.end()) ListPipeline(w.h, asked->second);
            }
            if (asked != late_psos_.end()) late_psos_.erase(asked);
            late_compiled_ += w.compiled;
            keep_module(w.vs, w.vm);
            keep_module(w.ps, w.pm);
        }
        blobs_.try_emplace(w.vs, w.vs_code);
        late_shaders_.erase(w.vs);
        if (w.ps) {
            blobs_.try_emplace(w.ps, w.ps_code);
            late_shaders_.erase(w.ps);
        }
    }
    if (end) {
        warm_threads_.clear();
        late_jobs_.clear();
    }
    if (!ended) return;
    // the modules of the lists' shaders too
    for (auto& [hash, s] : warm_shaders_) keep_module(hash, s.module);
    warm_shaders_.clear();
    warm_keys_ = {};
    warm_passes_ = {};
    warm_on_ = false;
    if (end) return;
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_from_).count();
    LOGR("vulkan: %u of %u pipelines from earlier sessions ready after %.1f s", warm_made_, warm_count_, secs);
}

VkPipeline VulkanBackend::CreatePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    bool points = k.topo == uint32_t(Topology::Points);
    VkShaderModule vm = EnsureModule(k.vs, vs);
    // (no pixel shader for a draw of depth alone, into the shadow picture's)
    VkShaderModule pm = ps ? EnsureModule(k.ps, ps) : VK_NULL_HANDLE;
    VkShaderModule gm = points ? EnsurePointShader(k.sprite != 0) : VK_NULL_HANDLE;
    if (!vm || (ps && !pm) || (points && !gm)) return VK_NULL_HANDLE;
    VkPipeline p = MakePipeline(k, vm, pm, gm);
    if (!p) LOGE("vulkan: pipeline creation failed");
    return p;
}

// (run by the session's start too, on its threads: nothing here but the device is the renderer's)
VkPipeline VulkanBackend::MakePipeline(const PsoKey& k, VkShaderModule vm, VkShaderModule pm, VkShaderModule gm) {
    bool points = k.topo == uint32_t(Topology::Points);
    // ATTR0 to ATTR15 in register order, as the vertex shaders declare their inputs
    VkVertexInputAttributeDescription attrs[16];
    VkVertexInputBindingDescription binds[16];
    uint32_t na = 0;
    uint32_t nb = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        uint32_t buffer = (e >> 8) & 0xFF;
        attrs[na] = {na, buffer, Vk(DXGI_FORMAT(e & 0xFF)), e >> 16};
        na++;
        nb = std::max(nb, buffer + 1);
    }
    for (uint32_t b = 0; b < nb; b++) binds[b] = {b, 0, VK_VERTEX_INPUT_RATE_VERTEX};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = nb;
    input.pVertexBindingDescriptions = binds;
    input.vertexAttributeDescriptionCount = na;
    input.pVertexAttributeDescriptions = attrs;

    // points are drawn by the geometry shader solid, front facing and never culled
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    bool wire = k.fill == kFillWireframe && wireframe_ && !points;
    rs.polygonMode = wire ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = k.cull && !points ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = k.ccw && !points ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = k.zbias || k.zslope;
    rs.depthBiasConstantFactor = float(k.zbias);
    rs.depthBiasSlopeFactor = k.zslope;
    rs.lineWidth = 1;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = k.zen;
    ds.depthWriteEnable = k.zwrite;
    ds.depthCompareOp = ReversedCmp(k.zfunc);
    ds.stencilTestEnable = k.sten;
    ds.front = {StencilOp(k.sfail), StencilOp(k.spass), StencilOp(k.szfail), Cmp(k.sfunc), k.smask, k.swmask, 0};
    ds.back = ds.front;

    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = k.blend;
    blend.srcColorBlendFactor = Blend(k.src, false);
    blend.dstColorBlendFactor = Blend(k.dst, false);
    blend.colorBlendOp = BlendOp(k.op);
    blend.srcAlphaBlendFactor = Blend(k.src, true);
    blend.dstAlphaBlendFactor = Blend(k.dst, true);
    blend.alphaBlendOp = BlendOp(k.op);
    blend.colorWriteMask = k.wmask;

    uint32_t dynamic = nb ? uint32_t(std::size(kDrawDynamic)) : kDrawDynamicNoVertices;
    PipelineParts parts{.vs = vm, .gs = gm, .ps = pm, .input = &input, .topology = TopologyClass(k.topo),
                        .raster = &rs, .depth = &ds, .blend = k.has_rt ? &blend : nullptr,
                        .color = k.has_rt ? Vk(DXGI_FORMAT(k.rtfmt)) : VK_FORMAT_UNDEFINED,
                        .depth_format = !k.has_ds ? VK_FORMAT_UNDEFINED : k.sun ? kSunDepthVk : kDepthVk,
                        .dynamic = std::span(kDrawDynamic, dynamic), .samples = std::max(k.msaa, 1u)};
    return CreateGraphicsPipeline(parts);
}

// a point is drawn as its whole console pixel, or a sprite as its square, by a geometry shader
VkShaderModule VulkanBackend::EnsurePointShader(bool sprite) {
    VkShaderModule& gs = point_gs_[sprite];
    if (gs) return gs;
    uint64_t h;
    ID3DBlob* code = Compile(sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_6_0", h);
    if (code) gs = EnsureModule(h, code);
    return gs;
}

// false when the ring has no room left for them
bool VulkanBackend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k,
                                    const DrawTextures& stages, GuestExtent size, DrawConstants& c, Bindings& b) {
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
    Alloc vc = Upload(sizeof(s.vsc), ubo_align_);
    Alloc dc = Upload(sizeof(c), ubo_align_);
    if (!vc.cpu || !dc.cpu) return false;
    std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
    std::memcpy(dc.cpu, &c, sizeof(c));
    b.cb[0] = {vc.buffer, vc.offset, sizeof(s.vsc)};
    b.cb[1] = {dc.buffer, dc.offset, sizeof(c)};
    return true;
}

// the console's built in border colours where one matches, else one of its own while the device has room
VkBorderColor BorderColor(const float c[4], bool custom) {
    bool black = c[0] == 0 && c[1] == 0 && c[2] == 0;
    bool white = c[0] == 1 && c[1] == 1 && c[2] == 1;
    if (black && c[3] == 0) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    if (black && c[3] == 1) return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    if (white && c[3] == 1) return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    if (custom) return VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
    if (c[3] < 0.5f) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    return c[0] + c[1] + c[2] < 1.5f ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
}

VkSampler VulkanBackend::EnsureSampler(const SamplerDesc& d) {
    uint64_t key = Hash(&d, sizeof(d));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (samplers_.size() >= kSamplersMax) {
        for (auto& [k, s] : samplers_) CurrentFrame().garbage.samplers.push_back(s);
        samplers_.clear();
        custom_borders_ = 0;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = VkFilter(d.mag);
    si.minFilter = VkFilter(d.min);
    si.mipmapMode = VkSamplerMipmapMode(d.mip);
    si.addressModeU = VkSamplerAddressMode(d.u);
    si.addressModeV = VkSamplerAddressMode(d.v);
    si.addressModeW = VkSamplerAddressMode(d.w);
    // the title can ask past the range the hardware takes
    si.mipLodBias = std::clamp(d.bias, -props_.limits.maxSamplerLodBias, props_.limits.maxSamplerLodBias);
    si.anisotropyEnable = d.aniso > 1 && aniso_;
    si.maxAnisotropy = std::min(float(d.aniso), props_.limits.maxSamplerAnisotropy);
    si.compareEnable = d.compare != 0;
    si.compareOp = d.compare ? VkCompareOp(d.compare - 1) : VK_COMPARE_OP_NEVER;
    si.minLod = d.min_lod;
    si.maxLod = d.max_lod;
    VkSamplerCustomBorderColorCreateInfoEXT custom{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    si.borderColor = BorderColor(d.border, custom_border_ && custom_borders_ < custom_borders_max_);
    if (si.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) {
        std::memcpy(custom.customBorderColor.float32, d.border, sizeof(d.border));
        si.pNext = &custom;
        custom_borders_++;
    }
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(device_, &si, nullptr, &s);
    return samplers_[key] = s;
}

SamplerDesc StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, bool fixed, uint32_t aniso,
                         bool depth_linear) {
    SamplerDesc sd{};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    sd.min = lin(min) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mag = lin(mag) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mip = mip == kTexfLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (stages.smooth[i]) sd.min = sd.mag = VK_FILTER_LINEAR;
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced only where the title filters across mip levels and the texture has them
    if (aniso && lin(min) && mip && stages.levels[i] > 1 && !stages.info[i].shadow) an = aniso;
    sd.aniso = std::min<uint32_t>(an, 16);
    // Direct3D's anisotropic filter is linear at every step
    if (sd.aniso > 1) {
        sd.min = sd.mag = VK_FILTER_LINEAR;
        sd.mip = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp, unless the fixed
    // function moves this stage's out of that range with a texture matrix or generates them
    if (fixed && ((t[kTssTexCoordIndex] >> 16 & 7) || (t[kTssTextureTransformFlags] & 7))) clamp = false;
    sd.u = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.v = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.w = Address(t[kTssAddressW]);
    sd.bias = Bits(t[kTssMipLodBias]);
    sd.min_lod = float(t[kTssMaxMipLevel]);
    sd.max_lod = mip ? VK_LOD_CLAMP_NONE : sd.min_lod;
    bool border = sd.u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || sd.v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                  sd.w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (border) Color(t[kTssBorderColor], sd.border);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, Vulkan tests r OP texel; both reversed (g_reversed_depth) keep the OP
        bool filtered = (lin(min) || lin(mag)) && depth_linear;
        sd.min = sd.mag = filtered ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sd.mip = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd.compare = CmpFunc(s.rs[kRsShadowFunc]);
        sd.aniso = 1;
    }
    return sd;
}

// a stage without a texture reads zero from a stand in of its kind
void VulkanBackend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawTextures& stages,
                                               Bindings& b) {
    bool fixed = !a.pretransformed && !((s.vs_handle & 1) && s.vs && !s.vs->program.empty());
    bool clamp = ReadsUnitTexcoords(s, a) && UnitTexcoords(a);
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < int(kStages); i++) {
        b.views[i] = stages.view[i] ? stages.view[i] : dummy_[stages.info[i].kind].view;
        b.samplers[i] = EnsureSampler(StageSampler(s, i, stages, clamp, fixed, aniso, depth_linear_));
        // the shadow picture's depth is read texel by texel (a gather): no filter is asked of its format
        if (stages.info[i].flags & kTexSun) b.samplers[i] = point_;
    }
    b.kept = stages.kept;
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
void VulkanBackend::SetViewportScissor(const State& s, uint32_t gw) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    SetViewport(0, 0, W, H);
    SetScissor(ViewportScissorRect(s, gw, W, H));
}

void VulkanBackend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    vkCmdSetBlendConstants(Cmd(), bf);
    vkCmdSetStencilReference(Cmd(), VK_STENCIL_FACE_FRONT_AND_BACK, SimpleState(s, kMStencilRef) & 0xFF);
}

void VulkanBackend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < int(kStages); i++) {
        TextureDesc d;
        if (!s.textures[size_t(i)] || !Describe(s.textures[size_t(i)], d)) continue;
        bool tg = targets_.count(SizedTargetKey(d.data, Format(d.format).depth, d.width, d.height));
        VkImageView view = stages.view[i];
        fprintf(cap_.file, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height,
                tg ? " target" : "", view ? "" : " unbound");
        if (!view || tg || stages.info[i].kind != kTex2D || !cap_.seen.insert(d.data).second) continue;
        StagePalette palette;
        ReadStagePalette(s, i, d, palette);
        cap_tex_.push_back({uint64_t(palette.va) << 32 | d.data, d.data, d.width, d.height});
    }
}

// false when the ring had no room for its buffers and nothing was drawn
bool VulkanBackend::DrawGeometry(const Assembled& a) {
    VkBuffer bufs[16];
    VkDeviceSize offsets[16];
    VkDeviceSize strides[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        if (!vb.cpu) return false;
        std::memcpy(vb.cpu, b.src, b.bytes);
        bufs[i] = vb.buffer;
        offsets[i] = vb.offset;
        strides[i] = b.stride;
    }
    if (a.buffer_count) vkCmdBindVertexBuffers2(Cmd(), 0, a.buffer_count, bufs, offsets, nullptr, strides);
    vkCmdSetPrimitiveTopology(Cmd(), Topology(a));
    if (!a.index_count) {
        vkCmdDraw(Cmd(), a.draw_count, 1, 0, 0);
        return true;
    }
    uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
    Alloc ib = Upload(ibytes, 4);
    if (!ib.cpu) return false;
    std::memcpy(ib.cpu, a.index_src, ibytes);
    vkCmdBindIndexBuffer(Cmd(), ib.buffer, ib.offset, a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(Cmd(), a.index_count, 1, 0, a.base_vertex, 0);
    return true;
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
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
    // a level's first frame may draw everything once: past the ring every upload would be a buffer of its own
    if (CurrentFrame().used > kUploadSize - kUploadReserve) Submit(true);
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
            LOGE("vulkan: the shadow picture's depth test did not compile: its shadows are its silhouettes");
        }
    }
    if ((!sh.vs_code && !sh.vs_late) || (!sh.ps_code && !sh.ps_late && !depth_only)) return;

    // pipeline
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite;
    VkPipeline pipeline = late ? LatePipeline(k, sh.vs_code, sh.ps_code) : EnsurePipeline(k, sh.vs_code, sh.ps_code);
    if (!pipeline) return;
    // a solid surface with a mirroring texture: drawn again after, with the last frame's picture mirrored in it
    bool mirror = stages.mirror && !k.blend && k.zen && k.has_rt && k.topo == uint32_t(Topology::Triangles) &&
                  !sh.quad && !sh.sprite && MirrorReady(s);
    // a layer of the sky the renderer's clouds stand in for, in a frame whose dome got them: left out
    if (stages.sky_layer && sky_drawn_ == presents_ && sky_v_.sent == presents_ && bound_rt_ && !depth_only) return;
    // the dome of the sky: drawn again after, with the renderer's clouds over it
    bool sky = stages.sky && !k.blend && k.has_rt && !depth_only && k.topo == uint32_t(Topology::Triangles) && !sh.quad &&
               !sh.sprite && SkyReady(s);

    // constants, texture views and samplers, then the draw in its targets' instance
    GuestExtent size;
    SurfaceSize(bound_rt_ || into_sun ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    Bindings b{};
    if (!UploadConstants(s, sh, k, stages, size, c, b)) return;
    if (cap_.file) {
        WriteDrawLine(cap_, s, {prim, count, bound_ds_ ? s.zs.data : 0}, k, c);
        CaptureTextures(s, stages);
        EndDrawLine(cap_, s, a, count, c);
        if (!depth_only) CaptureShaders(cap_, s, a, sh, pk);
    }
    // (depth alone reads no texture: the stand ins)
    if (!depth_only) SetTextureViewsAndSamplers(s, a, stages, b);
    BeginTargets(bound_rt_, bound_ds_);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    PushBindings(b);
    SetViewportScissor(s, size.w);
    SetBlendFactorStencilRef(s);

    // geometry, counted while the title runs a visibility test
    uint32_t query = BeginCountedDraw(s);
    bool drawn = DrawGeometry(a);
    EndCountedDraw(query);
    if (mirror && drawn) DrawMirror(a, sh, k, b);
    if (sky && drawn) DrawSky(a, sh, k, b);
    else if (sky) sky_drawn_ = UINT64_MAX;  // (the dome was not drawn: this frame's sky is the title's own, whole)
}

// A mirroring draw of the frame's scene (stage 0's texture marked, bound_rt_ and bound_ds_ its targets): whether it
// gets its second draw. The frame's first such draw says where the view lies in the target (the title's Reflections
// call comes before the scene has set its viewport) and fills the constants; the answer holds for the frame.
// It takes the last frame's view, the copies made of that frame and the same viewport in both; a water drawn whole
// (d3d::Water) is drawn without them too, with the sky's colour for its mirror.
bool VulkanBackend::MirrorReady(const State& s) {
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
    bool copies = mirror_c_.image && mirror_z_.image && mirror_kept_ + 1 == presents_ && mirror_w_ == rt->w &&
                  mirror_h_ == rt->h && mirror_fmt_ == rt->img.format;
    bool whole = p[23] > 0;
    mirror_read_ = last && copies;
    if (!mirror_read_ && !whole) return false;
    if (!mirror_ps_) {
        mirror_ps_ = Compile(MirrorHlsl(), "main", "ps_6_0", mirror_ph_);
        if (!mirror_ps_) {
            mirror_failed_ = true;
            LOGE("vulkan: the reflections' shader did not compile: surfaces are drawn without");
            return false;
        }
        LOGR("vulkan: %s, from the last frame's picture, %ux%u", whole ? "new water on, its mirror" : "reflections on",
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

// The draw just made, again in the same instance: the same geometry (its buffers are still bound), vertex shader and
// constants (b the draw's bindings), the mirror's pixel shader blended over it by its alpha where the surface is the
// nearest thing (its own depth, drawn a moment ago, passes), writing no depth. A water drawn whole is the same draw:
// its alpha is 1 but far off and in the fog.
void VulkanBackend::DrawMirror(const Assembled& a, const DrawShaders& sh, const PsoKey& k, Bindings b) {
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
    bool late = !warm_threads_.empty() && g_late_shaders.load(std::memory_order_relaxed) && !cap_.file;
    VkPipeline pipeline = late ? LatePipeline(mk, sh.vs_code, mirror_ps_) : EnsurePipeline(mk, sh.vs_code, mirror_ps_);
    if (!pipeline) return;
    // (not read: the stand ins behind the views, the shader loads none of them)
    for (uint32_t i = 0; i < kStages; i++) {
        b.views[i] = VK_NULL_HANDLE;
        b.samplers[i] = VK_NULL_HANDLE;
    }
    if (mirror_read_) {
        b.views[0] = mirror_c_.view;
        b.views[1] = mirror_z_.view;
    }
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    PushBindings(b);
    if (a.index_count) {
        vkCmdDrawIndexed(Cmd(), a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        vkCmdDraw(Cmd(), a.draw_count, 1, 0, 0);
    }
}

// The dome of the title's sky is being drawn into the frame's scene (stage 0's texture marked, bound_rt_ its target):
// whether it gets its second draw. The frame's first such draw says where the scene lies in the target (the title's
// Clouds call comes before the scene has set its viewport) and fills the constants.
bool VulkanBackend::SkyReady(const State& s) {
    SkyView& now = sky_v_;
    if (now.sent != presents_ || sky_failed_) return false;
    Target* rt = bound_rt_;
    if (!rt || rt->gw != guest_w_ || rt->gh != guest_h_) return false;
    if (!sky_ps_) {
        sky_ps_ = Compile(SkyHlsl(), "main", "ps_6_0", sky_ph_);
        if (!sky_ps_) {
            sky_failed_ = true;
            LOGE("vulkan: the sky's shader did not compile: the sky is drawn without its clouds");
            return false;
        }
        LOGR("vulkan: the sky's clouds are on, %ux%u", rt->w, rt->h);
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

// The dome's draw just made, again in the same instance: the same geometry (its buffers are still bound), vertex
// shader and constants (b the draw's bindings), the sky's pixel shader laid over it by (one, 1 - alpha), writing
// colour alone.
void VulkanBackend::DrawSky(const Assembled& a, const DrawShaders& sh, const PsoKey& k, Bindings b) {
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
    bool late = !warm_threads_.empty() && g_late_shaders.load(std::memory_order_relaxed) && !cap_.file;
    VkPipeline pipeline = late ? LatePipeline(sk, sh.vs_code, sky_ps_) : EnsurePipeline(sk, sh.vs_code, sky_ps_);
    if (!pipeline) {
        sky_drawn_ = UINT64_MAX;  // (its pipeline is still being made: this frame's sky is the title's own, whole)
        return;
    }
    // (not read: the stand ins behind the views, the shader loads none of them)
    for (uint32_t i = 0; i < kStages; i++) {
        b.views[i] = VK_NULL_HANDLE;
        b.samplers[i] = VK_NULL_HANDLE;
    }
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    PushBindings(b);
    if (a.index_count) {
        vkCmdDrawIndexed(Cmd(), a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        vkCmdDraw(Cmd(), a.draw_count, 1, 0, 0);
    }
}

// The world's scene is done (s its targets): its colour and depth are kept for the next frame's mirroring draws, in a
// frame the title sent Reflections and while such draws were seen in the last half second of frames. (A multisampled
// scene's images are what its instance left resolved as it ended.)
void VulkanBackend::MirrorKeep(const State& s) {
    constexpr uint64_t kIdle = 30;
    if (mirror_v_[0].sent != presents_ || mirror_failed_ || mirror_seen_ == UINT64_MAX || presents_ - mirror_seen_ > kIdle) return;
    Target* rt = FindTarget(s.rt, false);
    Target* ds = FindTarget(s.zs, true);
    if (!rt || !ds || rt->gw != guest_w_ || rt->gh != guest_h_ || ds->w != rt->w || ds->h != rt->h) return;
    if (mirror_w_ != rt->w || mirror_h_ != rt->h || mirror_fmt_ != rt->img.format) {
        Retire(mirror_c_);
        Retire(mirror_z_);
        mirror_w_ = rt->w;
        mirror_h_ = rt->h;
        mirror_fmt_ = rt->img.format;
    }
    if ((!mirror_c_.image && !CreateImage({mirror_fmt_, rt->w, rt->h, kTextureUsage}, mirror_c_)) ||
        (!mirror_z_.image && !CreateImage({ds->img.format, ds->w, ds->h, kDepthUsage}, mirror_z_))) {
        mirror_failed_ = true;
        LOGE("vulkan: no copies of the frame for the reflections: surfaces are drawn without");
        return;
    }
    EndRendering();
    Image* from[2] = {&rt->img, &ds->img};
    Image* to[2] = {&mirror_c_, &mirror_z_};
    for (int i = 0; i < 2; i++) {
        Transition(*from[i], kCopySource);
        Transition(*to[i], kCopyDest);
        VkImageSubresourceLayers layer{VkImageAspectFlags(i ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 0, 1};
        VkImageCopy c{layer, {0, 0, 0}, layer, {0, 0, 0}, {rt->w, rt->h, 1}};
        vkCmdCopyImage(Cmd(), from[i]->image, kCopySource, to[i]->image, kCopyDest, 1, &c);
        Transition(*to[i], kReadOnly);
    }
    mirror_kept_ = presents_;
}

// a draw while the title counts visible pixels gets an occlusion query of its own, kNoQuery otherwise; a query
// the GPU has not run since its last use leaves the draw uncounted
uint32_t VulkanBackend::BeginCountedDraw(const State& s) {
    if (!s.simple[kMCountEnable >> 2] || !query_pool_) return kNoQuery;
    uint32_t query = query_next_ % kQueries;
    if (query_value_[query] > Completed()) return kNoQuery;
    query_next_++;
    // the reset runs with the uploads, before the frame's commands
    vkCmdResetQueryPool(CurrentFrame().upload, query_pool_, query, 1);
    vkCmdBeginQuery(Cmd(), query_pool_, query, precise_ ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    query_value_[query] = value_ + 1;  // the next Submit signals it
    return query;
}

void VulkanBackend::EndCountedDraw(uint32_t query) {
    if (query == kNoQuery) return;
    vkCmdEndQuery(Cmd(), query_pool_, query);
    counted_.push_back({query, SamplesPerPixel()});
}

// the console counts its own pixels: the bound target's scale comes out
float VulkanBackend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1;
    return float(t->w) * float(t->h) / (float(t->gw) * float(t->gh)) * float(t->ms.samples);
}

// reports whose queries the GPU has finished, in order, written as the console's GPU writes them: time, count, then 0
// for done
void VulkanBackend::DeliverReports() {
    constexpr uint32_t kTime = 0;
    constexpr uint32_t kTimeHigh = 4;
    constexpr uint32_t kCount = 8;
    constexpr uint32_t kStatus = 12;
    uint64_t done = Completed();
    while (!reports_.empty()) {
        const Report& r = reports_.front();
        double pixels = 0;
        for (const Query& q : r.queries) {
            uint64_t n = 0;
            if (query_value_[q.index] > done) return;
            VkResult got = vkGetQueryPoolResults(device_, query_pool_, q.index, 1, sizeof(n), &n, sizeof(n),
                                                 VK_QUERY_RESULT_64_BIT);
            if (got != VK_SUCCESS) return;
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

// rs: the rects buffer, reused across targets; the instance drawing to t clears it, else one of its own
void VulkanBackend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<RECT>& rs) {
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
    float col[4] = {};
    uint8_t mask = 0;
    if (!t.depth) {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, Vulkan's colour write mask has the same order
        mask = uint8_t((c.flags & kClearTarget) >> 4);
    }
    std::vector<VkClearRect> cr;
    for (const RECT& r : rs) {
        if (r.right > r.left && r.bottom > r.top) cr.push_back({Rect(r), 0, 1});
    }
    t.drawn = true;
    if (cr.empty()) return;
    if (!t.depth && mask != kAllChannels) {
        ClearChannels(t, col, mask, cr);
        return;
    }
    VkClearAttachment ca{};
    if (t.depth) {
        ca.aspectMask = ((c.flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                        ((c.flags & kClearStencil) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        ca.clearValue.depthStencil = {1 - std::clamp(c.z, 0.0f, 1.0f), c.stencil & 0xFF};
    } else {
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        std::memcpy(ca.clearValue.color.float32, col, sizeof(col));
    }
    bool open = rendering_ && (open_color_ == &t.img || open_depth_ == &t.img);
    if (!open) {
        // all of a multisampled target cleared: what its image alone holds need not go into the samples first
        const VkRect2D& r = cr[0].rect;
        bool whole = cr.size() == 1 && r.offset.x == 0 && r.offset.y == 0 && r.extent.width == t.w &&
                     r.extent.height == t.h;
        bool all = !t.depth || ((c.flags & kClearZ) && (c.flags & kClearStencil));
        if (whole && all) t.ms_seen = t.img.writes;
        BeginTargets(t.depth ? nullptr : &t, t.depth ? &t : nullptr);
    }
    vkCmdClearAttachments(Cmd(), 1, &ca, uint32_t(cr.size()), cr.data());
}

// a quad per rect, scissored to it, writing only the channels in mask
void VulkanBackend::ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<VkClearRect>& cr) {
    VkPipeline p = EnsurePassPipeline({kClearHlsl, "vs", "psmain", t.img.format, false, mask});
    if (!p) return;
    BeginRendering(&t.img, nullptr);
    SetViewport(0, 0, float(t.w), float(t.h));
    const VkImageView none[kStages] = {};
    for (const VkClearRect& r : cr) {
        vkCmdSetScissor(Cmd(), 0, 1, &r.rect);
        DrawFullScreen(p, col, 4 * sizeof(float), none);
    }
}

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                          float z, uint32_t stencil) {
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
void VulkanBackend::Occlusion(const State& s, const float p[4 * kOcclusionRects]) {
    constexpr VkFormat kFormat = VK_FORMAT_R16G16_SFLOAT;  // kAoFormat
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
    if (!ao_[kAoTargets - 1].image || ao_[0].w != rt->w || ao_[0].h != rt->h) {
        for (Image& i : ao_) Retire(i);
        for (Image& i : ao_) {
            if (CreateImage({kFormat, rt->w, rt->h, kColorUsage}, i)) continue;
            for (Image& made : ao_) Retire(made);
            LOGE("vulkan: no %ux%u ambient occlusion target", rt->w, rt->h);
            return;
        }
    }
    if (cap_.file) {
        CapStep(s.rt);
        fprintf(cap_.file, "%04u occlusion rt %08X ds %08X\n", cap_.i++, s.rt.data, s.zs.data);
    }
    LOG_FIRST(1, "vulkan: ambient occlusion %s %ux%u, radius %.1f, projection %.4f %.4f, view z %.6f / (depth - %.8f)",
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
    PassDraw raw{kAoHlsl, "vs", p[6] == 1 ? "gtao" : "occlusion", &ao_[0], {&ds->img}, c, kAoConstants};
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
            LOGE("vulkan: ambient occlusion's pass for the gun and hands was not made: they are shaded as the world is");
        }
    }
    if (!held_drawn && !DrawPass(raw)) return;
    PassDraw across{kAoHlsl, "vs", "occlusion_blur", &ao_[1], {nullptr, &ao_[0]}, c, kAoConstants};
    across.scissor = &rect;
    c[kAoStepX] = 1;
    if (!DrawPass(across)) return;
    PassDraw down{kAoHlsl, "vs", "occlusion_apply", &rt->img, {nullptr, &ao_[1]}, c, kAoConstants};
    down.scissor = &rect;
    down.shade = true;
    c[kAoStepX] = 0;
    c[kAoStepY] = 1;
    if (sun) {
        // the same pass with the scene's depth at t0 and the picture's at t2
        PassDraw lit = down;
        lit.hlsl = AoHlsl(true, true).c_str();
        lit.ps_entry = "occlusion_apply_sun";
        lit.src[0] = &ds->img;
        lit.src[2] = &sun->img;
        lit.src[3] = SunKept();
        if (DrawPass(lit)) {
            rt->drawn = true;
            ao_frame_ = presents_, ao_ds_ = ds, ao_draws_ = dof_draws_;
            return;
        }
        sun_shade_failed_ = true;  // the plain pass from here on
        LOGE("vulkan: ambient occlusion cannot read the shadow picture's depth: it shades the same in sun and shade");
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
Image* VulkanBackend::ShadePattern() {
    if (shade_lut_state_ == 0) {
        shade_bake_ = std::async(std::launch::async, BakeCloudShade);
        shade_lut_state_ = 1;
    }
    if (shade_lut_state_ == 1 && shade_bake_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        std::vector<uint8_t> data = shade_bake_.get();
        const uint32_t n = kCloudBakeSize;
        if (data.size() == size_t(n) * n * 2 && CreateLookupImage(shade_lut_, VK_FORMAT_R8G8_UNORM, n, n, 2, data.data())) {
            shade_lut_state_ = 2;
            LOGR("vulkan: the clouds' shadow pattern is read from a picture made once, %ux%u", n, n);
        } else {
            shade_lut_state_ = 3;
            LOGE("vulkan: no picture for the clouds' shadow pattern: it is worked out for every pixel");
        }
    }
    return shade_lut_state_ == 2 ? &shade_lut_ : nullptr;
}

void VulkanBackend::CloudShade(const State& s, const float p[4 * kShadeRects]) {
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
    bool occluded = p[7] > 0.5f && after && ao_[1].image && ao_[1].w == rt->w && ao_[1].h == rt->h;
    // b1 of CloudShadeHlsl: the depth as Occlusion gives it, the rest as sent
    float zr = v.max_z - v.min_z;
    float past = float(1.0 - (double(v.min_z) + double(p[5]) * double(zr)));
    const float c[kAoConstants] = {p[0], p[1], p[2], p[3], p[4] * zr, past, p[20], p[21],
                                   float(rect.left), float(rect.top), float(rect.right - rect.left), float(rect.bottom - rect.top),
                                   p[6], occluded ? 1.0f : 0.0f, 0, 0,
                                   p[8], p[9], p[10], p[22], p[12], p[13], p[14], p[23], p[16], p[17], p[18], p[11],
                                   p[28], p[29], p[30], p[15], p[27], p[31], p[32], p[33],
                                   p[24], p[25], p[26], p[19]};
    Image* lut = ShadePattern();
    PassDraw pass{(lut ? read : computed).c_str(), "vs", "main", &rt->img,
                  {&ds->img, occluded ? &ao_[1] : nullptr, nullptr, lut}, c, kAoConstants};
    pass.scissor = &rect;
    pass.twice = true;
    bool drawn = DrawPass(pass);
    if (drawn) rt->drawn = true;
    if (shade_said_ != (drawn ? 1 : 2)) {
        shade_said_ = drawn ? 1 : 2;
        if (drawn) {
            LOGR("vulkan: the clouds' shadows are on, %ux%u (the most %.2f, the sky's colour %.2f %.2f %.2f)", rt->w, rt->h,
                 p[11], p[24], p[25], p[26]);
        } else {
            LOGE("vulkan: the clouds' shadows could not be drawn: their shader was not made");
        }
    }
}

// A title that draws the world, clears depth alone, draws the gun and clears depth again (g_dof's): the clear that
// ends the gun's scene is where the frame goes out of focus, the gun's depth still there and the HUD not yet drawn.
void VulkanBackend::DepthOfFieldStep(const State& s, uint32_t flags) {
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

void VulkanBackend::GunBlur(const State& s, float amount) {
    constexpr float kRadius = 0.011f;            // the widest blur, of the frame's height
    constexpr float kNear = 8.0f, kFar = 30.0f;  // near planes away: all of the blur, and none
    // a title's own end for the gun in hand (g_gun_reach), the start kept in proportion: one steady distance for a
    // gun, where reading the end off the picture made the blur jump as the gun kicked
    float end = g_gun_reach.load(std::memory_order_relaxed);
    end = end > 0 && std::isfinite(end) ? std::clamp(end, 2.0f, 400.0f) : kFar;
    float start = kNear * end / kFar;
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = EnsureTarget(s.zs, true);
    if (!rt || !ds || rt->w != ds->w || rt->h != ds->h || !Feedback(*rt)) return;
    float clear = g_gun_clear.load(std::memory_order_relaxed);
    clear = clear > 0 && std::isfinite(clear) ? std::min(clear, 2.0f) : 0.0f;
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, start, end,
                        float(rt->w) / float(rt->h), clear};
    if (DrawPass({kGunBlurHlsl, "vs", "gun_blur", &rt->img, {&rt->fb, &ds->img}, p, 8})) rt->drawn = true;
}

void VulkanBackend::DepthOfField(const State& s, float amount) {
    constexpr float kRadius = 0.014f;              // the widest blur, of the frame's height
    constexpr float kSharp = 0.30f, kWhole = 0.95f;  // half heights from the middle: sharp inside, all of the blur outside
    Target* rt = EnsureTarget(s.rt, false);
    if (!rt || !Feedback(*rt)) return;
    // the frame is shown as a picture of this shape whatever the target's own
    float aspect = app::ShownShape();
    const float p[8] = {1.0f / float(rt->w), 1.0f / float(rt->h), amount, float(rt->h) * kRadius, aspect, kSharp, kWhole};
    if (DrawPass({kDofHlsl, "vs", "dof", &rt->img, {&rt->fb}, p, 8})) rt->drawn = true;
}

// one Blit per rect: for formats or scales that differ
void VulkanBackend::CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l) {
    Transition(src_t.img, kReadOnly);
    BeginRendering(&dst_t.img, nullptr);
    // the source in the guest pixels the rects use
    float gw = src_t.gw * l.kx;
    float gh = src_t.gh * l.ky;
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
        float x = r.dx * dst_scale;
        float y = r.dy * dst_scale;
        float w = (r.x1 - r.x0) * dst_scale;
        float h = (r.y1 - r.y0) * dst_scale;
        // a Vulkan scissor starts inside the target
        RECT scissor{std::max(LONG(x), 0L), std::max(LONG(y), 0L), std::min(LONG(x + w), LONG(dst_t.w)),
                     std::min(LONG(y + h), LONG(dst_t.h))};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        SetViewport(x, y, w, h);
        SetScissor(scissor);
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        Blit(src_t.img.view, uv, {.alpha = true, .taps = taps, .mul = 1 / dst_t.range, .rtv = dst_t.fmt});
    }
    dst_t.drawn = true;
}

// one image copy per rect, clamped to both targets
void VulkanBackend::CopyByRegion(Target& src_t, Target& dst_t, const CopyList& l) {
    Transition(src_t.img, kCopySource);
    Transition(dst_t.img, kCopyDest);
    EndRendering();
    float dst_scale = float(dst_t.w) / dst_t.gw;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    std::vector<VkImageCopy> regions;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t left = 0;
        uint32_t top = 0;
        uint32_t right = std::min(src_t.w, dst_t.w);
        uint32_t bottom = std::min(src_t.h, dst_t.h);
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            left = ScaleUnsigned(r.left, dst_scale);
            top = ScaleUnsigned(r.top, dst_scale);
            right = std::min(ScaleUnsigned(r.right, dst_scale), src_t.w);
            bottom = std::min(ScaleUnsigned(r.bottom, dst_scale), src_t.h);
            dx = left;
            dy = top;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_scale);
                dy = ScaleUnsigned(p.y, dst_scale);
            }
        }
        if (right <= left || bottom <= top || dx >= dst_t.w || dy >= dst_t.h) continue;
        right = std::min(right, left + dst_t.w - dx);
        bottom = std::min(bottom, top + dst_t.h - dy);
        VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        regions.push_back({layer, {int32_t(left), int32_t(top), 0}, layer, {int32_t(dx), int32_t(dy), 0},
                           {right - left, bottom - top, 1}});
    }
    if (!regions.empty()) {
        vkCmdCopyImage(Cmd(), src_t.img.image, kCopySource, dst_t.img.image, kCopyDest, uint32_t(regions.size()),
                       regions.data());
    }
    dst_t.drawn = true;
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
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
        if (CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            if (Target* dst_t = FindTarget(dst, false)) UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points, .kx = src_kx, .ky = src_ky};
    if (src_t->fmt != dst_t->fmt || src_kx != 1 || src_ky != 1) {
        // formats or scales differ: drawn across
        CopyByDraw(*src_t, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, *dst_t, l);
    if (cap_.file) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_.i, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void VulkanBackend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    for (const CapTex& t : cap_tex_) {
        auto it = textures_.find(t.key);
        if (it == textures_.end()) continue;
        Tex& drawn = it->second.swap ? *it->second.swap : it->second;
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        CapSave(drawn.img, t.w, t.h, 1, name);
    }
    fclose(cap_.file);
    cap_.file = nullptr;
    cap_tex_.clear();
    LOGR("vulkan: frame captured to %s", cap_.dir.string().c_str());
}

// a factory made before Windows HDR was switched no longer tells
void VulkanBackend::DetectHdr() {
    HWND hwnd = static_cast<HWND>(app::Window());
    HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    bool front = GetForegroundWindow() == hwnd;
    bool back = front && !hdr_front_;
    hdr_front_ = front;
    if (factory_ && mon == hdr_mon_ && factory_->IsCurrent()) {
        // the window is back in front: the SDR content brightness slider in Windows' settings may have been moved
        if (back && hdr_display_) {
            paper_nits_ = SdrWhiteNits(mon);
            app::g_hdr_sdr_white.store(paper_nits_, std::memory_order_relaxed);
        }
        return;
    }
    hdr_mon_ = mon;
    if (!factory_ || !factory_->IsCurrent()) {
        factory_.Reset();
        CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_));
    }
    DXGI_OUTPUT_DESC1 desc{};
    bool found = factory_ && FindOutput(factory_.Get(), mon, desc);
    hdr_display_ = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    hdr_display_peak_ = found && desc.MaxLuminance > 0 && desc.MaxLuminance <= kMaxDisplayPeak ? desc.MaxLuminance : 0;
    paper_nits_ = SdrWhiteNits(mon);
    app::g_hdr_display.store(hdr_display_, std::memory_order_relaxed);
    app::g_hdr_display_peak.store(hdr_display_peak_, std::memory_order_relaxed);
    app::g_hdr_sdr_white.store(paper_nits_, std::memory_order_relaxed);
    LOGR("Display HDR: %s, SDR white %.0f nits, peak %.0f nits%s; the HDR setting is %s", hdr_display_ ? "on" : "off",
         paper_nits_, hdr_display_peak_ > 0 ? hdr_display_peak_ : kDefaultPeakNits,
         hdr_display_peak_ > 0 ? "" : " (not told)", app::Get().hdr ? "on" : "off");
}

void VulkanBackend::ResizeSwap() {
    RECT rc;
    GetClientRect(static_cast<HWND>(app::Window()), &rc);
    uint32_t w = uint32_t(std::max<LONG>(rc.right - rc.left, 0));
    uint32_t h = uint32_t(std::max<LONG>(rc.bottom - rc.top, 0));
    bool vsync = app::Get().vsync;
    minimized_ = !w || !h;
    if (minimized_) return;
    bool same = w == bb_w_ && h == bb_h_ && vsync == vsync_ && hdr_display_ == hdr_want_;
    if (swapchain_ && !swap_stale_ && same) return;
    CreateSwapChain(w, h, vsync, hdr_display_);
}

// the old swap chain goes once the GPU is idle; hdr: HDR10 where the window can show it, else SDR
bool VulkanBackend::CreateSwapChain(uint32_t w, uint32_t h, bool vsync, bool hdr) {
    vkDeviceWaitIdle(device_);
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!extent.width || !extent.height) {
        minimized_ = true;
        return false;
    }
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, formats.data());
    auto has = [&](VkFormat format, VkColorSpaceKHR space) {
        auto match = [&](const VkSurfaceFormatKHR& f) { return f.format == format && f.colorSpace == space; };
        return std::any_of(formats.begin(), formats.end(), match);
    };
    VkFormat hdr_format = Vk(kHdr10Format);
    bool hdr10 = hdr && colorspace_ext_ && has(hdr_format, VK_COLOR_SPACE_HDR10_ST2084_EXT);
    if (!hdr10 && !has(kSwapFormat, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)) {
        LOGE("vulkan: the window can't show BGRA");
        return false;
    }
    VkFormat format = hdr10 ? hdr_format : kSwapFormat;
    // on screen, queued, drawing and recording: GPU bound, Acquire never waits for a vblank flip
    uint32_t images = std::max(caps.minImageCount + 1, 4u);
    if (caps.maxImageCount) images = std::min(images, caps.maxImageCount);
    VkCompositeAlphaFlagBitsKHR composite = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & composite)) {
        composite = VkCompositeAlphaFlagBitsKHR(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha);
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = images;
    ci.imageFormat = format;
    ci.imageColorSpace = hdr10 ? VK_COLOR_SPACE_HDR10_ST2084_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = composite;
    ci.presentMode = PresentMode(vsync);
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = swapchain_;
    VkSwapchainKHR fresh = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(device_, &ci, nullptr, &fresh) != VK_SUCCESS) {
        LOGE("vulkan: no swap chain");
        return false;
    }
    DestroySwapImages();
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = fresh;
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    std::vector<VkImage> raw(n);
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, raw.data());
    for (VkImage image : raw) {
        Image i;
        i.image = image;
        i.format = format;
        i.w = extent.width;
        i.h = extent.height;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &vi, nullptr, &i.view);
        swap_images_.push_back(i);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        vkCreateSemaphore(device_, &si, nullptr, &s);
        rendered_.push_back(s);
    }
    bb_w_ = extent.width;
    bb_h_ = extent.height;
    app::g_window_shape.store(float(bb_w_) / float(bb_h_), std::memory_order_relaxed);
    vsync_ = vsync;
    hdr_want_ = hdr;
    hdr_out_ = hdr10;
    swap_stale_ = false;
    LOGR("vulkan: swap chain %ux%u, %u images, present mode %d", bb_w_, bb_h_, n, int(ci.presentMode));
    return true;
}

// tearing without vertical sync where the display allows it
VkPresentModeKHR VulkanBackend::PresentMode(bool vsync) {
    if (vsync) return VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &n, modes.data());
    for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
        if (std::find(modes.begin(), modes.end(), m) != modes.end()) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

void VulkanBackend::DestroySwapImages() {
    for (Image& i : swap_images_) vkDestroyImageView(device_, i.view, nullptr);
    swap_images_.clear();
    for (VkSemaphore s : rendered_) vkDestroySemaphore(device_, s, nullptr);
    rendered_.clear();
}

void VulkanBackend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    Alloc a = Upload(kRampBytes, 16);
    if (!a.cpu) return;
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
    UploadTransition(lut_, kCopyDest);
    VkBufferImageCopy c{a.offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {256, 1, 1}};
    vkCmdCopyBufferToImage(CurrentFrame().upload, a.buffer, lut_.image, kCopyDest, 1, &c);
    UploadTransition(lut_, kReadOnly);
}

// false when the swap chain is out of date: made again at the next present, this frame not shown
bool VulkanBackend::Acquire(VkSemaphore acquired, uint32_t& index) {
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, acquired, VK_NULL_HANDLE, &index);
    if (r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST) lost_ = true;
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

void VulkanBackend::DrawFrame(Target* t, uint32_t index) {
    Image* shown = t ? PrepareShownFrame(*t) : nullptr;
    if (shown) Transition(*shown, kReadOnly);
    Image& bb = swap_images_[index];
    // what the image held is not kept
    bb.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    // one screenshot at a time: the next waits for the last to be saved
    bool shot = !shot_.picture.buffer && g_screenshot.exchange(false);
    // the HDR setting: on an HDR10 swap chain the scene's highlights go past SDR white; off, or where that can't be
    // drawn, the whole picture is at SDR white
    bool set = app::Get().hdr;
    if (!set) hdr_failed_ = false;  // switched off and on again is another try
    bool stretched = hdr_out_ && set && !hdr_failed_;
    app::g_hdr_out.store(stretched, std::memory_order_relaxed);
    if (!stretched) DropHdrImages();
    if (hdr_out_) {
        // without its targets an HDR10 swap chain image stays black
        if (!EnsureOutTargets()) {
            ClearImage(bb);
        } else if (!stretched) {
            DrawHdr10Frame(shown, bb, shot);
        } else if (!DrawHdrFrame(t, shown, bb, shot)) {
            hdr_failed_ = true;
            LOGR("vulkan: the HDR picture could not be drawn: the picture is the SDR one");
            DrawHdr10Frame(shown, bb, shot);
        }
        Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        return;
    }
    if (shot) {
        DrawShotFrame(shown, bb);
        Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        return;
    }
    BeginRendering(&bb, nullptr);
    VkClearAttachment black{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
    black.clearValue.color.float32[3] = 1;
    VkClearRect all{{{0, 0}, {bb_w_, bb_h_}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &black, 1, &all);
    if (shown) BlitFrame(*shown);
    RenderUi();
    Transition(bb, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
}

// the frame and the panel targets at the swap chain's size
bool VulkanBackend::EnsureOutTargets() {
    if (out_[1].image && out_[1].w == bb_w_ && out_[1].h == bb_h_) return true;
    for (Image& o : out_) {
        Retire(o);
        if (!CreateImage({kSwapFormat, bb_w_, bb_h_, kColorUsage}, o)) return false;
    }
    return true;
}

// gpu::g_screenshot on an SDR swap chain: the window's picture drawn into an image of its own, which a copy for the
// CPU's side is taken of, and then shown as it is. A swap chain image is not read: the driver need not allow it
void VulkanBackend::DrawShotFrame(Image* shown, Image& bb) {
    Image pic;
    uint64_t bytes = uint64_t(bb_w_) * bb_h_ * 4;
    bool ok = CreateImage({kSwapFormat, bb_w_, bb_h_, kColorUsage}, pic) &&
              CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, shot_.picture);
    if (!ok) {
        DestroyBuffer(shot_.picture);
        LOGW("vulkan: no picture of the window for a screenshot");
    }
    Image& to = ok ? pic : bb;
    BeginRendering(&to, nullptr);
    VkClearAttachment black{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
    black.clearValue.color.float32[3] = 1;
    VkClearRect all{{{0, 0}, {bb_w_, bb_h_}}, 0, 1};
    vkCmdClearAttachments(Cmd(), 1, &black, 1, &all);
    if (shown) BlitFrame(*shown);
    RenderUi();
    if (ok) {
        CopyToBuffer(pic, shot_.picture, bb_w_, bb_h_);
        shot_.w = bb_w_;
        shot_.h = bb_h_;
        shot_.taken = true;
        Transition(pic, kReadOnly);
        SetBlitTarget(bb);
        float uv[4] = {0, 0, 1, 1};
        Blit(pic.view, uv, {});
    }
    Retire(pic);
}

// the copies a screenshot's frame took, once the GPU is past it: saved as the window's picture
void VulkanBackend::FinishScreenshot() {
    if (!shot_.picture.buffer || !shot_.value || shot_.value > Completed()) return;
    size_t bytes = size_t(shot_.w) * shot_.h * 4;
    std::vector<uint8_t> px(shot_.picture.mem.map, shot_.picture.mem.map + bytes);
    if (shot_.panel.buffer) {
        // an HDR10 frame: the panel, its colour multiplied by its alpha already, over the frame
        const uint8_t* u = shot_.panel.mem.map;
        for (size_t i = 0; i < bytes; i += 4) {
            uint32_t rest = 255 - u[i + 3];
            for (int c = 0; c < 3; c++) px[i + c] = uint8_t(std::min<uint32_t>(u[i + c] + (px[i + c] * rest + 127) / 255, 255));
        }
    }
    DestroyBuffer(shot_.picture);
    DestroyBuffer(shot_.panel);
    SaveWindowPicture(px, shot_.w, shot_.h);
    shot_ = {};
}

// gpu::SaveFrame: the frame about to be presented, filtered to the asked width, its rows cut out and made opaque
void VulkanBackend::SaveFrame(const Surface& front, const FrameSave& save) {
    Target* t = FindTarget(front, false);
    FrameSaveSize size = SaveSize(save);
    Image down;
    std::vector<uint8_t> px;
    bool read = t && Shrink(t->img, down, size.w, size.h, {.mul = t->range}) && ReadBack(down, size.w, size.h, px);
    Retire(down);
    if (!read) {
        LOGW("vulkan: no picture of the frame for %s", save.path.filename().string().c_str());
        return;
    }
    WriteFrameSave(save, px, "vulkan");
}

// the frame and the panel each into a target of their own, then both into the swap chain image at SDR white; shot: a
// copy of each is taken for a screenshot (a PNG holds an SDR picture)
void VulkanBackend::DrawHdr10Frame(Image* shown, Image& bb, bool shot) {
    VkPipeline p = EnsurePassPipeline({kSdrHdr10Hlsl, "vs", "psmain", bb.format});
    if (!p) return;
    for (Image& o : out_) ClearImage(o);
    SetBlitTarget(out_[0]);
    if (shown) BlitFrame(*shown);
    SetBlitTarget(out_[1]);
    RenderUi();
    if (shot) TakeShot();
    Transition(out_[0], kReadOnly);
    Transition(out_[1], kReadOnly);
    SetBlitTarget(bb);
    const VkImageView views[kStages] = {out_[0].view, out_[1].view};
    float c[4] = {paper_nits_};
    DrawFullScreen(p, c, sizeof(c), views);
}

// copies of the frame in out_[0] and the panel in out_[1] for a screenshot
void VulkanBackend::TakeShot() {
    uint64_t bytes = uint64_t(bb_w_) * bb_h_ * 4;
    if (CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, shot_.picture) &&
        CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, shot_.panel)) {
        CopyToBuffer(out_[0], shot_.picture, bb_w_, bb_h_);
        CopyToBuffer(out_[1], shot_.panel, bb_w_, bb_h_);
        shot_.w = bb_w_;
        shot_.h = bb_h_;
        shot_.taken = true;
    } else {
        DestroyBuffer(shot_.picture);
        LOGW("vulkan: no picture of the window for a screenshot");
    }
}

// The HDR setting's picture: the frame into a target of its own and the panel into out_[1], then both into the swap
// chain image (bb) as HDR10. Where the frame still is the 3D scene kept by HdrKeep, its highlights are stretched
// towards the peak; what was drawn over the scene since (the HUD), a frame with no scene (a menu, a movie, a loading
// screen) and the panel are at paper white. False, with nothing drawn, when it can't be made
bool VulkanBackend::DrawHdrFrame(Target* t, Image* shown, Image& bb, bool shot) {
    constexpr float kSame = 2.0f / 255, kSoft = 14.0f / 255;  // hdr_mix's: still the scene, and no longer
    VkFormat frame_format = Vk(kOutFrameFormat);
    VkPipeline last = EnsurePassPipeline({kHdrHlsl, "vs", "hdr10", bb.format});
    if (!last || !EnsurePassPipeline({kBlitHlsl, "vs", "psmain", frame_format})) return false;
    if (out_frame_.image && (out_frame_.w != bb_w_ || out_frame_.h != bb_h_)) Retire(out_frame_);
    if (!out_frame_.image && !CreateImage({frame_format, bb_w_, bb_h_, kColorUsage}, out_frame_)) {
        LOGE("vulkan: no %ux%u target for the HDR picture", bb_w_, bb_h_);
        return false;
    }
    bool mixed = false;
    if (t && shown && hdr_scene_live_ && hdr_scene_.image && hdr_scene_.w == t->w && hdr_scene_.h == t->h) {
        if (out_mix_.image && (out_mix_.w != t->w || out_mix_.h != t->h)) Retire(out_mix_);
        if (out_mix_.image || CreateImage({kSwapFormat, t->w, t->h, kColorUsage}, out_mix_)) {
            const float p[8] = {kSame, kSoft, float(t->w), float(t->h)};
            mixed = DrawPass({kHdrHlsl, "vs", "hdr_mix", &out_mix_, {shown, &hdr_scene_}, p, 8});
        }
        if (mixed) {
            shown = &out_mix_;
            Transition(out_mix_, kReadOnly);
        }
    }
    ClearImage(out_frame_);
    ClearImage(out_[1]);
    SetBlitTarget(out_frame_);
    // (without hdr_mix's alpha the blit writes 1: all of the frame is at paper white)
    if (shown) BlitFrame(*shown, mixed, kOutFrameFormat);
    if (shot) {
        // a PNG holds an SDR picture: the frame as an SDR window shows it, the panel put over it when it is saved
        ClearImage(out_[0]);
        SetBlitTarget(out_[0]);
        if (shown) BlitFrame(*shown);
    }
    SetBlitTarget(out_[1]);
    RenderUi();
    if (shot) TakeShot();
    Transition(out_frame_, kReadOnly);
    Transition(out_[1], kReadOnly);
    SetBlitTarget(bb);
    // paper white: the setting, else Windows' SDR content brightness; the peak: the setting, else the display's own
    HdrLevels l = HdrSettingLevels(paper_nits_, hdr_display_peak_);
    const float p[8] = {l.paper, l.peak, l.power, 0};
    const VkImageView views[kStages] = {out_frame_.view, out_[1].view};
    DrawFullScreen(last, p, sizeof(p), views);
    return true;
}

// the HDR setting's own images, when it is off or the swap chain is not HDR10
void VulkanBackend::DropHdrImages() {
    if (!out_frame_.image && !out_mix_.image && !hdr_scene_.image) return;
    for (Image* i : {&out_frame_, &out_mix_, &hdr_scene_}) Retire(*i);
    hdr_scene_kept_ = UINT64_MAX;
    hdr_scene_live_ = false;
}

// The HDR setting: the 3D scene is done, the world or the world and the gun (s its targets), and nothing is drawn
// over it yet. A copy is kept for the frame's end, where what has changed since is the HUD (DrawHdrFrame).
void VulkanBackend::HdrKeep(const State& s) {
    if (!app::g_hdr_out.load(std::memory_order_relaxed)) return;
    Target* rt = FindTarget(s.rt, false);
    if (!rt) return;
    if (hdr_scene_.image && (hdr_scene_.w != rt->w || hdr_scene_.h != rt->h || hdr_scene_.format != rt->img.format)) {
        Retire(hdr_scene_);
    }
    if (!hdr_scene_.image && !CreateImage({rt->img.format, rt->w, rt->h, kTextureUsage}, hdr_scene_)) return;
    Transition(rt->img, kCopySource);
    Transition(hdr_scene_, kCopyDest);
    EndRendering();
    VkImageSubresourceLayers layer{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageCopy c{layer, {0, 0, 0}, layer, {0, 0, 0}, {rt->w, rt->h, 1}};
    vkCmdCopyImage(Cmd(), rt->img.image, kCopySource, hdr_scene_.image, kCopyDest, 1, &c);
    Transition(hdr_scene_, kReadOnly);
    hdr_scene_kept_ = presents_;
}

// alpha: the frame's own alpha is written, else 1; rtv: the open target's format
void VulkanBackend::BlitFrame(Image& shown, bool alpha, DXGI_FORMAT rtv) {
    FramePlace at = PlaceFrame(float(bb_w_), float(bb_h_));
    SetViewport(at.x, at.y, at.w, at.h);
    SetScissor({0, 0, LONG(bb_w_), LONG(bb_h_)});
    Blit(shown.view, at.uv, {.gamma = gamma_, .alpha = alpha, .rtv = rtv});
}

// what the frame shows: the target, SMAA's blend of it when that is on
Image* VulkanBackend::PrepareShownFrame(Target& t) {
    if (app::Get().smaa && !g_smaa_off.load(std::memory_order_relaxed)) {
        if (Image* aa = Smaa(t.img, Vk(t.fmt), t.w, t.h)) return aa;
    }
    return &t.img;
}

// SMAA's blend of src, null when it can't run
Image* VulkanBackend::Smaa(Image& src, VkFormat fmt, uint32_t w, uint32_t h) {
    if (EnsureSmaaImages(fmt, w, h) && DrawSmaaPasses(src, SmaaHlsl().c_str())) return &smaa_[2];
    static bool told = false;  // report level: a release log drops LOG_FIRST's lines
    if (!told) LOGR("vulkan: SMAA is on but could not run: the frame is shown without it");
    told = true;
    return nullptr;
}

// SMAA's lookups (smaa_textures.h: area 160 x 560 in two channels, search 64 x 16 in one) and its own targets: edges,
// then blend weights, then the blended frame in the frame's format
bool VulkanBackend::EnsureSmaaImages(VkFormat fmt, uint32_t w, uint32_t h) {
    static_assert(sizeof(kSmaaArea) == 160 * 560 * 2);
    static_assert(sizeof(kSmaaSearch) == 64 * 16);
    if (!smaa_lut_[1].image) {
        if (!CreateLookupImage(smaa_lut_[0], VK_FORMAT_R8G8_UNORM, 160, 560, 2, kSmaaArea) ||
            !CreateLookupImage(smaa_lut_[1], VK_FORMAT_R8_UNORM, 64, 16, 1, kSmaaSearch)) {
            for (Image& i : smaa_lut_) Retire(i);
            return false;
        }
    }
    if (smaa_[2].image && smaa_[2].w == w && smaa_[2].h == h && smaa_[2].format == fmt) return true;
    const VkFormat f[kSmaaTargets] = {VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, fmt};
    for (Image& i : smaa_) Retire(i);
    for (int i = 0; i < kSmaaTargets; i++) {
        if (!CreateImage({f[i], w, h, kColorUsage}, smaa_[i])) {
            for (Image& made : smaa_) Retire(made);
            return false;
        }
    }
    LOGR("vulkan: SMAA on, %ux%u", w, h);
    return true;
}

// edges, blend weights, then the blend of src into smaa_[2]
bool VulkanBackend::DrawSmaaPasses(Image& src, const char* hlsl) {
    const float p[8] = {1.0f / smaa_[2].w, 1.0f / smaa_[2].h, float(smaa_[2].w), float(smaa_[2].h)};
    // edge detection discards where there is no edge, so the edges start clear each frame
    ClearImage(smaa_[0]);
    if (!DrawPass({hlsl, "vs_edges", "smaa_edges", &smaa_[0], {&src}, p, 8})) return false;
    ClearImage(smaa_[1]);
    if (!DrawPass({hlsl, "vs_weights", "smaa_weights", &smaa_[1], {&smaa_[0], &smaa_lut_[0], &smaa_lut_[1]}, p, 8})) {
        return false;
    }
    return DrawPass({hlsl, "vs_blend", "smaa_blend", &smaa_[2], {&src, &smaa_[1]}, p, 8});
}

void VulkanBackend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), Cmd());
}

void VulkanBackend::PresentImage(uint32_t index) {
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    VkResult r = vkQueuePresentKHR(queue_, &pi);
    if (r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
    if (r == VK_ERROR_DEVICE_LOST) lost_ = true;
}

// the frame slot after the GPU is done with what it held three presents ago
void VulkanBackend::ResetFrame() {
    Frame& f = CurrentFrame();
    WaitValue(f.value);
    RecycleFrame(f);
}

void VulkanBackend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            Retire(it->second.img);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void VulkanBackend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void VulkanBackend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    if (cap_.file) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture(cap_);
    }
    FinishScreenshot();
    if (auto save = TakeFrameSave()) SaveFrame(front, *save);
    DetectHdr();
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
        LOGR("vulkan: shadows from the picture's depth");
    }
    g_sun_depth_ok.store(sun_works_ && !sun_failed_, std::memory_order_relaxed);
    sun_on_ = sun_drawn_ = sun_view_on_ = sun_begun_ = false;
    dof_draws_ = 0;
    dof_stage_ = 0;
    if (ramp_dirty_) UploadGammaRamp();
    Frame& f = CurrentFrame();
    uint32_t index = 0;
    auto perf_swap = PerfClock::now();
    bool show = !minimized_ && swapchain_ && Acquire(f.acquired, index);
    g_perf.swap += PerfMs(perf_swap);
    if (show) DrawFrame(t, index);
    Presenting p{f.acquired, show ? rendered_[index] : VK_NULL_HANDLE};
    Submit(false, show ? &p : nullptr);
    present_value_[presents_ % (kFrames + 1)].store(value_);
    if (shot_.taken) shot_.value = value_;
    shot_.taken = false;
    if (show) {
        perf_swap = PerfClock::now();
        PresentImage(index);
        g_perf.swap += PerfMs(perf_swap);
    }

    DeliverReports();
    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    ResetFrame();
    ReleaseOldTextures();
    WarmTake();
    CountFps();
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void VulkanBackend::WaitGpuFrame(uint64_t n) { WaitValue(present_value_[n % (kFrames + 1)].load()); }

void VulkanBackend::ApplySettings() {
    if (texturedumper::Update()) ReleasePackTextures();
    float want = app::RenderScale(guest_h_);
    // a new pack setting, new pictures from the title or a new output size: every texture lets go of its old copy and
    // looks again before it draws
    uint32_t dump_gen = texturedumper::Generation(), override_ver = texture_override::Version();
    if (dump_gen != dump_gen_ || override_ver != override_ver_ || want != override_scale_) {
        if (override_ver != override_ver_ || want != override_scale_) {
            for (auto& entry : override_textures_) Retire(entry.second.second.img);
            override_textures_.clear();
        }
        dump_gen_ = dump_gen;
        override_ver_ = override_ver;
        override_scale_ = want;
        latch_gen_++;
    }
    uint32_t msaa = app::Get().msaa;
    float boost = g_boost.load(std::memory_order_relaxed);
    if (std::fabs(want - scale_) <= 1e-4f && msaa == msaa_set_ && boost == boost_set_) return;
    ReleaseTargets();
    scale_ = want;
    boost_set_ = boost;
    if (msaa != msaa_set_) {
        msaa_set_ = msaa;
        msaa_ = Samples(msaa_set_);
    }
}

// filters src into down, a w x h BGRA image made on first use, left as a copy source
bool VulkanBackend::Shrink(Image& src, Image& down, uint32_t w, uint32_t h, const ShrinkOptions& o) {
    g_perf.shrinks++;
    if (!down.image && !CreateImage({kSwapFormat, w, h, kColorUsage}, down)) return false;
    Transition(src, kReadOnly);
    SetBlitTarget(down);
    float uv[4] = {0, 0, 1, 1};
    Blit(src.view, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down, kCopySource);
    return true;
}

// the target as a guest sized BGRA copy source: itself, or down holding it shrunk; null on failure
Image* VulkanBackend::PrepareCopySource(Target& t, Image& down) {
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) return Shrink(t.img, down, t.gw, t.gh, {}) ? &down : nullptr;
    Transition(t.img, kCopySource);
    return &t.img;
}

// rows packed, then made visible to the CPU for when the submit is done
void VulkanBackend::CopyToBuffer(Image& src, const Buffer& b, uint32_t w, uint32_t h) {
    Transition(src, kCopySource);
    EndRendering();
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(Cmd(), src.image, kCopySource, b.buffer, 1, &c);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(Cmd(), &di);
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool VulkanBackend::ReadBack(Image& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    Buffer rb;
    if (!CreateBuffer(uint64_t(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, rb)) return false;
    CopyToBuffer(src, rb, w, h);
    Flush();
    out.assign(rb.mem.map, rb.mem.map + size_t(w) * h * 4);
    DestroyBuffer(rb);
    return true;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void VulkanBackend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    Target& t = it->second;
    Image down;
    Image* src = PrepareCopySource(t, down);
    std::vector<uint8_t> px;
    bool read = src && ReadBack(*src, t.gw, t.gh, px);
    Retire(down);
    if (!read) return;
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
void VulkanBackend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool VulkanBackend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = Completed();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.value[i] && l.value[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.value[i] > l.value[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) return false;
    if (l.value[best] > l.delivered) {
        const uint8_t* p = l.rb[best].mem.map;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.gw * 4, l.gw * 4);
        l.delivered = l.value[best];
    }
    return true;
}

// a slot set for another size: its buffers go with the frame
void VulkanBackend::ResetLate(Late& l, const Target& t) {
    for (Buffer& b : l.rb) Retire(b);
    Retire(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// src into the readback buffer of the slot, made on first use
void VulkanBackend::RecordLateCopy(Late& l, uint32_t slot, Image& src) {
    Buffer& rb = l.rb[slot];
    if (!rb.buffer && !CreateBuffer(uint64_t(l.gw) * l.gh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostRead, rb)) {
        return;
    }
    CopyToBuffer(src, rb, l.gw, l.gh);
    l.value[slot] = value_ + 1;  // the next Submit signals it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void VulkanBackend::RecordLate(uint32_t data) {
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
    uint32_t slot = l.next;
    if (l.value[slot] > Completed()) return;
    Image* src = PrepareCopySource(t, l.down);
    if (src) RecordLateCopy(l, slot, *src);
}

// src shrunk to w x h, colour times mul, as name.bmp
void VulkanBackend::CapSave(Image& src, uint32_t w, uint32_t h, float mul, const char* name) {
    Image down;
    std::vector<uint8_t> px;
    if (Shrink(src, down, w, h, {.mul = mul}) && ReadBack(down, w, h, px)) WriteBmp(cap_, name, px, w, h);
    Retire(down);
}

void VulkanBackend::CapSave(Target& t, const char* name) { CapSave(t.img, t.gw, t.gh, t.depth ? 1 : t.range, name); }

// the frame moves to another target: save the one it leaves
void VulkanBackend::CapStep(const Surface& rt) {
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

void VulkanBackend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }

// a running Vulkan renderer answers it; else an instance of its own looks, its instance functions left loaded for the
// next renderer to load over
bool VulkanSupported() {
    static const bool supported = [] {
        if (g_started > 0) return true;
        uint32_t version = 0;
        if (!LoadVulkan() || vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_3) {
            return false;
        }
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &ai;
        VkInstance instance = VK_NULL_HANDLE;
        if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return false;
        LoadInstanceFunctions(instance);
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance, &n, nullptr);
        std::vector<VkPhysicalDevice> devices(n);
        vkEnumeratePhysicalDevices(instance, &n, devices.data());
        bool any = false;
        for (VkPhysicalDevice pd : devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pd, &p);
            any |= Usable(pd, p);
        }
        vkDestroyInstance(instance, nullptr);
        LOGR("Vulkan: %s", any ? "supported" : "no device has what the renderer needs");
        return any;
    }();
    return supported;
}

}  // namespace gpu
