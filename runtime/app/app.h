#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

// the host side: window, settings
namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };
inline constexpr uint32_t kFpsCapRefresh = 1;  // fps_cap: the monitor's refresh rate

// what draws the frame
enum class Renderer : uint32_t { D3D11, D3D12, Vulkan };
inline const char* RendererName(Renderer r) {
    if (r == Renderer::D3D11) return "Direct3D 11";
    return r == Renderer::Vulkan ? "Vulkan" : "Direct3D 12";
}
Renderer DefaultRenderer();  // Vulkan on Wine and Proton, Direct3D 12 where it runs, else Direct3D 11

struct Settings {
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // of the output height
    uint32_t fps_cap = 60;           // 0 unlimited, kFpsCapRefresh the monitor's refresh rate
    bool vsync = true;
    uint32_t aniso = 0;              // 0 as the game asks
    uint32_t msaa = 0;               // samples a pixel of the scene: 0 off, 2, 4 or 8
    bool smaa = false;               // SMAA over the finished frame
    Renderer renderer = DefaultRenderer();  // one that fails to start, or loses the GPU, gives way to the others
    bool custom_textures = true;     // images in textures\replacement\ beside the exe replace the game's
    bool dump_textures = false;      // each texture once into textures\dumps\ beside the exe
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    // audio::kOutputAuto (0), Stereo, Surround or Mono. Stereo unless asked: the mix this port has always played;
    // automatic would switch a PC with 5.1 speakers to the console's surround mix
    uint32_t audio_output = 1;
    // HDR10 output, on a display Windows has HDR switched on for (on any other the picture is the SDR one as ever)
    bool hdr = false;
    uint32_t hdr_peak = 0;    // the display's brightest white in nits; 0 is what the display reports
    uint32_t hdr_paper = 0;   // white of the menus, the HUD and the picture's SDR range in nits; 0 is Windows' own
                              // "SDR content brightness"
    uint32_t hdr_black = 10;  // shadows: 10 as they are, under it darker, over it lighter, 0 to 20
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
};

Settings& Get();
void Load();
void Save();
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
void ApplyDisplay();  // any thread
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
Mode Output();
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV.
// A title with a setting of its own for the picture's shape tells it in g_asked_shape (width over height, 0 for none),
// which then decides instead of the output: under 3:2 a 4:3 TV, else a widescreen one.
inline std::atomic<float> g_asked_shape{0.0f};
bool Widescreen();
// The shape (width over height) of the picture the frame is shown as: 16:9 on a widescreen output, 4:3 on another.
// A title that draws its frame for a window of another shape asks for that shape (g_frame_shape, 0 for none; 3:2 at
// the least), and the frame is then shown as a picture of it: a window of that shape is filled, another has bars.
// The window's own shape is here for the title to read, 0 until there is one.
inline std::atomic<float> g_window_shape{0.0f}, g_frame_shape{0.0f};
inline float ShownShape() {
    if (!Widescreen()) return 4.0f / 3.0f;
    float frame = g_frame_shape.load(std::memory_order_relaxed);
    return frame > 0.0f ? std::max(1.5f, frame) : 16.0f / 9.0f;
}
// The part of the frame that is shown: a title whose menus sit in a band of the frame, with black above and below,
// shows only the band. top and bottom are fractions of the frame's height (0 and 1: all of it, as ever). The band
// keeps its shape (the frame is a 4:3 picture): on a window less wide than the band, up to `side` of the frame's
// width is left out at each side to fill it, then it is stretched by up to `stretch` (0.1: a tenth), and bars make
// up the rest; on a wider one, the stretch and bars beside.
inline std::atomic<float> g_frame_band_top{0.0f}, g_frame_band_bottom{1.0f}, g_frame_band_side{0.0f};
inline std::atomic<float> g_frame_band_stretch{0.0f};
inline void SetFrameBand(float top, float bottom, float side = 0.0f, float stretch = 0.0f) {
    bool ok = top >= 0.0f && bottom <= 1.0f && bottom - top > 0.1f && side >= 0.0f && side < 0.4f && stretch >= 0.0f;
    g_frame_band_stretch.store(ok ? stretch : 0.0f, std::memory_order_relaxed);
    g_frame_band_top.store(ok ? top : 0.0f, std::memory_order_relaxed);
    g_frame_band_bottom.store(ok ? bottom : 1.0f, std::memory_order_relaxed);
    g_frame_band_side.store(ok ? side : 0.0f, std::memory_order_relaxed);
}
struct FrameView {
    float x, y, w, h;      // where in the window (width by height) the part is shown
    float u, v, uw, vh;    // the part: its corner and size as fractions of the frame
};
// false when the whole frame is shown (no band set)
inline bool FrameBandView(float width, float height, FrameView& out) {
    float top = g_frame_band_top.load(std::memory_order_relaxed);
    float bottom = g_frame_band_bottom.load(std::memory_order_relaxed);
    if ((top <= 0.0f && bottom >= 1.0f) || width <= 0.0f || height <= 0.0f) return false;
    float shape = (4.0f / 3.0f) / (bottom - top), window = width / height;
    float cut = 0.0f;
    if (window < shape) {
        float most = g_frame_band_side.load(std::memory_order_relaxed);
        cut = (1.0f - window / shape) / 2.0f;
        if (cut > most) cut = most;
    }
    shape *= 1.0f - 2.0f * cut;
    float stretch = 1.0f + g_frame_band_stretch.load(std::memory_order_relaxed);
    if (window < shape) {
        out.w = width;
        out.h = width / shape * stretch;
        if (out.h > height) out.h = height;
    } else {
        out.h = height;
        out.w = height * shape * stretch;
        if (out.w > width) out.w = width;
    }
    out.x = (width - out.w) / 2.0f, out.y = (height - out.h) / 2.0f;
    out.u = cut, out.v = top, out.uw = 1.0f - 2.0f * cut, out.vh = bottom - top;
    return true;
}

// HDR: what the renderer found, for a title's menu to tell. The window's display has Windows HDR on; the frame is
// going out as HDR10; the peak the display reports and Windows' SDR content brightness, in nits (0 not known).
inline std::atomic<bool> g_hdr_display{false}, g_hdr_out{false};
inline std::atomic<float> g_hdr_display_peak{0.0f}, g_hdr_sdr_white{0.0f};
inline constexpr uint32_t kHdrBlackLevels = 20;  // Settings::hdr_black's most

std::filesystem::path ExeDir();
// the game in assets (game_files.cpp): its folder and this executable's xbe, from the extracted files or a disc
// image (.iso), which it mounts as D:; false after telling the player what is missing
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xbe;
};
bool FindGame(GameFiles& game);
std::string Sha1(const std::vector<uint8_t>& data);  // lower case hex
// the recompiled code, <exe>.dll, built from the game in assets when missing or out of date (game_code.cpp) and
// loaded; false after telling the player why the game cannot start, or when they chose not to start it yet
bool PrepareGameCode(const GameFiles& game);
int Instance();  // --instance N on the command line, 0 without: a second copy on this PC for system link tests
void* Window();  // HWND
// boot splash: GameInfo::splash .bmp or .png beside the exe, up before the game window
bool OpenSplash();        // window thread, at launch; false without one, and the game window opens at once
void SplashFirstFrame();  // the game's first Swap: waits out the splash's minimum, then opens the game window
void CloseSplash();       // window thread
void OpenGameWindow(bool apply = true);  // any thread but the window thread's; returns once the window is up
// relaunched: the previous instance keeps its window up until this one has shown its first frames (handover.cpp)
bool StartHandover();   // window thread, at launch; true: the game window starts hidden
bool HandingOver();
void FinishHandover();  // any thread but the window thread's: opens the game window, lets the old instance go

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// what the game repo defines once
struct Option {  // a setting in the settings file, flag or value
    const char* key;
    bool* flag;
    uint32_t* value;
};
struct GameInfo {
    const wchar_t* title;        // window and splash
    const wchar_t* short_title;  // message boxes
    const wchar_t* name;         // window classes, crash dumps, handover event
    const char* log;             // log prefix
    const char* settings;        // settings file beside the exe
    const wchar_t* splash;       // .bmp or .png beside the exe
    const wchar_t* missing;      // message when neither the game files nor a disc image are found
    std::vector<std::pair<const char*, const char*>> images;  // xbe file name, executable name
    std::vector<Option> options;
    // the settings file's toml::table, for what options cannot hold
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();                // after the settings load, before the window and boot
    void (*loaded)();              // image in memory, before its entry runs
    void (*window)(void* hwnd);    // the game window is up, before boot
    // window thread, each message after ImGui's; true returns result instead of the host's handling
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);        // each frame inside the ImGui frame, UiLock held
    void (*pad)(int port, input::Pad& pad);  // a polled pad before the game gets it
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    // xbe file name, SHA-1: other releases the executable runs, each from its own [xbe] named config
    std::vector<std::pair<const char*, const char*>> releases;
};
extern const GameInfo kGame;

// sleeps out the rest of the frame for the fps cap
void Pace();
// the next Pace holds that frame to at most fps, for titles that show one movie frame a frame
void LimitNextFrame(uint32_t fps);

}  // namespace app
