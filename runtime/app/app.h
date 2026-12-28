#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "app/game_info.h"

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
    // what a player's controller port has plugged in: the keyboard and mouse, a controller, or both
    struct Port {
        bool keyboard = false;
        int pad = -1;  // controller slot 0-3, -1 for none
    };
    static constexpr int kPorts = 4;

    std::string monitor;  // a Monitor::device, empty for the primary
    DisplayMode display_mode = DisplayMode::Borderless;
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // of the output height
    uint32_t fps_cap = 60;           // 0 unlimited, kFpsCapRefresh the monitor's refresh rate
    bool fps_counter = false;        // drawn by the F10 panel, games with their own menu draw theirs
    uint32_t colour_blind = 0;       // 0 off, 1 protanopia, 2 deuteranopia, 3 tritanopia
    bool vsync = true;
    bool hdr_output = true;          // HDR10 on a display with Windows HDR on
    uint32_t msaa = 0;               // samples a pixel, 0 off
    bool smaa = false;               // SMAA over the finished frame
    uint32_t aniso = 0;              // 0 off
    Renderer renderer = DefaultRenderer();  // one that fails to start, or loses the GPU, gives way to the others
    bool custom_textures = true;     // images in textures\replacement\ beside the exe replace the game's
    bool dump_textures = false;      // each texture once into textures\dumps\ beside the exe
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    bool async_shaders = true;         // draws wait for new shaders off the render thread, settings file only
    bool pause_on_focus_loss = true;   // the game and its sound stop while the window is in the background
    uint32_t audio_output = 0;         // audio::kOutputAuto, Stereo, Surround or Mono
    Port players[kPorts] = {{true, 0}, {false, 1}, {false, 2}, {false, 3}};  // guest ports 0 to 3
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
};

Settings& Get();
void Load();
void Save();
bool GameKeepsPlayers();  // GameInfo::save writes player1 itself: the runtime then leaves the ports alone
int KeyboardPort();       // the port the settings give the keyboard and mouse, -1 for none
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
void ApplyDisplay();  // any thread
struct Mode {
    uint32_t width, height;
};
Mode Desktop();
Mode Output();
Mode CachedOutput();  // Output, cheap enough to ask every frame
struct Monitor {
    std::string device;  // \\.\DISPLAY1
    int number;          // Windows' own number for it
    Mode desktop;
    bool primary;
};
std::vector<Monitor> Monitors();               // the connected ones in number order, never empty
void* FindMonitor(const std::string& device);  // HMONITOR, the primary for empty or an unplugged one
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV.
// A title with a setting of its own for the picture's shape tells it in g_asked_shape (width over height, 0 for none),
// which then decides instead of the output: under 3:2 a 4:3 TV, else a widescreen one.
inline std::atomic<float> g_asked_shape{0.0f};
bool Widescreen();
// the window's own shape (width over height), for the title to read, 0 until there is one
inline std::atomic<float> g_window_shape{0.0f};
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

// the title's thread, once per presented frame: the shape it is shown at, GameInfo::frame_aspect, else the console's
// 16:9 or 4:3
float FrameAspect();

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

// ui_font.cpp: the game's own .ttf for ImGui, sized for the screen. At boot, before a renderer takes ImGui's texture;
// none keeps ImGui's
void LoadUiFont(std::vector<uint8_t> ttf);
void LoadUiFont(PictureFont font);
float PanelTextPixels(float screen_height);

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// sleeps out the rest of the frame for the fps cap; the rate the title asks Direct3D for, 0 when not known
void Pace(uint32_t title_rate = 0);
// the next Pace holds that frame to at most fps, for titles that show one movie frame a frame
void LimitNextFrame(uint32_t fps);
void WaitForFocus();  // the title's thread, before a present: pause_on_focus_loss

}  // namespace app
