// the host side without a window: settings at their defaults, the run folder as the exe folder
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <thread>

#include "app/app.h"

namespace app {

Settings& Get() {
    static Settings s;
    return s;
}
Renderer DefaultRenderer() { return Renderer::D3D12; }
void Load() {}
void Save() {}
void ApplyDisplay() {}
Mode Desktop() { return {1280, 720}; }
Mode Output() { return Desktop(); }
float RenderScale(uint32_t) { return 1.0f; }
bool Widescreen() {
    float asked = g_asked_shape.load(std::memory_order_relaxed);
    return !(asked > 0.0f) || asked >= 1.5f;
}

float FrameAspect() { return kGame.frame_aspect ? kGame.frame_aspect() : Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f; }

std::filesystem::path ExeDir() {
    static const std::filesystem::path dir = std::filesystem::current_path();
    return dir;
}
int Instance() {
    static const int n = [] {
        const char* e = std::getenv("INSTANCE");
        return e ? std::atoi(e) : 0;
    }();
    return n;
}
void* Window() { return nullptr; }

bool OpenSplash() { return false; }
void SplashFirstFrame() {}
void CloseSplash() {}
void OpenGameWindow(bool) {}
bool StartHandover() { return false; }
bool HandingOver() { return false; }
void FinishHandover() {}

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void Pace(uint32_t) {}
void WaitForFocus() {}
void LimitNextFrame(uint32_t) {}
void LoadUiFont(std::vector<uint8_t>) {}
void LoadUiFont(PictureFont) {}

}  // namespace app
