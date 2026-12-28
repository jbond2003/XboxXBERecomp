#pragma once
// harness only, before every host file: the wide character calls of Windows' C library the portable files make
#include <cstdio>
#include <cstdlib>

inline std::FILE* _wfopen(const char* path, const wchar_t* mode) {
    char narrow[8] = {};
    for (int i = 0; i < 7 && mode[i]; i++) narrow[i] = char(mode[i]);
    return std::fopen(path, narrow);
}
inline const wchar_t* _wgetenv(const wchar_t*) { return nullptr; }
