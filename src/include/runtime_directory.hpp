#pragma once

#include <filesystem>
#include <iostream>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#include <string>
#endif

namespace gravity
{
// Keep input, shaders and generated CSVs together, even when launched outside VS.
inline bool use_executable_directory()
{
    std::error_code error;
    std::filesystem::path executable;
#ifdef _WIN32
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;)
    {
        const DWORD size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (size == 0)
        {
            error = std::error_code(GetLastError(), std::system_category());
            break;
        }
        if (size < buffer.size())
        {
            buffer.resize(size);
            executable = buffer;
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
#else
    executable = std::filesystem::read_symlink("/proc/self/exe", error);
#endif
    if (!error)
        std::filesystem::current_path(executable.parent_path(), error);
    if (error)
        std::cerr << "Cannot use executable directory: " << error.message() << '\n';
    return !error;
}
} // namespace gravity
