#include "core/platform.h"
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace igs {
#ifdef _WIN32

void initConsole() {
  static UINT code_page;  // the console outlives this process, so its setting is put back
  code_page = GetConsoleOutputCP();
  if (code_page && SetConsoleOutputCP(CP_UTF8)) std::atexit([] { SetConsoleOutputCP(code_page); });
  setvbuf(stdout, nullptr, _IONBF, 0);  // the C runtime has no line buffering
}

int processId() { return int(GetCurrentProcessId()); }

std::filesystem::path executableFolder() {
  std::wstring name(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, name.data(), DWORD(name.size()));
  if (!n || n >= name.size()) return {};
  name.resize(n);
  return std::filesystem::path(name).parent_path();
}

std::filesystem::path homeFolder() {
  const wchar_t* home = _wgetenv(L"USERPROFILE");
  return home ? std::filesystem::path(home) : std::filesystem::path();
}

#else

void initConsole() { setvbuf(stdout, nullptr, _IOLBF, 1 << 16); }

int processId() { return int(getpid()); }

std::filesystem::path executableFolder() {
  std::error_code ec;
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path() : exe.parent_path();
}

std::filesystem::path homeFolder() {
  const char* home = getenv("HOME");
  return home ? std::filesystem::path(home) : std::filesystem::path();
}

#endif
}  // namespace igs
