// The few operating-system services that the standard library does not cover.
#pragma once
#include <filesystem>
namespace igs {
void initConsole();                       // line-wise stdout; UTF-8 output on Windows
int processId();
std::filesystem::path executableFolder(); // empty if unknown
std::filesystem::path homeFolder();       // empty if unknown
}
