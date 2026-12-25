#pragma once
#include <cstddef>
#include <cstdint>
namespace igs {
struct Embedded { const char* name; const uint32_t* words; size_t bytes; };
extern const Embedded kEmbedded[];
extern const size_t kEmbeddedCount;
}
