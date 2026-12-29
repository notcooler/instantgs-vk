// The module of a decode worker (web/app/decode-worker.ts): the native photo loading, for bytes in memory.
#include <emscripten.h>
#include <new>
#include "data/dataset.h"

namespace {
igs::Image image;
std::string error;
}

extern "C" {
// Decodes, undistorts and resizes a file. lens: null, or fx, fy, cx, cy, k1, k2, p1, p2, width, height, zoom.
// Returns width * height * 3 bytes that stay valid until the next call, or null: then decodeError tells why.
EMSCRIPTEN_KEEPALIVE const uint8_t* decodePhoto(const uint8_t* file, size_t bytes, const char* name, int resolution,
                                                const double* lens) {
  image = {};
  try {
    igs::Lens l;
    if (lens) l = {true, lens[0], lens[1], lens[2], lens[3], lens[4], lens[5], lens[6], lens[7], int(lens[8]),
                   int(lens[9]), lens[10]};
    image = igs::decodeImage({file, bytes}, name, resolution, l);
    return image.rgb.data();
  } catch (const std::bad_alloc&) {
    error = std::string(name) + ": not enough memory to decode this photo";
  } catch (const std::exception& e) {
    error = e.what();
  }
  return nullptr;
}
EMSCRIPTEN_KEEPALIVE int decodedWidth() { return image.width; }
EMSCRIPTEN_KEEPALIVE int decodedHeight() { return image.height; }
EMSCRIPTEN_KEEPALIVE const char* decodeError() { return error.c_str(); }
}
