#pragma once
#include <vector>
#include "data/dataset.h"
namespace igs {
// Brute-force double-precision renderer of one view, independent of the shaders: W*H*3 colours. For small models only
// (it visits every splat of every 16x8 tile at every pixel).
std::vector<double> renderReference(const HostModel& model, const GpuCamera& camera, const float background[3]);
}
