#include "viewer/renderer.h"

#include <algorithm>
#include <cmath>

namespace igs::viewer {

Renderer::Renderer(Context& ctx, const ModelFolder& folder, const HostModel& host)
    : ctx_(ctx), raster_(ctx), mult_(float(folder.compact_box_mult)), extent_(float(folder.cameras_extent)),
      background_(folder.background) {
  uploadModel(ctx, host, model_);
  model_.count = uint32_t(host.count);
  saved_scaling_ = ctx.bufferFrom(host.scaling);
  for (Slot& slot : slots_) {
    slot.gate = ctx.buffer(sizeof(Gate), Mem::Readback);
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    vkCheck(vkCreateQueryPool(ctx.device, &qi, nullptr, &slot.queries), "vkCreateQueryPool");
  }
}

Renderer::~Renderer() {
  vkDeviceWaitIdle(ctx_.device);
  for (Slot& slot : slots_) vkDestroyQueryPool(ctx_.device, slot.queries, nullptr);
}

void Renderer::render(int index, const SplatRequest& request) {
  Slot& slot = slots_[index];
  slot.request = request;
  draw(slot, false);
}

void Renderer::draw(Slot& slot, bool clear_gate) {
  const auto& [camera, width, height, scale] = slot.request;
  const VkDeviceSize bytes = VkDeviceSize(width) * height * 4;
  if (slot.image.size < bytes) slot.image = ctx_.buffer(bytes);
  if (model_.count) raster_.reserve(model_.count, 1, width, height, false);

  Cmd& cmd = ctx_.begin();
  vkCmdResetQueryPool(cmd.cb, slot.queries, 0, 2);
  if (clear_gate) {
    raster_.clearGate(cmd);
    cmd.barrier();
  }
  if (scale != current_scale_ && model_.count) {
    struct { Addr source, result; uint32_t count; float delta; } p{saved_scaling_, model_.g.scaling, 3 * model_.count,
                                                                  std::log(scale)};
    const uint32_t groups_needed = groups(p.count, 256);
    cmd.dispatch("viewer/adjust_scale", p, std::min(groups_needed, 65535u), groups(groups_needed, 65535));
    cmd.barrier();
  }
  current_scale_ = scale;
  vkCmdWriteTimestamp2(cmd.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 0);
  struct { Addr color, result; uint32_t width, height, empty; float background[3]; } p{
      0, slot.image, uint32_t(width), uint32_t(height), model_.count == 0,
      {background_[0], background_[1], background_[2]}};
  if (model_.count) {
    RasterInput in;
    in.model = &model_;
    GpuCamera gpu{};
    std::copy_n(camera.view, 16, gpu.view);
    std::copy_n(camera.campos, 3, gpu.campos);
    gpu.tan_fovx = camera.tan_fovx;
    gpu.tan_fovy = camera.tan_fovy;
    gpu.width = width;
    gpu.height = height;
    in.cameras = {gpu};
    in.sh_degree = 3;
    in.compact_box_mult = mult_;
    in.extent = extent_;
    std::copy_n(background_.data(), 3, in.background);
    raster_.forward(cmd, in);
    cmd.barrier();
    p.color = raster_.frame().color;
  }
  cmd.dispatch("viewer/resolve", p, groups(width, 8), groups(height, 8));
  cmd.barrier();
  vkCmdWriteTimestamp2(cmd.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 1);
  cmd.copy(raster_.gate(), slot.gate, sizeof(Gate));
  slot.value = ctx_.submit(cmd);
}

bool Renderer::resolve(int index) {
  Slot& slot = slots_[index];
  bool redrawn = false;
  for (int attempt = 0;; ++attempt) {
    ctx_.wait(slot.value);
    const Gate gate = *slot.gate.as<Gate>();
    if (!model_.count || !gate.overflow) break;
    if (attempt == 8) throw std::runtime_error("the pair count of a frame keeps exceeding its capacity");
    // The latch is sticky, so a draw queued behind the one that overflowed also gets here; its pairs may already fit.
    ctx_.waitIdle();
    if (gate.pairs > raster_.pairCapacity()) raster_.growPairs(gate.pairs);
    draw(slot, true);
    redrawn = true;
  }
  uint64_t t[2] = {};
  slot.ms = -1;
  if (vkGetQueryPoolResults(ctx_.device, slot.queries, 0, 2, sizeof t, t, 8,
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
    slot.ms = double(t[1] - t[0]) * ctx_.props.limits.timestampPeriod * 1e-6;
  return redrawn;
}

}  // namespace igs::viewer
