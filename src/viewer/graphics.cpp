#include "viewer/graphics.h"

#include <algorithm>

#include "viewer/renderer.h"

namespace igs::viewer {
namespace {

struct FrameParams {               // shaders/viewer/frame.glsl
  Addr cloud, cameras, xyz, dc, scaling, rotation, splats;
  float view[16], projection[4], pixel[2];
  float point_size, ellipsoid_scale, camera_scale;
  uint32_t width;
};

struct Vertex {
  float xyz[3], rgb[3];
};
static_assert(sizeof(Point) == sizeof(Vertex));

VkPipeline makePipeline(Context& ctx, const char* vert, const char* frag, VkPrimitiveTopology topology, bool depth_test,
                        VkFormat format) {
  VkPipelineShaderStageCreateInfo stages[2]{};
  const char* files[] = {vert, frag};
  for (int i = 0; i < 2; ++i) {
    stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
    stages[i].module = ctx.shaderModule(files[i]);
    stages[i].pName = "main";
  }
  VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = topology;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.lineWidth = 1.f;
  VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  depth.depthTestEnable = depth.depthWriteEnable = depth_test;
  depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  VkPipelineColorBlendAttachmentState color{};
  color.colorWriteMask = 0xf;
  VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blend.attachmentCount = 1;
  blend.pAttachments = &color;
  const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = states;
  VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rendering.colorAttachmentCount = 1;
  rendering.pColorAttachmentFormats = &format;
  rendering.depthAttachmentFormat = kDepthFormat;
  VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
  ci.stageCount = 2;
  ci.pStages = stages;
  ci.pVertexInputState = &vertex;
  ci.pInputAssemblyState = &assembly;
  ci.pViewportState = &viewport;
  ci.pRasterizationState = &raster;
  ci.pMultisampleState = &samples;
  ci.pDepthStencilState = &depth;
  ci.pColorBlendState = &blend;
  ci.pDynamicState = &dynamic;
  ci.layout = ctx.layout;
  VkPipeline result = VK_NULL_HANDLE;
  const VkResult r = vkCreateGraphicsPipelines(ctx.device, ctx.cache, 1, &ci, nullptr, &result);
  for (auto& stage : stages) vkDestroyShaderModule(ctx.device, stage.module, nullptr);
  vkCheck(r, "vkCreateGraphicsPipelines");
  return result;
}

// Eight lines; rgb is each end's offset from the camera centre at unit depth.
void appendFrustum(std::vector<Vertex>& out, const CameraEntry& camera) {
  Vertex corners[5]{};
  for (int i = 0; i < 5; ++i) {
    const double x = (i == 1 || i == 2 ? 1 : -1) * camera.width / (2 * camera.fx);
    const double y = (i >= 2 ? 1 : -1) * camera.height / (2 * camera.fy);
    for (int k = 0; k < 3; ++k) {
      corners[i].xyz[k] = float(camera.position[k]);
      const double* row = camera.rotation.data() + k * 3;
      if (i != 4) corners[i].rgb[k] = float(row[0] * x + row[1] * y + row[2]);
    }
  }
  for (int i = 0; i < 4; ++i)
    for (int c : {4, i, i, (i + 1) % 4}) out.push_back(corners[c]);
}

}  // namespace

const size_t Graphics::kParamBytes = sizeof(FrameParams);

Graphics::Graphics(Context& ctx, const ModelFolder& model, const Renderer& renderer, const std::vector<Point>& points)
    : ctx_(ctx), model_(model), renderer_(renderer), points_(points) {}

Graphics::~Graphics() {
  for (VkPipeline p : pipelines_) vkDestroyPipeline(ctx_.device, p, nullptr);
}

void Graphics::prepare(const GraphicsFrame& frame, VkFormat format) {
  const auto need = [&](Layer layer, const char* vert, const char* frag, VkPrimitiveTopology topology) {
    if (!pipelines_[layer]) pipelines_[layer] = makePipeline(ctx_, vert, frag, topology, layer != Splats, format);
  };
  if (frame.mode == GraphicsMode::Splats)
    need(Splats, "viewer/splats.vert", "viewer/splats.frag", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
  if (frame.mode == GraphicsMode::Points) {
    need(Cloud, "viewer/point.vert", "viewer/color.frag", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    if (!cloud_ && !points_.empty()) cloud_ = ctx_.bufferFrom(points_);
  }
  if (frame.mode == GraphicsMode::Ellipsoids)
    need(Ellipsoids, "viewer/ellipsoid.vert", "viewer/ellipsoid.frag", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
  if (frame.show_cameras) {
    need(Cameras, "viewer/camera.vert", "viewer/color.frag", VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
    if (!cameras_) {
      std::vector<Vertex> lines;
      for (const auto& camera : model_.train_cameras) appendFrustum(lines, camera);
      cameras_ = ctx_.bufferFrom(lines);
    }
  }
}

void Graphics::record(VkCommandBuffer cb, const GraphicsFrame& frame, VkExtent2D size, const Buffer& params,
                      Addr splats) {
  const Model& m = renderer_.model();
  const float* p = frame.camera.projection;
  FrameParams u{cloud_, cameras_, m.g.xyz, m.g.dc, renderer_.savedScaling(), m.g.rotation, splats,
                {}, {p[0], p[5], p[10], p[14]}, {2.f / size.width, 2.f / size.height},
                frame.point_size, frame.ellipsoid_scale, float(0.03 * model_.cameras_extent), size.width};
  std::copy_n(frame.camera.view, 16, u.view);
  *params.as<FrameParams>() = u;

  const VkViewport viewport{0, 0, float(size.width), float(size.height), 0, 1};
  const VkRect2D area{{0, 0}, size};
  vkCmdSetViewport(cb, 0, 1, &viewport);
  vkCmdSetScissor(cb, 0, 1, &area);
  vkCmdPushConstants(cb, ctx_.layout, VK_SHADER_STAGE_ALL, 0, 8, &params.addr);
  const auto draw = [&](Layer layer, size_t vertices, size_t instances) {
    if (!vertices || !instances) return;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines_[layer]);
    vkCmdDraw(cb, uint32_t(vertices), uint32_t(instances), 0, 0);
  };
  if (frame.mode == GraphicsMode::Splats) draw(Splats, 3, 1);
  if (frame.mode == GraphicsMode::Points) draw(Cloud, 4, points_.size());
  if (frame.mode == GraphicsMode::Ellipsoids) draw(Ellipsoids, 4, m.count);
  if (frame.show_cameras) draw(Cameras, 16 * model_.train_cameras.size(), 1);
}

}  // namespace igs::viewer
