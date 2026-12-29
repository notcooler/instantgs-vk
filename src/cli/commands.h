#pragma once
#include <string>
#include <vector>
namespace igs {
using Args = std::vector<std::string>;
int cmdTrain(const Args& a);     // train.py
int cmdRender(const Args& a);    // render.py
int cmdEval(const Args& a);      // full_eval.py
int cmdView(const Args& a);      // instantgs-viewer
int cmdExport(const Args& a);    // standard 3DGS PLY for other tools
int cmdBench(const Args& a);     // GPU self-check and benchmark
int cmdLpips(const Args& a);     // convert LPIPS weights
}
