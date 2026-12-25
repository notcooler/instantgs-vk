// The command-line options of training as a table: one source for parsing, help and config.json.
#pragma once
#include <string>
#include <variant>
#include <vector>
#include "data/schedule.h"
namespace igs {
struct OptionSpec {
  const char* name;  // without "--"; also the config.json key
  const char* flag;  // short form or ""
  std::variant<std::string TrainOptions::*, int TrainOptions::*, double TrainOptions::*, bool TrainOptions::*,
               std::vector<int> TrainOptions::*, std::vector<double> TrainOptions::*> member;
};
constexpr int kSceneOptions = 6;               // the leading options that rendering accepts as well
const std::vector<OptionSpec>& optionSpecs();  // in upstream's order
// Applies the first `known` options of the table found in args and returns all other tokens in order.
std::vector<std::string> applyOptions(TrainOptions& out, const std::vector<std::string>& args, size_t known);
}
