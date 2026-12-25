#ifndef INSTANTGS_VIEWER
#include <stdexcept>
#include "cli/commands.h"
int igs::cmdView(const Args&) { throw std::runtime_error("this binary was built with -DINSTANTGS_VIEWER=OFF"); }
#endif
