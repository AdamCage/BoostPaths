// Optional observation buffer for the small numerical fixtures of stage 055.
// One serial fit at a time per thread. No file I/O and no model parameter changes.
#ifndef LIGHTGBM_BOOSTPATHS_TRACE_HPP_
#define LIGHTGBM_BOOSTPATHS_TRACE_HPP_

#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace LightGBM {
struct BoostPathsTrace {
  bool active = false;
  std::ostringstream stream;
  std::string result;

  void Start() {
    result.clear();
    stream.str("");
    stream.clear();
    stream.imbue(std::locale::classic());
    stream << std::setprecision(17);
    active = true;
  }

  const char* Finish() {
    active = false;
    result = stream.str();
    stream.str("");
    return result.c_str();
  }

  template <typename... Args>
  void Row(char event, const Args&... args) {
    if (!active) return;
    stream << event;
    int fields[] = {0, ((void)(stream << ',' << args), 0)...};
    (void)fields;
    stream << '\n';
  }
};

inline BoostPathsTrace& BPTrace() {
  static thread_local BoostPathsTrace instance;
  return instance;
}
}  // namespace LightGBM
#endif  // LIGHTGBM_BOOSTPATHS_TRACE_HPP_
