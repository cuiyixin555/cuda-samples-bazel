#include "async_api.h"

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

constexpr std::size_t kDefaultElementCount = 16 * 1024 * 1024;

bool parse_element_count(const char* text, std::size_t* value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }

  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (errno != 0 || *end != '\0' ||
      parsed > std::numeric_limits<std::size_t>::max()) {
    return false;
  }

  *value = static_cast<std::size_t>(parsed);
  return *value != 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::size_t element_count = kDefaultElementCount;
  if (argc > 2) {
    std::cerr << "Usage: " << argv[0] << " [element_count]\n";
    return EXIT_FAILURE;
  }
  if (argc == 2 && !parse_element_count(argv[1], &element_count)) {
    std::cerr << "element_count must be a positive integer\n";
    return EXIT_FAILURE;
  }

  const bool passed = async_api::run_demo(element_count);
  std::cout << (passed ? "Test PASSED" : "Test FAILED") << '\n';
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
