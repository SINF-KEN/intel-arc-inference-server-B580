// The buffers of a group of prompt-pass launches (runtime/prefill/group_args.h): a pointer two launches take is refused
// unless the group shares it. Host only.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "check.h"
#include "runtime/prefill/group_args.h"

int main() {
  runtime::prefill::GroupArgs g;
  float a[2], b[2], w[2], c[2];
  const auto add = [&](std::vector<const void*> ptrs) { return g.add(ptrs); };

  g.begin({});
  CHECK(add({a, b, a}) == nullptr);        // one launch may take a buffer twice
  CHECK(add({c, nullptr}) == nullptr);
  CHECK(add({nullptr, w}) == nullptr);     // null arguments are no buffer
  CHECK(add({b}) == b);                    // the first launch's
  CHECK(add({a + 1}) == nullptr);          // another offset counts as another buffer

  const std::vector<const void*> shared{w};
  g.begin(shared);                         // a new group forgets the last one's buffers
  CHECK(add({w, a}) == nullptr);
  CHECK(add({w, b}) == nullptr);
  CHECK(add({w, a}) == a);

  g.begin({});                             // and its shared ones
  CHECK(add({w}) == nullptr);
  CHECK(add({w}) == w);
  std::printf("group_args_test OK\n");
  return 0;
}
