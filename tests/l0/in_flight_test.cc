// l0/in_flight.h, the rule Queue::execute holds every engine to: a command list is submitted again only once somebody
// waited for its last submission or for a later one of the same queue. No card.
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "l0/in_flight.h"

namespace {
using Lists = std::vector<const void*>;

bool refused(l0::ListsInFlight& f, const Lists& lists) {
  try {
    f.check(lists);
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}
}  // namespace

int main() {
  int handles[4];
  const void *a = &handles[0], *b = &handles[1], *c = &handles[2], *d = &handles[3];
  l0::ListsInFlight f;
  const auto one = std::make_shared<l0::Submissions>(), two = std::make_shared<l0::Submissions>();
  const auto submit = [&](const std::shared_ptr<l0::Submissions>& q, const Lists& lists) {
    CHECK(!refused(f, lists));
    return f.submitted(q, lists);
  };

  // a step, a list behind it that nobody waits for, the step's fence waited for: the list may still run
  const uint64_t step = submit(one, {a});
  const uint64_t behind = submit(one, {b});
  CHECK_EQ(behind, step + 1);
  one->waited(step);
  CHECK(!refused(f, {a}));
  CHECK(refused(f, {b}));
  CHECK(refused(f, {a, b}));   // anywhere in a submission
  // a later submission of the queue waited for covers it
  const uint64_t store = submit(one, {c});
  one->waited(store);
  CHECK(!refused(f, {a, b, c}));
  one->waited(step);   // a wait for an earlier one takes nothing back
  CHECK(!refused(f, {b}));

  // a refused submission counts for nothing; one list twice in a submission leads back into itself
  CHECK_EQ(one->made.load(), store);
  CHECK(refused(f, {d, d}));

  // the last queue a list went to decides, and only its own waits
  submit(one, {a});
  one->waited(one->made);
  submit(two, {a});
  submit(one, {b});
  one->waited(one->made);
  CHECK(refused(f, {a}));
  two->waited(two->made);
  CHECK(!refused(f, {a}));

  // a new list at a destroyed one's handle starts afresh, and a list outlives the queue it ran on
  submit(two, {d});
  f.destroyed(d);
  CHECK(!refused(f, {d}));
  {
    const auto gone = std::make_shared<l0::Submissions>();
    submit(gone, {d});
    gone->waited(gone->made);
  }
  CHECK(!refused(f, {d}));
  std::printf("in_flight_test OK\n");
  return 0;
}
