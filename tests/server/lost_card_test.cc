// The end of a server whose card is gone: the one-request server on one mock card and the scheduler's over two
// (cli::ReplicaEngine), each step waiting on a real l0::Fence over driver calls replaced here, in a child process.
//   lost   the fence wait returns ZE_RESULT_ERROR_DEVICE_LOST while one request runs, one streams and others wait: every
//          client gets the error, the log names the card, its PCI address and the remedy, the exit code is 1
//   stuck  the wait never ends: the first request fails, the second ends the process
//   full   the driver refuses memory in every step: the third failed request in a row ends the process, two do not
//   late   the lost card beside a handler that never returns: the process still ends
// Host only.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/replica_engine.h"
#include "common/card_fault.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"

namespace {
enum class Mode { Ok, Lost, Stuck, Full };
std::atomic<Mode> g_mode{Mode::Ok};
int g_card[2];   // two device handles
}  // namespace

// The driver: two cards, the second one lost.
extern "C" {
ze_result_t zeFenceCreate(ze_command_queue_handle_t, const ze_fence_desc_t*, ze_fence_handle_t* f) {
  *f = reinterpret_cast<ze_fence_handle_t>(&g_card);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeFenceReset(ze_fence_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t, uint64_t) {   // a stuck wait's time is not slept
  const Mode m = g_mode;
  return m == Mode::Lost ? ZE_RESULT_ERROR_DEVICE_LOST : m == Mode::Stuck ? ZE_RESULT_NOT_READY : ZE_RESULT_SUCCESS;
}
ze_result_t zeDriverGet(uint32_t* n, ze_driver_handle_t* d) {
  *n = 1;
  if (d) *d = reinterpret_cast<ze_driver_handle_t>(&g_card);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* n, ze_device_handle_t* d) {
  *n = 2;
  if (d)
    for (int i = 0; i < 2; ++i) d[i] = reinterpret_cast<ze_device_handle_t>(&g_card[i]);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGetStatus(ze_device_handle_t d) {
  return d == reinterpret_cast<ze_device_handle_t>(&g_card[1]) ? ZE_RESULT_ERROR_DEVICE_LOST : ZE_RESULT_SUCCESS;
}
ze_result_t zeDevicePciGetPropertiesExt(ze_device_handle_t, ze_pci_ext_properties_t* p) {
  p->address = {0, 5, 0, 0};
  return ZE_RESULT_SUCCESS;
}
}

namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Card : StateMockEngine {
  alignas(l0::Queue) unsigned char no_queue[sizeof(l0::Queue)] = {};   // Fence only reads its null handle
  l0::Fence fence{reinterpret_cast<l0::Queue&>(no_queue)};
  uint32_t step(const server::Sampling& s) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (g_mode == Mode::Full) ZE_CHECK(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY);
    if (!fence.wait_for(30'000'000'000)) throw std::runtime_error("the step did not finish within 30 s");
    return StateMockEngine::step(s);
  }
};

// The child: a server as b70-serve runs it. Its port, then the mode asked on a pipe.
[[noreturn]] void serve(bool two, bool never_returns, int port_fd, int mode_fd) {
  MockTok tok;
  MockTemplate tmpl;
  Card c0, c1;
  for (Card* c : {&c0, &c1})
    for (int i = 0; i < 24; ++i) c->words.push_back(tok.id_of("w" + std::to_string(i)));
  server::Options options;
  options.host = "127.0.0.1";
  options.port = 0;
  options.served_model = "mock-model";
  options.eos_ids = {248046};
  options.queue_depth = 8;
  EngineSlots slots(c0);
  std::unique_ptr<cli::ReplicaEngine> engine;
  std::unique_ptr<server::Server> server;
  if (two) {
    engine = std::make_unique<cli::ReplicaEngine>(std::vector<cli::ReplicaEngine::Card>{{&c0, 8}, {&c1, 8}}, false, true);
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, c0}, options, engine.get());
  } else {
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, c0}, options, &slots);
  }
  std::thread([&] {
    int port = 0;
    while ((port = server->bound_port()) <= 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(write(port_fd, &port, sizeof port) == sizeof port);
    Mode m;
    while (read(mode_fd, &m, sizeof m) == sizeof m) g_mode = m;
  }).detach();
  {
    const common::FaultHandler on_fault([&] {
      if (never_returns) common::park_until_exit();
      server->fault();
    });
    server->listen();
  }   // after a fault the process ends here with code 1
  std::_Exit(0);
}

struct Child {
  pid_t pid;
  int port = 0, mode_fd;
  std::string log;
  Child(bool two, const std::string& name, bool never_returns = false) {
    int out[2], in[2];
    CHECK(pipe(out) == 0 && pipe(in) == 0);
    log = "/tmp/lost_card_test." + std::to_string(getpid()) + "." + name;
    std::fflush(stdout);
    pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      const int f = open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
      dup2(f, 2);
      ::close(in[1]);
      serve(two, never_returns, out[1], in[0]);
    }
    ::close(out[1]);
    ::close(in[0]);
    CHECK(read(out[0], &port, sizeof port) == sizeof port);
    ::close(out[0]);
    mode_fd = in[1];
  }
  void mode(Mode m) {
    CHECK(write(mode_fd, &m, sizeof m) == sizeof m);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  // The reply's body ("" when the connection was cut); `stream`: every frame.
  std::string chat(int n, uint32_t max_tokens, bool stream = false) const {
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(60, 0);
    const json body = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", "q" + std::to_string(n)}}})},
                       {"max_tokens", max_tokens}, {"stream", stream}, {"ignore_eos", true}};
    std::string raw;
    if (stream) {
      client.Post("/v1/chat/completions", httplib::Headers(), body.dump(), "application/json",
                  [&](const char* p, size_t k) { raw.append(p, k); return true; }, nullptr);
      return raw;
    }
    const auto r = client.Post("/v1/chat/completions", body.dump(), "application/json");
    return r ? r->body : "";
  }
  bool alive() const { return waitpid(pid, nullptr, WNOHANG) == 0; }
  // The exit code; the seconds it took from here within `bound`.
  int exit_code(double bound) const {
    const auto t0 = Clock::now();
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
      if (seconds_since(t0) > bound) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        return -1;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -2;
  }
  std::string text() const {
    std::string s;
    if (FILE* f = std::fopen(log.c_str(), "r")) {
      char b[4096];
      for (size_t n; (n = std::fread(b, 1, sizeof b, f)) != 0;) s.append(b, n);
      std::fclose(f);
    }
    return s;
  }
  ~Child() {
    ::close(mode_fd);
    std::remove(log.c_str());
  }
};
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

void test_lost(bool two) {
  Child c(two, "lost");
  CHECK(has(c.chat(0, 4), "\"content\""));
  std::vector<std::string> got(6);
  std::vector<std::thread> clients;
  for (int i = 0; i < 6; ++i)   // more than the cards take: some run (one of them streams), the others wait
    clients.emplace_back([&, i] { got[size_t(i)] = c.chat(i, 900, i == 0); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const auto t0 = Clock::now();
  c.mode(Mode::Lost);
  const int code = c.exit_code(9);   // before kFaultExit: the replies went out, nothing was waited for
  const double s = seconds_since(t0);
  for (std::thread& t : clients) t.join();
  const std::string log = c.text();
  if (code != 1) std::fprintf(stderr, "%s\n", log.c_str());
  CHECK_EQ(code, 1);
  int told = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const bool ok = has(got[i], "DEVICE_LOST");
    told += ok;
    if (!ok) std::fprintf(stderr, "client %zu%s got: \"%s\"\n", i, i == 0 ? " (streams)" : "", got[i].c_str());
  }
  if (told != 6) std::fprintf(stderr, "%s\n", log.c_str());
  CHECK_EQ(told, 6);
  CHECK(has(log, "FATAL: ZE_RESULT_ERROR_DEVICE_LOST in zeFenceHostSynchronize"));
  CHECK(has(log, "the driver reset card 1 (PCI 0000:05:00.0)"));
  CHECK(has(log, "Start it again"));
  std::printf("lost card, %s: 6 of 6 clients got the error, exit code 1 after %.2f s\n", two ? "two cards" : "one card", s);
}

void test_stuck(bool two) {
  Child c(two, "stuck");
  c.mode(Mode::Stuck);
  // two cards: both of a card's waits must be the same card's
  std::string last;
  int n = 0;
  for (; n < 4 && !has(last, "does not end"); ++n) last = c.chat(n, 8);
  CHECK(n >= 2);
  CHECK(has(last, "does not end"));
  CHECK_EQ(c.exit_code(9), 1);
  std::printf("work that never ends, %s: exit code 1 at request %d\n", two ? "two cards" : "one card", n);
}

void test_full(bool two) {
  Child c(two, "full");
  c.mode(Mode::Full);
  for (int i = 0; i < 2; ++i) CHECK(has(c.chat(i, 8), "OUT_OF_DEVICE_MEMORY"));
  c.mode(Mode::Ok);
  CHECK(has(c.chat(2, 8), "\"content\""));   // room again: the count starts over
  c.mode(Mode::Full);
  for (int i = 3; i < 5; ++i) CHECK(has(c.chat(i, 8), "OUT_OF_DEVICE_MEMORY"));
  CHECK(c.alive());
  CHECK(has(c.chat(5, 8), "OUT_OF_DEVICE_MEMORY"));
  CHECK_EQ(c.exit_code(9), 1);
  CHECK(has(c.text(), "a card stays out of memory: 3 requests in a row failed"));
  std::printf("full card, %s: two failures and a success go on, three in a row end the process with code 1\n",
              two ? "two cards" : "one card");
}

void test_late() {
  Child c(false, "late", /*never_returns=*/true);
  std::thread client([&] { c.chat(0, 900); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const auto t0 = Clock::now();
  c.mode(Mode::Lost);
  const int code = c.exit_code(double(common::kFaultExit.count()) + 3);
  client.join();
  CHECK_EQ(code, 1);
  std::printf("a stop that never returns: exit code 1 after %.1f s\n", seconds_since(t0));
}
}  // namespace

int main() {
  for (const bool two : {false, true}) {
    test_lost(two);
    test_stuck(two);
    test_full(two);
  }
  test_late();
  std::printf("lost_card_test: all cases passed\n");
  return 0;
}
