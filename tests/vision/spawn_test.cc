// The sidecar's serve-side process rules (docs/20-vision-sidecar.md): a spawned daemon sees the text
// process's ZE_AFFINITY_MASK unless it is given a card of its own (every other environment reaches it),
// a daemon named by its socket path is only greeted and must outlive the Sidecar object, a daemon the
// object started must be gone before the object is, and must end when its server ends without a word.
// argv[1] is the daemon binary ($<TARGET_FILE:b70-visiond>).
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "vision/client.h"
#include "vision/daemon.h"
#include "vision/protocol.h"
#include "vision/sidecar.h"

namespace {

std::string socket_path(const char* tag) {
  return "/tmp/b70-visiond-spawn-" + std::to_string(::getpid()) + tag + ".sock";
}

// The one live background daemon, so a CHECK that exits mid-test still leaves no survivor behind.
pid_t live_daemon = -1;

void cleanup() {
  if (live_daemon != -1) {
    ::kill(live_daemon, SIGTERM);
    ::waitpid(live_daemon, nullptr, 0);
  }
}

// Greet the fake daemon once it binds. A successful connect is also the proof that the child exec'd
// (it binds only after execv replaced its environment), which the environ read below depends on.
std::unique_ptr<vision::SidecarClient> greet(const std::string& sock, pid_t child) {
  for (int tries = 0; tries < 300; ++tries) {
    try {
      return std::make_unique<vision::SidecarClient>(sock);
    } catch (const std::system_error&) {
      CHECK(::kill(child, 0) == 0);   // a fake-mode daemon fails to live only if the binary failed to start
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  std::fprintf(stderr, "vision_spawn_test: the fake daemon never bound %s\n", sock.c_str());
  std::exit(1);
}

std::span<const uint8_t> bytes_of(const std::string& s) {
  return {reinterpret_cast<const uint8_t*>(s.data()), s.size()};
}

std::string read_environ(pid_t pid) {
  const int fd = ::open(("/proc/" + std::to_string(pid) + "/environ").c_str(), O_RDONLY);
  CHECK(fd >= 0);
  std::string out;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof buf);
    CHECK(n >= 0);
    if (n == 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  CHECK(::close(fd) == 0);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  // A spawned copy of this test binary can bind a socket and exit before speaking the protocol.
  // That gives Sidecar::start an early child death with a real stale socket to clean up.
  if (argc == 6 && std::string(argv[1]) == "--socket" && std::string(argv[3]) == "--early-socket") {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(fd >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    const size_t len = std::strlen(argv[2]);
    CHECK(len < sizeof addr.sun_path);
    std::memcpy(addr.sun_path, argv[2], len + 1);
    CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
    CHECK(::close(fd) == 0);
    return 0;
  }
  // ... or bind a socket that refuses every stream, for any user, and ignore SIGTERM. Its pid goes beside it.
  if (argc == 6 && std::string(argv[1]) == "--socket" && std::string(argv[3]) == "--deaf-socket") {
    CHECK(std::signal(SIGTERM, SIG_IGN) != SIG_ERR);
    std::FILE* f = std::fopen((std::string(argv[2]) + ".pid").c_str(), "w");
    CHECK(f != nullptr);
    std::fprintf(f, "%d\n", int(::getpid()));
    CHECK(std::fclose(f) == 0);
    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    CHECK(fd >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    const size_t len = std::strlen(argv[2]);
    CHECK(len < sizeof addr.sun_path);
    std::memcpy(addr.sun_path, argv[2], len + 1);
    CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
    std::this_thread::sleep_for(std::chrono::seconds(60));
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: vision_spawn_test <b70-visiond>\n");
    return 2;
  }
  const std::string daemon = argv[1];
  std::atexit(cleanup);

  // The text process is masked (as it was started, else to card 0) and carries one more variable.
  CHECK(::setenv("ZE_AFFINITY_MASK", "0", 0) == 0);
  CHECK(::unsetenv("XDG_RUNTIME_DIR") == 0);   // the owned sockets below are under /tmp
  CHECK(::setenv("B70_VISION_SPAWN_KEEP", "42", 1) == 0);

  // What a spawned child sees - a --fake daemon, so these run on any machine:
  const std::string sock_a = socket_path("-a");
  {
    const pid_t d = vision::spawn_daemon({daemon, "--socket", sock_a, "--fake"}, /*all_cards=*/true);
    live_daemon = d;
    {
      const std::unique_ptr<vision::SidecarClient> c = greet(sock_a, d);
      CHECK(c->handshake().protocol == vision::kProtocol);
      CHECK(c->handshake().device_name == "fake");
    }   // hang up: the daemon serves one connection at a time, and the object below has to greet it
    const std::string env = read_environ(d);
    CHECK(env.find("ZE_AFFINITY_MASK=") == std::string::npos);
    CHECK(env.find("B70_VISION_SPAWN_KEEP=42") != std::string::npos);

    // The lifecycle of a daemon named by its socket path: greet it, leave it alone.
    {
      vision::Sidecar s = vision::Sidecar::open({.socket = sock_a, .device = {}, .binary = {}, .extra_args = {}});
      CHECK(s.pid() == -1);   // not ours: the object neither stops it nor removes its socket
      CHECK(s.handshake().encoder.name == "fake");
    }
    CHECK(::kill(d, 0) == 0);   // it outlived the object that had connected to it
    CHECK(::kill(d, SIGTERM) == 0);
    CHECK(::waitpid(d, nullptr, 0) == d);
    live_daemon = -1;
    ::unlink(sock_a.c_str());
  }

  // Destroying an old daemon must not unlink a replacement's socket inode. The replacement stays
  // alive while the old object is destroyed, then removes its own path normally.
  {
    const std::string path = socket_path("-inode");
    ::unlink(path.c_str());
    vision::DaemonOptions options;
    options.socket_path = path;
    options.fake = true;
    std::unique_ptr<vision::VisionDaemon> replacement;
    {
      vision::VisionDaemon original(options);
      original.open();
      CHECK(::unlink(path.c_str()) == 0);
      replacement = std::make_unique<vision::VisionDaemon>(options);
      replacement->open();
    }   // original's destructor sees a different inode and leaves the replacement path alone
    CHECK(::access(path.c_str(), F_OK) == 0);
    replacement.reset();
    CHECK(::access(path.c_str(), F_OK) == -1);
  }

  // What an owned daemon's socket is made of: a directory named for this uid, private and ours,
  // with a 0600 socket inside it - other users can neither see the path nor connect through it.
  // --fake keeps this check card-free.
  {
    vision::Sidecar s =
        vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
    live_daemon = s.pid();
    struct stat dir_st{};
    CHECK(::stat(std::filesystem::path(s.socket()).parent_path().c_str(), &dir_st) == 0);
    CHECK(S_ISDIR(dir_st.st_mode) && dir_st.st_uid == ::getuid() && (dir_st.st_mode & 0777) == 0700);
    struct stat sock_st{};
    CHECK(::stat(s.socket().c_str(), &sock_st) == 0);
    CHECK((sock_st.st_mode & 0777) == 0600);
    // no card of its own: the daemon keeps to the cards this process was given
    CHECK(read_environ(s.pid()).find("ZE_AFFINITY_MASK=") != std::string::npos);
    live_daemon = -1;   // the scope end stops the daemon and waits for it
  }
  {   // --vision-device: its number counts every card of the machine
    vision::Sidecar s =
        vision::Sidecar::open({.socket = "on", .device = 0u, .binary = daemon, .extra_args = {"--fake"}});
    live_daemon = s.pid();
    CHECK(read_environ(s.pid()).find("ZE_AFFINITY_MASK=") == std::string::npos);
    live_daemon = -1;
  }

  // With $XDG_RUNTIME_DIR the directory is made there; a link in its place is refused, wherever it leads.
  {
    char runtime[] = "/tmp/b70-visiond-runtime-XXXXXX";
    CHECK(::mkdtemp(runtime) != nullptr);
    CHECK(::setenv("XDG_RUNTIME_DIR", runtime, 1) == 0);
    const std::string dir = std::string(runtime) + "/b70-visiond-" + std::to_string(::getuid());
    {
      vision::Sidecar s =
          vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
      live_daemon = s.pid();
      CHECK(s.socket().starts_with(dir + "/"));
      live_daemon = -1;
    }
    CHECK(::rename(dir.c_str(), (dir + "-real").c_str()) == 0);
    CHECK(::symlink((dir + "-real").c_str(), dir.c_str()) == 0);
    std::string why;
    try {
      vision::Sidecar s =
          vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
    } catch (const std::exception& e) {
      why = e.what();
    }
    CHECK(why.find("is not this user's directory") != std::string::npos);
    CHECK(::unsetenv("XDG_RUNTIME_DIR") == 0);
    std::filesystem::remove_all(runtime);
  }

  // A server that ends without destructors - killed here, as by a crash - takes its daemon along, with a
  // client connected and an encode running, although another process the server started lives on.
  {
    struct Started {
      pid_t daemon, other;
      char socket[108];
    } started{};
    CHECK(::prctl(PR_SET_CHILD_SUBREAPER, 1) == 0);   // both become this process's children when the server ends
    int told[2];
    CHECK(::pipe2(told, O_CLOEXEC) == 0);
    const pid_t server = ::fork();
    CHECK(server >= 0);
    if (server == 0) {
      try {
        vision::Sidecar s =
            vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
        started.daemon = s.pid();
        started.other = ::fork();
        if (started.other == 0) {
          ::execl("/bin/sleep", "sleep", "60", static_cast<char*>(nullptr));
          ::_Exit(127);
        }
        std::memcpy(started.socket, s.socket().c_str(), s.socket().size() + 1);
        if (::write(told[1], &started, sizeof started) != ssize_t(sizeof started)) ::_Exit(1);
        for (;;) ::pause();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "vision_spawn_test: the server to be killed: %s\n", e.what());
      }
      ::_Exit(1);
    }
    CHECK(::close(told[1]) == 0);
    CHECK(::read(told[0], &started, sizeof started) == ssize_t(sizeof started));
    CHECK(::close(told[0]) == 0);
    live_daemon = started.daemon;
    vision::SidecarClient client(started.socket);
    std::thread encode([&] {
      try {
        (void)client.encode(bytes_of("fake:slow"));
      } catch (const std::exception&) {   // the daemon ended under it
      }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(::kill(server, SIGKILL) == 0);
    CHECK(::waitpid(server, nullptr, 0) == server);
    int status = 0;
    pid_t ended = 0;
    for (int tries = 0; tries < 500 && ended == 0; ++tries) {
      ended = ::waitpid(started.daemon, &status, WNOHANG);
      if (ended == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::kill(started.other, SIGKILL);
    ::waitpid(started.other, nullptr, 0);
    CHECK(ended == started.daemon);
    live_daemon = -1;
    encode.join();
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(::access(started.socket, F_OK) == -1);   // nobody is left to remove it but the daemon
    CHECK(::prctl(PR_SET_CHILD_SUBREAPER, 0) == 0);
  }

  // An encoder that fails for a reason that is not the image's ends the daemon: this request fails, not
  // as a refused image, and the next one gets a fresh daemon.
  {
    vision::Sidecar s =
        vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
    const pid_t first = s.pid();
    live_daemon = first;
    const auto expected = s.handshake();
    bool refused = false, failed = false;
    try {
      (void)s.client().encode(bytes_of("fake:fault"));
    } catch (const std::invalid_argument&) {
      refused = true;
    } catch (const std::exception&) {
      failed = true;
    }
    CHECK(failed && !refused);
    siginfo_t info{};
    CHECK(::waitid(P_PID, first, &info, WEXITED | WNOWAIT) == 0);   // left for ensure_connected() to collect
    s.ensure_connected(expected);
    live_daemon = s.pid();
    CHECK(s.pid() > 0 && s.pid() != first);
    CHECK(s.client().encode(bytes_of("after the fault")).features.size() == 4u * 64u);
    live_daemon = -1;
  }

  // An owned daemon that has died is started again with the same arguments, and the existing
  // client is greeted against the replacement instead of being replaced under active leases.
  {
    vision::Sidecar s =
        vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
    const pid_t first = s.pid();
    live_daemon = first;
    const auto expected = s.handshake();
    CHECK(::kill(first, SIGKILL) == 0);
    // Wait for the exit without collecting it: ensure_connected() must do the reap itself. WNOWAIT
    // leaves the zombie waitable, unlike waitpid(), which would make the child look externally reaped.
    bool exited = false;
    for (int tries = 0; tries < 100 && !exited; ++tries) {
      siginfo_t info{};
      if (::waitid(P_PID, first, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == first)
        exited = true;
      else
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(exited);
    s.ensure_connected(expected);
    const pid_t second = s.pid();
    CHECK(second > 0);
    CHECK(::kill(second, 0) == 0);
    live_daemon = second;
    CHECK(s.handshake().encoder.name == "fake");
    const std::vector<uint8_t> image{1, 2, 3, 4};
    CHECK(s.client().encode(image).features.size() == 4u * 64u);
  }
  live_daemon = -1;   // the scope end stopped and reaped the replacement

  // A child that binds and exits before greeting must not leave its owned stale socket behind.
  {
    const std::string early_socket = "/tmp/b70-visiond-" + std::to_string(::getuid()) +
                                     "/b70-visiond-" + std::to_string(::getpid()) + ".sock";
    ::unlink(early_socket.c_str());
    bool early_death = false;
    try {
      auto s = vision::Sidecar::open({.socket = "on", .device = {}, .binary = argv[0],
                                      .extra_args = {"--early-socket"}});
    } catch (const std::exception& e) {
      early_death = std::string(e.what()).find("died before its greeting") != std::string::npos;
    }
    CHECK(early_death);
    CHECK(::access(early_socket.c_str(), F_OK) == -1);
  }

  // A daemon whose death a third party collected is no longer this object's: stop must neither
  // signal the number (a reused pid belongs to somebody else) nor unlink the path (if the daemon
  // still lives, the socket is its daemon's), and it must see this in one poll rather than spend
  // the bounded windows a live child is given. The stand-in below is ended and collected first;
  // the scope's end runs stop against the ECHILD.
  {
    const auto began = std::chrono::steady_clock::now();
    std::string orphan_socket;
    {
      vision::Sidecar s =
          vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
      const pid_t stolen = s.pid();
      orphan_socket = s.socket();
      const auto expected = s.handshake();
      live_daemon = stolen;
      CHECK(::kill(stolen, SIGTERM) == 0);
      CHECK(::waitpid(stolen, nullptr, 0) == stolen);   // the third party's collection
      live_daemon = -1;
      bool reconnect_refused = false;
      try {
        s.ensure_connected(expected);
      } catch (const std::exception&) {
        reconnect_refused = true;
      }
      CHECK(reconnect_refused);   // no owned respawn after ECHILD; the stale path is not ours
      CHECK(s.pid() == -1);
    }
    CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count()
          < 1000);   // open greeted quickly, and stop saw the ECHILD on its first poll
    CHECK(::access(orphan_socket.c_str(), F_OK) == 0);   // stop left the path it no longer owns
    ::unlink(orphan_socket.c_str());
  }

  // A live replacement may take the old owned pathname. Recovery must treat it as external: do not
  // unlink it, do not spawn over it, and do not stop it when this Sidecar is destroyed.
  {
    pid_t replacement = -1;
    std::string path;
    {
      vision::Sidecar s =
          vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {"--fake"}});
      const pid_t first = s.pid();
      path = s.socket();
      live_daemon = first;
      const auto expected = s.handshake();
      CHECK(::kill(first, SIGKILL) == 0);
      bool exited = false;
      for (int tries = 0; tries < 100 && !exited; ++tries) {
        siginfo_t info{};
        if (::waitid(P_PID, first, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == first)
          exited = true;
        else
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      CHECK(exited);
      replacement = vision::spawn_daemon({daemon, "--socket", path, "--fake"});
      live_daemon = replacement;
      auto replacement_client = greet(path, replacement);   // prove the replacement owns the path
      s.ensure_connected(expected);
      CHECK(s.pid() == -1);   // the live pathname is external now
      CHECK(::kill(replacement, 0) == 0);
      CHECK(::access(path.c_str(), F_OK) == 0);
      const std::vector<uint8_t> image{5, 6, 7, 8};
      CHECK(s.client().encode(image).features.size() == 4u * 64u);
    }   // the external Sidecar leaves both the replacement and its pathname alone
    CHECK(::kill(replacement, 0) == 0);
    CHECK(::access(path.c_str(), F_OK) == 0);
    CHECK(::kill(replacement, SIGTERM) == 0);
    CHECK(::waitpid(replacement, nullptr, 0) == replacement);
    live_daemon = -1;
    ::unlink(path.c_str());
  }

  // A greeting that fails for reasons of its own - EPROTOTYPE is not "not yet" - gives up now, and the
  // stop that follows is bounded even against a child that ignores SIGTERM: this whole open ends in
  // seconds, not in the minute the retry budget grants a daemon that will never bind. The stand-in
  // daemon (--deaf-socket above) binds a socket no stream can connect to, whoever the user is.
  {
    const std::string deaf_socket = "/tmp/b70-visiond-" + std::to_string(::getuid()) +
                                    "/b70-visiond-" + std::to_string(::getpid()) + ".sock";
    const std::string pid_file = deaf_socket + ".pid";
    ::unlink(deaf_socket.c_str());
    const auto began = std::chrono::steady_clock::now();
    int why = 0;
    try {
      vision::Sidecar s =
          vision::Sidecar::open({.socket = "on", .device = {}, .binary = argv[0], .extra_args = {"--deaf-socket"}});
    } catch (const std::system_error& e) {
      why = e.code().value();
    }
    const auto took = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - began).count();
    CHECK(why == EPROTOTYPE);
    CHECK(took < 20);   // fail now, then at most the two bounded stop windows
    int pid = -1;
    {
      std::FILE* f = std::fopen(pid_file.c_str(), "r");
      CHECK(f != nullptr);
      CHECK(std::fscanf(f, "%d", &pid) == 1);
      CHECK(std::fclose(f) == 0);
    }
    CHECK(::kill(pid, 0) == -1 && errno == ESRCH);   // the TERM-ignoring stand-in was killed and reaped
    ::unlink(pid_file.c_str());
    ::unlink(deaf_socket.c_str());
  }

  // A Sidecar object's own daemon seats a real card in its own view and dies with the object. Skipped
  // on a machine with no card in view, which cannot run such a daemon at all.
  uint32_t cards = 0;
  try {
    cards = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no driver, or a card this process may not open
  }
  if (cards != 0) {
    pid_t spawned_pid = -1;
    std::string spawned_socket;
    {
      vision::Sidecar s = vision::Sidecar::open({.socket = "on", .device = {}, .binary = daemon, .extra_args = {}});
      spawned_pid = s.pid();
      spawned_socket = s.socket();
      live_daemon = spawned_pid;
      CHECK(spawned_pid > 0);
      CHECK(s.handshake().device_name != "fake");   // a real card, named by itself
      CHECK(s.handshake().protocol == vision::kProtocol);
    }
    CHECK(::kill(spawned_pid, 0) == -1);   // the object waited for it: gone, not merely dead
    CHECK(::access(spawned_socket.c_str(), F_OK) == -1);   // and its socket file with it
    live_daemon = -1;
  } else {
    std::printf("spawned-sidecar checks skipped: no card in view\n");
  }

  std::printf("vision_spawn_test: ok\n");
  return 0;
}
