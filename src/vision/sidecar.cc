#include "vision/sidecar.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <thread>

extern char** environ;

namespace vision {
namespace {

std::string exe_dir() {
  std::array<char, 4096> buf{};
  const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
  if (n <= 0) throw std::system_error(errno, std::system_category(), "vision: readlink /proc/self/exe");
  return std::filesystem::path(std::string(buf.data(), size_t(n))).parent_path().string();
}

// Where an owned daemon's socket lives: a directory named for this uid in $XDG_RUNTIME_DIR, or in /tmp
// without one, private (0700) and refused unless it is truly ours - in a shared /tmp another user can
// plant their own socket, or a link to a directory of ours, at a guessed name. The daemon guards the
// socket inside (0600); the directory keeps even the path out of other users' reach.
std::string socket_dir() {
  const char* const runtime = std::getenv("XDG_RUNTIME_DIR");
  const std::string dir = std::string(runtime != nullptr && *runtime != '\0' ? runtime : "/tmp") + "/b70-visiond-" +
                          std::to_string(::getuid());
  if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)
    throw std::system_error(errno, std::system_category(), "vision: mkdir " + dir);
  struct stat st{};
  if (::lstat(dir.c_str(), &st) != 0)
    throw std::system_error(errno, std::system_category(), "vision: stat " + dir);
  if (!S_ISDIR(st.st_mode) || st.st_uid != ::getuid())
    throw std::runtime_error("vision: '" + dir + "' is not this user's directory - remove it, or start "
                             "the daemon yourself and name its socket path");
  // mkdir answers to the umask (a 0777 umask would have stripped everything); chmod does not.
  if (::chmod(dir.c_str(), 0700) != 0)
    throw std::system_error(errno, std::system_category(), "vision: chmod " + dir);
  return dir;
}

enum class SocketState { Missing, Dead, Live, Unknown };

// Never unlink a pathname merely because our child is gone. A replacement may already be listening
// there. Only a socket which refuses a connection (or has disappeared) is stale and removable.
SocketState socket_state(const std::string& path) {
  struct stat st{};
  if (::lstat(path.c_str(), &st) != 0)
    return errno == ENOENT ? SocketState::Missing : SocketState::Unknown;
  if (!S_ISSOCK(st.st_mode)) return SocketState::Unknown;
  try {
    Connection probe(Connection::connect_to(path));
    probe.close();
    return SocketState::Live;
  } catch (const std::system_error& e) {
    const int why = e.code().value();
    if (why == ECONNREFUSED || why == ENOENT) return SocketState::Dead;
    return SocketState::Unknown;
  } catch (...) {
    return SocketState::Unknown;
  }
}

bool remove_stale_socket(const std::string& path, dev_t expected_dev, ino_t expected_ino) {
  if (expected_ino == 0) return false;
  struct stat before {};
  if (::lstat(path.c_str(), &before) != 0 || before.st_dev != expected_dev || before.st_ino != expected_ino)
    return false;
  if (socket_state(path) != SocketState::Dead) return false;
  // The pathname may have been replaced while the probe was in flight. Check the inode again before
  // taking it away; a live replacement is never our stale socket.
  struct stat after {};
  if (::lstat(path.c_str(), &after) != 0 || after.st_dev != expected_dev || after.st_ino != expected_ino)
    return false;
  return ::unlink(path.c_str()) == 0 || errno == ENOENT;
}

}  // namespace

pid_t spawn_daemon(const std::vector<std::string>& argv, bool all_cards, int lifeline) {
  if (argv.empty()) throw std::invalid_argument("vision: empty daemon argument vector");
  // Everything allocating or reading the environment happens before fork. The child only calls the
  // async-signal-safe fcntl, execve and _Exit, which matters when the server has other threads running.
  std::vector<char*> args;
  for (const auto& s : argv) args.push_back(const_cast<char*>(s.c_str()));
  args.push_back(nullptr);
  std::vector<char*> envp;
  constexpr char affinity_mask[] = "ZE_AFFINITY_MASK";
  constexpr size_t affinity_mask_len = sizeof(affinity_mask) - 1;
  for (char** entry = ::environ; entry != nullptr && *entry != nullptr; ++entry) {
    if (all_cards && std::strncmp(*entry, affinity_mask, affinity_mask_len) == 0 &&
        ((*entry)[affinity_mask_len] == '=' || (*entry)[affinity_mask_len] == '\0'))
      continue;
    envp.push_back(*entry);
  }
  envp.push_back(nullptr);
  // Keep raw pointers as well: the child does not touch either vector after fork.
  char* executable = args[0];
  char** child_args = args.data();
  char** child_envp = envp.data();

  const pid_t child = ::fork();
  if (child < 0) throw std::system_error(errno, std::system_category(), "vision: fork b70-visiond");
  if (child == 0) {
    if (lifeline >= 0) ::fcntl(lifeline, F_SETFD, 0);   // in the child alone: no other process started here gets it
    ::execve(executable, child_args, child_envp);
    ::_Exit(127);   // the parent's greeting loop learns of it as a child that died before binding
  }
  return child;
}

Sidecar Sidecar::open(const SidecarSpec& spec) {
  Sidecar s;
  if (spec.socket == "on") {
    s.owned_ = true;
    s.spec_ = spec;
    if (s.spec_.binary.empty()) s.spec_.binary = exe_dir() + "/b70-visiond";
    if (::access(s.spec_.binary.c_str(), X_OK) != 0)
      throw std::runtime_error("vision: no runnable b70-visiond at '" + s.spec_.binary +
                               "' - build/install it, or name a daemon already listening by its socket path");
    s.path_ = socket_dir() + "/b70-visiond-" + std::to_string(::getpid()) + ".sock";
    s.start();
    try {
      s.client_ = std::make_unique<SidecarClient>(s.path_);
    } catch (...) {
      s.stop();
      throw;
    }
  } else {
    s.path_ = spec.socket;
    try {
      s.client_ = std::make_unique<SidecarClient>(s.path_);
    } catch (const std::system_error& e) {
      throw std::runtime_error("vision: the daemon on '" + s.path_ + "' is not answering: " + e.what());
    }
  }
  return s;
}

// Called with recovery_mu_ held during recovery, and before the object is shared during open().
void Sidecar::start() {
  if (child_ != -1) throw std::runtime_error("vision: an owned b70-visiond is already running");
  if (!owned_) throw std::runtime_error("vision: cannot start an external daemon");
  if (socket_owned_) remove_stale_socket(path_, socket_dev_, socket_ino_);
  socket_owned_ = false;
  socket_dev_ = socket_ino_ = 0;

  // Remember what was at the path before this child started. If the child dies before a greeting,
  // only a newly created or replaced inode can be its socket; an unchanged pre-existing path is not
  // ours to remove. The observation is refreshed after every failed connect as well.
  struct stat initial {};
  const int initial_status = ::lstat(path_.c_str(), &initial);
  const int initial_error = initial_status == 0 ? 0 : errno;
  const bool initial_valid = initial_status == 0 || initial_error == ENOENT;
  const bool initial_exists = initial_status == 0;

  std::vector<std::string> args{spec_.binary, "--socket", path_};
  if (spec_.device) args.insert(args.end(), {"--device", std::to_string(*spec_.device)});
  args.insert(args.end(), spec_.extra_args.begin(), spec_.extra_args.end());
  // Both ends close on exec, from their creation: the write end stays with this process alone, whatever
  // it or another of its threads starts, and the child takes only the read end across its exec.
  close_lifeline();
  int ends[2];
  if (::pipe2(ends, O_CLOEXEC) != 0) throw std::system_error(errno, std::system_category(), "vision: pipe");
  lifeline_ = ends[1];
  args.insert(args.end(), {"--lifeline", std::to_string(ends[0])});
  try {
    child_ = spawn_daemon(args, spec_.device.has_value(), ends[0]);
  } catch (...) {
    ::close(ends[0]);
    throw;
  }
  ::close(ends[0]);
  dev_t observed_dev = 0, observed_ino = 0;
  bool observed_valid = false;
  auto observe_socket = [&] {
    struct stat current {};
    if (::lstat(path_.c_str(), &current) == 0) {
      observed_dev = current.st_dev;
      observed_ino = current.st_ino;
      observed_valid = true;
    } else {
      observed_valid = false;
    }
  };
  try {
    // Taking the card can take seconds. A raw connection is not enough: SO_PEERCRED proves that
    // this pathname belongs to the child we spawned, not to a replacement which won the race.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (;;) {
      observe_socket();
      try {
        Connection probe(Connection::connect_to(path_));
        const pid_t peer = probe.peer_pid();
        probe.close();
        if (peer != child_)
          throw std::runtime_error("vision: socket path " + path_ + " is owned by another daemon");
        struct stat bound {};
        if (::lstat(path_.c_str(), &bound) != 0)
          throw std::system_error(errno, std::system_category(), "vision: stat spawned socket");
        socket_dev_ = bound.st_dev;
        socket_ino_ = bound.st_ino;
        socket_owned_ = true;
        break;
      } catch (const std::system_error& e) {
        // Only "not listening yet" is a retry. Permission and other arrangement errors are final.
        const int why = e.code().value();
        if (why != ENOENT && why != ECONNREFUSED) throw;
      }
      observe_socket();

      pid_t answer;
      do {
        answer = ::waitpid(child_, nullptr, WNOHANG);
      } while (answer == -1 && errno == EINTR);
      if (answer == child_) {
        child_ = -1;
        // The child may have bound the path after the last probe. Re-read it now that it is reaped.
        observe_socket();
        if (observed_valid && initial_valid &&
            (!initial_exists || observed_dev != initial.st_dev || observed_ino != initial.st_ino))
          remove_stale_socket(path_, observed_dev, observed_ino);
        // Cleanup probes the inode too, but a replacement can arrive after that probe. Recheck the
        // pathname before allowing a later recovery to spawn over it.
        const auto state = socket_state(path_);
        if (state == SocketState::Live || state == SocketState::Unknown) owned_ = false;
        socket_owned_ = false;
        socket_dev_ = socket_ino_ = 0;
        throw std::runtime_error("vision: b70-visiond died before its greeting (its line above names the reason)");
      }
      if (answer == -1 && errno == ECHILD) {
        child_ = -1;
        owned_ = false;
        socket_owned_ = false;
        throw std::runtime_error("vision: b70-visiond was collected before its greeting");
      }
      if (answer == -1) throw std::system_error(errno, std::system_category(), "vision: waitpid b70-visiond");
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("vision: b70-visiond did not greet within a minute of being started");
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  } catch (...) {
    // Do not call stop(): its mutex is already held when start() is called from ensure_connected().
    stop_unlocked();
    throw;
  }
}

void Sidecar::ensure_connected(const Handshake& expected) {
  std::unique_lock<std::mutex> recovery(recovery_mu_);
  if (!owned_) {
    // An external daemon is left to its launcher. Do not hold the ownership lock while the client
    // waits for active image requests.
    recovery.unlock();
    client_->ensure_connected(expected);
    return;
  }

  bool invalidated = false;
  if (child_ != -1) {
    pid_t answer;
    do {
      answer = ::waitpid(child_, nullptr, WNOHANG);
    } while (answer == -1 && errno == EINTR);
    if (answer == child_) {
      child_ = -1;
      invalidated = true;
      const bool had_socket = socket_owned_;
      const dev_t old_dev = socket_dev_;
      const ino_t old_ino = socket_ino_;
      socket_owned_ = false;
      socket_dev_ = socket_ino_ = 0;
      // Our child is gone, but a replacement may have claimed its pathname since. Never unlink a
      // live replacement; from this point the pathname is external and the launcher owns it.
      const auto state = socket_state(path_);
      if (state == SocketState::Live) {
        owned_ = false;
      } else if (state == SocketState::Unknown) {
        throw std::runtime_error("vision: cannot verify the socket path " + path_);
      } else if (had_socket) {
        remove_stale_socket(path_, old_dev, old_ino);
      }
    } else if (answer == -1 && errno == ECHILD) {
      // The child was collected behind our back. Do not signal a reused pid or remove its path.
      child_ = -1;
      owned_ = false;
      socket_owned_ = false;
      invalidated = true;
    } else if (answer == -1) {
      throw std::system_error(errno, std::system_category(), "vision: waitpid b70-visiond");
    }
  }

  if (!owned_) {
    recovery.unlock();
    // The old owned streams are invalid even though this object no longer owns the endpoint.
    client_->ensure_connected(expected, invalidated);
    return;
  }
  if (child_ == -1) {
    start();
    invalidated = true;
  }
  // A respawn invalidates every old stream even if the client has not observed the failure yet.
  // Keep recovery_mu_ through the reconnect so another image request cannot respawn or encode
  // against the old streams while this replacement is being greeted.
  client_->ensure_connected(expected, invalidated);
}

Sidecar::Sidecar(Sidecar&& other) noexcept
    : client_(std::move(other.client_)), path_(std::move(other.path_)), child_(other.child_),
      lifeline_(other.lifeline_), spec_(std::move(other.spec_)), owned_(other.owned_),
      socket_owned_(other.socket_owned_), socket_dev_(other.socket_dev_), socket_ino_(other.socket_ino_) {
  other.lifeline_ = -1;
  other.child_ = -1;   // the moved-from object must not stop a daemon that is not its own anymore
  other.owned_ = false;
  other.socket_owned_ = false;
  other.socket_dev_ = other.socket_ino_ = 0;
}

Sidecar::~Sidecar() {
  stop();
  close_lifeline();
}

void Sidecar::close_lifeline() {
  if (lifeline_ >= 0) ::close(lifeline_);
  lifeline_ = -1;
}

void Sidecar::stop() {
  std::lock_guard<std::mutex> recovery(recovery_mu_);
  stop_unlocked();
}

void Sidecar::stop_unlocked() {
  if (!owned_) {
    socket_owned_ = false;
    return;   // a daemon named by its socket path is not ours to stop - nor its socket to remove
  }
  if (child_ == -1) {
    // A failed start can leave a stale socket. Remove it only after proving that nobody is listening;
    // a live replacement belongs to its launcher, not to this object.
    if (owned_ && socket_owned_) {
      const auto state = socket_state(path_);
      if (state == SocketState::Live || state == SocketState::Unknown) owned_ = false;
      else remove_stale_socket(path_, socket_dev_, socket_ino_);
    }
    socket_owned_ = false;
    socket_dev_ = socket_ino_ = 0;
    return;
  }

  // SIGTERM's default action ends the daemon - but the wait is bounded at both stages, so a daemon
  // that traps the signal or is slow in the driver's teardown cannot hang the server's own exit:
  // five seconds on TERM, then SIGKILL, and past that only a task stuck in the kernel can still
  // answer nothing. Every answer counts: the child or ECHILD says it is gone, and a number we no
  // longer own gets no signal - a reused pid belongs to somebody else - and no unlink.
  const pid_t child = child_;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool signalled = false, killed = false;
  for (;;) {
    pid_t answer;
    do {
      answer = ::waitpid(child, nullptr, WNOHANG);
    } while (answer == -1 && errno == EINTR);
    if (answer == child) break;
    if (answer == -1) {
      // ECHILD and every other waitpid error mean we cannot prove ownership of this pid or path.
      child_ = -1;
      owned_ = false;
      socket_owned_ = false;
      return;
    }
    if (!signalled) {
      ::kill(child, SIGTERM);
      signalled = true;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      if (killed) {
        // An uninterruptible child is no longer ours to reap or whose path we may remove.
        child_ = -1;
        owned_ = false;
        socket_owned_ = false;
        return;
      }
      ::kill(child, SIGKILL);
      killed = true;
      deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  child_ = -1;
  if (owned_ && socket_owned_) {
    const auto state = socket_state(path_);
    if (state == SocketState::Live || state == SocketState::Unknown) owned_ = false;
    else remove_stale_socket(path_, socket_dev_, socket_ino_);
  }
  socket_owned_ = false;
  socket_dev_ = socket_ino_ = 0;
}

}  // namespace vision
