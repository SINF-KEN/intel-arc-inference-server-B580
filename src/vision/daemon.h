#pragma once
// b70-visiond's body (docs/20-vision-sidecar.md): the Unix socket, the handshake, and the request
// loop in front of one Encoder. Several client streams can be accepted and drained concurrently;
// the shared encoder mutex serializes only cache lookup and tower calls, never socket reads or writes.
#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "l0/context.h"
#include "vision/encoder.h"

namespace vision {

struct DaemonOptions {
  std::string socket_path;
  uint32_t device = 0;  // the L0 device to hold, counted in this process's view (see --device)
  bool fake = false;    // report no device at all: the host-test mode, which never opens Level Zero
  std::string model;    // the release whose tower to load (--model); empty: the stand-in
  uint32_t max_pixels = 0, min_pixels = 0;  // the tower's image bounds, 0: the checkpoint's own
  // The read end of a pipe whose write end only the server that owns this daemon holds: its hang-up is that
  // server's end, however it came, and ends the daemon. -1: nobody owns it.
  int lifeline = -1;
  // What stands behind the socket, built at open() once the card is in hand: b70-visiond gives the
  // real tower for --model and leaves this empty for the stand-in (--fake, or a card with no
  // release given). A factory, so the tower's device code stays out of everything that only
  // speaks the protocol - the tests, and b70-serve's client.
  std::function<std::unique_ptr<Encoder>(l0::Context&)> make_encoder;
};

class VisionDaemon {
 public:
  explicit VisionDaemon(DaemonOptions options);
  ~VisionDaemon();
  // bind, listen, and - unless --fake - take the card: an out-of-range --device says so here, at
  // startup, with the visible-card count, instead of at the first image. A socket file left by a
  // dead daemon is replaced at bind; a path a live daemon holds is refused naming the socket, and
  // the refusal leaves that daemon's pathname untouched.
  void open();
  // One line for the log, after open(): the socket, the encoder behind it, and whose card it holds.
  std::string describe() const;
  // Poll the listener, accept clients, and serve each stream on its own worker until the process is
  // stopped or the lifeline hangs up. The workers share the encoder but serialize its calls.
  [[noreturn]] void run();

 private:
  // Workers own this state, rather than capturing the VisionDaemon object. If run() fails and the
  // object is destroyed, an existing connection can finish without a dangling this pointer.
  struct Shared {
    explicit Shared(DaemonOptions o) : options(std::move(o)) {}
    DaemonOptions options;
    // Destruction is reverse declaration order: the encoder must release its device allocations
    // before the Level Zero context that those allocations belong to is destroyed.
    std::shared_ptr<l0::Context> ctx;
    std::shared_ptr<Encoder> encoder;
    std::mutex encoder_mu;  // lookup and encode only; never held during socket I/O
  };
  static void serve(const std::shared_ptr<Shared>& shared, int client_fd);
  void remove_socket();   // the path, when it is still the socket this process bound

  std::shared_ptr<Shared> shared_;
  int listen_fd_ = -1;
  bool socket_bound_ = false;   // this process bound the path, and so owns its removal
  dev_t socket_dev_ = 0;        // inode identity of that exact socket file
  ino_t socket_ino_ = 0;
};

}  // namespace vision
