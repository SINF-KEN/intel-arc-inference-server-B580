#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spawn.h>

extern char** environ;

namespace {

using json = nlohmann::json;
constexpr uint32_t kGenerated = 32;
const char* const kPrompts[] = {"prose", "code", "cjk"};

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

std::string read_text(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) fail("cannot open '" + path + "'");
  std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  while (!text.empty() && text.back() == '\n') text.pop_back();
  return text;
}

uint32_t parse_id(const std::string& word, const std::string& path) {
  if (word.empty() || word.find_first_not_of("0123456789") != std::string::npos)
    fail("invalid id in '" + path + "': '" + word + "'");
  const unsigned long long value = std::stoull(word);
  if (value > 0xFFFFFFFFull) fail("out-of-range id in '" + path + "': '" + word + "'");
  return static_cast<uint32_t>(value);
}

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream input(path);
  if (!input) fail("cannot open '" + path + "'");
  std::vector<uint32_t> ids;
  std::string word;
  while (input >> word) ids.push_back(parse_id(word, path));
  if (!input.eof()) fail("cannot parse ids in '" + path + "'");
  if (ids.empty()) fail("no ids in '" + path + "'");
  return ids;
}

std::string id_list(const std::vector<uint32_t>& ids) {
  std::ostringstream output;
  output << '[';
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) output << ", ";
    output << ids[i];
  }
  output << ']';
  return output.str();
}

void require_equal(const std::string& prompt, const char* label, const std::vector<uint32_t>& actual,
                   const std::vector<uint32_t>& expected) {
  if (actual == expected) return;
  std::fprintf(stderr, "%s %s mismatch\n  actual:   %s\n  expected: %s\n", prompt.c_str(), label,
               id_list(actual).c_str(), id_list(expected).c_str());
  fail(prompt + " " + label + " mismatch");
}

uint16_t free_port() {
  const int socket_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (socket_fd < 0) fail("socket: " + std::string(std::strerror(errno)));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  if (::bind(socket_fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
    const std::string error = std::strerror(errno);
    ::close(socket_fd);
    fail("bind: " + error);
  }
  socklen_t length = sizeof(address);
  if (::getsockname(socket_fd, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
    const std::string error = std::strerror(errno);
    ::close(socket_fd);
    fail("getsockname: " + error);
  }
  ::close(socket_fd);
  return ntohs(address.sin_port);
}

pid_t spawn(const std::vector<std::string>& args, posix_spawn_file_actions_t* actions = nullptr) {
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const std::string& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  const int result = posix_spawn(&pid, argv.front(), actions, nullptr, argv.data(), environ);
  if (result != 0) fail("posix_spawn " + args.front() + ": " + std::strerror(result));
  return pid;
}

void stop(pid_t pid) {
  if (pid <= 0) return;
  if (::kill(pid, SIGTERM) != 0 && errno != ESRCH)
    fail("SIGTERM " + std::to_string(pid) + ": " + std::strerror(errno));
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) fail("waitpid " + std::to_string(pid) + ": " + std::strerror(errno));
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    fail("server exited unsuccessfully after SIGTERM");
}

void wait_ready(uint16_t port) {
  httplib::Client client("127.0.0.1", port);
  // B70_SERVE_WAIT_S (seconds, default 300) - a two-card model, or a busy machine, takes longer to load.
  uint32_t seconds = 300;
  if (const char* wait = std::getenv("B70_SERVE_WAIT_S")) seconds = static_cast<uint32_t>(std::strtoul(wait, nullptr, 10));
  if (seconds == 0) seconds = 300;   // 0 or not a number: the default
  for (uint32_t attempt = 0; attempt < seconds * 2; ++attempt) {
    const auto response = client.Get("/v1/models");
    if (response && response->status == 200) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  fail("b70-serve did not answer GET /v1/models within " + std::to_string(seconds) + " seconds");
}

std::vector<uint32_t> run_decode(const std::string& decode, const std::string& snapshot,
                                 const std::string& ids_path) {
  int output[2] = {-1, -1};
  if (::pipe(output) != 0) fail("pipe: " + std::string(std::strerror(errno)));
  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) fail("posix_spawn_file_actions_init failed");
  const int dup_result = posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
  const int close_read = posix_spawn_file_actions_addclose(&actions, output[0]);
  const int close_write = posix_spawn_file_actions_addclose(&actions, output[1]);
  if (dup_result != 0 || close_read != 0 || close_write != 0) {
    posix_spawn_file_actions_destroy(&actions);
    ::close(output[0]);
    ::close(output[1]);
    fail("posix_spawn_file_actions setup failed");
  }
  // Both CLIs run the int8 lm_head.
  const pid_t pid = spawn({decode, snapshot, "--ids", ids_path, "--n", "32", "--prefill"}, &actions);
  posix_spawn_file_actions_destroy(&actions);
  ::close(output[1]);
  std::string text;
  char buffer[4096];
  for (;;) {
    const ssize_t count = ::read(output[0], buffer, sizeof(buffer));
    if (count > 0) {
      text.append(buffer, static_cast<size_t>(count));
    } else if (count == 0) {
      break;
    } else if (errno != EINTR) {
      ::close(output[0]);
      fail("read b70-decode: " + std::string(std::strerror(errno)));
    }
  }
  ::close(output[0]);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) fail("waitpid b70-decode: " + std::string(std::strerror(errno)));
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) fail("b70-decode failed for '" + ids_path + "'");

  std::istringstream input(text);
  std::vector<uint32_t> ids;
  std::string word;
  while (input >> word) ids.push_back(parse_id(word, "b70-decode stdout"));
  if (!input.eof()) fail("b70-decode stdout is not ids");
  return ids;
}

}  // namespace

// `--chat` (a 5th argument) sends each prompt's text as one user message to
// /v1/chat/completions instead (the checkpoint's own chat template renders it), and runs b70-decode on the response's
// prompt_token_ids, written to a temporary file under $TMPDIR. The prompt ids are not compared
// with <name>.ids (another model's tokenisation); the generated ids are, as in the default
// mode. This is
// "a short greedy chat through the server equal to b70-decode on the same ids" for a model
// whose golden .ids are not its own.
std::string write_ids_file(const std::string& name, const std::vector<uint32_t>& ids) {
  const char* dir = std::getenv("TMPDIR");
  const std::string path = std::string(dir && *dir ? dir : "/tmp") + "/golden_server_test." +
                           std::to_string(::getpid()) + "." + name + ".ids";
  std::ofstream out(path);
  if (!out) fail("cannot write '" + path + "'");
  for (uint32_t id : ids) out << id << '\n';
  if (!out) fail("cannot write '" + path + "'");
  return path;
}

int main(int argc, char** argv) {
  const bool chat = argc == 6 && std::string(argv[5]) == "--chat";
  if (argc != 5 && !chat) {
    std::fprintf(stderr, "usage: golden_server_test <b70-serve> <b70-decode> <prompts-dir> <snapshot> [--chat]\n");
    return 2;
  }

  pid_t server = -1;
  try {
    const std::string serve = argv[1];
    const std::string decode = argv[2];
    const std::string prompts = argv[3];
    const std::string snapshot = argv[4];
    const uint16_t port = free_port();
    // B70_SERVE_ARGS (whitespace-separated) are appended to b70-serve's command line -
    // `--parallel tp`, for one, against b70-decode on ONE card. Unset: `--parallel 1` (below).
    // `--spec off`: the server's default is the model's MTP head (--spec auto), whose verify rows are not bitwise
    // the plain step's (docs/14-golden-gate.md's f32 judge grades those); this test is plain greedy against
    // b70-decode's plain list.
    std::vector<std::string> serve_args{serve, snapshot, "--host", "127.0.0.1", "--port", std::to_string(port),
                                        "--spec", "off"};
    if (const char* extra = std::getenv("B70_SERVE_ARGS")) {
      std::istringstream words(extra);
      std::string w;
      while (words >> w) serve_args.push_back(w);
    } else {
      // Unset: one card, as b70-decode. With both cards visible --parallel auto picks tp for Qwen3.8, whose default
      // (folded) crossing is not bitwise one card - cjk's ids part from b70-decode's at id 10.
      serve_args.insert(serve_args.end(), {"--parallel", "1"});
    }
    // B70_SERVE_DECODE_AFTER=1 (chat mode): collect every chat response first, stop b70-serve, THEN run b70-decode on
    // each saved prompt - a model filling both cards cannot be resident twice. Unset: b70-decode runs beside it.
    const char* after = std::getenv("B70_SERVE_DECODE_AFTER");
    const bool decode_after = chat && after != nullptr && std::string(after) == "1";
    struct Saved {
      std::string name;
      std::vector<uint32_t> prompt_ids, served_ids;
    };
    std::vector<Saved> saved;
    const auto compare_chat = [&](const std::string& name, const std::vector<uint32_t>& prompt_ids,
                                  const std::vector<uint32_t>& served_ids) {
      const std::string ids_path = write_ids_file(name, prompt_ids);
      const std::vector<uint32_t> decoded_ids = run_decode(decode, snapshot, ids_path);
      std::remove(ids_path.c_str());
      if (decoded_ids.size() != kGenerated)
        fail(name + " b70-decode returned " + std::to_string(decoded_ids.size()) + " ids, expected 32");
      const size_t compared = std::min(served_ids.size(), decoded_ids.size());
      require_equal(name, "chat generated ids", std::vector<uint32_t>(served_ids.begin(), served_ids.begin() + compared),
                    std::vector<uint32_t>(decoded_ids.begin(), decoded_ids.begin() + compared));
      std::printf("%s: chat of %zu prompt ids (first %u), %zu/%u generated ids identical to b70-decode\n", name.c_str(),
                  prompt_ids.size(), prompt_ids.empty() ? 0u : prompt_ids[0], compared, kGenerated);
    };
    // B70_SERVE_CLIENTS=N (chat mode) sends every prompt from N clients at once (one
    // thread and connection each) - under --parallel replica the two cards serve them together - and every reply is
    // held to b70-decode's ids. Unset: one client.
    size_t clients = 1;
    if (const char* c = std::getenv("B70_SERVE_CLIENTS")) clients = std::max<size_t>(1, std::strtoul(c, nullptr, 10));
    if (clients > 1 && !chat) fail("B70_SERVE_CLIENTS needs --chat");
    server = spawn(serve_args);
    wait_ready(port);
    httplib::Client client("127.0.0.1", port);

    for (const char* prompt_name : kPrompts) {
      const std::string name = prompt_name;
      if (chat) {
        const json request = {{"messages", json::array({{{"role", "user"},
                                                          {"content", read_text(prompts + "/" + name + ".txt")}}})},
                              {"max_tokens", kGenerated},
                              {"temperature", 0},
                              {"return_token_ids", true}};
        std::vector<std::string> bodies(clients), errors(clients);
        const auto post = [&](size_t c) {
          try {
            httplib::Client own("127.0.0.1", port);
            own.set_read_timeout(600, 0);
            const auto response = own.Post("/v1/chat/completions", request.dump(), "application/json");
            if (!response) fail(name + " /v1/chat/completions did not return a response");
            if (response->status != 200)
              fail(name + " /v1/chat/completions status " + std::to_string(response->status) + ": " + response->body);
            bodies[c] = response->body;
          } catch (const std::exception& e) {
            errors[c] = e.what();
          }
        };
        if (clients == 1) {
          post(0);
        } else {
          std::vector<std::thread> threads;
          for (size_t c = 0; c < clients; ++c) threads.emplace_back(post, c);
          for (std::thread& t : threads) t.join();
        }
        for (size_t c = 0; c < clients; ++c) {
          if (!errors[c].empty()) fail(errors[c]);
          const json body = json::parse(bodies[c]);
          const std::vector<uint32_t> prompt_ids = body.at("prompt_token_ids").get<std::vector<uint32_t>>();
          const std::vector<uint32_t> served_ids =
              body.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
          if (served_ids.size() > kGenerated) fail(name + " server returned more than 32 generated ids");
          const std::string label = clients == 1 ? name : name + " (client " + std::to_string(c) + ")";
          if (decode_after) {   // collected; b70-decode runs once the server is gone (below)
            saved.push_back({label, prompt_ids, served_ids});
            continue;
          }
          compare_chat(label, prompt_ids, served_ids);
        }
        continue;
      }
      const std::string ids_path = prompts + "/" + name + ".ids";
      const std::vector<uint32_t> expected_prompt = read_ids(ids_path);
      const json request = {{"prompt", read_text(prompts + "/" + name + ".txt")},
                            {"max_tokens", kGenerated},
                            {"temperature", 0},
                            {"return_token_ids", true}};
      const auto response = client.Post("/v1/completions", request.dump(), "application/json");
      if (!response) fail(name + " /v1/completions did not return a response");
      if (response->status != 200)
        fail(name + " /v1/completions status " + std::to_string(response->status) + ": " + response->body);
      const json body = json::parse(response->body);
      const std::vector<uint32_t> prompt_ids = body.at("prompt_token_ids").get<std::vector<uint32_t>>();
      const std::vector<uint32_t> served_ids =
          body.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
      require_equal(name, "prompt ids", prompt_ids, expected_prompt);
      if (served_ids.size() > kGenerated) fail(name + " server returned more than 32 generated ids");
      if (served_ids.size() < kGenerated)
        std::printf("%s: stopped on EOS after %zu/%u generated ids\n", name.c_str(), served_ids.size(), kGenerated);

      const std::vector<uint32_t> decoded_ids = run_decode(decode, snapshot, ids_path);
      if (decoded_ids.size() != kGenerated)
        fail(name + " b70-decode returned " + std::to_string(decoded_ids.size()) + " ids, expected 32");
      const size_t compared = std::min(served_ids.size(), decoded_ids.size());
      require_equal(name, "generated ids", std::vector<uint32_t>(served_ids.begin(), served_ids.begin() + compared),
                    std::vector<uint32_t>(decoded_ids.begin(), decoded_ids.begin() + compared));
      std::printf("%s: prompt ids identical, %zu/%u generated ids identical\n", name.c_str(), compared, kGenerated);
    }

    if (decode_after) {
      stop(server);
      server = -1;
      for (const Saved& r : saved) compare_chat(r.name, r.prompt_ids, r.served_ids);
    }
    stop(server);
    return 0;
  } catch (const std::exception& error) {
    const std::string message = error.what();
    try {
      stop(server);
    } catch (const std::exception& cleanup_error) {
      std::fprintf(stderr, "golden_server_test cleanup: %s\n", cleanup_error.what());
    }
    std::fprintf(stderr, "golden_server_test: %s\n", message.c_str());
    return 1;
  }
}
