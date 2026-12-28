// d1_audio_server_test - b70-serve's d1 routes with audio over HTTP (cli/d1_serve.h), d1-Omni-2B on one card:
//   1. /v1/decisions with a clip as input_audio WAV, beside a text state and as the whole state; the same clip as d1's
//      waveform form answers bit for bit the same; a 44.1 kHz stereo WAV, an MP3 and a FLAC clip, and a spoken question
//      among written ones are answered; usage counts the clip's rows;
//   2. /v1/d1/slots with a planned sequence's ids and its clip: the logits of the WAV and the waveform form equal, the
//      encodes' audio_ms answered; a run of the wrong length and a missing clip refused;
//   3. the 400s: a clip path, a picture, an unknown format, bad base64, an empty waveform, a waveform with no rate;
//   4. 413 one byte past the 256 MiB body;
//   5. 503 with Retry-After when a request would pass the live decoded audio (here 1 MiB: two 10 s clips);
//   6. --metrics: the clips encoded and their seconds;
//   7. d1-2B (when its snapshot is present) refusing audio on both routes.
// SKIP 77 without d1-Omni-2B's snapshot.
//
//   d1_audio_server_test OMNI_SNAPSHOT D1_2B_SNAPSHOT TESTS_DIR
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "audio/decode.h"
#include "audio/log_mel.h"
#include "check.h"
#include "cli/d1_serve.h"
#include "loader/snapshot.h"
#include "runtime/lfm3/decide.h"

namespace {

using json = nlohmann::ordered_json;
constexpr uint32_t kHidden = 2048;

std::string file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  CHECK(f.good());
  return std::string(std::istreambuf_iterator<char>(f), {});
}

int free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
  socklen_t n = sizeof a;
  CHECK(::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n) == 0);
  ::close(fd);
  return ntohs(a.sin_port);
}

// One model behind cli::d1::serve on its own thread, stopped when it goes.
struct Server {
  Server(const std::string& snapshot, size_t audio_budget) : port(free_port()) {
    t = std::thread([this, snapshot, audio_budget] {
      try {
        cli::d1::serve(snapshot, false, "d1-test", "127.0.0.1", port, true, std::nullopt, nullptr, [] {}, svr, audio_budget);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "serve: %s\n", e.what());
        std::exit(1);
      }
    });
    while (svr.load() == nullptr) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    svr.load()->wait_until_ready();
  }
  ~Server() {
    svr.load()->stop();
    t.join();
  }
  httplib::Result post(const std::string& path, const json& body) const {
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(300);
    return c.Post(path, body.dump(), "application/json");
  }
  json ok(const std::string& path, const json& body) const {
    const httplib::Result r = post(path, body);
    CHECK(r);
    if (r->status != 200) std::fprintf(stderr, "%s -> %d %s\n", path.c_str(), r->status, r->body.c_str());
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  }
  // the refusal's status and message
  std::pair<int, std::string> refused(const std::string& path, const json& body) const {
    const httplib::Result r = post(path, body);
    CHECK(r);
    const json j = json::parse(r->body);
    return {r->status, j["error"]["message"].get<std::string>()};
  }
  int port;
  std::atomic<httplib::Server*> svr{nullptr};
  std::thread t;
};

json input_audio(const std::string& bytes, const char* format) {
  return {{"type", "input_audio"}, {"input_audio", {{"data", cli::d1::base64(bytes.data(), bytes.size())},
                                                    {"format", format}}}};
}
json waveform(const audio::Clip& c) {
  json channels = json::array();
  for (uint32_t ch = 0; ch < c.channels; ++ch) {
    json s = json::array();
    for (size_t i = ch; i < c.samples.size(); i += c.channels) s.push_back(c.samples[i]);
    channels.push_back(std::move(s));
  }
  return {{"type", "audio"}, {"audio", c.channels == 1 ? channels[0] : channels}, {"sampling_rate", c.rate}};
}
json request(json state, json media, json questions) {
  json r{{"model", "d1-test"}, {"state", std::move(state)}, {"questions", std::move(questions)}};
  if (!media.is_null()) r["media"] = std::move(media);
  return r;
}
const json kQuestions = {{"tone", {{"type", "noul"}, {"instructions", "Is there a steady tone in the clip?"}}},
                         {"kind", {{"type", "choice"}, {"instructions", "What does the clip hold?"},
                                   {"criteria", {{"speech", "Someone speaks"}, {"music", "Music plays"},
                                                 {"tone", "A steady tone"}, {"silence", "Nothing is heard"}}}}}};

bool has(const std::string& s, const std::string& part) {
  if (s.find(part) != std::string::npos) return true;
  std::fprintf(stderr, "'%s' does not hold '%s'\n", s.c_str(), part.c_str());
  return false;
}

// The status an oversized body gets: one byte past the limit, sent whole (the server reads to the limit, then answers).
int status_of_oversized(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(uint16_t(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
  const size_t body = cli::d1::kAudioBodyBytes + 1;
  const std::string head = "POST /v1/decisions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                           "Content-Length: " + std::to_string(body) + "\r\n\r\n";
  CHECK(::send(fd, head.data(), head.size(), MSG_NOSIGNAL) == ssize_t(head.size()));
  const std::vector<char> block(size_t(1) << 20, ' ');
  for (size_t sent = 0; sent < body;) {
    const ssize_t n = ::send(fd, block.data(), std::min(block.size(), body - sent), MSG_NOSIGNAL);
    if (n <= 0) break;   // the server answered and closed
    sent += size_t(n);
  }
  char buf[256] = {};
  const ssize_t n = ::recv(fd, buf, sizeof buf - 1, 0);
  ::close(fd);
  int status = 0;
  if (n > 12) std::sscanf(buf, "HTTP/1.1 %d", &status);
  return status;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: d1_audio_server_test OMNI_SNAPSHOT D1_2B_SNAPSHOT TESTS_DIR\n");
    return 2;
  }
  std::string omni;
  try {
    omni = loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  const std::string tests = argv[3];
  const std::string wav = file(tests + "/runtime/d1_tone_3.2s.wav"), wav10 = file(tests + "/runtime/d1_tone_10.03s.wav"),
                    stereo = file(tests + "/runtime/d1_tone_0.5s_44100_stereo.wav"),
                    mp3 = file(tests + "/audio/fixtures/tone_44k_stereo.mp3"),
                    flac = file(tests + "/audio/fixtures/tone_16k.flac");
  const audio::Clip clip = audio::decode({reinterpret_cast<const uint8_t*>(wav.data()), wav.size()}, audio::Format::Wav);
  CHECK(clip.rate == 16000 && clip.channels == 1);
  const uint32_t rows = uint32_t(audio::tokens(clip.samples.size()));

  {
    const Server srv(omni, size_t(1) << 20);
    std::printf("d1_audio_server_test: d1-Omni-2B on port %d, a 3.2 s clip is %u rows\n", srv.port, rows);

    // 1. the decision route
    const json state = "Caller: hello, I am calling about my order.";
    const json a_wav = srv.ok("/v1/decisions", request(state, json::array({input_audio(wav, "wav")}), kQuestions));
    const json a_wave = srv.ok("/v1/decisions", request(state, json::array({waveform(clip)}), kQuestions));
    CHECK(a_wav["answers"] == a_wave["answers"]);
    CHECK(a_wav["answers"].contains("tone") && a_wav["answers"].contains("kind"));
    const json text_only = srv.ok("/v1/decisions", request(state, nullptr, kQuestions));
    CHECK_EQ(a_wav["usage"]["input_tokens"].get<uint32_t>(), text_only["usage"]["input_tokens"].get<uint32_t>() + rows + 2);
    (void)srv.ok("/v1/decisions", request(nullptr, json::array({input_audio(wav, "wav")}), kQuestions));
    for (const json& m : {input_audio(stereo, "wav"), input_audio(mp3, "mp3"), input_audio(flac, "flac")})
      (void)srv.ok("/v1/decisions", request(state, json::array({m}), kQuestions));
    json spoken = kQuestions;
    spoken["said"] = {{"type", "noul"}, {"instructions", input_audio(wav, "wav")}};
    const json a_spoken = srv.ok("/v1/decisions", request(state, nullptr, spoken));
    CHECK(a_spoken["answers"].contains("said"));
    std::printf("1. /v1/decisions: input_audio WAV and the waveform form answer the same; the state null; 44.1 kHz "
                "stereo WAV, MP3 and FLAC; a spoken question; usage counts the %u rows and the 2 markers\n", rows);

    // 2. the slots route: a planned sequence's ids with its clip
    {
      const runtime::lfm3::Decider decider(omni);
      const runtime::lfm3::Plan plan = decider.plan(request(state, json::array({input_audio(wav, "wav")}), kQuestions));
      const runtime::lfm3::Sequence& s = plan.sequences.at(0);
      json body{{"ids", s.ids}, {"state_len", s.state_len}, {"question", s.question}, {"slot_rows", s.slot_rows},
                {"head_rows", s.head_rows}, {"head_ids", s.head_ids}, {"state_rows", s.state_rows}};
      body["media"] = json::array({input_audio(wav, "wav")});
      const json r_wav = srv.ok("/v1/d1/slots", body);
      body["media"] = json::array({waveform(clip)});
      const json r_wave = srv.ok("/v1/d1/slots", body);
      CHECK(r_wav["logits"] == r_wave["logits"] && r_wav["slot_hidden"] == r_wave["slot_hidden"]);
      CHECK(r_wav["audio_ms"].get<double>() > 0);
      body["media"] = json::array({input_audio(stereo, "wav")});   // 0.5 s: another row count
      auto [st, why] = srv.refused("/v1/d1/slots", body);
      CHECK(st == 400 && has(why, "ids long, and media item 0 encodes to"));
      body["media"] = json::array();
      body["media"].push_back(input_audio(wav, "wav"));
      body["media"].push_back(input_audio(wav, "wav"));
      std::tie(st, why) = srv.refused("/v1/d1/slots", body);
      CHECK(st == 400 && has(why, "1 <|audio|> runs and media 2 clips"));
      std::printf("2. /v1/d1/slots: the WAV and the waveform form give the same logits and hidden rows (audio %.2f "
                  "ms); a run of another length and an extra clip refused\n", r_wav["audio_ms"].get<double>());
    }

    // 3. the refusals
    const std::pair<json, const char*> bad[] = {
        {{{"type", "audio"}, {"path", "/etc/clip.wav"}}, "this server reads no files"},
        {{{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}, "vision tower"},
        {input_audio(wav, "ogg"), "this server reads wav, mp3 and flac"},
        {{{"type", "input_audio"}, {"input_audio", {{"data", "%%%"}, {"format", "wav"}}}}, "media item 0"},
        {{{"type", "audio"}, {"audio", json::array()}, {"sampling_rate", 16000}}, "\"audio\" is the waveform"},
        {{{"type", "audio"}, {"audio", {0.1, 0.2}}}, "needs its sampling_rate"},
    };
    for (const auto& [item, why] : bad) {
      const auto [st, msg] = srv.refused("/v1/decisions", request(state, json::array({item}), kQuestions));
      CHECK(st == 400 && has(msg, why));
    }
    json deep = json::array();
    for (int i = 0; i < 1000; ++i) deep = json::array({deep});
    for (const char* route : {"/v1/decisions", "/v1/d1/slots"}) {
      const auto [st, msg] = srv.refused(route, request(deep, nullptr, kQuestions));
      CHECK(st == 400 && has(msg, "nests more than 256 levels deep"));
    }
    std::printf("3. 400 for a clip path, a picture, an unknown format, bad base64, an empty waveform, one with no "
                "rate and a body nested 1,000 deep\n");

    // 4. the body limit
    CHECK_EQ(status_of_oversized(srv.port), 413);
    std::printf("4. 413 past the %zu MiB body\n", cli::d1::kAudioBodyBytes >> 20);

    // 5. the live budget: one 10 s clip holds 0.64 MB of the 1 MiB, two do not fit
    (void)srv.ok("/v1/decisions", request(state, json::array({input_audio(wav10, "wav")}), kQuestions));
    {
      const httplib::Result r = srv.post("/v1/decisions", request(state, json::array({input_audio(wav10, "wav"),
                                                                                      input_audio(wav10, "wav")}),
                                                                   kQuestions));
      CHECK(r && r->status == 503 && r->get_header_value("Retry-After") == "1");
    }
    std::printf("5. 503 with Retry-After past the live decoded audio (two 10 s clips over a 1 MiB budget)\n");

    // 6. the metrics
    {
      httplib::Client c("127.0.0.1", srv.port);
      const httplib::Result m = c.Get("/metrics");
      CHECK(m && m->status == 200);
      CHECK(has(m->body, "b70:d1_audio_clips_total{") && has(m->body, "b70:d1_audio_seconds_total{"));
      CHECK(m->body.find("b70:d1_audio_clips_total{model_name=\"d1-test\",engine=\"0\"} 0") == std::string::npos);
    }
    std::printf("6. --metrics counts the clips encoded and their seconds\n");
  }

  // 7. d1-2B
  try {
    const std::string d12b = loader::resolve_snapshot(argv[2]);
    const Server srv(d12b, cli::d1::kLiveAudioBytes);
    auto [st, why] = srv.refused("/v1/decisions", request("a state", json::array({input_audio(wav, "wav")}), kQuestions));
    CHECK(st == 400 && has(why, "this checkpoint has none"));
    json body{{"ids", {1, 2, 3}}, {"state_len", 3}, {"question", {-1, -1, -1}}};
    body["media"] = json::array({input_audio(wav, "wav")});
    std::tie(st, why) = srv.refused("/v1/d1/slots", body);
    CHECK(st == 400 && has(why, "this checkpoint has none"));
    std::printf("7. d1-2B refuses audio on /v1/decisions and /v1/d1/slots\n");
  } catch (const std::runtime_error& e) {
    std::printf("7. skipped: %s\n", e.what());
  }
  std::printf("d1_audio_server_test OK\n");
  return 0;
}
