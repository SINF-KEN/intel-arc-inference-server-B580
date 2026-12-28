#include "server/images.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <new>
#include <stdexcept>

#include "server/sha256.h"

namespace server {

namespace {
// the key of an image's token j: the digest's 32-bit word j % 8 with bit 31 set (outside every vocabulary)
uint32_t image_key(const std::array<uint8_t, 32>& digest, uint32_t j) {
  const uint8_t* w = digest.data() + 4 * (j % 8);
  return 0x80000000u | ((uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3]) & 0x7fffffffu);
}

// The 8 keys before the image's first token at `at` (the prompt's first 8 when it starts sooner) XORed with the words
// of the sha256 of its digest, bit 31 set: a restore past the image's first token, 8 or more positions into the
// prompt, compares 8 keys that each hold 31 bits of it, whatever the image's token count. A fixed mask per key keeps
// the keys of different text apart.
void key_window(std::vector<uint32_t>& keys, uint32_t at, const std::array<uint8_t, 32>& digest) {
  const std::array<uint8_t, 32> mask = sha256(digest.data(), digest.size());
  const size_t from = at >= 8 ? at - 8 : 0, to = std::min(keys.size(), from + 8);
  for (size_t p = from; p < to; ++p) keys[p] ^= image_key(mask, uint32_t(p - from));
}

void check_pads(const std::vector<uint32_t>& ids, size_t images, uint32_t pad) {
  const size_t pads = size_t(std::count(ids.begin(), ids.end(), pad));
  if (pads != images)
    throw std::invalid_argument("the prompt holds " + std::to_string(pads) + " image pads for " +
                                std::to_string(images) + " images");
}
}  // namespace

std::optional<VisionIface::Image> VisionIface::kept(const std::array<uint8_t, 32>& key) {
  const std::lock_guard<std::mutex> lock(kept_mu_);
  for (auto it = kept_.begin(); it != kept_.end(); ++it)
    if (it->first == key) {
      kept_.splice(kept_.begin(), kept_, it);
      return it->second;
    }
  return std::nullopt;
}

VisionIface::Probe VisionIface::probe(const std::string& url) {
  Probe p;
  p.key = sha256(url.data(), url.size());
  if (const std::optional<Image> im = kept(p.key)) {
    p.tokens = im->grid_t * (im->grid_h / merge()) * (im->grid_w / merge());
    return p;
  }
  const Header h = header(url);
  p.tokens = h.tokens;
  p.bytes = h.bytes;
  p.pixels = h.pixels;
  return p;
}

VisionIface::Image VisionIface::encode(const std::string& url, const Probe& probe, const std::function<bool()>& gone) {
  if (const std::optional<Image> im = kept(probe.key)) return *im;
  // the decode waits its turn, first come first served, and then for room among the bytes the decodes running hold
  // (asking `gone` while it waits)
  const uint64_t bytes = probe.bytes != 0 ? probe.bytes : header(url).bytes;   // kept at the probe, not now
  std::unique_lock<std::mutex> room(decode_mu_);
  const uint64_t ticket = next_decode_++;
  decode_queue_.push_back(ticket);
  while (decode_queue_.front() != ticket || (decoding_ != 0 && decoding_ + bytes > kDecodingBytes)) {
    if (gone()) {
      decode_queue_.erase(std::ranges::find(decode_queue_, ticket));
      room.unlock();
      decode_cv_.notify_all();
      throw Cancelled("the request was cancelled while its image waited to be decoded");
    }
    decode_cv_.wait_for(room, std::chrono::milliseconds(200));
  }
  decode_queue_.pop_front();
  decoding_ += bytes;
  room.unlock();
  decode_cv_.notify_all();   // the next one in the queue may fit beside it
  const auto done = [&] {
    {
      const std::lock_guard<std::mutex> lock(decode_mu_);
      decoding_ -= bytes;
    }
    decode_cv_.notify_all();
  };
  const auto seconds = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  Decoded d;
  const auto t_decode = std::chrono::steady_clock::now();
  try {
    d = decode(url);
  } catch (...) {
    done();
    throw;
  }
  done();
  Image im = d.image;
  const double decode_s = d.timed ? im.decode_s : seconds(t_decode);
  double tower_s = im.tower_s;
  im.decode_s = im.tower_s = 0;   // as the features are kept; this request's copy gets its times at the end
  {
    const std::lock_guard<std::mutex> tower(tower_mu_);
    if (gone()) throw Cancelled("the request was cancelled before its image's tower run");
    const auto t_tower = std::chrono::steady_clock::now();
    std::vector<uint16_t> features = run(d);
    if (!d.timed) tower_s = seconds(t_tower);
    // Allocate the vector object before charging the live bytes. If the shared_ptr control block cannot
    // be allocated, its constructor invokes this deleter, which restores the charge and frees the vector.
    auto tracked = std::make_unique<std::vector<uint16_t>>(std::move(features));
    const uint64_t n = tracked->size() * sizeof(uint16_t);
    *live_ += n;
    im.features = std::shared_ptr<const std::vector<uint16_t>>(
        tracked.release(), [live = live_, n](const std::vector<uint16_t>* v) {
          *live -= n;
          delete v;
        });
  }
  const std::lock_guard<std::mutex> lock(kept_mu_);
  while (*live_ > live_limit_ && !kept_.empty()) {   // the least recently used kept features go first
    bytes_ -= kept_.back().second.features->size() * 2;
    kept_.pop_back();
  }
  if (*live_ > live_limit_) throw std::bad_alloc();
  bool held = false;   // another request encoded the same URL meanwhile
  for (const auto& [key, other] : kept_)
    if (key == probe.key) {
      im = other;
      held = true;
    }
  if (!held) {
    kept_.emplace_front(probe.key, im);
    bytes_ += im.features->size() * 2;
    while (bytes_ > kept_limit_ && kept_.size() > 1) {
      bytes_ -= kept_.back().second.features->size() * 2;
      kept_.pop_back();
    }
  }
  im.decode_s = decode_s;
  im.tower_s = tower_s;
  return im;
}

ImagePrompt expand_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images, uint32_t pad,
                          uint32_t merge) {
  check_pads(ids, images.size(), pad);
  ImagePrompt out;
  out.media = std::make_shared<runtime::PromptMedia>();
  runtime::PromptMedia& m = *out.media;
  uint32_t c = 0, top = 0;   // the running position, the largest given
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.ids.push_back(id);
      out.keys.push_back(id);
      m.pos.push_back({c, c, c});
      top = std::max(top, c++);
      continue;
    }
    const VisionIface::Image& im = images[k++];
    const uint32_t rows = im.grid_h / merge, cols = im.grid_w / merge;
    m.rows.emplace_back(uint32_t(out.ids.size()), im.features);
    uint32_t j = 0;   // the image's token: its key is the digest's 32-bit word j % 8
    for (uint32_t t = 0; t < im.grid_t; ++t)
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t col = 0; col < cols; ++col, ++j) {
          out.ids.push_back(pad);
          out.keys.push_back(image_key(im.digest, j));
          m.pos.push_back({c + t, c + r, c + col});
          top = std::max({top, c + t, c + r, c + col});
        }
    c += std::max(rows, cols);
  }
  m.shift = int32_t(int64_t(top) + 1 - int64_t(out.ids.size()));
  for (size_t i = 0; i < images.size(); ++i) key_window(out.keys, m.rows[i].at, images[i].digest);
  return out;
}

ImagePrompt expand_inkling_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images,
                                  uint32_t pad, uint32_t merge, std::pair<uint32_t, uint32_t> wrap) {
  check_pads(ids, images.size(), pad);
  ImagePrompt out;
  out.media = std::make_shared<runtime::PromptMedia>();
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.ids.push_back(id);
      out.keys.push_back(id);
      continue;
    }
    const VisionIface::Image& im = images[k++];
    const uint32_t tokens = im.grid_t * (im.grid_h / merge) * (im.grid_w / merge);
    if (wrap.first != 0) {
      out.ids.push_back(wrap.first);
      out.keys.push_back(wrap.first);
    }
    out.media->rows.emplace_back(uint32_t(out.ids.size()), im.features);
    for (uint32_t j = 0; j < tokens; ++j) {
      out.ids.push_back(pad);
      out.keys.push_back(image_key(im.digest, j));
    }
    if (wrap.second != 0) {
      out.ids.push_back(wrap.second);
      out.keys.push_back(wrap.second);
    }
  }
  for (size_t i = 0; i < images.size(); ++i) key_window(out.keys, out.media->rows[i].at, images[i].digest);
  return out;
}

std::vector<uint32_t> expand_pads(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& tokens, uint32_t pad,
                                  std::pair<uint32_t, uint32_t> wrap) {
  check_pads(ids, tokens.size(), pad);
  std::vector<uint32_t> out;
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.push_back(id);
    } else {
      if (wrap.first != 0) out.push_back(wrap.first);
      out.insert(out.end(), tokens[k++], pad);
      if (wrap.second != 0) out.push_back(wrap.second);
    }
  }
  return out;
}

}  // namespace server
