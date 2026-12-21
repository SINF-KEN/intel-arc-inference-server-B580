#include "server/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

namespace server {

struct PrefixCache::Entry {
  bool is_block = true;
  Entry* parent = nullptr;               // nullptr only for the root
  uint64_t hash = 0;                     // the chain: hash(parent->hash, ids)
  uint64_t id = 0;                       // the disk tier's chain (disk_chain), set when the tier is on
  uint32_t begin = 0, end = 0;           // KV [begin, end); a snapshot's pos is `end`
  std::vector<uint32_t> ids;             // ids [begin, end), exact
  void* state = nullptr;                 // snapshot only
  void* kv = nullptr;                    // KV [begin, end) in save_kv's layout (may be null)
  void* head = nullptr;                  // a prompt-end snapshot's head image (may be null)
  size_t bytes = 0;                      // everything it holds
  // A snapshot's two allocations: `state` holds the state then the head (state_alloc bytes), `kv` the tail's KV (the
  // rest of `bytes`). A block's one allocation is `kv`.
  size_t state_alloc = 0;
  std::vector<Entry*> children;
  uint64_t lru = 0;
  bool reused = false;   // restored since the last second chance
  int pins = 0;
  bool ready = false;
  // The disk tier. A stub (resident false) is an entry only its file holds: its ids, sizes and place in the tree stay
  // (`bytes` and `state_alloc` are what a promotion allocates), its memory is gone.
  bool resident = true;
  bool with_head = false;                // a snapshot that keeps a head image
  bool anywhere = false;                 // a restore point off the grid (reserve's `anywhere`)
  bool on_disk = false;                  // its file is complete
  bool writing = false;                  // queued for the writer: its memory must stay as it is
  bool dead = false;                     // its file is gone (or its parent's is): never a hit again
  bool in_plan = false;                  // plan() holds a pointer to it: it may become a stub, never leave the tree
  int res_kids = 0;                      // children that are resident
  std::string file;
};

namespace {
uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// The marker of a zero-byte snapshot's storage (reserve()); never read or written.
uint8_t kNoBytes = 0;

bool same_ids(const std::vector<uint32_t>& a, const uint32_t* b) {
  return std::memcmp(a.data(), b, a.size() * sizeof(uint32_t)) == 0;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

const char* plan_kind_name(PrefixCache::Plan::Kind k) {
  switch (k) {
    case PrefixCache::Plan::Cold: return "cold";
    case PrefixCache::Plan::Continue: return "continue";
    case PrefixCache::Plan::Restore: return "restore";
  }
  return "?";
}

uint64_t store_root(uint64_t kv_form, uint64_t drafter_key) {
  if (drafter_key == 0) return kv_form;
  return splitmix(kv_form ^ splitmix(drafter_key ^ 0xD5A61266F0C9392Cull));
}

PrefixCache::PrefixCache(size_t budget_bytes, size_t state_bytes, size_t kv_bytes_per_pos,
                         uint32_t block, HostAlloc& alloc, HashFn hash, uint64_t kv_form, uint32_t grid)
    : PrefixCache(budget_bytes, state_bytes, [kv_bytes_per_pos](uint32_t n) { return kv_bytes_per_pos * n; },
                  block, alloc, std::move(hash), kv_form, 0, grid) {}

PrefixCache::PrefixCache(size_t budget_bytes, size_t state_bytes, KvBytesFn kv_bytes, uint32_t block,
                         HostAlloc& alloc, HashFn hash, uint64_t kv_form, size_t head_bytes, uint32_t grid)
    : budget_(budget_bytes),
      state_bytes_(state_bytes),
      head_bytes_(head_bytes),
      kv_bytes_(std::move(kv_bytes)),
      block_(block),
      grid_(grid),
      alloc_(alloc),
      hash_(std::move(hash)),
      root_(std::make_unique<Entry>()) {
  if (const char* v = std::getenv("B70_PREFIX_SECOND_CHANCE"); v && *v) {
    if (std::strcmp(v, "1") == 0) second_chance_ = true;
    else if (std::strcmp(v, "0") != 0)
      throw std::invalid_argument("B70_PREFIX_SECOND_CHANCE must be 0 or 1");
  }
  root_->ready = true;
  root_->hash = kv_form;   // every chain starts from the KV form (0 = bf16)
  root_->id = kv_form;
}

uint64_t PrefixCache::kv_form() const { return root_->hash; }

PrefixCache::~PrefixCache() {
  disk_.reset();   // the writer finishes before the memory it reads from goes back
  for (auto& e : all_) everybody_wants_a_backstage_pass(*e);
}

void PrefixCache::everybody_wants_a_backstage_pass(const Entry& e) {
  if (!e.resident) return;
  if (e.state_alloc) alloc_.free(e.state, e.state_alloc);
  if (e.kv && e.bytes > e.state_alloc) alloc_.free(e.kv, e.bytes - e.state_alloc);
}

size_t PrefixCache::entries() const { return n_resident_; }

uint64_t PrefixCache::hash(uint64_t parent, const uint32_t* ids, size_t n) const {
  if (hash_) return hash_(parent, ids, n);
  uint64_t h = splitmix(parent ^ 0x5851F42D4C957F2Dull);
  for (size_t i = 0; i < n; ++i) h = splitmix(h ^ ids[i]);
  return splitmix(h ^ n);
}

PrefixCache::Entry* PrefixCache::find_block(Entry* parent, const uint32_t* ids) const {
  const uint64_t h = hash(parent->hash, ids, block_);
  for (Entry* c : parent->children)
    if (c->is_block && c->ready && !c->dead && c->hash == h && same_ids(c->ids, ids)) return c;
  return nullptr;
}

PrefixCache::Entry* PrefixCache::find_snap(Entry* parent, const uint32_t* ids,
                                           uint32_t end) const {
  const uint32_t n = end - parent->end;
  const uint64_t h = hash(parent->hash, ids, n);
  for (Entry* c : parent->children)
    if (!c->is_block && !c->dead && c->end == end && c->hash == h && same_ids(c->ids, ids)) return c;
  return nullptr;
}

void PrefixCache::pin(Entry* e) {
  ++e->pins;
  pinned_.push_back(e);
}

void PrefixCache::but_a_rooms_too_small_cant_fit_that_mass(Entry* e) {
  Entry* p = e->parent;
  p->children.erase(std::find(p->children.begin(), p->children.end(), e));
  everybody_wants_a_backstage_pass(*e);
  if (e->resident) {
    used_ -= e->bytes;
    --n_resident_;
    --p->res_kids;
  }
  if (e->dead) --n_dead_;
  if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
  auto it = std::find_if(all_.begin(), all_.end(), [e](const auto& u) { return u.get() == e; });
  all_.erase(it);
}

bool PrefixCache::excommunicado() {
  reap();
  Entry* victim = nullptr;
  Entry* cold = nullptr;
  for (auto& u : all_) {
    Entry* e = u.get();
    if (!e->resident || e->res_kids != 0 || e->pins > 0 || !e->ready || e->writing) continue;
    if (e->in_plan && (!e->on_disk || e->dead)) continue;   // it would leave the tree under plan()
    if (victim == nullptr || e->lru < victim->lru) victim = e;
    if (second_chance_ && !e->reused && (!cold || e->lru < cold->lru)) cold = e;
  }
  if (victim == nullptr) return false;
  // A run of one-off prompts can flush a shared prefix. Move a restored snapshot to the back once.
  // If every eligible leaf was reused, fall back to ordinary LRU.
  if (victim->reused && cold) {
    victim->reused = false;
    victim->lru = ++clock_;
    victim = cold;
  }
  // A dropped snapshot is a prefix cache miss for the next prompt that would have restored from it: say so.
  const bool kept = victim->on_disk && !victim->dead;
  std::print(stderr, "prefix cache: full - dropped {} ending at {:d} ids ({:.1f} MB) for a new entry{}; "
                     "{:d} entries left, {:.2f} of {:.2f} GB\n",
             victim->is_block ? "block" : "snapshot", victim->end, victim->bytes / 1e6,
             !disk_ ? "" : kept ? " (still on disk)" : victim->children.empty() ? " (not on disk)"
                                                     : " (not on disk, nor the entries under it)", n_resident_ - 1,
             (used_ - victim->bytes) / 1e9, budget_ / 1e9);
  if (kept) {
    to_stub(victim);
  } else if (victim->children.empty()) {
    but_a_rooms_too_small_cant_fit_that_mass(victim);
  } else {
    // Stubs hang off an entry with no file (its write was skipped or its file pruned): only it leads to them, and
    // after a restart their files have no parent. Its memory goes now; it and they are dead until reap_dead() drops
    // them, so a parent that is never written does not hold the RAM tier.
    to_stub(victim);
    mark_dead(victim);
    reap_dead();
  }
  return true;
}

bool PrefixCache::clear_the_chimney(size_t bytes) {
  if (bytes > budget_) return false;
  while (used_ + bytes > budget_)
    if (!excommunicado()) return false;
  return true;
}

void* PrefixCache::alloc(size_t bytes) {
  if (!clear_the_chimney(bytes)) return nullptr;
  for (;;) {
    if (void* p = alloc_.alloc(bytes)) return p;
    if (!excommunicado()) return nullptr;   // fragmentation: free more and retry
  }
}

PrefixCache::Slot PrefixCache::reserve(const std::vector<uint32_t>& ids, uint32_t end,
                                       bool is_block_end, bool head, bool anywhere) {
  reap();
  Slot slot;
  if (end == 0 || ids.size() < end) return slot;
  contract_assert(is_block_end == (end % block_ == 0));
  const uint32_t base = end / block_ * block_;
  // The chain of present blocks, pinned so that making room cannot evict it.
  Entry* node = root_.get();
  uint32_t at = 0;
  while (at < base) {
    Entry* b = find_block(node, ids.data() + at);
    if (b == nullptr) break;
    b->lru = ++clock_;
    pin(b);
    maybe_write(b);
    touch(b);
    node = b;
    at += block_;
  }
  // The missing blocks, in order; a block that cannot be stored ends the chain.
  while (at < base) {
    const size_t bytes = kv_bytes_(block_);
    void* p = alloc(bytes);
    if (p == nullptr) return slot;
    auto e = std::make_unique<Entry>();
    e->parent = node;
    e->begin = at;
    e->end = at + block_;
    e->ids.assign(ids.begin() + at, ids.begin() + at + block_);
    e->hash = hash(node->hash, e->ids.data(), block_);
    if (disk_) e->id = disk_chain(node->id, e->ids.data(), block_);
    e->kv = p;
    e->bytes = bytes;
    e->lru = ++clock_;
    used_ += bytes;
    node->children.push_back(e.get());
    ++node->res_kids;
    ++n_resident_;
    pin(e.get());
    slot.kv.push_back({at, at + block_, p});
    slot.entries.push_back(e.get());
    node = e.get();
    all_.push_back(std::move(e));
    at += block_;
  }
  // The snapshot at `end`, under the block that ends at base.
  if (Entry* s = find_snap(node, ids.data() + base, end)) {
    s->lru = ++clock_;
    maybe_write(s);
    touch(s);
    return slot;
  }
  const size_t kv = end > base ? kv_bytes_(end - base) : 0;
  const size_t hb = head ? head_bytes_ : 0;
  const size_t sb = state_bytes_ + hb;
  // The state (with the head) and the tail's KV are two allocations. Every state is the same size and a tail at most
  // a block, so each fits the hole an evicted snapshot or block left in the pinned pieces; one allocation of their sum
  // fitted neither, and after a long prompt's snapshot at every block end the pieces held no hole that large - the
  // store kept a session's blocks and lost every snapshot, so nothing of it could be restored.
  // an engine without recurrent state (state_bytes() == 0) has an empty snapshot at a block end - a
  // restore point that costs nothing. It gets no allocation (a HostAlloc need not hand out zero bytes) and a non-null
  // marker, so the slot is still filled (save_state of zero bytes) and plan() still hands it to load_state, which
  // restores pos alone; everybody_wants_a_backstage_pass() frees only what was allocated.
  void* p = sb != 0 ? alloc(sb) : static_cast<void*>(&kNoBytes);
  if (p == nullptr) return slot;
  used_ += sb;   // counted before the KV's room is made, so the budget holds both
  void* q = nullptr;
  if (kv != 0 && (q = alloc(kv)) == nullptr) {
    if (sb != 0) alloc_.free(p, sb);
    used_ -= sb;
    return slot;
  }
  auto e = std::make_unique<Entry>();
  e->is_block = false;
  e->parent = node;
  e->begin = base;
  e->end = end;
  e->ids.assign(ids.begin() + base, ids.begin() + end);
  e->hash = hash(node->hash, e->ids.data(), end - base);
  if (disk_) e->id = disk_chain(node->id, e->ids.data(), end - base);
  e->state = p;
  e->kv = q;
  e->head = hb ? static_cast<uint8_t*>(p) + state_bytes_ : nullptr;
  e->with_head = hb != 0;
  e->anywhere = anywhere;
  e->state_alloc = sb;
  e->bytes = sb + kv;
  e->lru = ++clock_;
  used_ += kv;
  node->children.push_back(e.get());
  ++node->res_kids;
  ++n_resident_;
  pin(e.get());
  slot.state = p;
  slot.head = e->head;
  if (kv) slot.kv.push_back({base, end, e->kv});
  slot.entries.push_back(e.get());
  all_.push_back(std::move(e));
  return slot;
}

void PrefixCache::commit(const Slot& slot) {
  for (Entry* e : slot.entries) {
    e->ready = true;
    maybe_write(e);
  }
}

void PrefixCache::release() {
  holding_ = false;
  held_.clear();
  for (Entry* e : pinned_) --e->pins;
  pinned_.clear();
  // Reserved and never committed (the engine threw while filling): drop, deepest first.
  for (bool again = true; again;) {
    again = false;
    for (auto& u : all_) {
      Entry* e = u.get();
      if (!e->ready && e->children.empty()) {
        but_a_rooms_too_small_cant_fit_that_mass(e);
        again = true;
        break;
      }
    }
  }
}

uint64_t PrefixCache::keep(const std::vector<uint32_t>& ids, uint32_t end, uint32_t* restore_at) {
  if (restore_at) *restore_at = 0;
  std::vector<Entry*> held;
  Entry* node = root_.get();
  while (node->end + block_ <= end) {
    Entry* b = find_block(node, ids.data() + node->end);
    if (b == nullptr || !b->ready) break;
    held.push_back(b);
    node = b;
  }
  if (end != 0)   // its snapshot hangs off the block at its base (the chain's end when the store has every block)
    if (Entry* s = find_snap(node, ids.data() + node->end, end); s != nullptr && s->ready) {
      held.push_back(s);
      if (restore_at) *restore_at = end;
    }
  if (held.empty()) return 0;
  for (Entry* e : held) ++e->pins;
  kept_[++next_keep_] = std::move(held);
  return next_keep_;
}

uint32_t PrefixCache::holds(const std::vector<uint32_t>& ids, uint32_t end, bool* snapshot) const {
  uint32_t n = 0;
  Entry* node = root_.get();
  while (node->end + block_ <= end) {
    Entry* b = find_block(node, ids.data() + node->end);
    if (b == nullptr) break;
    ++n;
    node = b;
  }
  const Entry* s = end != 0 ? find_snap(node, ids.data() + node->end, end) : nullptr;
  *snapshot = s != nullptr && s->ready;
  return n;
}

void PrefixCache::unkeep(uint64_t handle) {
  const auto it = kept_.find(handle);
  if (it == kept_.end()) return;
  for (Entry* e : it->second) --e->pins;
  kept_.erase(it);
}

PrefixCache::Plan PrefixCache::plan(const std::vector<uint32_t>& prompt,
                                    const std::vector<uint32_t>& resident, bool resident_valid,
                                    bool whole, bool continues) {
  Plan out;
  const uint32_t len = uint32_t(prompt.size());
  if (len == 0) return out;
  reap();
  promoted_ = 0;
  promoted_bytes_ = 0;
  promoted_ms_ = 0;
  uint32_t lcp = 0;
  if (resident_valid) {
    const size_t n = std::min(prompt.size(), resident.size());
    while (lcp < n && prompt[lcp] == resident[lcp]) ++lcp;
  }
  const bool cont = continues && resident_valid && !resident.empty() && resident.size() <= len - 1 &&
                    lcp == resident.size();

  // The snapshots whose ids are prompt[0:p], p <= len - 1 - or with `whole` p == len for one that keeps a head
  // image - each with the number of matched blocks below it; the deepest that can be restored is the restore point.
  // Below len a prompt-pass snapshot counts only at a multiple of the grid: the prefill from there computes the rest
  // as a cold run does. The prompt end it also keeps (at most grid - 1 further) serves the same prompt whole.
  const uint32_t top = whole ? len : len - 1;
  std::vector<Entry*> chain;             // matched blocks, root excluded
  struct Candidate {
    Entry* snap;
    size_t blocks;
  };
  std::vector<Candidate> candidates;
  Entry* node = root_.get();
  for (;;) {
    for (Entry* c : node->children) {
      if (c->is_block || !c->ready || c->dead) continue;
      const uint32_t e = c->end;
      if (e > len - 1 && (e > top || !c->with_head)) continue;
      if (c->anywhere ? prompt_pass_only_ : e < len && e % grid_ != 0) continue;
      if (c->hash != hash(node->hash, prompt.data() + node->end, e - node->end)) continue;
      if (!same_ids(c->ids, prompt.data() + node->end)) continue;
      candidates.push_back({c, chain.size()});
    }
    if (node->end + block_ > top) break;
    Entry* b = find_block(node, prompt.data() + node->end);
    if (b == nullptr) break;
    chain.push_back(b);
    node = b;
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& a, const Candidate& b) { return a.snap->end > b.snap->end; });
  // Every candidate and the chain stay in the tree until plan() returns: reading one in makes room by evicting, which
  // frees a leaf that has no file (a shallower candidate the plan may fall back to), and a prune reaped meanwhile can
  // mark one dead. Making them stubs stays allowed, so a deeper restore point can still push out the shallower ones.
  const auto hold = [&](bool on) {
    for (Entry* b : chain) b->in_plan = on;
    for (const Candidate& c : candidates) c.snap->in_plan = on;
  };
  hold(true);

  // The deepest one whose entries are all in RAM or can be read into it; a file that is gone or fails its checks
  // sends the plan to the next best, and with none left it continues the resident session or starts cold.
  for (const Candidate& cand : candidates) {
    Entry* best = cand.snap;
    if (cont && best->end <= resident.size()) break;
    if (best->dead) continue;
    const uint32_t d = std::min(lcp, best->end);
    std::vector<Entry*> need;            // what the restore reads
    for (size_t i = 0; i < cand.blocks; ++i)
      if (chain[i]->end > d) need.push_back(chain[i]);
    need.push_back(best);
    if (!bring_in(need)) continue;
    out.kind = Plan::Restore;
    out.restart = best->end;
    out.state = best->state;
    if (best->end == len) out.head = best->head;
    out.kv_from = best->end;
    for (size_t i = 0; i < cand.blocks; ++i) {   // blocks below the snapshot's base only
      Entry* b = chain[i];
      if (b->end > d) {
        out.kv.push_back({b->begin, b->end, b->kv});
        out.kv_from = std::min(out.kv_from, b->begin);
      }
      b->lru = ++clock_;
      pin(b);
      maybe_write(b);
      touch(b);
    }
    if (best->end > best->begin && best->end > d) {
      out.kv.push_back({best->begin, best->end, best->kv});
      out.kv_from = std::min(out.kv_from, best->begin);
    }
    best->lru = ++clock_;
    best->reused = second_chance_;
    pin(best);
    maybe_write(best);
    touch(best);
    hold(false);
    reap_dead();                         // best and its blocks are pinned now
    out.disk_entries = promoted_;
    out.disk_bytes = promoted_bytes_;
    out.disk_ms = promoted_ms_;
    return out;
  }
  hold(false);
  reap_dead();
  if (cont) {
    out.kind = Plan::Continue;
    out.restart = uint32_t(resident.size());
    out.kv_from = out.restart;
  }
  out.disk_entries = promoted_;
  out.disk_bytes = promoted_bytes_;
  out.disk_ms = promoted_ms_;
  return out;
}

// ---- the disk tier -----------------------------------------------------------------

DiskMeta PrefixCache::meta_of(const Entry& e) const {
  DiskMeta m;
  m.is_block = e.is_block;
  m.begin = e.begin;
  m.end = e.end;
  m.id = e.id;
  m.parent_id = e.parent->id;
  m.state_bytes = e.state_alloc;
  m.kv_bytes = e.bytes - e.state_alloc;
  m.head = e.with_head;
  m.anywhere = e.anywhere;
  m.ids = e.ids;
  return m;
}

void PrefixCache::enable_disk(const DiskConfig& cfg) {
  DiskIdentity id;
  id.model = cfg.model;
  id.root = root_->hash;
  id.state_bytes = state_bytes_;
  id.kv_block_bytes = kv_bytes_(block_);
  id.head_bytes = head_bytes_;
  id.block = block_;
  disk_ = std::make_unique<PrefixDisk>(cfg, id);
  std::vector<PrefixDisk::File> files = disk_->scan();
  // Parents before their children: by end, a block before the snapshot that ends where it does.
  std::sort(files.begin(), files.end(), [](const PrefixDisk::File& a, const PrefixDisk::File& b) {
    return a.meta.end != b.meta.end ? a.meta.end < b.meta.end : a.meta.is_block && !b.meta.is_block;
  });
  // A block is found by its end and id; two files with both (an id collision) are neither believed.
  std::map<std::pair<uint32_t, uint64_t>, int> twins;
  for (const auto& f : files)
    if (f.meta.is_block) ++twins[{f.meta.end, f.meta.id}];
  std::map<std::pair<uint32_t, uint64_t>, Entry*> blocks;
  size_t found = 0, bytes = 0, dropped = 0;
  for (auto& f : files) {
    DiskMeta& m = f.meta;
    Entry* parent = nullptr;
    if (m.begin == 0) {
      parent = root_.get();
    } else if (const auto it = blocks.find({m.begin, m.parent_id}); it != blocks.end()) {
      parent = it->second;
    }
    const uint32_t n = m.end - m.begin;
    bool ok = parent != nullptr && parent->id == m.parent_id && m.ids.size() == n &&
              (!m.is_block || twins[{m.end, m.id}] == 1) &&
              disk_chain(parent->id, m.ids.data(), m.ids.size()) == m.id;
    if (ok && m.is_block)
      ok = m.begin % block_ == 0 && n == block_ && m.state_bytes == 0 && !m.head && m.kv_bytes == kv_bytes_(block_);
    else if (ok)
      ok = m.end != 0 && m.begin == m.end / block_ * block_ && (!m.head || head_bytes_ != 0) &&
           m.state_bytes == state_bytes_ + (m.head ? head_bytes_ : 0) && m.kv_bytes == (n ? kv_bytes_(n) : 0);
    if (!ok) {
      disk_->remove(f.name);
      ++dropped;
      continue;
    }
    auto e = std::make_unique<Entry>();
    e->is_block = m.is_block;
    e->parent = parent;
    e->begin = m.begin;
    e->end = m.end;
    e->ids = std::move(m.ids);
    e->hash = hash(parent->hash, e->ids.data(), e->ids.size());
    e->id = m.id;
    e->state_alloc = m.state_bytes;
    e->bytes = m.state_bytes + m.kv_bytes;
    e->with_head = m.head;
    e->anywhere = m.anywhere;
    e->resident = false;
    e->ready = true;
    e->on_disk = true;
    e->file = f.name;
    parent->children.push_back(e.get());
    by_file_[f.name] = e.get();
    if (e->is_block) blocks[{e->end, e->id}] = e.get();
    all_.push_back(std::move(e));
    ++found;
    bytes += f.bytes;
  }
  std::print(stderr, "prefix cache disk: {} (namespace {}), cap {:.1f} GB ({}); {:d} entries, {:.2f} GB found{}\n",
             cfg.dir.c_str(), disk_->ns().substr(0, 8).c_str(), cfg.cap_bytes / 1e9, cfg.cap_why.c_str(), found,
             bytes / 1e9, dropped ? std::format("; {:d} unusable files deleted", dropped).c_str() : "");
}

void PrefixCache::forget_disk() {
  if (disk_) disk_->forget();
}

size_t PrefixCache::disk_entries() {
  reap();
  return size_t(std::count_if(all_.begin(), all_.end(), [](const auto& e) { return e->on_disk; }));
}

void PrefixCache::reap() {
  if (!disk_) return;
  std::vector<PrefixDisk::Done> done;
  std::vector<std::string> pruned;
  disk_->reap(done, pruned);
  for (const PrefixDisk::Done& d : done) {
    Entry* e = static_cast<Entry*>(d.token);
    e->writing = false;
    e->on_disk = d.ok;
    // its parent went while it was written: the file goes too, unless a newer entry of the same ids owns the name
    if (d.ok && e->dead && !by_file_.contains(e->file)) disk_->remove(e->file);
    if (!d.ok) {
      if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
      e->file.clear();
    }
  }
  for (const std::string& name : pruned) {
    const auto f = by_file_.find(name);
    if (f == by_file_.end()) continue;
    Entry* e = f->second;
    by_file_.erase(f);
    e->on_disk = false;
    e->file.clear();
    if (!e->resident) mark_dead(e);   // only the disk held it
  }
  reap_dead();
}

void PrefixCache::maybe_write(Entry* e, bool past_queue) {
  if (!disk_ || !e->ready || !e->resident || e->on_disk || e->writing || e->dead) return;
  if (holding_) {
    held_.push_back(e);   // twice is harmless: the second maybe_write() finds it writing
    return;
  }
  const DiskMeta m = meta_of(*e);
  const std::string name = disk_file_name(m);
  if (!disk_->write(name, m, e->state, e->kv, e, past_queue)) return;
  e->writing = true;
  e->file = name;
  by_file_[name] = e;
}

void PrefixCache::hold_writes(bool hold) {
  holding_ = hold;
  if (!hold)
    for (Entry* e : std::exchange(held_, {})) maybe_write(e, true);
}

void PrefixCache::touch(Entry* e) {
  if (disk_ && e->on_disk) disk_->touch(e->file);
}

void PrefixCache::to_stub(Entry* e) {
  everybody_wants_a_backstage_pass(*e);
  used_ -= e->bytes;
  --n_resident_;
  --e->parent->res_kids;
  e->resident = false;
  e->reused = false;
  e->state = e->kv = e->head = nullptr;
}

// An entry that was dropped and a restore needs again gets its memory as a store does: the same allocator (so the
// pinned, locked pieces) and the same eviction of what has been used least.
bool PrefixCache::map_in(Entry* e) {
  const size_t sb = e->state_alloc, kv = e->bytes - sb;
  void* p = nullptr;
  void* q = nullptr;
  if (e->is_block) {
    if ((q = alloc(kv)) == nullptr) return false;
    used_ += kv;
  } else {
    p = sb != 0 ? alloc(sb) : static_cast<void*>(&kNoBytes);
    if (p == nullptr) return false;
    used_ += sb;
    if (kv != 0 && (q = alloc(kv)) == nullptr) {
      if (sb != 0) alloc_.free(p, sb);
      used_ -= sb;
      return false;
    }
    used_ += kv;
  }
  e->state = p;
  e->kv = q;
  e->head = e->with_head ? static_cast<uint8_t*>(p) + state_bytes_ : nullptr;
  e->resident = true;
  ++n_resident_;
  ++e->parent->res_kids;
  return true;
}

bool PrefixCache::promote(Entry* e) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!map_in(e)) return false;
  const PrefixDisk::Read r = disk_->read(e->file, meta_of(*e), e->state, e->kv);
  if (r == PrefixDisk::Read::Ok) {
    e->lru = ++clock_;
    ++promoted_;
    promoted_bytes_ += e->bytes;
    promoted_ms_ += ms_since(t0);
    return true;
  }
  std::print(stderr, "prefix cache disk: the file of the {} ending at {:d} ids is {}; restoring from an earlier point\n",
             e->is_block ? "block" : "snapshot", e->end,
             r == PrefixDisk::Read::Missing ? "gone (pruned?)" : "damaged and was deleted");
  to_stub(e);
  e->on_disk = false;                    // nothing to delete; mark_dead() takes its name out of by_file_
  mark_dead(e);
  return false;
}

bool PrefixCache::bring_in(const std::vector<Entry*>& need) {
  size_t total = 0;
  for (const Entry* e : need) total += e->bytes;
  if (total > budget_) return false;     // more than the RAM tier can hold at once
  for (Entry* e : need) ++e->pins;       // nothing read in for this restore is evicted by the next read
  bool ok = true;
  for (Entry* e : need)
    if (!e->resident && !promote(e)) {
      ok = false;
      break;
    }
  for (Entry* e : need) --e->pins;
  return ok;
}

void PrefixCache::mark_dead(Entry* e) {
  if (e->dead) return;
  e->dead = true;
  ++n_dead_;
  e->lru = 0;                            // the first to go when it is in RAM
  if (!e->file.empty()) {
    if (disk_ && e->on_disk) disk_->remove(e->file);
    if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
  }
  e->on_disk = false;
  for (Entry* c : e->children) mark_dead(c);
}

void PrefixCache::reap_dead() {
  for (bool again = n_dead_ != 0; again;) {
    again = false;
    for (auto& u : all_) {
      Entry* e = u.get();
      if (e->dead && e->children.empty() && e->pins == 0 && !e->writing && !e->in_plan) {
        but_a_rooms_too_small_cant_fit_that_mass(e);
        again = true;
        break;
      }
    }
  }
}

// ---- the request path --------------------------------------------------------------

PrefixSession::PrefixSession(EngineIface& engine, size_t budget_bytes, HostAlloc* alloc, const DiskConfig* disk,
                             bool recompute_answers)
    : engine_(engine), recompute_(recompute_answers) {
  if (budget_bytes == 0) return;
  if (alloc == nullptr) throw std::invalid_argument("PrefixSession: a budget needs an allocator");
  cache_ = std::make_unique<PrefixCache>(budget_bytes, engine.state_bytes(),
                                         [this](uint32_t n) { return engine_.kv_bytes(n); },
                                         engine.block(), *alloc, PrefixCache::HashFn{},
                                         store_root(engine.kv_form(), engine.drafter_key()),
                                         engine.head_bytes(), engine.restore_grid());
  cache_->prompt_pass_only(recompute_);
  if (disk != nullptr) cache_->enable_disk(*disk);
  engine_.set_block_hook([this](uint32_t end, bool is_block_end) {
    if (prompt_ == nullptr) return;
    // --prefix-split-last's prompt end (len - 1) is restored there wherever it sits - with recompute_answers only on
    // the grid, as every prompt-pass snapshot
    store(*prompt_, end, is_block_end, end == head_at_, split_ && end == prefill_end_ && !recompute_);
    // a cancelled request stops at this snapshot point, now stored; every engine's hook may throw (its Control says
    // the chunks written, the work it submitted finishes first)
    if (end < prefill_end_ && cancel_ != nullptr && *cancel_ && (*cancel_)()) {
      cancelled_at_ = end;
      throw Cancelled(end, 0);
    }
  });
}

PrefixSession::Cancelled::Cancelled(uint32_t at, uint32_t restart)
    : std::runtime_error("the prompt pass was cancelled at " + std::to_string(at) + " ids"), at(at), restart(restart) {}

PrefixSession::~PrefixSession() {
  if (cache_) engine_.set_block_hook({});
}

void PrefixSession::store(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head,
                          bool anywhere) {
  const auto t0 = std::chrono::steady_clock::now();
  PrefixCache::Slot slot = cache_->reserve(ids, end, is_block_end, head, anywhere);
  if (!slot.empty()) {
    if (slot.head) engine_.save_head(slot.head);   // before pending_id() settles the first id
    if (defer_ && head) deferred_ = std::move(slot);
    else fill(slot);
  }
  store_ms_ += ms_since(t0);
}

void PrefixSession::fill(const PrefixCache::Slot& slot) {
  if (slot.state) engine_.save_state(slot.state);
  for (const auto& p : slot.kv) engine_.save_kv(p.begin, p.end, p.host);
  cache_->commit(slot);
}

double PrefixSession::store_deferred() {
  if (!deferred_) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    fill(*deferred_);
  } catch (...) {
    fail();
    throw;
  }
  deferred_.reset();
  cache_->release();
  return ms_since(t0);
}

void PrefixSession::fail() {
  valid_ = false;
  prompt_kv_ = {};
  if (!deferred_) return;
  deferred_.reset();
  cache_->release();
}

uint32_t common_prefill(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& previous) {
  const size_t n = std::min(prompt.size(), previous.size());
  if (n <= 1) return 0;
  const auto match = std::mismatch(prompt.begin(), prompt.begin() + (n - 1), previous.begin());
  return uint32_t(match.first - prompt.begin());
}

uint32_t PromptKv::match(const std::vector<uint32_t>& prompt) const {
  return std::max(common_prefill(prompt, ids), common_prefill(prompt, saved));
}

uint32_t PromptKv::begin(const std::vector<uint32_t>& prompt, uint32_t max_len, uint32_t max_tokens,
                         const std::function<void(uint32_t, uint32_t)>& move) {
  const uint32_t here = common_prefill(prompt, ids);
  const uint32_t back = common_prefill(prompt, saved);
  if (back > here) {
    saved.clear();
    ids.clear();
    move(rows, back);
    return back;
  }
  // Bound every write, including the final decode step. Keep a saved prompt across
  // retries of the side request only while they stay inside the protected span.
  const size_t writes = prompt.size() + max_tokens;
  if (writes > rows) saved.clear();
  if (saved.empty() && ids.size() >= kLong && writes <= ids.size() / 2 && ids.size() + writes <= max_len) {
    rows = uint32_t(writes);
    move(rows, 0);
    saved = std::move(ids);
  }
  ids.clear();
  return here;
}

PrefixSession::Report PrefixSession::begin(const std::vector<uint32_t>& prompt, bool split_last,
                                           bool defer_prompt_end, const std::function<bool()>& cancelled,
                                           const std::vector<uint32_t>* keys, bool reuse_prompt_kv,
                                           uint32_t max_tokens, uint32_t prefix_hint) {
  Report r;
  const std::vector<uint32_t>& key = keys ? *keys : prompt;
  if (!cache_) {
    if (reuse_prompt_kv && valid_) {
      valid_ = false;
      r.restart = prompt_kv_.begin(key, engine_.max_len(), max_tokens,
                                   [&](uint32_t rows, uint32_t at) { engine_.move_prompt_kv(rows, at); });
    } else {
      prompt_kv_ = {};
      valid_ = false;
    }
    if (r.restart) {
      r.kind = PrefixCache::Plan::Continue;
      engine_.truncate_to(r.restart);
    } else {
      engine_.reset();
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (r.restart) engine_.prefill(std::vector<uint32_t>(prompt.begin() + r.restart, prompt.end()));
    else engine_.prefill(prompt);
    if (reuse_prompt_kv) {
      prompt_kv_.ids = key;
      valid_ = true;
    }
    r.prefill_ms = ms_since(t0);
    return r;
  }
  // the whole prompt may be restored only where its prompt-end snapshot sits at len (no split).
  const auto t_plan = std::chrono::steady_clock::now();
  // recompute_answers: a session decode wrote into is not continued, and only its prompt-pass rows count as on the
  // card (a restore further on reads the rest from the store)
  const bool on_grid = resident_.size() % engine_.restore_grid() == 0;
  const bool continues = recompute_ ? !decoded_ && on_grid : decoded_ || on_grid;
  const PrefixCache::Plan plan =
      recompute_ && decoded_
          ? cache_->plan(key, std::vector<uint32_t>(resident_.begin(), resident_.begin() + pass_end_), valid_,
                         !split_last, false)
          : cache_->plan(key, resident_, valid_, !split_last, continues);
  r.plan_ms = ms_since(t_plan);
  valid_ = false;
  store_ms_ = 0;
  try {
    const auto t0 = std::chrono::steady_clock::now();
    if (plan.kind == PrefixCache::Plan::Cold) {
      engine_.reset();
    } else if (plan.kind == PrefixCache::Plan::Restore) {
      engine_.load_state(plan.state, plan.restart);
      for (const auto& run : plan.kv) {
        engine_.load_kv(run.begin, run.end, run.host);
        r.kv_bytes += engine_.kv_bytes(run.end - run.begin);
      }
      if (plan.head) engine_.load_head(plan.head);   // pos == len, the first id pending
    }
    r.restore_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    // split_last: the tail to len - 1 (its last hook call is the prompt-end snapshot, at
    // len - 1), then the last id through one decode replay. Otherwise the whole tail in one
    // prefill, the prompt-end snapshot at len (with the head image). Either way pos ==
    // len with the first generated id pending; plan() keeps restart <= len - 1 except for a
    // whole-prompt restore, which leaves nothing to prefill.
    const size_t end = split_last ? prompt.size() - 1 : prompt.size();
    if (plan.restart < end) {
      prompt_ = &key;
      head_at_ = split_last ? 0 : end;
      defer_ = defer_prompt_end && !split_last;
      split_ = split_last;
      cancel_ = &cancelled;
      prefill_end_ = end;
      cancelled_at_ = 0;
      cache_->hold_writes(true);
      const uint32_t grid = engine_.restore_grid();
      const uint32_t blk = engine_.block();
      const uint32_t snap_at = prefix_hint > 0 && grid > 0 ? (prefix_hint / grid) * grid : 0;
      if (snap_at > plan.restart && snap_at < end && snap_at % blk != 0) {
        engine_.prefill(std::vector<uint32_t>(prompt.begin() + plan.restart, prompt.begin() + snap_at));
        engine_.prefill(std::vector<uint32_t>(prompt.begin() + snap_at, prompt.begin() + end));
      } else {
        engine_.prefill(std::vector<uint32_t>(prompt.begin() + plan.restart, prompt.begin() + end));
      }
      cache_->hold_writes(false);
      defer_ = false;
      split_ = false;
      cancel_ = nullptr;
      prompt_ = nullptr;
    }
    if (split_last) engine_.ingest({prompt.back()});
    r.prefill_ms = ms_since(t1) - store_ms_;
  } catch (...) {
    prompt_ = nullptr;
    defer_ = false;
    split_ = false;
    cancel_ = nullptr;
    deferred_.reset();
    cache_->release();
    // the hook's stop, whatever an engine made of it on the way out
    if (cancelled_at_ != 0) throw Cancelled(std::exchange(cancelled_at_, 0u), plan.restart);
    throw;
  }
  r.kind = plan.kind;
  r.restart = plan.restart;
  r.disk_entries = plan.disk_entries;
  r.disk_bytes = plan.disk_bytes;
  r.disk_ms = plan.disk_ms;
  r.store_ms = store_ms_;
  resident_ = key;
  valid_ = true;
  decoded_ = split_last;
  pass_end_ = split_last ? key.size() - 1 : key.size();
  if (!deferred_) cache_->release();   // with one, store_deferred() releases
  return r;
}

void PrefixSession::fed(uint32_t id) {
  if (cache_ && valid_) {
    resident_.push_back(id);
    decoded_ = true;
  }
}

double PrefixSession::end() {
  if (!cache_ || !valid_) return 0;
  // The engine's pos is the truth: every id step() returned has had its KV written.
  const uint32_t pos = engine_.pos();
  if (resident_.size() > pos) resident_.resize(pos);
  if (resident_.size() != pos) {
    valid_ = false;
    return 0;
  }
  store_ms_ = 0;
  if (recompute_ && decoded_) return 0;   // the prompt end and every block below it are stored already
  try {
    store(resident_, pos, pos % cache_->block() == 0, false, /*anywhere=*/decoded_);
  } catch (...) {
    valid_ = false;
    cache_->release();
    throw;
  }
  cache_->release();
  return store_ms_;
}

}  // namespace server
