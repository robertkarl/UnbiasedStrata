// src/poly/conversations.hpp - the conversations a server has read, kept so that a prompt which starts like one of
// them is not read again from its first token.
//
// The engine holds one sequence at a time.  Coming back to an earlier point of a sequence takes two things: the
// recurrent state at that point, which is a checkpoint, and the rows its tokens left in the attention caches.  The
// rows of the sequence in the engine are there already.  A conversation that makes room for another is parked:
// its rows are copied to host memory, up to its last checkpoint.  What is saved is written once and never changed,
// so conversations that start alike share it, and a parked conversation comes back bit for bit.  Between requests
// it leaves the process for the file cache (release(), spill.hpp).
//
// Nothing here knows the model.  E is the engine:
//     void reset();
//     size_t state_bytes() const;  void save_state(uint8_t*);  void load_state(const uint8_t*, int64_t pos);
//     size_t row_bytes() const;    void save_rows(int64_t first, int64_t n, uint8_t*);
//     void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "spill.hpp"

namespace strata::poly {

struct CacheOptions {
    int checkpoints = 6;       ///< kept per conversation; 0: a prompt is reread unless it goes on from the last token
    int64_t every = 2048;      ///< a checkpoint every so many prompt tokens, besides the one at a prompt's end and
                               ///< the one where its last turn begins (turn_at()); 0: none
    int64_t park_mib = 0;      ///< host memory for parked conversations; 0: none is parked
    int park_slots = 4;        ///< parked conversations at most
    int64_t park_min = 1024;   ///< a conversation with fewer tokens before its last checkpoint is not parked
    int64_t pin_mib = 0;       ///< host memory limit for pinned prefixes; 0: unlimited
    std::function<bool(size_t)> admit;                 ///< whether the host can spare this many bytes; unset: it can
    std::function<std::optional<uint64_t>()> available;///< live free host RAM sampler; unset: disabled
    FILE* log = nullptr;       ///< where parking is reported; the server reads these lines
};

template<class E>
class Conversations {
public:
    Conversations(E& engine, CacheOptions o)
        : e_(engine), o_(std::move(o)), slots_((size_t) std::max(o_.park_slots, 0) + 1) {}

    /// The tokens the engine has read.
    std::vector<int32_t> seq() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slots_[cur_].seq;
    }

    /// Leaves the engine at the furthest point of `ids` that can be come back to, and returns that position.
    int64_t resume(const std::vector<int32_t>& ids) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const int64_t n = (int64_t) ids.size();
        turn_ = -1;
        size_t best = cur_;
        int64_t at = 0, same = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const int64_t c = common(slots_[i].seq, ids), r = reach(i, c, n);
            if (r > at || (r == at && i == cur_)) best = i, at = r, same = c;
        }
        ++clock_;
        // Pinned prefixes get the prompt further than any kept one (longest matching prefix wins).
        size_t best_pin = pinned_.size();
        int64_t best_far = at, best_same = 0;
        for (size_t i = 0; i < pinned_.size(); ++i) {
            const int64_t c = common(pinned_[i].slot.seq, ids);
            const int64_t f = marked(pinned_[i].slot, c, n);
            if (f > best_far ||
                (f == best_far && best_pin < pinned_.size() &&
                 (c > best_same || (c == best_same && pinned_[i].stamp > pinned_[best_pin].stamp)))) {
                best_pin = i;
                best_far = f;
                best_same = c;
            } else if (f == at && at > 0 && best_pin == pinned_.size() &&
                       (f > 0)) {
                best_pin = i;
                best_same = c;
            }
        }
        if (best_pin < pinned_.size() && best_far > at) {
            pinned_[best_pin].stamp = clock_;
            return from_pinned(pinned_[best_pin].slot, best_far);
        }
        if (best_pin < pinned_.size() && best_far == at && at > 0) pinned_[best_pin].stamp = clock_;
        if (at == 0) {
            // nothing kept starts like this
            if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
            slots_[cur_] = Slot{};
            e_.reset();
        } else if (best != cur_ || at < len(cur())) {
            if (best != cur_) enter(best, at);
            // The conversation is left at `at`.  If the prompt the client sent for it went on from there, the
            // client may send that again, so the conversation is parked and this one goes on in a copy.
            if (same >= cur().prompt || !branch(at)) cut(cur(), at);
            e_.load_state(state_at(cur(), at), at);
        }
        cur().stamp = clock_;
        return at;
    }

    /// One more checkpoint of the prompt resume() took up: where its chat's last turn begins, which the server
    /// knows from the template.  The chat's next request renders the conversation up to there as this one does,
    /// but this turn's header and reply not always in the same tokens (a template drops the reply's thinking), so
    /// the checkpoint before the prompt's last token is seldom where it goes on from.  A place the read does not
    /// pass adds none.
    void turn_at(int64_t at) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        turn_ = at;
    }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    int64_t until_checkpoint(int64_t at, int64_t want) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1) return want;
        if (o_.every > 0) want = std::min(want, (at / o_.every + 1) * o_.every - at);
        return turn_ > at ? std::min(want, turn_ - at) : want;
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.  Takes a checkpoint if one is
    /// due.  One sits before the last token of every prompt, so coming back to it leaves a token to read and the
    /// logits that come with it.
    void before(int64_t at, bool last) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (o_.checkpoints < 1 || at < 1 || (!last && at != turn_ && (o_.every < 1 || at % o_.every != 0))) return;
        if (const BlobPtr b = mark(at)) e_.save_state(b->data());
    }

    /// For an engine that reads past checkpoints in one go, of n tokens from `at`: the checkpoints due after the
    /// read's first token.  `out` gets, for each, how many of the read's tokens come before it and where its
    /// state_bytes() go; null where no state is wanted, and the engine still breaks its work there as if one
    /// were.  The engine writes a state when it has it.  The checkpoints are the conversation's once read() has
    /// the read's tokens, and not at all when the read is given up (rewind()).
    ///
    /// A state is wanted for the checkpoints the conversation would still have, had each been taken in turn as
    /// before() takes one.  A long prompt has more due than are kept, and a state can be hundreds of MiB.
    void inside(int64_t at, int64_t n, std::vector<std::pair<int64_t, uint8_t*>>& out) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        out.clear();
        due_.clear();
        after_.clear();
        if (o_.checkpoints < 1) return;
        std::vector<int64_t> due;
        if (o_.every > 0)
            for (int64_t p = (at / o_.every + 1) * o_.every; p < at + n; p += o_.every) due.push_back(p);
        if (turn_ > at && turn_ < at + n && (o_.every < 1 || turn_ % o_.every != 0))
            due.insert(std::upper_bound(due.begin(), due.end(), turn_), turn_);
        if (due.empty()) return;
        for (const Checkpoint& m : cur().marks) after_.push_back(m.pos);
        for (const int64_t p : due) {
            after_.push_back(p);
            while (after_.size() > (size_t) o_.checkpoints) after_.erase(after_.begin() + (std::ptrdiff_t) drop_of(after_));
        }
        for (const int64_t p : due) {
            const bool stays = std::find(after_.begin(), after_.end(), p) != after_.end();
            due_.push_back({p, stays ? blob(e_.state_bytes()) : nullptr});
            out.emplace_back(p - at, due_.back().state ? due_.back().state->data() : nullptr);
        }
    }

    /// The engine has read these tokens.  A read that inside() was asked about is done with them, and its
    /// checkpoints take their places.
    void read(const int32_t* t, int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s.seq.insert(s.seq.end(), t, t + n);
        if (due_.empty()) return;
        const auto stays = [&](const Checkpoint& m) {
            return m.state && std::find(after_.begin(), after_.end(), m.pos) != after_.end();
        };
        std::vector<Checkpoint> marks;
        for (const Checkpoint& m : s.marks)
            if (stays(m)) marks.push_back(m);
        for (const Checkpoint& m : due_)
            if (stays(m)) marks.push_back(m);
        s.marks = std::move(marks);
        due_.clear();
    }

    /// A read was given up part way: what it left in the engine is not the conversation's, and the checkpoints
    /// inside it are not taken.  The conversation goes back to its last checkpoint, which the engine is left
    /// at, or is forgotten when it has none.  Returns where the conversation is then.
    int64_t rewind() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        due_.clear();
        Slot& s = cur();
        if (s.marks.empty()) {
            slots_[cur_] = Slot{};
            e_.reset();
            return 0;
        }
        const int64_t at = s.marks.back().pos;
        cut(s, at);
        e_.load_state(s.marks.back().state->data(), at);
        return at;
    }
    /// The first n tokens of the conversation are the prompt the client sent.
    void prompt_was(int64_t n) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        cur().prompt = std::min(n, len(cur()));
    }
    /// After an engine error: the conversation being read is lost.  The caller resets the engine.
    void drop() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        slots_[cur_] = Slot{};
        due_.clear();
    }

    /// The engine's sequence is about to hold another conversation, read elsewhere (a batch slot's copy): the one
    /// it holds is parked, as resume() parks it, or forgotten.  adopt() then says what it holds.
    void leave() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        slots_[cur_] = Slot{};
        due_.clear();
    }
    /// The engine holds `seq` now, with the state at its end: a prompt that goes on from there reads none of it.
    void adopt(std::vector<int32_t> seq) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        Slot& s = cur();
        s = Slot{};
        s.seq = std::move(seq);
        s.prompt = len(s);
        s.stamp = ++clock_;
    }

    // A session file's part of the conversation in the engine, to come back to in another run of the engine
    // (SAVE and RESTORE in main.cpp, which bind the file to the model and hash it).  The bytes, in order: a Saved,
    // the tokens, each checkpoint's position and state with the state at the conversation's end as the last,
    // then the rows in pieces of Saved::piece_rows rows, each as the engine's save_rows() writes it.
    //
    // Of the conversation's checkpoints a file has the last two: where its last turn began and the end of its
    // prompt, which is where its next turn goes on from when not from its end.  A state is 63 MiB of Qwen3.6's,
    // and with all of them the file of a 24K conversation was half states.  An edit before those two is read
    // from the start after a restore.
    struct Saved {
        uint64_t row_bytes, state_bytes, tokens, prompt, marks, piece_rows;
    };
    /// What save() writes for the conversation as it stands; 0: the engine holds none.
    uint64_t save_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return slot_save_bytes(cur());
    }
    /// put(data, bytes) gets save_bytes() bytes, the rows in pieces of `piece` bytes at most, and returns false
    /// to stop.  The engine must be at the conversation's end.  The conversation stays as it is.  False: put
    /// stopped, or there was no memory for a piece.
    template<class Put>
    bool save(size_t piece, Put&& put) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const Slot& s = cur();
        const int64_t n = len(s);
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
        const Saved head{row, state, (uint64_t) n, (uint64_t) s.prompt, marks_saved(s), (uint64_t) per};
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[std::max((size_t) per * row, state)]);
        if (n < 1 || !buf || !put(&head, sizeof head) || !put(s.seq.data(), (size_t) n * 4)) return false;
        for (size_t k = first_saved(s); k < s.marks.size(); ++k) {
            const Checkpoint& m = s.marks[k];
            if (!m.state->data() || !put(&m.pos, 8) || !put(m.state->data(), state)) return false;
        }
        if (!at_end(s)) {
            e_.save_state(buf.get());
            if (!put(&n, 8) || !put(buf.get(), state)) return false;
        }
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            e_.save_rows(first, m, buf.get());
            if (!put(buf.get(), (size_t) m * row)) return false;
        }
        return true;
    }

    enum class Restored {
        ok,
        other,    ///< not what save() writes for this engine and `bytes`, or longer than `most` tokens; nothing changed
        memory,   ///< no memory for it; nothing changed
        cut,      ///< get() ended inside the rows: the engine holds no conversation now
    };
    /// What save() wrote, `bytes` of it from get(data, bytes), becomes the conversation in the engine, with its
    /// checkpoints.  The one that was there is parked if it can be.  The caller that then finds the bytes were
    /// not the saved ones (a hash) calls drop() and resets the engine.
    template<class Get>
    Restored restore(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        const std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[(size_t) per * row]);
        if (!buf) return Restored::memory;
        // from here the engine holds the file's conversation, or none
        leave();
        e_.reset();
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            if (!get(buf.get(), (size_t) m * row)) {
                e_.reset();
                return Restored::cut;
            }
            e_.load_rows(buf.get(), first, m, first, m);
        }
        e_.load_state(in.marks.back().state->data(), n);
        while (!in.marks.empty() && in.marks.size() > (size_t) std::max(o_.checkpoints, 0)) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : in.marks) pos.push_back(m.pos);
            in.marks.erase(in.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        in.prompt = (int64_t) head.prompt;
        in.stamp = ++clock_;
        slots_[cur_] = std::move(in);
        return Restored::ok;
    }

    struct PinInfo {
        std::string name;
        int64_t tokens = 0;
        size_t bytes = 0;
        bool resident = true;
    };

    /// What save() wrote becomes the anonymous pinned conversation (`""`), in place of one pinned before: a system
    /// prompt that every chat starts with, read once.
    template<class Get>
    Restored pin(uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pin_named("", true, bytes, most, piece, std::forward<Get>(get));
    }
    /// Pin what save() wrote under `name` beside the conversation cache (resident in RAM when `resident` is true).
    template<class Get>
    Restored pin_named(const std::string& name, bool resident, uint64_t bytes, int64_t most, size_t piece, Get&& get) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named(name);
        const size_t row = e_.row_bytes();
        Saved head;
        Slot in;
        if (const Restored r = read_start(bytes, most, piece, get, head, in); r != Restored::ok) return r;
        const int64_t n = (int64_t) head.tokens, per = (int64_t) head.piece_rows;
        for (int64_t first = 0; first < n; first += per) {
            const int64_t m = std::min(per, n - first);
            const BlobPtr b = blob((size_t) m * row);
            if (!b) return Restored::memory;
            if (!get(b->data(), (size_t) m * row)) return Restored::cut;
            in.rows.push_back({b, first, m, m});
        }
        in.prompt = n;
        if (!fit_pins(name, slot_bytes(in))) return Restored::memory;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    /// Capture the current conversation in the engine into a named pinned slot (`name` must be non-empty).
    Restored pin_current(const std::string& name, bool resident = true) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (name.empty()) return Restored::other;
        Slot& s = cur();
        const int64_t n = len(s);
        if (n < 1) return Restored::other;
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        const int64_t from = saved(s);
        const bool need_end = !at_end(s);
        size_t need = 0;
        for (const Checkpoint& m : s.marks)
            if (!is_pinned_excluding(m.state.get(), name)) need += m.state->bytes();
        if (need_end) need += state;
        for (const Rows& r : s.rows)
            if (!is_pinned_excluding(r.blob.get(), name)) need += r.blob->bytes();
        if (from < n) need += (size_t) (n - from) * row;
        if (!fit_pins(name, need)) return Restored::memory;

        const BlobPtr end_mark = need_end ? blob(state) : nullptr;
        if (need_end && !end_mark) return Restored::memory;
        const BlobPtr tail = from < n ? blob((size_t) (n - from) * row) : nullptr;
        if (from < n && !tail) return Restored::memory;

        if (end_mark) e_.save_state(end_mark->data());
        if (tail) {
            e_.save_rows(from, n - from, tail->data());
            s.rows.push_back({tail, from, n - from, n - from});
        }
        Slot in;
        in.seq = s.seq;
        in.prompt = n;
        in.marks = s.marks;
        if (end_mark) in.marks.push_back({n, end_mark});
        in.rows = s.rows;
        if (resident) {
            for (const Checkpoint& m : in.marks)
                if (!m.state->pin_ram()) return Restored::memory;
            for (const Rows& r : in.rows)
                if (!r.blob->pin_ram()) return Restored::memory;
        }
        unpin_named(name);
        pinned_.push_back({name, resident, ++clock_, std::move(in)});
        return Restored::ok;
    }
    void unpin() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        unpin_named("");
    }
    bool unpin_named(const std::string& name) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < pinned_.size(); ++i) {
            if (pinned_[i].name != name) continue;
            PinnedEntry old = std::move(pinned_[i]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) i);
            release_unpinned_blobs(old);
            return true;
        }
        return false;
    }
    void unpin_all() {
        std::lock_guard<std::recursive_mutex> lk(m_);
        auto old = std::move(pinned_);
        pinned_.clear();
        for (const PinnedEntry& p : old) release_unpinned_blobs(p);
    }
    size_t pinned_count() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_.size();
    }
    /// Total tokens across all pinned slots (0: none), or one slot's tokens when named.
    int64_t pinned_tokens() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        int64_t total = 0;
        for (const PinnedEntry& p : pinned_) total += len(p.slot);
        return total;
    }
    int64_t pinned_tokens(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return len(p.slot);
        return 0;
    }
    size_t pinned_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return pinned_bytes_excluding(nullptr);
    }
    size_t pinned_bytes(const std::string& name) const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (const PinnedEntry& p : pinned_)
            if (p.name == name) return slot_bytes(p.slot);
        return 0;
    }
    std::vector<PinInfo> pinned_info() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        std::vector<PinInfo> out;
        out.reserve(pinned_.size());
        for (const PinnedEntry& p : pinned_)
            out.push_back({p.name, len(p.slot), slot_bytes(p.slot), p.resident});
        return out;
    }

    /// Between requests: what the parked conversations hold leaves the process.  On the laptop four parked
    /// conversations of Qwen3.6 held 1.1 to 1.7 GB, one of 29K tokens 1.05 GB.  The one in the engine keeps its
    /// states in memory: every request saves one (63 MB of Qwen3.6's), and the next request most likely goes on
    /// from it, so written to the disk it would mostly be read back at once.  Resident pinned prefixes stay hot in
    /// Host RAM.
    void release() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == cur_) continue;
            for (const Checkpoint& m : slots_[i].marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : slots_[i].rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
        for (const PinnedEntry& p : pinned_) {
            if (p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (!is_resident_pinned(m.state.get())) m.state->release();
            for (const Rows& r : p.slot.rows)
                if (!is_resident_pinned(r.blob.get())) r.blob->release();
        }
    }

    /// Evicts LRU parked conversations (never cur_ and never pinned_) until o_.available() >= min_free_bytes or no
    /// parked conversations remain.  No-op when o_.available is unset or returns nullopt.
    size_t evict_to_ram_budget(uint64_t min_free_bytes) {
        std::lock_guard<std::recursive_mutex> lk(m_);
        if (!o_.available) return 0;
        const size_t held_before = held(slots_.size()).bytes;
        size_t evicted = 0;
        uint64_t last_avail = 0;
        for (;;) {
            const std::optional<uint64_t> avail = o_.available();
            if (!avail || *avail >= min_free_bytes) break;
            last_avail = *avail;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) break;
            slots_[out] = Slot{};
            ++evictions_;
            ++evicted;
        }
        if (evicted > 0 && o_.log) {
            const Held h = held(slots_.size());
            const size_t freed_bytes = held_before > h.bytes ? held_before - h.bytes : 0;
            std::fprintf(o_.log,
                         "strata-poly: conversation cache: evicted %zu parked (%zu MiB) for host RAM "
                         "(avail=%llu MiB < floor=%llu MiB); parked=%zu bytes=%zu evictions=%zu\n",
                         evicted, freed_bytes >> 20, (unsigned long long) (last_avail >> 20),
                         (unsigned long long) (min_free_bytes >> 20), h.count, h.bytes, evictions_);
        }
        return evicted;
    }

    /// The parked conversations, the bytes they hold, and how many were pushed out so far.
    size_t parked() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).count;
    }
    size_t parked_bytes() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return held(slots_.size()).bytes;
    }
    size_t evictions() const {
        std::lock_guard<std::recursive_mutex> lk(m_);
        return evictions_;
    }

private:
    using Clock = std::chrono::steady_clock;

    using Blob = Spill;
    using BlobPtr = std::shared_ptr<const Blob>;
    struct Checkpoint {
        int64_t pos;
        BlobPtr state;
    };
    // The blob holds `count` rows from row `first`; the first `keep` of them are this conversation's.
    struct Rows {
        BlobPtr blob;
        int64_t first, count, keep;
    };
    struct Slot {
        std::vector<int32_t> seq;
        int64_t prompt = 0;             // seq's first tokens that the client sent
        std::vector<Checkpoint> marks;  // by position
        std::vector<Rows> rows;         // back to back from row 0; a parked conversation has all of its rows
        uint64_t stamp = 0;
    };
    struct PinnedEntry {
        std::string name;
        bool resident = true;
        uint64_t stamp = 0;
        Slot slot;
    };
    struct Held {
        size_t count = 0, bytes = 0;
    };

    uint64_t slot_save_bytes(const Slot& s) const {
        const uint64_t n = (uint64_t) len(s);
        return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();
    }
    static size_t slot_bytes(const Slot& s) {
        size_t bytes = 0;
        for (const Checkpoint& m : s.marks) bytes += m.state->bytes();
        for (const Rows& r : s.rows) bytes += r.blob->bytes();
        return bytes;
    }
    bool is_pinned_excluding(const Blob* b, const std::string& exclude) const {
        for (const PinnedEntry& p : pinned_) {
            if (p.name == exclude) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    bool is_resident_pinned(const Blob* b) const {
        for (const PinnedEntry& p : pinned_) {
            if (!p.resident) continue;
            for (const Checkpoint& m : p.slot.marks)
                if (m.state.get() == b) return true;
            for (const Rows& r : p.slot.rows)
                if (r.blob.get() == b) return true;
        }
        return false;
    }
    void release_unpinned_blobs(const PinnedEntry& dropped) const {
        if (!dropped.resident) return;
        for (const Checkpoint& m : dropped.slot.marks)
            if (!is_resident_pinned(m.state.get())) m.state->unpin_ram();
        for (const Rows& r : dropped.slot.rows)
            if (!is_resident_pinned(r.blob.get())) r.blob->unpin_ram();
    }
    size_t pinned_bytes_excluding(const std::string* exclude) const {
        std::vector<const Blob*> seen;
        for (const PinnedEntry& p : pinned_) {
            if (exclude && p.name == *exclude) continue;
            for (const Checkpoint& m : p.slot.marks) seen.push_back(m.state.get());
            for (const Rows& r : p.slot.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        size_t total = 0;
        for (const Blob* b : seen) total += b->bytes();
        return total;
    }
    bool fit_pins(const std::string& keep_name, size_t need) {
        if (o_.pin_mib < 1) return true;
        const size_t budget = (size_t) o_.pin_mib << 20;
        while (pinned_bytes_excluding(&keep_name) + need > budget) {
            size_t victim = pinned_.size();
            for (size_t i = 0; i < pinned_.size(); ++i)
                if (pinned_[i].name != keep_name && (victim == pinned_.size() || pinned_[i].stamp < pinned_[victim].stamp))
                    victim = i;
            if (victim == pinned_.size()) return false;
            PinnedEntry gone = std::move(pinned_[victim]);
            pinned_.erase(pinned_.begin() + (std::ptrdiff_t) victim);
            release_unpinned_blobs(gone);
            if (o_.log)
                std::fprintf(o_.log, "strata-poly: pinned prefix '%s' evicted (%lld tokens) to stay within %lld MiB\n",
                             gone.name.c_str(), (long long) len(gone.slot), (long long) o_.pin_mib);
        }
        return true;
    }

    Slot& cur() { return slots_[cur_]; }
    const Slot& cur() const { return slots_[cur_]; }
    static int64_t len(const Slot& s) { return (int64_t) s.seq.size(); }
    static int64_t saved(const Slot& s) { return s.rows.empty() ? 0 : s.rows.back().first + s.rows.back().keep; }
    // The checkpoints save() writes: the last two before the conversation's end, and one at its end, which is
    // the conversation's own when it has one there.
    static bool at_end(const Slot& s) { return !s.marks.empty() && s.marks.back().pos == len(s); }
    static size_t first_saved(const Slot& s) {
        const size_t keep = at_end(s) ? 3 : 2;
        return s.marks.size() > keep ? s.marks.size() - keep : 0;
    }
    static uint64_t marks_saved(const Slot& s) { return s.marks.size() - first_saved(s) + (at_end(s) ? 0 : 1); }

    static int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return (int64_t) n;
    }

    // How far into a prompt of n tokens slot i gets it, given that they start with `same` tokens alike.
    int64_t reach(size_t i, int64_t same, int64_t n) const {
        const Slot& s = slots_[i];
        if (i == cur_ && same > 0 && same == len(s) && n > same) return same;   // the engine is right there
        return marked(s, same, n);
    }
    // The last checkpoint of s a prompt of n tokens can be taken up from, when they start with `same` tokens alike.
    static int64_t marked(const Slot& s, int64_t same, int64_t n) {
        int64_t at = 0;
        for (const Checkpoint& m : s.marks)
            if (m.pos <= std::min(same, n - 1)) at = m.pos;
        return at;
    }

    // The start of what save() wrote, for restore() and pin(): the sizes checked against this engine and `bytes`,
    // the tokens and the checkpoints with their states.  The checkpoints are taken as a request's are (mark()),
    // without asking CacheOptions::admit: that is for what parking adds, and on a PC whose RAM the model fills
    // the question refused every restore.
    template<class Get>
    Restored read_start(uint64_t bytes, int64_t most, size_t piece, Get&& get, Saved& head, Slot& in) {
        const size_t row = e_.row_bytes(), state = e_.state_bytes();
        if (bytes < sizeof head || !get(&head, sizeof head) || head.row_bytes != row || head.state_bytes != state ||
            head.tokens == 0 || head.tokens > (uint64_t) most || head.prompt > head.tokens || head.marks == 0 ||
            head.marks > 64 || head.piece_rows == 0 ||
            head.piece_rows > std::max<uint64_t>(piece / std::max<size_t>(row, 1), 1) ||
            bytes != sizeof head + head.tokens * 4 + head.marks * (8 + state) + head.tokens * row)
            return Restored::other;
        const int64_t n = (int64_t) head.tokens;
        try {
            in.seq.resize((size_t) n);
        } catch (const std::bad_alloc&) {
            return Restored::memory;
        }
        if (!get(in.seq.data(), (size_t) n * 4)) return Restored::other;
        for (uint64_t k = 0; k < head.marks; ++k) {
            int64_t pos = 0;
            const int64_t after = in.marks.empty() ? 0 : in.marks.back().pos;
            if (!get(&pos, 8) || pos <= after || pos > n || (pos == n) != (k + 1 == head.marks)) return Restored::other;
            const BlobPtr b = blob(state);
            if (!b) return Restored::memory;
            if (!get(b->data(), state)) return Restored::other;
            in.marks.push_back({pos, b});
        }
        return Restored::ok;
    }

    // The engine takes a copy of the pinned conversation's first `at` tokens, a checkpoint of it, and the pinned one
    // stays as it is.  The conversation that leaves is parked if it can be.  The rows it has from the pinned one's
    // blobs are in the caches already: a chat that began as such a copy gives way to the next one without a copy.
    int64_t from_pinned(const Slot& p, int64_t at) {
        const Clock::time_point t0 = Clock::now();
        int64_t have = 0;
        for (size_t k = 0; k < p.rows.size() && k < cur().rows.size() && p.rows[k].blob == cur().rows[k].blob; ++k) {
            have = p.rows[k].first + std::min(p.rows[k].keep, cur().rows[k].keep);
            if (p.rows[k].keep != cur().rows[k].keep) break;
        }
        if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);
        Slot c;
        c.seq.assign(p.seq.begin(), p.seq.begin() + (std::ptrdiff_t) at);
        c.prompt = at;
        for (const Checkpoint& m : p.marks)
            if (m.pos <= at) c.marks.push_back(m);
        for (const Rows& r : p.rows) {
            if (r.first >= at) break;
            c.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, at);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        e_.load_state(state_at(p, at), at);
        while (c.marks.size() > (size_t) std::max(o_.checkpoints, 0)) c.marks.erase(c.marks.begin());
        c.stamp = clock_;
        slots_[cur_] = std::move(c);
        say("restored", at, t0, slots_.size(), " (pinned)");
        return at;
    }

    static const uint8_t* state_at(const Slot& s, int64_t at) {
        for (const Checkpoint& m : s.marks)
            if (m.pos == at) return m.state->data();
        return nullptr;   // resume() only goes to positions reach() found
    }

    static BlobPtr blob(size_t bytes) {
        auto b = std::make_shared<Blob>(bytes);
        return b->data() ? b : nullptr;
    }

    // A checkpoint of the current conversation at `at`, its state still to be written.  Null: there is one there,
    // or no memory for it.
    BlobPtr mark(int64_t at) {
        Slot& s = cur();
        if (!s.marks.empty() && s.marks.back().pos == at) return nullptr;
        const BlobPtr b = blob(e_.state_bytes());
        if (!b) return nullptr;
        s.marks.push_back({at, b});
        while (s.marks.size() > (size_t) o_.checkpoints) {
            std::vector<int64_t> pos;
            for (const Checkpoint& m : s.marks) pos.push_back(m.pos);
            s.marks.erase(s.marks.begin() + (std::ptrdiff_t) drop_of(pos));
        }
        return b;
    }

    // Of more checkpoints than are kept, the one that goes: the one whose neighbours are closest together.  The
    // last two stay, the end of this prompt and of the one before being where a client most often comes back to.
    static size_t drop_of(const std::vector<int64_t>& pos) {
        size_t drop = 0;
        int64_t gap = INT64_MAX;
        for (size_t k = 0; k + 2 < pos.size(); ++k) {
            const int64_t g = pos[k + 1] - (k ? pos[k - 1] : 0);
            if (g < gap) gap = g, drop = k;
        }
        return drop;
    }

    static void cut(Slot& s, int64_t at) {
        if (at >= len(s)) return;
        s.seq.resize((size_t) at);
        s.prompt = std::min(s.prompt, at);
        while (!s.marks.empty() && s.marks.back().pos > at) s.marks.pop_back();
        while (!s.rows.empty() && s.rows.back().first >= at) s.rows.pop_back();
        if (!s.rows.empty()) s.rows.back().keep = std::min(s.rows.back().keep, at - s.rows.back().first);
    }

    // The parked conversations and what they hold; a blob several of them share counts once.  The current one
    // counts when `with` is its slot.
    Held held(size_t with) const {
        Held h;
        std::vector<const Blob*> seen;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.seq.empty() || (i == cur_ && i != with)) continue;
            ++h.count;
            for (const Checkpoint& m : s.marks) seen.push_back(m.state.get());
            for (const Rows& r : s.rows) seen.push_back(r.blob.get());
        }
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        // what a conversation shares with any pinned one is the pinned one's, outside the budget
        const auto pinned = [this](const Blob* b) {
            for (const PinnedEntry& p : pinned_) {
                for (const Checkpoint& m : p.slot.marks)
                    if (m.state.get() == b) return true;
                for (const Rows& r : p.slot.rows)
                    if (r.blob.get() == b) return true;
            }
            return false;
        };
        for (const Blob* b : seen)
            if (!pinned(b)) h.bytes += b->bytes();
        return h;
    }

    // Makes the parked conversations, the current one among them and `extra` bytes more, fit the budget and the
    // slots.  The least recently used goes first, whatever its length: a long conversation can lose its place to
    // several short ones.  Slot `keep` stays; it is the one about to take the engine, if any, so it frees a slot.
    // False: it does not fit, or the host cannot spare the bytes.
    bool fit(size_t extra, size_t keep) {
        const size_t budget = (size_t) o_.park_mib << 20;
        for (;;) {
            const Held h = held(cur_);
            const size_t leaving = keep < slots_.size() && keep != cur_ && !slots_[keep].seq.empty() ? 1 : 0;
            if (h.bytes + extra <= budget && h.count - leaving <= (size_t) o_.park_slots) break;
            size_t out = slots_.size();
            for (size_t i = 0; i < slots_.size(); ++i)
                if (i != cur_ && i != keep && !slots_[i].seq.empty() &&
                    (out == slots_.size() || slots_[i].stamp < slots_[out].stamp))
                    out = i;
            if (out == slots_.size()) return false;
            slots_[out] = Slot{};
            ++evictions_;
        }
        return extra == 0 || !o_.admit || o_.admit(extra);
    }

    // Copies the rows the current conversation still has only in the engine, up to its last checkpoint; what it
    // read after that cannot be come back to and is dropped.  False: it cannot be kept.
    bool park(size_t keep) {
        Slot& s = cur();
        if (o_.park_mib < 1 || o_.park_slots < 1 || s.marks.empty() || s.marks.back().pos < o_.park_min) return false;
        const Clock::time_point t0 = Clock::now();
        const int64_t end = s.marks.back().pos, from = saved(s);
        cut(s, end);
        const size_t bytes = (size_t) (end - from) * e_.row_bytes();
        const BlobPtr b = from < end && fit(bytes, keep) ? blob(bytes) : nullptr;
        if (from < end && !b) {
            say("skipped", end, t0, slots_.size());
            return false;
        }
        if (b) {
            e_.save_rows(from, end - from, b->data());
            s.rows.push_back({b, from, end - from, end - from});
        }
        if (!fit(0, keep)) return false;
        say("parked", end, t0, cur_);
        return true;
    }

    // An empty slot other than `keep`.
    size_t take(size_t keep) {
        size_t out = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == keep) continue;
            if (slots_[i].seq.empty()) return i;
            if (out == slots_.size() || slots_[i].stamp < slots_[out].stamp) out = i;
        }
        slots_[out] = Slot{};   // park() left one empty, so this is not reached
        ++evictions_;
        return out;
    }

    // Slot i takes the engine, with its rows before `need` back in the caches.  The conversation that leaves is
    // parked if it can be.  Rows that both have from the same blob are in the caches already.
    void enter(size_t i, int64_t need) {
        const Clock::time_point t0 = Clock::now();
        const Slot& in = slots_[i];
        int64_t have = 0;
        for (size_t k = 0; k < in.rows.size() && k < cur().rows.size() && in.rows[k].blob == cur().rows[k].blob; ++k) {
            have = in.rows[k].first + std::min(in.rows[k].keep, cur().rows[k].keep);
            if (in.rows[k].keep != cur().rows[k].keep) break;
        }
        if (cur().seq.empty() || !park(i)) slots_[cur_] = Slot{};
        for (const Rows& r : in.rows) {
            const int64_t a = std::max(r.first, have), b = std::min(r.first + r.keep, need);
            if (a < b) e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);
        }
        cur_ = i;
        say("restored", need, t0, slots_.size());
    }

    // Parks the current conversation whole and goes on at `at` in a copy of its start, which shares what is
    // saved.  False: it cannot be parked.
    bool branch(int64_t at) {
        const size_t from = cur_;
        if (!park(slots_.size())) return false;
        const size_t to = take(from);
        const Slot& a = slots_[from];
        Slot b;
        b.seq.assign(a.seq.begin(), a.seq.begin() + (std::ptrdiff_t) at);
        b.prompt = std::min(a.prompt, at);
        for (const Checkpoint& m : a.marks)
            if (m.pos <= at) b.marks.push_back(m);
        for (const Rows& r : a.rows)
            if (r.first < at) b.rows.push_back({r.blob, r.first, r.count, std::min(r.keep, at - r.first)});
        slots_[to] = std::move(b);
        cur_ = to;
        return true;
    }

    // `with` is the current slot when its conversation is the one just parked.
    void say(const char* what, int64_t tokens, Clock::time_point t0, size_t with, const char* note = "") const {
        if (!o_.log) return;
        const Held h = held(with);
        std::fprintf(o_.log,
                     "strata-poly: conversation cache: %s %lld tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     what, (long long) tokens, note,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), h.count, h.bytes, evictions_);
    }

    E& e_;
    CacheOptions o_;
    mutable std::recursive_mutex m_;
    std::vector<Slot> slots_;           // the current conversation and the parked ones
    std::vector<PinnedEntry> pinned_;   // named & anonymous pinned prefixes beside them, never pushed out by chats
    size_t cur_ = 0;
    uint64_t clock_ = 0;
    size_t evictions_ = 0;
    std::vector<Checkpoint> due_;   // inside()'s checkpoints, until read() makes them the conversation's
    std::vector<int64_t> after_;    // where the conversation's checkpoints are once that read is done
    int64_t turn_ = -1;             // turn_at()'s place in the prompt being read; -1: none
};

}  // namespace strata::poly
