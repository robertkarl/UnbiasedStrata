// src/poly/conversations_test.cpp - Conversations against an engine whose state can be checked: after every
// request the engine must hold exactly what reading the prompt from its first token gives.
//
//   g++ -std=c++20 src/poly/conversations_test.cpp src/poly/spill.cpp -o conversations_test && ./conversations_test
#include "conversations.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>

using strata::poly::CacheOptions;
using strata::poly::Conversations;

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

uint64_t mix(uint64_t h, int32_t t) { return (h ^ (uint64_t) (uint32_t) t) * 0x9E3779B97F4A7C15ull + 0x7F4A7C15ull; }

// The recurrent state is a hash of the tokens read.  A token leaves two rows, as the real engine's layers do: the
// hash after it, and the token.
struct Fake {
    static constexpr int64_t ctx = 1 << 16;
    uint64_t h = 1;
    int64_t at = 0, read = 0;
    size_t state = 8;   // bytes a checkpoint takes; the hash is the first 8
    std::vector<uint64_t> a = std::vector<uint64_t>(ctx), b = std::vector<uint64_t>(ctx);

    void reset() { h = 1, at = 0; }
    void eval(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n; ++i, ++at, ++read) {
            a[(size_t) at] = h = mix(h, t[i]);
            b[(size_t) at] = (uint64_t) t[i];
        }
    }
    size_t state_bytes() const { return state; }
    void save_state(uint8_t* dst) const { std::memcpy(dst, &h, 8); }
    void load_state(const uint8_t* src, int64_t pos) { std::memcpy(&h, src, 8), at = pos; }
    size_t row_bytes() const { return 16; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
        std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        std::memcpy(&a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        std::memcpy(&b[(size_t) first], src + count * 8 + (first - from) * 8, (size_t) n * 8);
    }

    bool holds(const std::vector<int32_t>& ids) const {
        uint64_t x = 1;
        for (size_t i = 0; i < ids.size(); ++i)
            if (a[i] != (x = mix(x, ids[i])) || b[i] != (uint64_t) ids[i]) return false;
        return at == (int64_t) ids.size() && h == x;
    }
};

// Above zero: the prompts are read this many tokens at a time, past the checkpoints inside (inside()), as an
// engine does that reads several calls together.  Zero: a call at a time, up to the next checkpoint.
int64_t far = 0;
// Above zero: one such read in so many is given up part way (rewind()), and the request is made again.
unsigned quits = 0;

struct Chat {
    Fake e;
    Conversations<Fake> kept;
    std::mt19937 rng{7};
    std::vector<std::pair<int64_t, uint8_t*>> due;
    explicit Chat(const CacheOptions& o) : kept(e, o) {}

    // A request as the server makes it: the prompt, where its last turn begins, then `reply` generated tokens.
    // Returns where the prompt was taken up, and leaves the tokens the engine then holds in `ids`.
    int64_t ask(std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        kept.turn_at(turn);
        check(from >= 0 && from < n && e.at == from, "a prompt is taken up before its last token");
        for (int64_t i = from; i < n;) {
            const bool last = i == n - 1;
            const int64_t room = std::min<int64_t>(n - 1 - i, far > 0 ? far : 100);
            const int64_t m = last ? 1 : far > 0 ? room : kept.until_checkpoint(i, room);
            kept.before(i, last);
            if (far > 0 && !last && quits > 0 && rng() % quits == 0) {
                // the engine got part of the way, a state among the ones due written or not, and stopped
                kept.inside(i, m, due);
                e.eval(ids.data() + i, m / 2);
                if (!due.empty() && due[0].second && due[0].first <= m / 2) e.save_state(due[0].second);
                e.h ^= 0x5EEDull;
                const int64_t back = kept.rewind();
                check(back <= i && e.at == back && e.holds(kept.seq()), "a read given up leaves the last checkpoint");
                return ask(ids, reply, turn);
            }
            if (far > 0 && !last) {
                kept.inside(i, m, due);
                int64_t done = 0;
                for (const auto& d : due) {   // the engine writes a state when it has read up to it
                    e.eval(ids.data() + i + done, d.first - done);
                    done = d.first;
                    if (d.second) e.save_state(d.second);
                }
                e.eval(ids.data() + i + done, m - done);
            } else {
                e.eval(ids.data() + i, m);
            }
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t t = 1000000 + (int32_t) (rng() % 1000);
            e.eval(&t, 1);
            kept.read(&t, 1);
            ids.push_back(t);
        }
        check(e.holds(ids) && kept.seq() == ids, "the engine holds the prompt and the reply");
        kept.release();   // between requests, as the server does: what comes back is read from the file cache
        return from;
    }
};

std::vector<int32_t> text(int seed, int n) {
    std::vector<int32_t> v((size_t) n);
    std::mt19937 r((unsigned) seed);
    for (int32_t& t : v) t = (int32_t) (r() % 50000);
    return v;
}

std::vector<int32_t> operator+(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

CacheOptions options(int64_t park_mib, int slots = 4) {
    CacheOptions o;
    o.every = 2048;
    o.park_mib = park_mib;
    o.park_slots = slots;
    return o;
}

void one_conversation() {
    Chat c(options(0));
    std::vector<int32_t> a = text(1, 5000);
    check(c.ask(a) == 0, "a first prompt is read from its start");
    const std::vector<int32_t> turn1 = a;
    a = a + text(2, 300);
    check(c.ask(a) == (int64_t) turn1.size(), "a prompt that goes on from the reply goes on from the engine");

    // the client sends the reply back in other tokens: back to the checkpoint before the first prompt's last token
    std::vector<int32_t> b(turn1.begin(), turn1.begin() + 5000);
    b = b + text(3, 400);
    check(c.ask(b) == 4999, "a rewritten reply costs the reply");

    // an edit far back: the last checkpoint before it
    std::vector<int32_t> d(b.begin(), b.begin() + 3000);
    d = d + text(4, 100);
    check(c.ask(d) == 2048, "an edit goes back to the checkpoint before it");
    check(c.kept.parked() == 0, "nothing is parked without a budget");

    std::vector<int32_t> other = text(5, 4000);
    check(c.ask(other) == 0, "another conversation starts from nothing");
    check(c.ask(d) == 0, "and without a budget the first one is gone");
}

void two_conversations() {
    Chat c(options(64));
    std::vector<int32_t> a = text(1, 9000), b = text(2, 3000);
    c.ask(a);
    c.ask(b);
    check(c.kept.parked() == 1, "the first conversation is parked");
    a = a + text(3, 200);
    const int64_t before = c.e.read;
    check(c.ask(a) == 8999, "it comes back at the end of its prompt");
    check(c.e.read - before == 3 + 200 + 1 + 3, "and only the reply and the new turn are read");
    b = b + text(4, 100);
    check(c.ask(b) == 2999, "so does the second");

    // a side request too short to be worth a slot
    std::vector<int32_t> title = text(6, 300);
    c.ask(title);
    a = a + text(7, 50);
    check(c.ask(a) > 9000, "a short request between two turns costs nothing");
    check(c.kept.parked() == 1, "and is not kept");
}

void shared_start() {
    Chat c(options(64));
    const std::vector<int32_t> sys = text(1, 5000);
    std::vector<int32_t> a = sys + text(2, 6000), sub = sys + text(3, 2500);
    c.ask(a);
    check(c.ask(sub) == 4096, "a prompt with the same start takes it from the checkpoint inside");
    check(c.kept.parked() == 1, "and the first conversation is kept whole");
    sub = sub + text(4, 100);
    check(c.ask(sub) == 7503, "the second goes on from where the engine is");
    a = a + text(5, 100);
    check(c.ask(a) == 10999, "and so does the first");
    std::vector<int32_t> sub2 = sys + text(6, 2500);
    check(c.ask(sub2) == 4096, "a third shares the start again");
    check(c.kept.parked() == 2, "with both others parked");
}

// The server says where a prompt's last turn begins.  The chat's next request has the reply in other tokens than
// the ones the prompt ended with after the turn's header (a template drops the reply's thinking): it goes on from
// the turn, and not from a checkpoint thousands of tokens back.
void last_turn() {
    const std::vector<int32_t> sys = text(1, 5000), head = text(2, 3), think = text(3, 2);
    Chat c(options(64));
    std::vector<int32_t> a = sys + head + think;
    check(c.ask(a, 3, 5000) == 0, "a first prompt is read from its start");
    std::vector<int32_t> b = sys + head + text(4, 300) + head + think;
    check(c.ask(b, 3, 5303) == 5000, "the next turn goes on from where the last one began");
    std::vector<int32_t> d = sys + head + text(4, 300) + head + text(5, 200) + head + think;
    check(c.ask(d, 3, 5506) == 5303, "and so does the one after it");

    Chat e(options(64));
    a = sys + head + think;
    e.ask(a);
    b = sys + head + text(4, 300) + head + think;
    check(e.ask(b) == 4096, "without the place, the checkpoint before the last token is past where they differ");
}

void limits() {
    // two slots: a third conversation pushes out the one not used for longest
    Chat c(options(64, 2));
    std::vector<int32_t> v[4] = {text(1, 3000), text(2, 3000), text(3, 3000), text(4, 3000)};
    for (auto& x : v) c.ask(x);
    check(c.kept.parked() == 2 && c.kept.evictions() == 1, "the slots bound what is parked");
    v[0] = v[0] + text(5, 10);
    check(c.ask(v[0]) == 0, "the pushed-out conversation is read again");
    v[2] = v[2] + text(6, 10);
    check(c.ask(v[2]) == 2999, "a kept one is not");

    // a budget of 1 MiB with checkpoints of 300 KiB: a parked conversation holds one checkpoint and its rows
    Chat d(options(1, 8));
    d.e.state = 300 << 10;
    std::vector<int32_t> w[4] = {text(1, 1500), text(2, 1500), text(3, 1500), text(4, 1500)};
    for (auto& x : w) d.ask(x);
    check(d.kept.parked_bytes() <= (1u << 20) && d.kept.parked() == 3, "the budget bounds what is parked");
    for (auto& x : w) d.ask(x = x + text(9, 5));

    // the host says no
    CacheOptions o = options(64);
    o.admit = [](size_t) { return false; };
    Chat e(o);
    std::vector<int32_t> p = text(1, 3000), q = text(2, 3000);
    e.ask(p);
    e.ask(q);
    check(e.kept.parked() == 0, "nothing is parked when the host has no memory to spare");
}

using Restored = Conversations<Fake>::Restored;

std::vector<uint8_t> saved(Chat& c) {
    std::vector<uint8_t> f;
    check(c.kept.save(1000, [&](const void* p, size_t n) {
              f.insert(f.end(), (const uint8_t*) p, (const uint8_t*) p + n);
              return true;
          }),
          "a conversation is saved");
    check(f.size() == c.kept.save_bytes(), "in the bytes it said it takes");
    return f;
}

// Restores f, of which only the first `have` bytes can be read.
Restored restored(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX, int64_t most = Fake::ctx) {
    size_t at = 0;
    return c.kept.restore(f.size(), most, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A session file: a conversation leaves one engine as bytes and takes another, with its checkpoints.
void session_files() {
    Chat a(options(0));
    std::vector<int32_t> ids = text(1, 5000);
    a.ask(ids);
    const std::vector<uint8_t> f = saved(a);
    check(a.e.holds(ids) && a.kept.seq() == ids, "saving leaves the conversation as it was");

    Chat b(options(0));
    check(restored(b, f) == Restored::ok && b.e.holds(ids) && b.kept.seq() == ids, "another engine takes it whole");
    std::vector<int32_t> next = ids + text(2, 300);
    const int64_t before = b.e.read;
    check(b.ask(next) == (int64_t) ids.size(), "and the next turn goes on from its end");
    check(b.e.read - before == 300 + 3, "reading the new turn and the reply only");

    Chat c(options(0));
    restored(c, f);
    std::vector<int32_t> edit(ids.begin(), ids.begin() + 4500);
    edit = edit + text(3, 100);
    check(c.ask(edit) == 4096, "an edit goes back to a checkpoint that came with it");
    Chat c2(options(0));
    restored(c2, f);
    std::vector<int32_t> early(ids.begin(), ids.begin() + 3000);
    early = early + text(11, 100);
    check(c2.ask(early) == 0, "and one before the two checkpoints a file has is read from the start");

    Chat d(options(64));
    std::vector<int32_t> mine = text(4, 3000);
    d.ask(mine);
    check(restored(d, f) == Restored::ok && d.e.holds(ids) && d.kept.parked() == 1, "the one in the engine is parked");
    mine = mine + text(5, 10);
    check(d.ask(mine) == 2999, "and comes back");
    next = ids + text(6, 20);
    check(d.ask(next) == (int64_t) ids.size(), "and so does the restored one, parked in its turn");

    Chat e(options(64));
    std::vector<int32_t> held = text(7, 2000);
    e.ask(held);
    std::vector<uint8_t> g = f;
    g.pop_back();
    check(restored(e, g) == Restored::other, "bytes that do not add up are refused");
    check(restored(e, f, SIZE_MAX, 5000) == Restored::other, "and a conversation longer than the context");
    e.e.state = 16;
    check(restored(e, f) == Restored::other, "and a file of an engine with another state");
    check(e.e.holds(held) && e.kept.seq() == held && e.kept.parked() == 0, "a refused file changes nothing");

    Chat h(options(64));
    std::vector<int32_t> was = text(8, 3000);
    h.ask(was);
    check(restored(h, f, f.size() - 100) == Restored::cut && h.kept.seq().empty() && h.e.at == 0,
          "a file that ends inside its rows leaves the engine empty");
    was = was + text(9, 10);
    check(h.ask(was) == 2999, "and the conversation it held parked");

    CacheOptions tight = options(64);
    tight.admit = [](size_t) { return false; };
    Chat t(tight);
    std::vector<int32_t> gone = text(10, 3000);
    t.ask(gone);
    check(restored(t, f) == Restored::ok && t.e.holds(ids) && t.kept.parked() == 0,
          "a host with no memory to spare for parking still takes the file");
}

// Pins f, of which only the first `have` bytes can be read.
Restored pinned(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX) {
    size_t at = 0;
    return c.kept.pin(f.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A pinned conversation: a system prompt that every chat starts with, read once and saved.  A new chat goes on
// from its end whatever took the engine since, and neither the slots nor the budget nor a long chat push it out.
void pinned_prompt() {
    const std::vector<int32_t> sys = text(1, 3000);
    Chat maker(options(0));
    std::vector<int32_t> ids = sys;
    maker.ask(ids, 0);
    const std::vector<uint8_t> f = saved(maker);

    for (const int64_t budget : {0, 64}) {
        Chat c(options(budget, 2));
        check(pinned(c, f) == Restored::ok && c.kept.pinned_tokens() == 3000 && c.e.at == 0 && c.e.read == 0,
              "a file is pinned without touching the engine");
        std::vector<int32_t> q = sys + text(2, 50);
        check(c.ask(q) == 3000 && c.e.read == 50 + 3, "a chat that starts with it reads its own tokens only");
        q = sys + text(3, 60);
        check(c.ask(q) == 3000, "and so does the next new chat");
        for (int k = 0; k < 4; ++k) {
            std::vector<int32_t> other = text(10 + k, 9000);
            c.ask(other);
        }
        q = sys + text(4, 70);
        check(c.ask(q) == 3000, "after other conversations took the engine and every slot, a new chat still does");
        check(c.kept.parked() <= 2 && c.kept.parked_bytes() <= ((size_t) budget << 20),
              "it is outside the slots and the budget");
        std::vector<int32_t> big = sys + text(5, 30000);
        c.ask(big);
        q = sys + text(6, 10);
        check(c.ask(q) == 3000, "after a long chat that began from it, the next one starts there again");
        std::vector<int32_t> part(sys.begin(), sys.begin() + 2500);
        part = part + text(7, 10);
        check(c.ask(part) == 2048, "a prompt that leaves it inside takes its checkpoint before that place");
        q = sys + text(8, 5);
        check(c.ask(q) == 3000, "and it is whole for the chat after that");
    }

    Chat d(options(64));
    check(pinned(d, f, f.size() - 100) == Restored::cut && d.kept.pinned_tokens() == 0, "a file cut short pins nothing");
    std::vector<int32_t> q = sys + text(9, 5);
    check(d.ask(q) == 0, "and the prompt is read from its start");
}

void multi_slot_host_ram_pins() {
    const std::vector<int32_t> common = text(100, 1200);
    const std::vector<int32_t> meta = common + text(200, 1800);        // 3000 tokens
    const std::vector<int32_t> alter_ego = common + text(300, 600);    // 1800 tokens

    Chat c(options(64, 2));
    std::vector<int32_t> m = meta;
    c.ask(m, 0);
    check(c.kept.pin_current("meta", true) == Restored::ok, "pin_current captures meta");
    check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("meta") == 3000, "meta tokens recorded");
    const std::vector<uint8_t> meta_bin = saved(c);

    std::vector<int32_t> a = alter_ego;
    c.ask(a, 0);
    check(c.kept.pin_current("alter_ego", true) == Restored::ok, "pin_current captures alter_ego");
    check(c.kept.pinned_count() == 2 && c.kept.pinned_tokens("alter_ego") == 1800, "both pins coexist");
    const std::vector<uint8_t> alter_bin = saved(c);

    // Longer match vs shorter match, alternating slots with parallel=1
    std::vector<int32_t> qm1 = meta + text(400, 40);
    int64_t read_before = c.e.read;
    check(c.ask(qm1) == 3000 && (c.e.read - read_before) == 40 + 3, "meta pin hit restores all 3000 tokens");
    std::vector<int32_t> qa1 = alter_ego + text(500, 35);
    read_before = c.e.read;
    check(c.ask(qa1) == 1800 && (c.e.read - read_before) == 35 + 3, "alternating to alter_ego hits 1800 tokens");
    for (int k = 0; k < 4; ++k) {
        std::vector<int32_t> noise = text(600 + k, 4000);
        c.ask(noise);
        c.kept.release();
    }
    std::vector<int32_t> qm2 = meta + text(700, 25);
    check(c.ask(qm2) == 3000, "meta remains pinned after unrelated traffic and release() cycles");
    std::vector<int32_t> qa2 = alter_ego + text(800, 20);
    check(c.ask(qa2) == 1800, "alter_ego remains pinned too");

    Chat restarted(options(0, 1));
    auto load = [&](const std::string& name, const std::vector<uint8_t>& bytes) {
        size_t at = 0;
        return restarted.kept.pin_named(name, true, bytes.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
            if (n > bytes.size() - at) return false;
            std::memcpy(p, bytes.data() + at, n);
            at += n;
            return true;
        });
    };
    check(load("meta", meta_bin) == Restored::ok && load("alter_ego", alter_bin) == Restored::ok,
          "restarted engine reloads persisted multi-slot .bin pins");
    check(restarted.kept.pinned_count() == 2 && restarted.e.at == 0 && restarted.e.read == 0,
          "reload touches neither engine KV nor position");
    std::vector<int32_t> qr1 = meta + text(900, 15);
    check(restarted.ask(qr1) == 3000, "reloaded meta resumes at 3000");
    std::vector<int32_t> qr2 = alter_ego + text(901, 15);
    check(restarted.ask(qr2) == 1800, "reloaded alter_ego resumes at 1800");

    // Unpinning one slot keeps the other intact
    check(restarted.kept.unpin_named("meta") && !restarted.kept.unpin_named("meta"), "unpin_named removes target only");
    check(restarted.kept.pinned_count() == 1 && restarted.kept.pinned_tokens("alter_ego") == 1800,
          "remaining pin survives unpin_named");
}

void resident_pin_skips_spill_and_respects_budget() {
    // Verify resident Spill blob stays in heap across release(), whereas normal Spill leaves heap.
    const size_t n = (size_t(3) << 20) + 64;
    auto resident = std::make_shared<const strata::poly::Spill>(n);
    check(resident->pin_ram() && resident->is_pinned_ram(), "pin_ram marks blob resident");
    for (int i = 0; i < 20; ++i) {
        resident->release();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(resident->has_heap(), "resident pinned blob never leaves heap RAM");
    resident->unpin_ram();
    check(!resident->is_pinned_ram(), "unpin_ram clears residency lock");

    // pin_mib LRU eviction
    CacheOptions o = options(0, 1);
    o.pin_mib = 2;   // each 500-token pin with marks at 499 & 500 takes ~1.18 MiB; 2 pins (~2.36 MiB) exceed 2 MiB
    Chat bounded(o);
    bounded.e.state = 600 << 10;
    std::vector<int32_t> p1 = text(10, 500);
    bounded.ask(p1, 0);
    check(bounded.kept.pin_current("first", true) == Restored::ok, "first pin fits 2 MiB budget");
    std::vector<int32_t> p2 = text(20, 500);
    bounded.ask(p2, 0);
    check(bounded.kept.pin_current("second", true) == Restored::ok, "second pin evicts LRU first pin to fit");
    check(bounded.kept.pinned_count() == 1 && bounded.kept.pinned_tokens("first") == 0 &&
          bounded.kept.pinned_tokens("second") == 500,
          "LRU pin evicted cleanly while newest pin kept");
}

void evict_to_ram_budget_cases() {
    constexpr uint64_t MiB = uint64_t(1) << 20;
    uint64_t sim_avail = 4096 * MiB;
    bool return_unknown = false;

    CacheOptions o = options(64, 4);
    o.available = [&]() -> std::optional<uint64_t> {
        if (return_unknown) return std::nullopt;
        return sim_avail;
    };

    Chat maker(options(0));
    std::vector<int32_t> pin_ids = text(77, 1500);
    maker.ask(pin_ids, 0);
    const std::vector<uint8_t> pin_bin = saved(maker);

    Chat c(o);
    check(pinned(c, pin_bin) == Restored::ok && c.kept.pinned_count() == 1, "pinned entry present before RAM pressure");

    std::vector<int32_t> p1 = text(1, 2200), p2 = text(2, 2200), p3 = text(3, 2200), cur_p = text(4, 2200);
    c.ask(p1);
    c.ask(p2);
    c.ask(p3);
    c.ask(cur_p);   // cur_p is cur_; p1, p2, p3 are parked in LRU order (p1 oldest)
    check(c.kept.parked() == 3, "three conversations parked before pressure");

    // Above floor: 0 evictions.
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "above floor evicts nothing");

    // Unknown reading: fail-safe, 0 evictions.
    return_unknown = true;
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "nullopt available evicts nothing");
    return_unknown = false;

    // Unset available callback: 0 evictions.
    Chat no_cb(options(64, 4));
    std::vector<int32_t> u1 = text(51, 2200), u2 = text(52, 2200);
    no_cb.ask(u1);
    no_cb.ask(u2);
    check(no_cb.kept.evict_to_ram_budget(uint64_t(1) << 40) == 0 && no_cb.kept.parked() == 1,
          "unset available callback evicts nothing");

    // Gradual recovery simulation: each evicted parked slot raises simulated avail by 200 MiB.
    uint64_t base_free = 2800 * MiB;
    CacheOptions o3 = options(64, 4);
    std::unique_ptr<Chat> dyn;
    o3.available = [&]() -> std::optional<uint64_t> {
        const size_t cur_parked = dyn ? dyn->kept.parked() : 3;
        const size_t evicted_so_far = 3 > cur_parked ? (3 - cur_parked) : 0;
        return base_free + evicted_so_far * 200 * MiB;
    };
    dyn = std::make_unique<Chat>(o3);
    check(pinned(*dyn, pin_bin) == Restored::ok, "pinned entry loaded");
    std::vector<int32_t> q1 = text(11, 2200), q2 = text(12, 2200), q3 = text(13, 2200), qcur = text(14, 2200);
    dyn->ask(q1);
    dyn->ask(q2);
    dyn->ask(q3);
    dyn->ask(qcur);
    check(dyn->kept.parked() == 3 && dyn->kept.parked_bytes() > 0, "3 parked with nonzero bytes before pressure");

    // Floor = 3072 MiB, base_free = 2800 MiB -> shortfall 272 MiB -> 2 LRU evictions (q1, q2) reach 3200 MiB!
    const size_t ev = dyn->kept.evict_to_ram_budget(3072 * MiB);
    check(ev == 2 && dyn->kept.parked() == 1 && dyn->kept.evictions() == 2,
          "evict_to_ram_budget stops once avail recovers past floor");
    check(dyn->kept.pinned_tokens() == 1500 && dyn->kept.seq() == qcur, "pinned and cur_ preserved");

    // Verify q1 (LRU) was evicted while q3 (MRU) stayed parked!
    std::vector<int32_t> q1_next = q1 + text(15, 5);
    check(dyn->ask(q1_next) == 0, "oldest parked q1 was evicted");
    std::vector<int32_t> q3_next = q3 + text(16, 5);
    check(dyn->ask(q3_next) > 2000, "most recent parked q3 remained cached");

    // Concurrent reader/evictor thread safety check.
    base_free = 1000 * MiB;
    std::atomic<bool> stop_threads{false};
    std::thread reader([&] {
        while (!stop_threads.load()) {
            (void) dyn->kept.parked();
            (void) dyn->kept.parked_bytes();
            (void) dyn->kept.evictions();
            (void) dyn->kept.seq();
            (void) dyn->kept.pinned_tokens();
        }
    });
    for (int k = 0; k < 50; ++k) (void) dyn->kept.evict_to_ram_budget(3072 * MiB);
    stop_threads.store(true);
    reader.join();
    check(dyn->kept.parked() == 0 && dyn->kept.pinned_tokens() == 1500,
          "concurrent evict_to_ram_budget drains parked slots safely without touching pinned");

    // Verify eviction log deduplicates shared pinned_ blobs (reports 0 MiB freed instead of counting shared pin).
    std::FILE* log_f = std::tmpfile();
    if (log_f) {
        CacheOptions maker_shared_opts = options(0);
        maker_shared_opts.every = 100;
        maker_shared_opts.checkpoints = 32;
        CacheOptions lo = options(256, 4);
        lo.every = 100;
        lo.checkpoints = 32;
        lo.log = log_f;
        uint64_t fake_avail = 2000 * MiB;
        lo.available = [&]() -> std::optional<uint64_t> { return fake_avail; };
        auto maker_shared = std::make_unique<Chat>(maker_shared_opts);
        maker_shared->e.state = 64 * 1024;   // 64 KiB * 24 marks = 1.5 MiB shared by pinned_
        std::vector<int32_t> pin_seq = text(77, 2500);
        maker_shared->ask(pin_seq, 0);
        const std::vector<uint8_t> pin_bytes = saved(*maker_shared);

        Chat shared_chat(lo);
        shared_chat.e.state = 64 * 1024;
        check(pinned(shared_chat, pin_bytes) == Restored::ok, "shared pinned loaded");
        std::vector<int32_t> s1 = pin_seq + text(78, 10);
        std::vector<int32_t> s2 = pin_seq + text(79, 10);
        shared_chat.ask(s1, 2);
        shared_chat.ask(s2, 2);
        check(shared_chat.kept.parked() == 1 && shared_chat.kept.parked_bytes() < 1 * MiB,
              "parked slot sharing pinned blob excludes pinned bytes from held");
        fake_avail = 1000 * MiB;
        check(shared_chat.kept.evict_to_ram_budget(3072 * MiB) == 1, "shared parked slot evicted");
        std::fflush(log_f);
        std::rewind(log_f);
        char buf[1024] = {};
        const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, log_f);
        buf[nread] = '\0';
        std::fclose(log_f);
        check(std::strstr(buf, "(0 MiB)") != nullptr,
              "evict_to_ram_budget log reports 0 MiB freed rather than counting shared pinned blob");
    }
}

// Any order of prompts over conversations that share starts, under any options: the engine always ends up
// holding the prompt.  Now and then the conversation is saved as a session file, and one saved earlier comes back.
// Half the rounds have a pinned conversation, which some prompts start with.
void any_order() {
    std::mt19937 rng(11);
    const int64_t every[] = {0, 64, 256, 1000}, budget[] = {0, 1, 64};
    for (int round = 0; round < 60; ++round) {
        CacheOptions o;
        o.checkpoints = (int) (rng() % 5);
        o.every = every[rng() % 4];
        o.park_mib = budget[rng() % 3];
        o.park_slots = (int) (rng() % 4);
        o.park_min = rng() % 2 ? 200 : 0;
        Chat c(o);
        c.e.state = rng() % 2 ? 100 << 10 : 8;
        c.rng.seed((unsigned) round);
        std::vector<std::vector<int32_t>> chats;
        std::vector<std::vector<uint8_t>> files;
        std::vector<int32_t> sys;
        if (rng() % 2) {
            Chat maker(o);
            maker.e.state = c.e.state;
            sys = text((int) rng(), 300 + (int) (rng() % 3000));
            std::vector<int32_t> read = sys;
            maker.ask(read, 0);
            check(pinned(c, saved(maker)) == Restored::ok, "a conversation is pinned");
            chats.push_back(sys);
        }
        for (int step = 0; step < 40; ++step) {
            if (!c.kept.seq().empty() && rng() % 6 == 0) {
                files.push_back(saved(c));
                check(restored(c, files[rng() % files.size()]) == Restored::ok && c.e.holds(c.kept.seq()),
                      "a session file comes back whole");
            }
            std::vector<int32_t> ids;
            const unsigned what = rng() % 10;
            if (chats.empty() || what == 0) {
                ids = text((int) rng(), 1 + (int) (rng() % 1500));
            } else {
                ids = chats[rng() % chats.size()];
                if (what < 4) ids.resize(1 + rng() % ids.size());   // goes on from somewhere inside
                ids = ids + text((int) rng(), (int) (rng() % 400));
            }
            const int64_t turn = rng() % 2 ? (int64_t) (rng() % ids.size()) : -1;
            c.ask(ids, (int) (rng() % 5), turn);
            chats.push_back(ids);
            check(c.kept.parked() <= (size_t) std::max(o.park_slots, 0), "no more parked than slots");
            check(c.kept.parked_bytes() <= ((size_t) o.park_mib << 20), "no more parked than the budget");
        }
    }
}

}  // namespace

// A long prompt read in one go has more checkpoints due than a conversation keeps.  Only the ones it keeps get a
// state, and they are the ones that reading up to each checkpoint in turn leaves: where a prompt that goes on
// from each place is taken up says which are there.
void long_read() {
    std::vector<int64_t> left[2];
    const std::vector<int32_t> a = text(1, 31000);
    for (int way = 0; way < 2; ++way) {
        far = way ? 40000 : 0;
        for (int64_t place = 2048; place < 31000; place += 2048) {
            Chat c(options(0));
            c.e.state = 1 << 20;
            std::vector<int32_t> first = a;
            check(c.ask(first) == 0, "a first prompt is read from its start");
            std::vector<int32_t> b(a.begin(), a.begin() + place + 1);
            b = b + text(3, 5);
            left[way].push_back(c.ask(b));
        }
    }
    far = 0;
    check(left[0] == left[1], "a read past its checkpoints keeps the ones a read to each of them keeps");
    const std::vector<int64_t> six = {0,     0,     0,     8192,  8192,  8192,  8192, 16384,
                                      16384, 16384, 22528, 22528, 22528, 28672, 30720};
    check(left[1] == six, "which are five of the fifteen inside, beside the one before the prompt's last token");
}

// What is kept leaves the heap for a temporary file after a release, and reads back the same, before and after its
// pages leave the process again.  The writer is a thread: the heap goes once it is done and a release follows.
void spill() {
    const size_t n = (size_t(3) << 20) + 123;   // not a whole number of pages
    auto s = std::make_shared<const strata::poly::Spill>(n);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->bytes() == n, "a spill has its bytes");
    for (size_t i = 0; i < n; ++i) heap[i] = (uint8_t) (i * 131 + (i >> 9));
    std::vector<uint8_t> want(heap, heap + n);
    s->release();   // hands it to the writer
    const uint8_t* p = heap;
    for (int k = 0; k < 500 && p == heap; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        s->release();   // frees the heap once it is written
        p = s->data();
    }
    check(p != heap, "the heap is let go once the file holds it");
    check(std::memcmp(p, want.data(), n) == 0, "the file holds the same bytes");
    s->release();   // the pages the read brought back leave the process
    check(std::memcmp(s->data(), want.data(), n) == 0, "and reads back the same after its pages left");
}

int main() {
    spill();
    for (const int64_t f : {0, 6000, 700}) {   // 700: reads that start and end between checkpoints
        far = f;
        one_conversation();
        two_conversations();
        shared_start();
        last_turn();
        limits();
        any_order();
    }
    far = 0;
    session_files();
    pinned_prompt();
    multi_slot_host_ram_pins();
    resident_pin_skips_spill_and_respects_budget();
    evict_to_ram_budget_cases();
    quits = 3;   // with reads given up, the places a prompt is taken up from are others: any order, any options
    for (const int64_t f : {6000, 700}) {
        far = f;
        any_order();
    }
    quits = 0;
    long_read();
    std::printf("conversations_test: %d checks passed\n", checks);
    return 0;
}
