#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace strata::core::iq3_dynamic {

// Per-session, per-layer estimates in microseconds, trained only from
// completed singleton windows on the mapped, single-device path.
struct Costs {
    double cpu = 0, transfer = 0, fixed = 0;
    int nc = 0, np = 0;
    struct Bin { double us = 0; int n = 0; };
    std::array<Bin, 11> host_jobs{}, gpu_jobs{};
    static bool by_jobs() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_IQ3_JOB_COST");
            return v && v[0] == '1';
        }();
        return on;
    }

    static void observe(double& avg, double x, int& count) {
        // Ignore rare stalls after warm-up instead of repricing an entire lane.
        if (count >= 8) x = std::clamp(x, avg * .5, avg * 2);
        avg += (x - avg) / std::min(++count, 32);
        if (count > 32) count = 32;
    }

    void sample(int c, int p, double host, double before, double fetch) {
        if (c < 0 || p < 0 || c + p > 10 || !(host > 0 && host < 3000 &&
            before >= 0 && before < 500 && fetch > 0 && fetch < 3000)) return;
        if (c) observe(cpu, host / c, nc);
        if (p) {
            observe(transfer, fetch / p, np);
            fixed += (before - fixed) / np;
        }
        if (by_jobs()) {
            observe(host_jobs[c].us, host, host_jobs[c].n);
            observe(gpu_jobs[p].us, before + fetch, gpu_jobs[p].n);
        }
    }

    // Fetches overlap resident work. Fit elapsed time at each lane width
    // directly instead of charging the whole launch overhead per expert.
    // Interpolate unobserved widths, falling back to the linear estimate.
    static double predict(const std::array<Bin, 11>& bins, int jobs, double linear) {
        auto ready = [&](int i) { return bins[i].n >= 8; };
        if (ready(jobs)) return bins[jobs].us;
        int lo = jobs - 1, hi = jobs + 1;
        while (lo >= 0 && !ready(lo)) --lo;
        while (hi <= 10 && !ready(hi)) ++hi;
        if (lo < 0 || hi > 10) return linear;
        const double w = double(jobs - lo) / (hi - lo);
        return (1. - w) * bins[lo].us + w * bins[hi].us;
    }

    int pick(int misses, int base) const {
        if (nc < 8 || np < 8 || misses < 2 || misses > 10 || base < 0 || base >= misses) return base;
        auto cost = [&](int p) {
            const double h = cpu * (misses - p), g = fixed + transfer * p;
            if (!by_jobs()) return std::max(h, g);
            return std::max(predict(host_jobs, misses - p, h), predict(gpu_jobs, p, g));
        };
        int best = base;
        for (int p = std::max(0, base - 1); p <= std::min(misses - 1, base + 1); ++p)
            if (cost(p) < cost(best)) best = p;
        return cost(best) + 12 < cost(base) ? best : base;
    }
};

// A small independent ring per layer. Only previously staged PCIe work
// can hit here. The pipeline may resolve those hits before job placement.
struct Recent {
    static constexpr int capacity = 4;
    uint64_t base = 0, stride = 0;
    int width = 0, cursor = 0;
    struct Entry { int id = -1, pending = -1; bool busy = false; };
    Entry slots[capacity]{};

    bool contains(int expert) const {
        if (expert < 0) return false;
        for (int i = 0; i < width; ++i) if (slots[i].id == expert) return true;
        return false;
    }

    void begin() {
        for (auto& s : slots) {
            s.busy = false;
            s.pending = -1; // a plan without a completion stamp was abandoned
        }
    }
    uint64_t hit(int expert) {
        if (expert < 0) return 0;
        for (int i = 0; i < width; ++i) if (slots[i].id == expert) {
            slots[i].busy = true;
            return base + i * stride;
        }
        return 0;
    }
    uint64_t reserve(int expert) {
        for (int n = 0; n < width; ++n) {
            const int i = cursor;
            if (++cursor == width) cursor = 0;
            if (slots[i].busy) continue; // main stream may still be reading this hit
            slots[i] = {-1, expert, true};
            return base + i * stride;
        }
        return 0;
    }
    // Prefer empty and duplicate slots. The heat snapshot decays with
    // the main cache. A colder arrival can use transient staging instead.
    uint64_t admit(int expert, const float* heat, const int32_t* resident) {
        int victim = -1;
        float limit = heat[expert];
        for (int i = 0; i < width; ++i) {
            if (slots[i].busy) continue;
            const int old = slots[i].id;
            if (old < 0 || resident[old] >= 0) {
                victim = i;
                break;
            }
            if (heat[old] <= limit) {
                limit = heat[old];
                victim = i;
            }
        }
        if (victim < 0) return 0;
        slots[victim] = {-1, expert, true};
        return base + victim * stride;
    }
    void complete() {
        for (auto& s : slots) if (s.pending >= 0) {
            s.id = s.pending;
            s.pending = -1;
        }
    }
};

// Predict only what to touch in L3. The real router and its outputs never
// use this table. A key is one of the prior layer's three leading ranks.
struct Transition {
    struct History {
        int16_t ids[3] = {-1, -1, -1};
        uint32_t step = 0;
    };
    std::array<History, 512> history{};
    int keys[3] = {-1, -1, -1};
    uint32_t step = 0;
    int hint = -1;
    int attempts = 0, correct = 0;
    bool enabled = true;

    int predict(const int32_t* route, const int32_t* resident, const Recent& ring) {
        ++step;
        hint = -1;
        int candidates[9], votes[9] = {}, count = 0;
        for (int r = 0; r < 3; ++r) {
            keys[r] = route[r];
            if ((unsigned)keys[r] >= history.size()) continue;
            const auto& h = history[keys[r]];
            if (step - h.step > 24) continue;
            for (int id : h.ids) {
                if (id < 0 || resident[id] >= 0 || ring.contains(id)) continue;
                int j = 0;
                while (j < count && candidates[j] != id) ++j;
                if (j == count) candidates[count++] = id;
                ++votes[j];
            }
        }
        // A layer with poor precision only probes one in eight windows.
        if (enabled || (step & 7u) == 0) {
            int best = 1;
            for (int i = 0; i < count; ++i) if (votes[i] > best) {
                hint = candidates[i];
                best = votes[i];
            }
        }
        return hint;
    }

    bool observe(const int32_t* ids, const int32_t* kind, int n) {
        History next;
        next.step = step;
        int used = 0;
        bool matched = false;
        for (int i = 0; i < n; ++i) if (kind[i] == -1 && (unsigned)ids[i] < history.size()) {
            matched |= ids[i] == hint;
            if (used < 3) next.ids[used++] = (int16_t)ids[i];
        }
        for (int& key : keys) {
            if ((unsigned)key < history.size()) history[key] = next;
            key = -1;
        }
        if (hint >= 0) {
            correct += matched;
            if (++attempts == 16) {
                enabled = correct >= 4;
                attempts = correct = 0;
            }
        }
        hint = -1;
        return matched;
    }
};

struct Pipeline {
    std::array<Transition, 48> next{};
    uint64_t layers = 0, misses = 0, hits = 0, requested = 0, saved = 0;
    uint64_t hints = 0, matched = 0, hint_bytes = 0;
    bool hot = false;

    // A transfer also populates a reuse slot. Prefer frequent misses,
    // leaving an already prefetched CPU candidate local whenever possible.
    struct Order {
        int rank[10]{};
        float score[10]{};
        int size = 0;
        void add(int q, float heat, bool prefetched) {
            const float weight = prefetched ? -1.f : heat;
            int j = size++;
            while (j && score[j-1] < weight) {
                score[j] = score[j-1];
                rank[j] = rank[j-1];
                --j;
            }
            score[j] = weight;
            rank[j] = q;
        }
    };
};

// The CPU pool and mapped reads compete for host bandwidth. A single
// observation ends when both lanes are ready, including any exposed wait.
// Index by *both* job counts, so a busy CPU does not reprice a light layer.
struct JointCost {
    Costs::Bin pair[11][11]{};
    void sample(int c, int p, double us) {
        if (c < 1 || c > 10 || p < 0 || p > 10-c || !(us > 0 && us < 3000)) return;
        auto& x = pair[c][p];
        Costs::observe(x.us, us, x.n);
    }
    int pick(const Costs& model, int misses, int base, int fallback) const {
        if (misses < 2 || misses > 10 || base < 0 || base >= misses || fallback < 0 || fallback >= misses ||
            model.nc < 8 || model.np < 8) return fallback;
        auto estimate = [&](int p) {
            const int c = misses-p;
            const auto& x = pair[c][p];
            const double host = Costs::predict(model.host_jobs, c, model.cpu*c);
            const double gpu = Costs::predict(model.gpu_jobs, p, model.fixed + model.transfer*p);
            const double weight = std::min(x.n, 12) / 12.;
            return weight*x.us + (1.-weight)*std::max(host, gpu);
        };
        int best = fallback;
        double price = estimate(best);
        for (int p = std::max(0, base-1); p <= std::min(misses-1, base+1); ++p) {
            const double candidate = estimate(p);
            if (candidate + 8 < price) {
                price = candidate;
                best = p;
            }
        }
        return best;
    }
};

struct Feedback {
    std::unique_ptr<JointCost[]> joint;
    std::unique_ptr<Pipeline> pipeline;
    std::array<Costs, 48> layers{};
    std::array<Recent, 48> recent{};
    uint64_t reused = 0, avoided_bytes = 0, staged = 0;
    uint64_t decisions = 0, more = 0, fewer = 0;
};

// One unmatched hot and cold expert per layer after local replacements.
// A layer participates in at most one exchange per refresh.
struct Exchange {
    struct Offer {
        int in = -1, out = -1;
        float hot = 0, cold = 0;
    };
    std::array<Offer, 48> offers{};

    template<class Fits, class Emit>
    void match(float margin, Fits fits, Emit emit) const {
        std::array<bool, 48> used{};
        for (int round = 0; round < 4; ++round) {
            int to = -1, from = -1;
            float gain = margin;
            for (int i = 0; i < 48; ++i) {
                if (used[i] || offers[i].in < 0 || offers[i].hot <= gain) continue;
                for (int j = 0; j < 48; ++j) {
                    if (i == j || used[j] || offers[j].out < 0) continue;
                    const float g = offers[i].hot - offers[j].cold;
                    if (g > gain && fits(i, j)) {
                        gain = g;
                        to = i;
                        from = j;
                    }
                }
            }
            if (to < 0) break;
            used[to] = used[from] = true;
            emit(gain, to, offers[to].in, from, offers[from].out);
        }
    }
};

}  // namespace strata::core::iq3_dynamic
