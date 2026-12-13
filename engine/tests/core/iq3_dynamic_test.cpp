#include "strata/core/iq3_dynamic.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

int main() {
    using namespace strata::core::iq3_dynamic;
    {
        JointCost j;
        Costs m;
        m.cpu = 95;
        m.transfer = 110;
        m.nc = m.np = 20;
        for (int i = 0; i < 12; ++i) {
            j.sample(4, 2, 450);
            j.sample(3, 3, 404);
            j.sample(2, 4, 590);
            j.sample(4, 3, 250);
            j.sample(3, 3, 8000);
        }
        assert(j.pick(m, 6, 3, 2) == 3);
        assert(j.pair[3][3].n == 12);
        assert(j.pick(m, 1, 0, 0) == 0);
        for (int n = 2; n <= 10; ++n) for (int p = 0; p < n; ++p) {
            const int result = j.pick(m, n, p, p);
            assert(result >= 0 && result < n && std::abs(result-p) <= 1);
        }
        Recent empty;
        empty.stride = 1971200;
        float heat[] = {1};
        int32_t resident[] = {-1};
        assert(!empty.hit(0) && !empty.reserve(0) && !empty.admit(0, heat, resident));
    }
    {
        Pipeline::Order o;
        for (int i = 0; i < 10; ++i) o.add(i, float(i / 2), i == 9);
        assert(o.size == 10 && o.rank[0] == 8 && o.rank[1] == 6 && o.rank[2] == 7 && o.rank[9] == 9);
        bool found[10]{};
        for (int i : o.rank) {
            assert(i >= 0 && i < 10 && !found[i]);
            found[i] = true;
        }
        float heat[] = {5.f, 3.f, 1.f, 4.f, 2.f};
        int32_t resident[] = {-1, -1, -1, -1, -1};
        Recent r;
        r.base = 1024;
        r.stride = 256;
        r.width = 2;
        r.begin();
        assert(r.admit(0, heat, resident) == 1024 && r.admit(1, heat, resident) == 1280);
        r.complete();
        r.begin();
        assert(!r.admit(2, heat, resident)); // transient staging
        assert(r.hit(1) == 1280 && !r.admit(3, heat, resident));
        r.begin();
        assert(r.admit(3, heat, resident) == 1280 && !r.hit(3));
        r.complete();
        r.begin();
        resident[0] = 2;
        assert(r.admit(4, heat, resident) == 1024 && r.hit(3) == 1280);
    }
    {
        Transition t;
        Recent ring;
        ring.base = 1024;
        ring.width = 2;
        ring.stride = 256;
        int32_t resident[512];
        std::fill_n(resident, 512, -1);
        int32_t route[] = {12, 57, 511}, ids[] = {9, 30, 40, 45}, kind[] = {0, -1, 1, -1};
        assert(t.predict(route, resident, ring) == -1);
        assert(!t.observe(ids, kind, 4));
        assert(t.predict(route, resident, ring) == 30);
        assert(t.observe(ids, kind, 4));
        resident[30] = 0;
        assert(t.predict(route, resident, ring) == 45);
        assert(t.observe(ids, kind, 4));
        ring.begin();
        assert(ring.reserve(45) == 1024);
        ring.complete();
        ring.begin();
        assert(t.predict(route, resident, ring) == -1);
        assert(!ring.slots[0].busy);
        int32_t other[] = {12, 9, 27};
        resident[30] = -1;
        assert(t.predict(other, resident, ring) == -1);
        t.step += 25;
        assert(t.predict(route, resident, ring) == -1);
    }
    for (int width = 0; width <= Recent::capacity; ++width) {
        Recent r;
        r.width = width;
        r.base = 1024;
        r.stride = 256;
        r.begin();
        for (int i = 0; i < width; ++i) {
            assert(r.reserve(i) == 1024u + i * 256u);
            assert(!r.hit(i));
        }
        assert(!r.reserve(10));
        r.complete();
        r.begin();
        for (int i = 0; i < width; ++i) assert(r.hit(i) == 1024u + i * 256u);
        assert(!r.reserve(11)); // concurrent reads are protected
        r.begin();
        if (width) {
            assert(r.reserve(12) == 1024u);
            r.begin(); // interrupted pass cannot publish either tag
            r.complete();
            assert(!r.hit(0) && !r.hit(12));
            for (int i = 1; i < width; ++i) assert(r.hit(i));
        }
    }
    Costs slow, fast;
    for (int i = 0; i < 8; ++i) {
        assert(slow.pick(6, 2) == 2);
        slow.sample(4, 2, 240., 40., 500.);
        fast.sample(4, 2, 480., 40., 160.);
    }
    assert(slow.pick(6, 2) == 1);
    assert(fast.pick(6, 2) == 3);
    for (int i = 0; i < 100; ++i) {
        fast.sample(0, 0, 50., 10., 15.);
        fast.sample(5, 5, 1e5, 1., 1.);
        slow.sample(1, 2, NAN, 20., 30.);
    }
    assert(fast.nc == 8 && fast.np == 8 && slow.nc == 8);
    if (Costs::by_jobs()) {
        Costs bins;
        for (int i = 0; i < 12; ++i) {
            bins.sample(4, 2, 360., 15., 250.);
            bins.sample(2, 4, 160., 20., 410.);
            bins.sample(3, 3, 265., 20., 300.);
        }
        assert(bins.pick(6, 2) == 3);
        assert(bins.pick(6, 4) == 3);
        assert(Costs::predict(bins.gpu_jobs, 0, 20.) == 20.);
        bins.gpu_jobs[3] = {};
        assert(Costs::predict(bins.gpu_jobs, 3, 1.) == 347.5);
        bins.sample(11, 0, 400., 10., 100.);
        bins.sample(-1, 1, 400., 10., 100.);
        assert(bins.gpu_jobs[0].n == 0 && bins.gpu_jobs[1].n == 0);
    }
    for (int n = 0; n <= 10; ++n)
        for (int m = 0; m <= n; ++m)
            for (const auto& model : {fast, slow}) {
                const int p = model.pick(n, m);
                assert(0 <= p && p <= n && std::abs(p - m) <= 1);
                if (m == n || n < 2) assert(p == m);
            }

    Exchange market;
    bool used[48]{};
    int count = 0;
    for (int l = 0; l < 48; ++l)
        market.offers[l] = {l + 10, l + 20, float(48 - l), float(l)};
    auto fits = [](int l, int v) { return l % 2 == v % 2; };
    market.match(2.5f, fits, [&](float gain, int l, int e, int v, int out) {
        assert(gain > 2.5f && l != v && fits(l, v) && !used[l] && !used[v]);
        assert(e == l + 10 && out == v + 20);
        used[l] = used[v] = true;
        ++count;
    });
    assert(count == 4);
    auto fail = [](float, int, int, int, int) { assert(false); };
    market.match(48.f, fits, fail);
    market.match(0.f, [](int, int) { return false; }, fail);
    Exchange{}.match(0.f, fits, fail);
}
