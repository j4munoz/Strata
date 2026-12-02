// engine/tests/core/ink_serve_test.cpp - unit tests for the ink_serve.h picture-reuse logic
// (image_aware_match, renumber_prompt_img_idx, ImageEmbedCache); host only, no GPU.
#include "ink_serve.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace ink2;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static ImageHash h_of(uint64_t a, uint64_t b) { return ImageHash{a, b}; }

int main() {
    // (a) skip-rows renumbering: rows below skip_rows map to -1, rows above decrement by skip_rows
    {
        std::vector<int32_t> v = {0, 1, 2, 3};
        renumber_prompt_img_idx(v, 2);
        CHECK(v[0] == -1 && v[1] == -1 && v[2] == 0 && v[3] == 1);
        std::vector<int32_t> w = {-1, 2, 3};
        renumber_prompt_img_idx(w, 2);
        CHECK(w[0] == -1 && w[1] == 0 && w[2] == 1);
        std::vector<int32_t> u = {1, 2, 3};
        renumber_prompt_img_idx(u, 0);
        CHECK(u[0] == 1 && u[1] == 2 && u[2] == 3);
    }

    // (b) all-or-nothing partial-prefix cut: a picture mismatching at its start cuts the match to the picture start
    {
        const std::vector<int32_t> cached = {10, 20, 30, 40, 50};
        const std::vector<ImageSpan> c_spans = {ImageSpan{2, 2, h_of(1, 1)}};
        const std::vector<ImageSpan> spans = {ImageSpan{2, 2, h_of(1, 1)}};
        const std::vector<int32_t> ids = {10, 20, 30, 40, 50};
        CHECK(image_aware_match(cached, c_spans, ids, spans) == 5);  // same picture at same place: full reuse

        const std::vector<ImageSpan> spans2 = {ImageSpan{2, 2, h_of(9, 9)}};
        CHECK(image_aware_match(cached, c_spans, ids, spans2) == 2);  // different picture at the same place: cut at picture start
        CHECK(image_aware_match(cached, c_spans, ids, {}) == 5);      // no pictures at all: plain prefix match
    }

    // (c) ImageEmbedCache eviction / cap / reader tag
    {
        // tiny cap: 1 MiB
        setenv("STRATA_INKLING_IMAGE_CACHE_MB", "1", 1);
        ImageEmbedCache cache;
        const std::vector<float> e = std::vector<float>(120000, 1.0f);  // 480 KiB
        ImageHash h1 = h_of(1, 1), h2 = h_of(2, 2), h3 = h_of(3, 3);
        cache.put(h1, e, "gpu");
        cache.put(h2, e, "cpu");
        CHECK(cache.get(h1, "gpu") != nullptr);
        CHECK(cache.get(h1, "cpu") == nullptr);   // different reader: rejected
        CHECK(cache.get(h2, "gpu") == nullptr);   // h2 was put by cpu: rejected for gpu run
        // LRU refresh: bumping h1's tick so h2 is the eviction victim when the third entry is put
        cache.get(h1, "gpu");
        cache.put(h3, e, "gpu");
        CHECK(cache.get(h2, "cpu") == nullptr);   // h2 evicted
        CHECK(cache.get(h1, "gpu") != nullptr);   // h1 survived (LRU refresh worked)
        CHECK(cache.get(h3, "gpu") != nullptr);
        // oversized entry skipped
        const std::vector<float> big = std::vector<float>(300000, 1.0f);  // 1.2 MiB > 1 MiB cap
        cache.put(h_of(4, 4), big, "gpu");
        CHECK(cache.get(h_of(4, 4), "gpu") == nullptr);
        // cap 0: everything is skipped
        setenv("STRATA_INKLING_IMAGE_CACHE_MB", "0", 1);
        ImageEmbedCache off;
        off.put(h_of(5, 5), e, "gpu");
        CHECK(off.get(h_of(5, 5), "gpu") == nullptr);
        setenv("STRATA_INKLING_IMAGE_CACHE_MB", "512", 1);
    }

    if (failed) { std::fprintf(stderr, "%d checks failed\n", failed); return 1; }
    std::printf("ink_serve_test OK\n");
    return 0;
}
