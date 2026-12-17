// llama_mmap::unmap_fragment must report only the bytes it actually released
#include "../src/llama-mmap.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
static size_t page_size() { return 4096; }
#else
#include <sys/mman.h>
#include <unistd.h>
static size_t page_size() { return (size_t) sysconf(_SC_PAGESIZE); }
#endif

static int n_fail = 0;

static void expect(const char * what, size_t got, size_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %zu, want %zu\n", what, got, want);
        n_fail++;
    }
}

int main() {
    if (!llama_mmap::SUPPORTED) {
        fprintf(stderr, "mmap not supported, skipping\n");
        return 0;
    }

    const size_t pg = page_size();
    const auto path = (std::filesystem::temp_directory_path() / "test-mmap-unmap.bin").string();
    {
        std::vector<char> buf(64 * pg, 1);
        FILE * f = fopen(path.c_str(), "wb");
        fwrite(buf.data(), 1, buf.size(), f);
        fclose(f);
    }

    {
        llama_file file(path.c_str(), "rb");
        llama_mmap map(&file);

#ifdef _WIN32
        // unmapping is a no-op on Windows, so nothing is ever released
        expect("windows no-op", map.unmap_fragment(10*pg, 20*pg), 0);
#else
        // partial pages at either end stay mapped
        expect("inward rounding", map.unmap_fragment(10*pg + 5, 20*pg + 7), 9*pg);
        // pages already unmapped are not counted again
        expect("repeat",          map.unmap_fragment(10*pg + 5, 20*pg + 7), 0);
        expect("half overlap",    map.unmap_fragment(15*pg, 30*pg), 10*pg);
        expect("within one page", map.unmap_fragment(40*pg + 1, 41*pg - 1), 0);

        // a hole may be reused by another mapping; unmapping the same range again must leave it alone
        char * hole = (char *) map.addr() + 50*pg;
        expect("hole", map.unmap_fragment(50*pg, 52*pg), 2*pg);
        void * other = mmap(hole, 2*pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (other == MAP_FAILED) {
            fprintf(stderr, "FAIL could not map into the hole\n");
            n_fail++;
        } else {
            hole[0] = 42;
            expect("hole reused", map.unmap_fragment(50*pg, 52*pg), 0);
            expect("other mapping intact", (size_t) hole[0], 42); // segfaults if it was unmapped
            munmap(other, 2*pg);
        }
#endif
    }

    std::filesystem::remove(path);
    if (n_fail == 0) {
        printf("OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
