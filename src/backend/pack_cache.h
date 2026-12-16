#pragma once

#ifdef MINI_PACK_CACHE
#include <openssl/evp.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <cstdlib>
#include <cstring>
#include <string>

// One replaceable entry per packing mode in a user-selected private directory.
// Restrict reuse to the validated pair of GGUF shards.
static std::string cache_key(const char *path, const std::vector<Matrix> &matrices) {
    std::string first(path);
    const std::string suffix = "-00001-of-00002.gguf";
    if (first.size() < suffix.size() ||
        first.compare(first.size() - suffix.size(), suffix.size(), suffix)) return {};
    std::string key = "q4_0-v1";
#ifdef MINI_PACK_AVX512
    if (MINI_PACK_AVX512) key += "-avx512";
#endif
    for (int i = 1; i <= 2; ++i) {
        first[first.size() - suffix.size() + 5] = char('0' + i);
        struct stat st;
        if (stat(first.c_str(), &st) || !S_ISREG(st.st_mode)) return {};
        key += ":" + std::to_string(st.st_dev) + ":" + std::to_string(st.st_ino)
            + ":" + std::to_string(st.st_size) + ":" + std::to_string(st.st_ctim.tv_sec)
            + ":" + std::to_string(st.st_ctim.tv_nsec);
    }
    for (const auto &m : matrices) {
        key += ":" + std::string(m.tensor->name) + ":" + std::to_string(m.tensor->type)
            + ":" + std::to_string(m.offset) + ":" + std::to_string(m.stride)
            + ":" + std::to_string(m.tensor->ne[1]);
    }
    return key;
}

static bool transfer_cache(int fd, bool writing, const std::string &key, char *base, size_t size,
                           llama_progress_callback progress, void *data) {
    unsigned char digest[32];
    auto *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) && EVP_DigestUpdate(ctx, key.data(), key.size());
    while (ok && size) {
        const size_t n = std::min(size, size_t(4 << 20));
        ok = progress(0, data) && (!writing || write(fd, base, n) == ssize_t(n))
             && EVP_DigestUpdate(ctx, base, n);
        size -= n;
        base += n;
    }
    ok = ok && EVP_DigestFinal_ex(ctx, digest, nullptr);
    EVP_MD_CTX_free(ctx);
    if (!ok) return false;
    if (writing) return write(fd, digest, sizeof digest) == sizeof digest;
    return !memcmp(base, digest, sizeof digest);
}

static bool pack_cache(bool writing, const char *path, const std::vector<Matrix> &matrices,
                       char *&base, size_t size, llama_progress_callback progress, void *data) try {
    const char *dir = getenv("MINI_Q4_CACHE");
    if (!dir || !*dir) return false;
    struct stat st;
    if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) return false;
    const auto key = cache_key(path, matrices);
    if (key.empty()) return false;
    const auto file = std::string(dir) + "/mini-q4-" + std::to_string(matrices.size()) + ".bin";
    auto tmp = file + ".XXXXXX";
    int fd = writing ? mkstemp(tmp.data()) : open(file.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    const size_t length = size + 32;
    void *mapping = MAP_FAILED;
    if (!writing && !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == off_t(length)) {
        mapping = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    bool ok = (writing || mapping != MAP_FAILED) &&
        transfer_cache(fd, writing, key, writing ? base : static_cast<char *>(mapping), size, progress, data);
    if (close(fd)) ok = false;
    if (mapping != MAP_FAILED) {
        if (ok) base = static_cast<char *>(mapping);
        else munmap(mapping, length);
    }
    if (writing && (!ok || rename(tmp.c_str(), file.c_str()))) {
        unlink(tmp.c_str());
        return false;
    }
    return ok;
} catch (...) {
    return false;
}
#else
static bool pack_cache(bool, const char *, const std::vector<Matrix> &, char *&, size_t,
                       llama_progress_callback, void *) { return false; }
#endif
