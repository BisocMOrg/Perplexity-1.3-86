#pragma once

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace pplx86 {

enum class DType {
    BF16,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    I32,
    I64,
    BOOL,
    UNKNOWN
};

inline DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F64") return DType::F64;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "I16") return DType::I16;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    if (s == "BOOL") return DType::BOOL;
    return DType::UNKNOWN;
}

struct TensorView {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

struct MappedFile {
    int fd = -1;
    uint8_t* addr = nullptr;
    size_t size = 0;

    MappedFile() = default;
    explicit MappedFile(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("safetensors: failed to open " + path);
        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0) {
            ::close(fd);
            throw std::runtime_error("safetensors: fstat failed for " + path);
        }
        size = static_cast<size_t>(st_buf.st_size);
        if (size < 8) {
            ::close(fd);
            throw std::runtime_error("safetensors: file too small " + path);
        }
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("safetensors: mmap failed for " + path);
        }
        ::madvise(p, size, MADV_SEQUENTIAL);
        addr = static_cast<uint8_t*>(p);
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& o) noexcept : fd(o.fd), addr(o.addr), size(o.size) {
        o.fd = -1;
        o.addr = nullptr;
        o.size = 0;
    }

    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            close_map();
            fd = o.fd;
            addr = o.addr;
            size = o.size;
            o.fd = -1;
            o.addr = nullptr;
            o.size = 0;
        }
        return *this;
    }

    ~MappedFile() { close_map(); }

    void close_map() {
        if (addr && addr != MAP_FAILED) ::munmap(addr, size);
        if (fd >= 0) ::close(fd);
        addr = nullptr;
        fd = -1;
        size = 0;
    }
};

class SafeTensors {
public:
    void load_file(const std::string& path) {
        files_.emplace_back(path);
        const auto& mf = files_.back();
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mf.addr, sizeof(uint64_t));
        if (hdr_len + 8 > mf.size) {
            throw std::runtime_error("safetensors: invalid header length in " + path);
        }
        const uint8_t* data_base = mf.addr + 8 + hdr_len;
        size_t data_max = mf.size - 8 - hdr_len;
        auto j = nlohmann::json::parse(mf.addr + 8, mf.addr + 8 + hdr_len);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            TensorView tv;
            tv.name = it.key();
            tv.dtype = parse_dtype(v.at("dtype").get<std::string>());
            tv.shape = v.at("shape").get<std::vector<int64_t>>();
            auto offs = v.at("data_offsets").get<std::vector<size_t>>();
            if (offs.size() != 2 || offs[1] < offs[0] || offs[1] > data_max) {
                throw std::runtime_error("safetensors: invalid offsets for " + tv.name);
            }
            tv.data = data_base + offs[0];
            tv.nbytes = offs[1] - offs[0];
            tensors_[tv.name] = tv;
        }
    }

    void load_dir(const std::string& dir) {
        namespace fs = std::filesystem;
        fs::path root(dir);
        fs::path idx_path = root / "model.safetensors.index.json";
        if (fs::exists(idx_path)) {
            std::ifstream f(idx_path);
            auto j = nlohmann::json::parse(f);
            std::unordered_map<std::string, bool> seen;
            for (auto& [k, v] : j.at("weight_map").items()) {
                std::string shard = v.get<std::string>();
                if (!seen[shard]) {
                    seen[shard] = true;
                    load_file((root / shard).string());
                }
            }
        } else {
            load_file((root / "model.safetensors").string());
        }
    }

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
        return it->second;
    }

private:
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace pplx86
