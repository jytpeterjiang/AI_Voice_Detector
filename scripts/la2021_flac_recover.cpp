// Recover mono 16-bit LA FLAC streams. Read FLAC on stdin, write signed
// little-endian PCM on stdout. The caller MUST check the STREAMINFO PCM MD5.
// Build: c++ -O2 -std=c++17 la2021_flac_recover.cpp -o la2021_flac_recover
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using Bytes = std::vector<uint8_t>;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

class Bits {
    const Bytes& data;
public:
    size_t pos = 0;
    explicit Bits(const Bytes& data) : data(data) {}
    uint32_t read(unsigned count) {
        require(count <= 32 && count <= data.size() * 8 - pos, "invalid bit field");
        uint32_t value = 0;
        while (count) {
            unsigned remaining = 8 - pos % 8;
            unsigned take = std::min(count, remaining);
            value = (value << take) | ((data[pos / 8] >> (remaining - take)) & ((1u << take) - 1));
            pos += take;
            count -= take;
        }
        return value;
    }
    void skip_bytes(size_t count) {
        require(pos % 8 == 0 && count <= data.size() - pos / 8, "truncated FLAC");
        pos += count * 8;
    }
    unsigned unary() {
        unsigned zeros = 0;
        while (!read(1)) {
            require(zeros < UINT32_MAX, "unary overflow");
            ++zeros;
        }
        return zeros;
    }
};

// Sign-extend the low width bits, including out-of-range reconstructed values.
static int32_t signed_bits(int64_t value, unsigned width) {
    if (!width) return 0;
    const int64_t modulus = int64_t{1} << width;
    const int64_t low = value & (modulus - 1);
    return static_cast<int32_t>(low >= modulus / 2 ? low - modulus : low);
}

static unsigned frame_header(Bits& bits) {
    require((bits.read(16) & 0xfffe) == 0xfff8, "invalid frame sync");
    const unsigned block = bits.read(4), rate = bits.read(4);
    require(bits.read(4) == 0, "expected mono subframe");
    const unsigned depth = bits.read(3);
    require((depth == 0 || depth == 4) && bits.read(1) == 0, "expected 16-bit frame");
    unsigned number = bits.read(8);
    if (number & 0x80) {
        unsigned prefix = 0;
        for (unsigned mask = 128; mask && (number & mask); mask >>= 1) ++prefix;
        require(prefix >= 2 && prefix <= 7, "invalid coded frame number");
        for (unsigned i = 1; i < prefix; ++i)
            require((bits.read(8) & 0xc0) == 0x80, "invalid continuation");
    }
    require(block && rate < 15, "reserved frame header");
    unsigned samples;
    if (block == 1) samples = 192;
    else if (block <= 5) samples = 576u << (block - 2);
    else if (block <= 7) samples = 1 + bits.read(block == 6 ? 8 : 16);
    else samples = 256u << (block - 8);
    if (rate == 12) bits.skip_bytes(1);
    if (rate == 13 || rate == 14) bits.skip_bytes(2);
    bits.skip_bytes(1); // Header CRC; verified PCM is the acceptance criterion.
    return samples;
}

static void predicted(Bits& bits, std::vector<int32_t>& x, unsigned type, unsigned width,
                      unsigned group) {
    const bool lpc = type >= 32;
    require(lpc || (type >= 8 && type <= 12), "unsupported subframe");
    const unsigned order = lpc ? type - 31 : type - 8;
    require(order <= x.size(), "invalid predictor order");
    for (unsigned i = 0; i < order; ++i) x[i] = signed_bits(bits.read(width), width);
    static const int fixed[5][4] = {{}, {1}, {2,-1}, {3,-3,1}, {4,-6,4,-1}};
    std::vector<int32_t> coefficients(order);
    int shift = 0;
    if (lpc) {
        unsigned precision = bits.read(4) + 1;
        require(precision < 16, "reserved LPC precision");
        shift = signed_bits(bits.read(5), 5);
        require(shift >= 0, "invalid LPC shift");
        for (auto& coefficient : coefficients)
            coefficient = signed_bits(bits.read(precision), precision);
    } else {
        std::copy_n(fixed[order], order, coefficients.begin());
    }
    const unsigned method = bits.read(2);
    require(method <= 1, "reserved residual method");
    const unsigned param_bits = 4 + method;
    const unsigned partitions = 1u << bits.read(4);
    require(x.size() % partitions == 0 && x.size() / partitions >= order, "invalid partitions");
    // Some streams use full-width predictor history on a final incomplete group
    // of residuals. Keep the untruncated sum so that the tail can use it.
    const size_t wide_start = x.size() - (x.size() - order) % group;
    size_t i = order;
    for (unsigned p = 0; p < partitions; ++p) {
        const unsigned rice = bits.read(param_bits);
        const bool escape = rice == (1u << param_bits) - 1;
        const unsigned raw_width = escape ? bits.read(5) : 0;
        const size_t end = (p + 1) * (x.size() / partitions);
        for (; i < end; ++i) {
            int64_t residual;
            if (escape) residual = signed_bits(bits.read(raw_width), raw_width);
            else {
                uint64_t folded = uint64_t{bits.unary()} << rice;
                folded |= bits.read(rice);
                require(folded <= UINT32_MAX, "residual overflow");
                residual = static_cast<int64_t>(folded >> 1);
                if (folded & 1) residual = -1 - residual;
            }
            int64_t prediction = 0;
            for (unsigned j = 0; j < order; ++j) {
                const int32_t prior = x[i - 1 - j];
                prediction += int64_t{coefficients[j]} * (i < wide_start ? signed_bits(prior, width) : prior);
            }
            const int64_t divisor = int64_t{1} << shift;
            const int64_t scaled = prediction >= 0 ? prediction / divisor : -((-prediction + divisor - 1) / divisor);
            x[i] = signed_bits(scaled + residual, 32);
        }
    }
}

static Bytes decode(const Bytes& input, unsigned group) {
    Bits bits(input);
    require(bits.read(32) == 0x664c6143, "missing fLaC signature");
    bool last;
    do {
        last = bits.read(1);
        bits.read(7);
        bits.skip_bytes(bits.read(24));
    } while (!last);
    Bytes pcm;
    while (bits.pos < input.size() * 8) {
        std::vector<int32_t> x(frame_header(bits));
        require(bits.read(1) == 0, "invalid subframe header");
        const unsigned type = bits.read(6);
        const unsigned wasted = bits.read(1) ? bits.unary() + 1 : 0;
        require(wasted < 16, "invalid wasted bits");
        const unsigned width = 16 - wasted;
        if (type == 0) std::fill(x.begin(), x.end(), signed_bits(bits.read(width), width));
        else if (type == 1) for (auto& sample : x) sample = signed_bits(bits.read(width), width);
        else predicted(bits, x, type, width, group);
        require(bits.read((8 - bits.pos % 8) % 8) == 0, "invalid frame padding");
        bits.skip_bytes(2); // Frame CRC; caller validates the entire decoded signal.
        for (int32_t sample : x) {
            const uint16_t word = static_cast<uint16_t>(static_cast<uint32_t>(sample) << wasted);
            pcm.push_back(static_cast<uint8_t>(word));
            pcm.push_back(static_cast<uint8_t>(word >> 8));
        }
    }
    return pcm;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        std::ios::sync_with_stdio(false);
        Bytes input{std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
        const int group = argc == 2 ? std::stoi(argv[1]) : 1;
        require(argc <= 2 && group > 0 && group <= 65536, "invalid group size");
        Bytes pcm = decode(input, static_cast<unsigned>(group));
        std::cout.write(reinterpret_cast<const char*>(pcm.data()), pcm.size());
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
