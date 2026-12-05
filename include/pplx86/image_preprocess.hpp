#pragma once

#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pplx86::img {

struct RGBImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // [height, width, 3]
};

struct PreprocessedImage {
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    std::vector<float> patches;  // [grid_h * grid_w, 1536]
};

inline std::vector<uint8_t> base64_decode(const std::string& in) {
    static const int8_t tbl[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = tbl[c];
        if (d == -2) break;
        if (d < 0) throw std::invalid_argument("Invalid base64 character in image data");
        val = (val << 6) | (uint32_t)d;
        bits += 6;
        if (bits >= 0) {
            out.push_back((uint8_t)((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

inline RGBImage decode_png(const uint8_t* data, size_t len) {
    struct MemReader { const uint8_t* ptr; size_t left; } mr{data, len};
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) throw std::runtime_error("libpng init failed");
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        throw std::runtime_error("libpng info failed");
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw std::invalid_argument("Failed to decode PNG image");
    }
    png_set_read_fn(png, &mr, [](png_structp p, png_bytep out, png_size_t n) {
        auto* r = static_cast<MemReader*>(png_get_io_ptr(p));
        if (n > r->left) png_error(p, "PNG truncated");
        std::memcpy(out, r->ptr, n);
        r->ptr += n;
        r->left -= n;
    });
    png_read_info(png, info);
    int w = (int)png_get_image_width(png, info);
    int h = (int)png_get_image_height(png, info);
    png_byte ct = png_get_color_type(png, info);
    png_byte bd = png_get_bit_depth(png, info);
    if (bd == 16) png_set_strip_16(png);
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (ct & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
    png_read_update_info(png, info);

    RGBImage out;
    out.width = w;
    out.height = h;
    out.rgb.resize((size_t)w * h * 3);
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = out.rgb.data() + (size_t)y * w * 3;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    return out;
}

inline RGBImage decode_jpeg(const uint8_t* data, size_t len) {
    jpeg_decompress_struct cinfo{};
    struct ErrMgr { jpeg_error_mgr pub; jmp_buf jb; } jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = [](j_common_ptr c) {
        auto* e = reinterpret_cast<ErrMgr*>(c->err);
        longjmp(e->jb, 1);
    };
    if (setjmp(jerr.jb)) {
        jpeg_destroy_decompress(&cinfo);
        throw std::invalid_argument("Failed to decode JPEG image");
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), (unsigned long)len);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    RGBImage out;
    out.width = (int)cinfo.output_width;
    out.height = (int)cinfo.output_height;
    out.rgb.resize((size_t)out.width * out.height * 3);
    while (cinfo.output_scanline < cinfo.output_height) {
        unsigned char* row = out.rgb.data() + (size_t)cinfo.output_scanline * out.width * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return out;
}

inline RGBImage decode_webp(const uint8_t* data, size_t len) {
    int w = 0, h = 0;
    uint8_t* dec = WebPDecodeRGB(data, len, &w, &h);
    if (!dec) throw std::invalid_argument("Failed to decode WebP image");
    RGBImage out;
    out.width = w;
    out.height = h;
    out.rgb.assign(dec, dec + (size_t)w * h * 3);
    WebPFree(dec);
    return out;
}

inline RGBImage decode_image_bytes(const uint8_t* data, size_t len) {
    if (len < 12) throw std::invalid_argument("Image payload too short");
    if (data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return decode_png(data, len);
    }
    if (data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        return decode_jpeg(data, len);
    }
    if (std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) {
        return decode_webp(data, len);
    }
    throw std::invalid_argument("Unsupported image format (expected PNG, JPEG, or WebP)");
}

inline RGBImage load_image_from_spec(const std::string& spec) {
    if (spec.rfind("data:image/", 0) == 0) {
        auto comma = spec.find(',');
        if (comma == std::string::npos) throw std::invalid_argument("Malformed data:image URI");
        auto raw = base64_decode(spec.substr(comma + 1));
        return decode_image_bytes(raw.data(), raw.size());
    }
    std::ifstream f(spec, std::ios::binary);
    if (f) {
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return decode_image_bytes(raw.data(), raw.size());
    }
    auto raw = base64_decode(spec);
    return decode_image_bytes(raw.data(), raw.size());
}

// Catmull-Rom cubic filter (a = -0.5) matching Pillow's BICUBIC resampling
inline double bicubic_filter(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

inline RGBImage resize_bicubic(const RGBImage& src, int dst_w, int dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src;
    auto build_coeffs = [](int in_sz, int out_sz,
                           std::vector<int>& bounds_start,
                           std::vector<int>& bounds_len,
                           std::vector<double>& kk) {
        double scale = (double)in_sz / (double)out_sz;
        double filterscale = std::max(1.0, scale);
        double support = 2.0 * filterscale;
        int ksize = (int)std::ceil(support) * 2 + 1;
        bounds_start.resize(out_sz);
        bounds_len.resize(out_sz);
        kk.assign((size_t)out_sz * ksize, 0.0);
        for (int xx = 0; xx < out_sz; ++xx) {
            double center = (xx + 0.5) * scale;
            int xmin = std::max(0, (int)(center - support + 0.5));
            int xmax = std::min(in_sz, (int)(center + support + 0.5));
            int count = xmax - xmin;
            bounds_start[xx] = xmin;
            bounds_len[xx] = count;
            double ww = 0.0;
            double* krow = &kk[(size_t)xx * ksize];
            for (int i = 0; i < count; ++i) {
                double w = bicubic_filter((i + xmin - center + 0.5) / filterscale);
                krow[i] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int i = 0; i < count; ++i) krow[i] /= ww;
            }
        }
        return ksize;
    };

    std::vector<int> xs, xl;
    std::vector<double> xk;
    int xksize = build_coeffs(src.width, dst_w, xs, xl, xk);
    std::vector<float> tmp((size_t)src.height * dst_w * 3);
    for (int y = 0; y < src.height; ++y) {
        const uint8_t* srow = src.rgb.data() + (size_t)y * src.width * 3;
        float* trow = tmp.data() + (size_t)y * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            int x0 = xs[x], cnt = xl[x];
            const double* k = &xk[(size_t)x * xksize];
            double r = 0, g = 0, b = 0;
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* p = srow + (size_t)(x0 + i) * 3;
                r += p[0] * k[i];
                g += p[1] * k[i];
                b += p[2] * k[i];
            }
            trow[x * 3 + 0] = (float)r;
            trow[x * 3 + 1] = (float)g;
            trow[x * 3 + 2] = (float)b;
        }
    }

    std::vector<int> ys, yl;
    std::vector<double> yk;
    int yksize = build_coeffs(src.height, dst_h, ys, yl, yk);
    RGBImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize((size_t)dst_h * dst_w * 3);
    for (int y = 0; y < dst_h; ++y) {
        int y0 = ys[y], cnt = yl[y];
        const double* k = &yk[(size_t)y * yksize];
        uint8_t* drow = dst.rgb.data() + (size_t)y * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            double r = 0, g = 0, b = 0;
            for (int i = 0; i < cnt; ++i) {
                const float* p = tmp.data() + ((size_t)(y0 + i) * dst_w + x) * 3;
                r += p[0] * k[i];
                g += p[1] * k[i];
                b += p[2] * k[i];
            }
            auto clip = [](double v) -> uint8_t {
                int iv = (int)std::lround(v);
                return (uint8_t)std::clamp(iv, 0, 255);
            };
            drow[x * 3 + 0] = clip(r);
            drow[x * 3 + 1] = clip(g);
            drow[x * 3 + 2] = clip(b);
        }
    }
    return dst;
}

inline std::pair<int, int> smart_resize(int height, int width, int factor = 32,
                                        int min_pixels = 65536, int max_pixels = 1638400) {
    if (height <= 0 || width <= 0) throw std::invalid_argument("Invalid image dimensions");
    if ((double)std::max(height, width) / (double)std::min(height, width) > 200.0) {
        throw std::invalid_argument("Image aspect ratio exceeds 200");
    }
    int h_bar = (int)std::llround((double)height / factor) * factor;
    int w_bar = (int)std::llround((double)width / factor) * factor;
    if (h_bar == 0) h_bar = factor;
    if (w_bar == 0) w_bar = factor;
    if ((int64_t)h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((double)height * (double)width / (double)max_pixels);
        h_bar = std::max(factor, (int)std::floor(height / beta / factor) * factor);
        w_bar = std::max(factor, (int)std::floor(width / beta / factor) * factor);
    } else if ((int64_t)h_bar * w_bar < min_pixels) {
        double beta = std::sqrt((double)min_pixels / ((double)height * (double)width));
        h_bar = (int)std::ceil(height * beta / factor) * factor;
        w_bar = (int)std::ceil(width * beta / factor) * factor;
    }
    return {h_bar, w_bar};
}

// Qwen3.5 vision preprocessing: smart_resize -> bicubic -> normalize [-1, 1] -> [bh, bw, mh, mw, 3, 2, 16, 16]
inline PreprocessedImage preprocess_qwen35_image(const RGBImage& raw,
                                                 int min_pixels = 65536,
                                                 int max_pixels = 1638400) {
    constexpr int patch_size = 16;
    constexpr int merge_size = 2;
    constexpr int temporal_patch_size = 2;
    constexpr int factor = patch_size * merge_size;

    auto [rh, rw] = smart_resize(raw.height, raw.width, factor, min_pixels, max_pixels);
    RGBImage img = resize_bicubic(raw, rw, rh);

    int grid_h = rh / patch_size;
    int grid_w = rw / patch_size;
    int blocks_h = grid_h / merge_size;
    int blocks_w = grid_w / merge_size;

    PreprocessedImage out;
    out.grid_t = 1;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.patches.resize((size_t)grid_h * grid_w * 3 * temporal_patch_size * patch_size * patch_size);

    size_t patch_idx = 0;
    for (int bh = 0; bh < blocks_h; ++bh) {
        for (int bw = 0; bw < blocks_w; ++bw) {
            for (int mh = 0; mh < merge_size; ++mh) {
                for (int mw = 0; mw < merge_size; ++mw) {
                    int y0 = (bh * merge_size + mh) * patch_size;
                    int x0 = (bw * merge_size + mw) * patch_size;
                    float* dst = out.patches.data() + patch_idx * 1536;
                    size_t off = 0;
                    for (int c = 0; c < 3; ++c) {
                        for (int td = 0; td < temporal_patch_size; ++td) {
                            for (int py = 0; py < patch_size; ++py) {
                                const uint8_t* row = img.rgb.data() + (size_t)(y0 + py) * rw * 3;
                                for (int px = 0; px < patch_size; ++px) {
                                    dst[off++] = ((float)row[(x0 + px) * 3 + c] * (1.0f / 255.0f) - 0.5f) * 2.0f;
                                }
                            }
                        }
                    }
                    patch_idx++;
                }
            }
        }
    }
    return out;
}

}  // namespace pplx86::img
