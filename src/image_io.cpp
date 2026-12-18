#include "fk/image_io.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wincodec.h>
#endif

namespace fk {

namespace {

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

template <typename T>
struct ComPtr {
    T* ptr = nullptr;
    ~ComPtr() { if (ptr) ptr->Release(); }
    T** put() { return &ptr; }
    T* operator->() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct CoInitGuard {
    bool did_init = false;
    CoInitGuard() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (hr == S_OK || hr == S_FALSE) did_init = true;
    }
    ~CoInitGuard() {
        if (did_init) CoUninitialize();
    }
};
#endif

} // namespace

bool load_image_rgba(
    const std::string& path,
    int& width_out,
    int& height_out,
    std::vector<uint8_t>& rgba_out,
    std::string* err_out) {
#ifdef _WIN32
    CoInitGuard co_guard;
    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(factory.put()));
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CoCreateInstance failed";
        return false;
    }

    const std::wstring wpath = utf8_to_wide(path);
    ComPtr<IWICBitmapDecoder> decoder;
    hr = factory->CreateDecoderFromFilename(
        wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put());
    if (FAILED(hr)) {
        if (err_out) *err_out = "Failed to open/decode image: " + path;
        return false;
    }

    ComPtr<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0, frame.put());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC GetFrame failed for: " + path;
        return false;
    }

    UINT w = 0, h = 0;
    frame->GetSize(&w, &h);
    if (w == 0 || h == 0) {
        if (err_out) *err_out = "Image has zero dimensions: " + path;
        return false;
    }

    ComPtr<IWICFormatConverter> converter;
    hr = factory->CreateFormatConverter(converter.put());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CreateFormatConverter failed";
        return false;
    }
    hr = converter->Initialize(
        frame.ptr, GUID_WICPixelFormat32bppRGBA,
        WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC RGBA conversion failed for: " + path;
        return false;
    }

    const UINT stride = w * 4U;
    rgba_out.resize(static_cast<size_t>(stride) * h);
    hr = converter->CopyPixels(nullptr, stride, static_cast<UINT>(rgba_out.size()), rgba_out.data());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CopyPixels failed for: " + path;
        return false;
    }

    width_out = static_cast<int>(w);
    height_out = static_cast<int>(h);
    return true;
#else
    (void)path; (void)width_out; (void)height_out; (void)rgba_out;
    if (err_out) *err_out = "load_image_rgba is only implemented on Windows (WIC)";
    return false;
#endif
}

bool resize_image_rgba(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& dst_rgba,
    std::string* err_out) {
    if (!src_rgba || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        if (err_out) *err_out = "Invalid arguments to resize_image_rgba";
        return false;
    }
    if (src_w == dst_w && src_h == dst_h) {
        dst_rgba.assign(src_rgba, src_rgba + static_cast<size_t>(src_w) * src_h * 4ULL);
        return true;
    }
#ifdef _WIN32
    CoInitGuard co_guard;
    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(factory.put()));
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CoCreateInstance failed";
        return false;
    }
    ComPtr<IWICBitmap> bmp;
    hr = factory->CreateBitmapFromMemory(
        static_cast<UINT>(src_w), static_cast<UINT>(src_h),
        GUID_WICPixelFormat32bppRGBA,
        static_cast<UINT>(src_w * 4),
        static_cast<UINT>(static_cast<size_t>(src_w) * src_h * 4ULL),
        const_cast<BYTE*>(src_rgba),
        bmp.put());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CreateBitmapFromMemory failed";
        return false;
    }
    ComPtr<IWICBitmapScaler> scaler;
    hr = factory->CreateBitmapScaler(scaler.put());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC CreateBitmapScaler failed";
        return false;
    }
    hr = scaler->Initialize(bmp.ptr, static_cast<UINT>(dst_w), static_cast<UINT>(dst_h), WICBitmapInterpolationModeHighQualityCubic);
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC scaler Initialize failed";
        return false;
    }
    const UINT dst_stride = static_cast<UINT>(dst_w * 4);
    dst_rgba.resize(static_cast<size_t>(dst_stride) * dst_h);
    hr = scaler->CopyPixels(nullptr, dst_stride, static_cast<UINT>(dst_rgba.size()), dst_rgba.data());
    if (FAILED(hr)) {
        if (err_out) *err_out = "WIC scaler CopyPixels failed";
        return false;
    }
    return true;
#else
    (void)err_out;
    return false;
#endif
}

void flatten_rgba_over_white_rgb(
    const uint8_t* rgba,
    int width,
    int height,
    std::vector<uint8_t>& rgb_out) {
    const size_t n = static_cast<size_t>(width) * height;
    rgb_out.resize(n * 3ULL);
    for (size_t i = 0; i < n; ++i) {
        const float a = static_cast<float>(rgba[i * 4 + 3]) / 255.0f;
        const float inv_a = 1.0f - a;
        for (int c = 0; c < 3; ++c) {
            const float v = static_cast<float>(rgba[i * 4 + c]) * a + 255.0f * inv_a;
            rgb_out[i * 3 + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
        }
    }
}

std::pair<int, int> calculate_qwen21_dimensions(int target_area, double ratio) {
    const double w = std::sqrt(static_cast<double>(target_area) * ratio);
    const double h = w / ratio;
    const int width = std::max(32, static_cast<int>(std::llround(w / 32.0)) * 32);
    const int height = std::max(32, static_cast<int>(std::llround(h / 32.0)) * 32);
    return {width, height};
}

} // namespace fk
