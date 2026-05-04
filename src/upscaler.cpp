#include "upscaler.hpp"
#include <filesystem>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>

namespace fs = std::filesystem;
using namespace hailort;

Upscaler::Upscaler(std::shared_ptr<VDevice> vdevice,
                   const std::string& hef_path,
                   const std::string& label)
    : vdevice_(vdevice), label_(label)
{
    name_ = fs::path(hef_path).stem().string();

    auto im_exp = vdevice_->create_infer_model(hef_path);
    if (!im_exp)
        throw std::runtime_error("Failed to load HEF: " +
                                 std::to_string(im_exp.status()));
    infer_model_ = im_exp.release();

    infer_model_->input() ->set_format_type(HAILO_FORMAT_TYPE_UINT8);
    infer_model_->output()->set_format_type(HAILO_FORMAT_TYPE_UINT8);
    infer_model_->set_batch_size(1);

    auto cfg_exp = infer_model_->configure();
    if (!cfg_exp)
        throw std::runtime_error("Configure failed: " +
                                 std::to_string(cfg_exp.status()));
    configured_model_ = std::make_unique<ConfiguredInferModel>(cfg_exp.release());

    tile_out_ = static_cast<int>(infer_model_->output()->shape().height);
    scale_    = tile_out_ / tile_in_;
    ready_    = true;

    std::cout << "[Upscaler] Ready — " << label_
              << "  scale: x" << scale_
              << "  tile: " << tile_in_ << "→" << tile_out_ << "\n";
}

cv::Mat Upscaler::makeCosineWindow(int size)
{
    cv::Mat w1d(1, size, CV_32F);
    for (int i = 0; i < size; ++i) {
        float t = static_cast<float>(i) / (size - 1);
        w1d.at<float>(0, i) = std::pow(std::sin(t * CV_PI), 2.0f);
    }
    cv::Mat w2d;
    cv::gemm(w1d.t(), w1d, 1.0, cv::Mat(), 0.0, w2d);
    return w2d;
}

cv::Mat Upscaler::inferTile(const cv::Mat& tile_rgb)
{
    std::vector<uint8_t> in_buf(tile_in_ * tile_in_ * 3);
    std::memcpy(in_buf.data(), tile_rgb.data, in_buf.size());

    std::vector<uint8_t> out_buf(tile_out_ * tile_out_ * 3);

    std::lock_guard<std::mutex> lock(infer_mutex_);

    auto b_exp = configured_model_->create_bindings();
    if (!b_exp) throw std::runtime_error("create_bindings failed");
    auto bindings = b_exp.release();

    bindings.input() ->set_buffer(MemoryView(in_buf.data(),
                                             in_buf.size() * sizeof(uint8_t)));
    bindings.output()->set_buffer(MemoryView(out_buf.data(),
                                             out_buf.size() * sizeof(uint8_t)));

    auto status = configured_model_->run({bindings},
                                         std::chrono::milliseconds(20000));
    if (HAILO_SUCCESS != status)
        throw std::runtime_error("Inference failed: " + std::to_string(status));

    cv::Mat out_u8(tile_out_, tile_out_, CV_8UC3, out_buf.data());
    cv::Mat result;
    out_u8.clone().convertTo(result, CV_32FC3, 1.0f / 255.0f);
    return result;
}

ProcessResult Upscaler::process(const std::string& input_path,
                                const std::string& output_dir,
                                const std::string& filename_hint,
                                ProgressCb         on_progress)
{
    ProcessResult result{};
    auto t0 = std::chrono::steady_clock::now();

    try {
        cv::Mat src = cv::imread(input_path, cv::IMREAD_COLOR);
        if (src.empty())
            throw std::runtime_error("Cannot read image: " + input_path);

        const int SRC_H   = src.rows;
        const int SRC_W   = src.cols;
        const int OVERLAP = 32;
        const int STRIDE  = tile_in_ - 2 * OVERLAP;

        cv::Mat padded = src;
        int pad_h = 0, pad_w = 0;
        if (SRC_H < tile_in_ || SRC_W < tile_in_) {
            pad_h = std::max(0, tile_in_ - SRC_H);
            pad_w = std::max(0, tile_in_ - SRC_W);
            cv::copyMakeBorder(src, padded, 0, pad_h, 0, pad_w,
                               cv::BORDER_REFLECT_101);
        }

        auto tileStarts = [&](int imgSize) -> std::vector<int> {
            std::vector<int> starts;
            for (int s = 0; s < imgSize; s += STRIDE) {
                int st = std::min(s, imgSize - tile_in_);
                if (starts.empty() || st != starts.back())
                    starts.push_back(st);
                if (st + tile_in_ >= imgSize) break;
            }
            if (starts.empty()) starts.push_back(0);
            return starts;
        };

        auto row_starts = tileStarts(padded.rows);
        auto col_starts = tileStarts(padded.cols);

        const int TOTAL = static_cast<int>(row_starts.size() * col_starts.size());
        const int DST_H = SRC_H * scale_;
        const int DST_W = SRC_W * scale_;

        cv::Mat acc_rgb(DST_H, DST_W, CV_32FC3, cv::Scalar(0));
        cv::Mat acc_w  (DST_H, DST_W, CV_32F,   cv::Scalar(0));

        cv::Mat cos_win = makeCosineWindow(tile_in_);
        cv::Mat cos_win_out;
        cv::resize(cos_win, cos_win_out, cv::Size(tile_out_, tile_out_),
                   0, 0, cv::INTER_LINEAR);

        int tile_idx = 0;
        for (int ry : row_starts) {
            for (int cx : col_starts) {
                ++tile_idx;
                if (on_progress) on_progress(tile_idx - 1, TOTAL);

                cv::Mat tile_bgr = padded(cv::Rect(cx, ry, tile_in_, tile_in_)).clone();
                cv::Mat tile_rgb;
                cv::cvtColor(tile_bgr, tile_rgb, cv::COLOR_BGR2RGB);

                cv::Mat tile_out = inferTile(tile_rgb);

                const int dst_y    = ry * scale_;
                const int dst_x    = cx * scale_;
                const int acc_h    = std::min(tile_out_, DST_H - dst_y);
                const int acc_w_px = std::min(tile_out_, DST_W - dst_x);

                cv::Rect d(dst_x, dst_y, acc_w_px, acc_h);
                cv::Rect s(0,     0,     acc_w_px, acc_h);

                std::vector<cv::Mat> chans(3);
                cv::split(tile_out(s), chans);
                cv::Mat wwin = cos_win_out(s);

                std::vector<cv::Mat> wchans(3);
                for (int c = 0; c < 3; ++c)
                    wchans[c] = chans[c].mul(wwin);

                cv::Mat weighted;
                cv::merge(wchans, weighted);
                acc_rgb(d) += weighted;
                acc_w  (d) += wwin;
            }
        }

        if (on_progress) on_progress(TOTAL, TOTAL);

        cv::Mat acc_w3;
        cv::merge(std::vector<cv::Mat>{acc_w, acc_w, acc_w}, acc_w3);
        cv::Mat out_f32 = acc_rgb / cv::max(acc_w3, 1e-6f);
        out_f32 = cv::min(cv::max(out_f32, 0.0f), 1.0f);

        cv::Mat out_u8;
        out_f32.convertTo(out_u8, CV_8UC3, 255.0f);
        cv::Mat out_bgr;
        cv::cvtColor(out_u8, out_bgr, cv::COLOR_RGB2BGR);

        if (pad_h > 0 || pad_w > 0)
            out_bgr = out_bgr(cv::Rect(0, 0, DST_W, DST_H));

        std::string clean_name = fs::path(filename_hint).filename().string();
        if (clean_name.size() > 10 && clean_name.substr(0, 10) == "processed_")
            clean_name = clean_name.substr(10);
        fs::path out_path = fs::path(output_dir) / ("processed_" + clean_name);

        if (!cv::imwrite(out_path.string(), out_bgr))
            throw std::runtime_error("imwrite failed: " + out_path.string());

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();

        result.success     = true;
        result.output_path = out_path.string();
        result.tiles_total = TOTAL;
        result.elapsed_ms  = static_cast<int>(ms);
    }
    catch (const std::exception& e) {
        result.success = false;
        result.error   = e.what();
    }
    return result;
}
