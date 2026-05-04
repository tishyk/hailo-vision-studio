#include "dncnn_processor.hpp"
#include <filesystem>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>

namespace fs = std::filesystem;
using namespace hailort;

DncnnProcessor::DncnnProcessor(std::shared_ptr<VDevice> vdevice,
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

    const auto& in_shape = infer_model_->input()->shape();
    tile_h_    = static_cast<int>(in_shape.height);
    tile_w_    = static_cast<int>(in_shape.width);
    channels_  = static_cast<int>(in_shape.features);
    grayscale_ = (channels_ == 1);
    ready_     = true;

    std::cout << "[DnCNN] Ready — " << label_
              << "  tile: " << tile_w_ << "x" << tile_h_
              << "  channels: " << channels_
              << (grayscale_ ? " (grayscale)" : " (color)") << "\n";
}

cv::Mat DncnnProcessor::makeCosineWindow(int h, int w)
{
    cv::Mat wr(1, h, CV_32F), wc(1, w, CV_32F);
    for (int i = 0; i < h; ++i) {
        float t = static_cast<float>(i) / (h - 1);
        wr.at<float>(0, i) = std::pow(std::sin(t * CV_PI), 2.0f);
    }
    for (int i = 0; i < w; ++i) {
        float t = static_cast<float>(i) / (w - 1);
        wc.at<float>(0, i) = std::pow(std::sin(t * CV_PI), 2.0f);
    }
    cv::Mat w2d;
    cv::gemm(wr.t(), wc, 1.0, cv::Mat(), 0.0, w2d);
    return w2d;
}

cv::Mat DncnnProcessor::inferTile(const cv::Mat& tile)
{
    const int sz = tile_h_ * tile_w_ * channels_;
    std::vector<uint8_t> in_buf(sz), out_buf(sz);
    std::memcpy(in_buf.data(), tile.data, sz);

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

    int cv_type = grayscale_ ? CV_8UC1 : CV_8UC3;
    int cv_f32  = grayscale_ ? CV_32FC1 : CV_32FC3;

    cv::Mat out_u8(tile_h_, tile_w_, cv_type, out_buf.data());
    cv::Mat result;
    out_u8.clone().convertTo(result, cv_f32, 1.0f / 255.0f);
    return result;
}

ProcessResult DncnnProcessor::process(const std::string& input_path,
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

        const int SRC_H = src.rows;
        const int SRC_W = src.cols;

        const int OVERLAP_H = tile_h_ / 8;
        const int OVERLAP_W = tile_w_ / 8;
        const int STRIDE_H  = tile_h_ - 2 * OVERLAP_H;
        const int STRIDE_W  = tile_w_ - 2 * OVERLAP_W;

        // For grayscale model: convert to YCbCr, process only Y
        cv::Mat work, ycbcr, Cr, Cb;

        if (grayscale_) {
            cv::cvtColor(src, ycbcr, cv::COLOR_BGR2YCrCb);
            std::vector<cv::Mat> ch(3);
            cv::split(ycbcr, ch);
            work = ch[0];
            Cr   = ch[1];
            Cb   = ch[2];
        } else {
            cv::cvtColor(src, work, cv::COLOR_BGR2RGB);
        }

        cv::Mat padded = work;
        int pad_h = 0, pad_w = 0;
        if (SRC_H < tile_h_ || SRC_W < tile_w_) {
            pad_h = std::max(0, tile_h_ - SRC_H);
            pad_w = std::max(0, tile_w_ - SRC_W);
            cv::copyMakeBorder(work, padded, 0, pad_h, 0, pad_w,
                               cv::BORDER_REFLECT_101);
        }

        auto tileStarts = [](int imgSize, int tileSize, int stride) -> std::vector<int> {
            std::vector<int> starts;
            for (int s = 0; s < imgSize; s += stride) {
                int st = std::min(s, imgSize - tileSize);
                if (starts.empty() || st != starts.back())
                    starts.push_back(st);
                if (st + tileSize >= imgSize) break;
            }
            if (starts.empty()) starts.push_back(0);
            return starts;
        };

        auto row_starts = tileStarts(padded.rows, tile_h_, STRIDE_H);
        auto col_starts = tileStarts(padded.cols, tile_w_, STRIDE_W);
        const int TOTAL = static_cast<int>(row_starts.size() * col_starts.size());

        int acc_type = grayscale_ ? CV_32FC1 : CV_32FC3;
        cv::Mat acc(SRC_H, SRC_W, acc_type, cv::Scalar(0));
        cv::Mat acc_w(SRC_H, SRC_W, CV_32FC1, cv::Scalar(0));

        cv::Mat cos_win = makeCosineWindow(tile_h_, tile_w_);

        int tile_idx = 0;
        for (int ry : row_starts) {
            for (int cx : col_starts) {
                ++tile_idx;
                if (on_progress) on_progress(tile_idx - 1, TOTAL);

                cv::Mat tile = padded(cv::Rect(cx, ry, tile_w_, tile_h_)).clone();
                cv::Mat tile_out = inferTile(tile);

                const int acc_h    = std::min(tile_h_, SRC_H - ry);
                const int acc_w_px = std::min(tile_w_, SRC_W - cx);

                cv::Rect d(cx, ry, acc_w_px, acc_h);
                cv::Rect s(0,  0,  acc_w_px, acc_h);

                cv::Mat wwin = cos_win(s);

                if (grayscale_) {
                    acc(d)   += tile_out(s).mul(wwin);
                } else {
                    std::vector<cv::Mat> chans(3);
                    cv::split(tile_out(s), chans);
                    std::vector<cv::Mat> wchans(3);
                    for (int c = 0; c < 3; ++c)
                        wchans[c] = chans[c].mul(wwin);
                    cv::Mat weighted;
                    cv::merge(wchans, weighted);
                    acc(d) += weighted;
                }
                acc_w(d) += wwin;
            }
        }

        if (on_progress) on_progress(TOTAL, TOTAL);

        cv::Mat out_f32;
        if (grayscale_) {
            out_f32 = acc / cv::max(acc_w, 1e-6f);
        } else {
            cv::Mat acc_w3;
            cv::merge(std::vector<cv::Mat>{acc_w, acc_w, acc_w}, acc_w3);
            out_f32 = acc / cv::max(acc_w3, 1e-6f);
        }
        out_f32 = cv::min(cv::max(out_f32, 0.0f), 1.0f);

        cv::Mat out_bgr;
        if (grayscale_) {
            cv::Mat Y_u8;
            out_f32.convertTo(Y_u8, CV_8UC1, 255.0f);
            std::vector<cv::Mat> merge_ch = {Y_u8, Cr, Cb};
            cv::Mat out_ycbcr;
            cv::merge(merge_ch, out_ycbcr);
            cv::cvtColor(out_ycbcr, out_bgr, cv::COLOR_YCrCb2BGR);
        } else {
            cv::Mat out_u8;
            out_f32.convertTo(out_u8, CV_8UC3, 255.0f);
            cv::cvtColor(out_u8, out_bgr, cv::COLOR_RGB2BGR);
        }

        if (pad_h > 0 || pad_w > 0)
            out_bgr = out_bgr(cv::Rect(0, 0, SRC_W, SRC_H));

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
