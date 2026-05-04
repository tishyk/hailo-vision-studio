#include "ddcolor_cpu_processor.hpp"
#include <filesystem>
#include <stdexcept>
#include <iostream>
#include <chrono>
#include <onnxruntime_cxx_api.h>

namespace fs = std::filesystem;

DDColorCPUProcessor::DDColorCPUProcessor(
    const std::string& onnx_path,
    const std::string& label)
    : label_(label), onnx_path_(onnx_path)
{
    name_ = fs::path(onnx_path).stem().string();

    if (!fs::exists(onnx_path))
        throw std::runtime_error("ONNX not found: " + onnx_path);

    ready_ = true;
    std::cout << "[DDColorCPU] Ready — " << label_
              << "  model: " << onnx_path << "\n";
}

ProcessResult DDColorCPUProcessor::process(
    const std::string& input_path,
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

        if (on_progress) on_progress(0, 3);

        // ── Prepare input ─────────────────────────────────────────────────
        // Convert to grayscale, replicate to 3ch, resize to 256x256
        cv::Mat gray;
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        cv::Mat gray_3ch;
        cv::cvtColor(gray, gray_3ch, cv::COLOR_GRAY2BGR);
        cv::Mat resized;
        cv::resize(gray_3ch, resized,
                   cv::Size(in_size_, in_size_), 0, 0, cv::INTER_LINEAR);
        cv::Mat rgb;
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

        // Normalize to [0,1] and convert to NCHW float32
        cv::Mat rgb_float;
        rgb.convertTo(rgb_float, CV_32FC3, 1.0f / 255.0f);

        std::vector<float> input_data(3 * in_size_ * in_size_);
        std::vector<cv::Mat> chans(3);
        cv::split(rgb_float, chans);
        for (int c = 0; c < 3; c++)
            std::memcpy(input_data.data() + c * in_size_ * in_size_,
                        chans[c].data,
                        in_size_ * in_size_ * sizeof(float));

        if (on_progress) on_progress(1, 3);

        // ── Run onnxruntime inference ─────────────────────────────────────
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ddcolor");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        Ort::Session session(env, onnx_path_.c_str(), opts);

        std::array<int64_t, 4> in_shape = {1, 3, in_size_, in_size_};
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        auto in_tensor = Ort::Value::CreateTensor<float>(
            mem, input_data.data(), input_data.size(),
            in_shape.data(), in_shape.size());

        const char* in_names[]  = {"input"};
        const char* out_names[] = {"output"};

        auto outputs = session.Run(
            Ort::RunOptions{nullptr},
            in_names, &in_tensor, 1,
            out_names, 1);

        if (on_progress) on_progress(2, 3);

        // ── Decode ab output ──────────────────────────────────────────────
        // Output: [1, 2, 256, 256] float, ab in [-110, +110] range
        float* ab_data = outputs[0].GetTensorMutableData<float>();
        const int ab_size = in_size_ * in_size_;

        cv::Mat a_small(in_size_, in_size_, CV_32FC1, ab_data);
        cv::Mat b_small(in_size_, in_size_, CV_32FC1, ab_data + ab_size);

        // Scale ab by 110 (model outputs normalized ab)
        a_small *= 110.0f;
        b_small *= 110.0f;

        // Resize ab to original resolution
        cv::Mat a_full, b_full;
        cv::resize(a_small, a_full, cv::Size(SRC_W, SRC_H),
                   0, 0, cv::INTER_LINEAR);
        cv::resize(b_small, b_full, cv::Size(SRC_W, SRC_H),
                   0, 0, cv::INTER_LINEAR);

        // ── Merge original L + colorized ab → BGR ─────────────────────────
        cv::Mat src_float;
        src.convertTo(src_float, CV_32FC3, 1.0f / 255.0f);
        cv::Mat src_lab;
        cv::cvtColor(src_float, src_lab, cv::COLOR_BGR2Lab);

        std::vector<cv::Mat> src_ch(3);
        cv::split(src_lab, src_ch);

        std::vector<cv::Mat> out_ch = {src_ch[0], a_full, b_full};
        cv::Mat out_lab;
        cv::merge(out_ch, out_lab);

        cv::Mat out_bgr_float;
        cv::cvtColor(out_lab, out_bgr_float, cv::COLOR_Lab2BGR);

        cv::Mat out_bgr;
        out_bgr_float.convertTo(out_bgr, CV_8UC3, 255.0f);

        if (on_progress) on_progress(3, 3);

        // ── Save ──────────────────────────────────────────────────────────
        std::string clean_name = fs::path(filename_hint).filename().string();
        if (clean_name.size() > 10 && clean_name.substr(0, 10) == "processed_")
            clean_name = clean_name.substr(10);

        fs::path out_path = fs::path(output_dir) /
                            ("processed_" + clean_name);

        if (!cv::imwrite(out_path.string(), out_bgr))
            throw std::runtime_error("imwrite failed: " + out_path.string());

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();

        result.success     = true;
        result.output_path = out_path.string();
        result.tiles_total = 1;
        result.elapsed_ms  = static_cast<int>(ms);
    }
    catch (const std::exception& e) {
        result.success = false;
        result.error   = e.what();
    }
    return result;
}
