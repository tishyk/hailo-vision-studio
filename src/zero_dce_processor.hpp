#pragma once
#include "iprocessor.hpp"
#include <mutex>
#include <hailo/hailort.hpp>
#include <opencv2/opencv.hpp>

// Zero-DCE low-light enhancement processor.
// Input:  UINT8 NHWC(400x600x3) RGB
// Output: UINT8 NHWC(400x600x3) RGB  (same size, enhanced brightness)
// Strategy: tile with cosine blending, scale=1.

class ZeroDceProcessor : public IProcessor {
public:
    ZeroDceProcessor(std::shared_ptr<hailort::VDevice> vdevice,
                     const std::string& hef_path,
                     const std::string& label = "Zero-DCE");

    ProcessResult process(const std::string& input_path,
                          const std::string& output_dir,
                          const std::string& filename_hint,
                          ProgressCb         on_progress = nullptr) override;

    std::string name()  const override { return name_; }
    std::string label() const override { return label_; }
    bool        ready() const override { return ready_; }

private:
    cv::Mat inferTile(const cv::Mat& tile_rgb);
    cv::Mat makeCosineWindow(int h, int w);

    std::shared_ptr<hailort::VDevice>              vdevice_;
    std::shared_ptr<hailort::InferModel>           infer_model_;
    std::unique_ptr<hailort::ConfiguredInferModel> configured_model_;

    std::string name_;
    std::string label_;
    int  tile_h_ = 400;
    int  tile_w_ = 600;
    bool ready_  = false;
    std::mutex infer_mutex_;
};
