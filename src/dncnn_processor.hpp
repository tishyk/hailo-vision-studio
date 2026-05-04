#pragma once
#include "iprocessor.hpp"
#include <mutex>
#include <hailo/hailort.hpp>
#include <opencv2/opencv.hpp>

// DnCNN denoising processor.
// dncnn3:            grayscale input/output (1 channel)  — UINT8 NHWC(321x481x1)
// dncnn_color_blind: RGB input/output       (3 channels) — UINT8 NHWC(321x481x3)
// Channels detected automatically from HEF shape.
// Strategy: tile with cosine blending, scale=1 (same size in and out).

class DncnnProcessor : public IProcessor {
public:
    DncnnProcessor(std::shared_ptr<hailort::VDevice> vdevice,
                   const std::string& hef_path,
                   const std::string& label = "DnCNN");

    ProcessResult process(const std::string& input_path,
                          const std::string& output_dir,
                          const std::string& filename_hint,
                          ProgressCb         on_progress = nullptr) override;

    std::string name()  const override { return name_; }
    std::string label() const override { return label_; }
    bool        ready() const override { return ready_; }

private:
    cv::Mat inferTile(const cv::Mat& tile);
    cv::Mat makeCosineWindow(int h, int w);

    std::shared_ptr<hailort::VDevice>              vdevice_;
    std::shared_ptr<hailort::InferModel>           infer_model_;
    std::unique_ptr<hailort::ConfiguredInferModel> configured_model_;

    std::string name_;
    std::string label_;
    int  tile_h_    = 0;
    int  tile_w_    = 0;
    int  channels_  = 0;
    bool grayscale_ = false;
    bool ready_     = false;
    std::mutex infer_mutex_;
};
