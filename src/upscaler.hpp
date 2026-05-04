#pragma once
#include "iprocessor.hpp"
#include <mutex>
#include <hailo/hailort.hpp>
#include <opencv2/opencv.hpp>

// Real-ESRGAN upscaler — tiled inference with cosine blending.
// Input:  UINT8 NHWC(512x512x3) RGB
// Output: UINT8 NHWC(1024x1024x3) RGB  (x2)
// Scale factor derived automatically from HEF output shape.

class Upscaler : public IProcessor {
public:
    Upscaler(std::shared_ptr<hailort::VDevice> vdevice,
             const std::string& hef_path,
             const std::string& label = "Real-ESRGAN");

    ProcessResult process(const std::string& input_path,
                          const std::string& output_dir,
                          const std::string& filename_hint,
                          ProgressCb         on_progress = nullptr) override;

    std::string name()  const override { return name_; }
    std::string label() const override { return label_; }
    bool        ready() const override { return ready_; }

private:
    cv::Mat inferTile(const cv::Mat& tile_rgb);
    cv::Mat makeCosineWindow(int size);

    std::shared_ptr<hailort::VDevice>              vdevice_;
    std::shared_ptr<hailort::InferModel>           infer_model_;
    std::unique_ptr<hailort::ConfiguredInferModel> configured_model_;

    std::string name_;
    std::string label_;
    int  tile_in_  = 512;
    int  tile_out_ = 0;
    int  scale_    = 0;
    bool ready_    = false;
    std::mutex infer_mutex_;
};
