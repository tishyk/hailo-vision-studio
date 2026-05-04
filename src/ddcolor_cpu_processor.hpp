#pragma once
#include "iprocessor.hpp"
#include <opencv2/opencv.hpp>
#include <string>

// DDColor CPU processor — runs DDColor-tiny ONNX on ARM CPU via onnxruntime.
// No Hailo chip used. Full 256x256 inference for best color quality.
//
// Input:  BGR image, any resolution
// Output: Colorized BGR image, same resolution as input
//
// Pipeline:
//   BGR → grayscale → 3ch gray → resize 256x256 → normalize [0,1]
//   → onnxruntime inference → ab channels float [-110,+110]
//   → resize ab to original → merge with original L → BGR
//
// Model: DDColor-tiny ONNX (ddcolor_tiny_256_simplified.onnx)
// Download weights: see scripts/compile_colorization.sh

class DDColorCPUProcessor : public IProcessor {
public:
    DDColorCPUProcessor(const std::string& onnx_path,
                        const std::string& label = "DDColor HD");

    ProcessResult process(const std::string& input_path,
                          const std::string& output_dir,
                          const std::string& filename_hint,
                          ProgressCb         on_progress = nullptr) override;

    std::string name()  const override { return name_; }
    std::string label() const override { return label_; }
    bool        ready() const override { return ready_; }

private:
    std::string name_;
    std::string label_;
    std::string onnx_path_;
    int         in_size_ = 256;
    bool        ready_   = false;
};
