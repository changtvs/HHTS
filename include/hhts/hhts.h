// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#ifndef HHTS_HHTS_H
#define HHTS_HHTS_H

#include <vector>
#include <opencv2/core.hpp>

namespace HHTS
{
    enum ColorChannel
    {
        RGB = 1,
        HSV = 2,
        LAB = 4
    };

    struct Params
    {
        std::vector<int> superpixels = {500}; ///< Target superpixel counts (sorted ascending; -1 = auto-termination)
        double splitThreshold = 0.0;          ///< Minimum segment split priority (0.0 = no threshold)
        int histogramBins = 32;               ///< Number of histogram bins (default: 32)
        int minSegmentSize = 64;              ///< Minimum detail size in pixels (default: 64)
        int colorChannels = RGB | HSV | LAB;  ///< Bitmask of ColorChannel flags
        bool applyBlur = false;               ///< Apply 3x3 Gaussian blur per color space
        int numThreads = 0;                   ///< 0 = auto, 1 = single-threaded, >1 = N worker threads
    };

    /// Single-level HHTS segmentation (backward-compatible + optional numThreads).
    /// Output: CV_32SC1 with 1-based label IDs [1..K]. Returns actual label count K.
    int hhts(cv::InputArray image,
             cv::OutputArray outputLabels,
             int superpixels,
             double splitThreshold = 0.0,
             int histogramBins = 32,
             int minSegmentSize = 64,
             int colorChannels = RGB | HSV | LAB,
             bool applyBlur = false,
             cv::InputArray preLabels = cv::noArray(),
             int numThreads = 0);

    /// Multi-level HHTS segmentation (supports -1 for auto-termination).
    /// Empty superpixels vector returns {} cleanly without error.
    std::vector<int> hhts(cv::InputArray image,
                          cv::OutputArrayOfArrays outputLabels,
                          const std::vector<int> &superpixels = {},
                          double splitThreshold = 0.0,
                          int histogramBins = 32,
                          int minSegmentSize = 64,
                          int colorChannels = RGB | HSV | LAB,
                          bool applyBlur = false,
                          cv::InputArray preLabels = cv::noArray(),
                          int numThreads = 0);

    /// Params-struct overload (multi-level).
    std::vector<int> hhts(cv::InputArray image,
                          cv::OutputArrayOfArrays outputLabels,
                          const Params &params,
                          cv::InputArray preLabels = cv::noArray());

    /// Batch multi-image HHTS segmentation (parallelizes across images).
    /// Returns per-image label counts (single target superpixels per image, or -1 for auto-termination).
    std::vector<int> hhtsBatch(const std::vector<cv::Mat> &images,
                               std::vector<cv::Mat> &outputLabels,
                               int superpixels,
                               double splitThreshold = 0.0,
                               int histogramBins = 32,
                               int minSegmentSize = 64,
                               int colorChannels = RGB | HSV | LAB,
                               bool applyBlur = false,
                               const std::vector<cv::Mat> &preLabels = {},
                               int numThreads = 0);
} // namespace HHTS

#endif // HHTS_HHTS_H
