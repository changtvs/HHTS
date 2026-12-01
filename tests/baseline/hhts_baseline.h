// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.
//
// Reference baseline implementation of HHTS (original CVPR 2024 code),
// preserved for exactness regression testing and benchmarking.

#ifndef HHTS_BASELINE_H
#define HHTS_BASELINE_H

#include <vector>
#include <opencv2/core.hpp>

namespace HHTSBaseline
{
    enum ColorChannel
    {
        RGB = 1,
        HSV = 2,
        LAB = 4
    };

    struct SplitParams
    {
        std::vector<int> superpixels;
        double splitThreshold;
        int histogramBins;
        int minSegmentSize;

        SplitParams(const std::vector<int> &superpixels = {},
                    const double splitThreshold = 0.0,
                    const int histogramBins = 16,
                    const int minSegmentSize = 64)
            : superpixels(superpixels),
              splitThreshold(splitThreshold),
              histogramBins(histogramBins),
              minSegmentSize(minSegmentSize)
        {
        }
    };

    struct ChannelInfo
    {
        int min, max, width;
        double splitCriteria;
        ChannelInfo(const cv::InputArray channel, const cv::InputArray mask, const int size);
    };

    struct Label
    {
        int id;

        cv::Mat mask;

        std::vector<ChannelInfo> channelInfos;
        double labelSplitCriteria;
        int labelSplitChannel;

        int labelSize;
        int childMinSize;

        Label(const cv::InputArrayOfArrays channels,
              const cv::InputArray mask,
              const int labelSize,
              const int id,
              const SplitParams &splitParams);
        bool isSizeSplittable() const { return labelSize / 2 >= childMinSize; }
        bool isSplittable(const double splitThreshold) const { return labelSplitCriteria > splitThreshold && isSizeSplittable(); }
        void split(const cv::InputArrayOfArrays channels,
                   const cv::InputOutputArray inputOutputLabels,
                   const cv::Size &size,
                   int &nextLabel,
                   std::vector<Label> &splittableLabels,
                   const SplitParams &splitParams);
        static bool compare(const Label &label0, const Label &label1) { return label0.labelSplitCriteria > label1.labelSplitCriteria; }

    private:
        void interruptSplit(const cv::InputOutputArray inputOutputLabels,
                            std::vector<Label> &splittableLabels,
                            const SplitParams &splitParams);
    };

    // returns nextLabel (original baseline behavior)
    int hhts(const cv::InputArray image,
             const cv::OutputArray outputLabels,
             const int superpixels,
             const double splitThreshold = 0.0,
             const int histogramBins = 16,
             const int minSegmentSize = 64,
             const int colorChannels = RGB | HSV | LAB,
             const bool applyBlur = false,
             const cv::InputArray preLabels = cv::noArray());

    std::vector<int> hhts(const cv::InputArray image,
                          const cv::OutputArrayOfArrays outputLabels,
                          const std::vector<int> &superpixels = {},
                          const double splitThreshold = 0.0,
                          const int histogramBins = 16,
                          const int minSegmentSize = 64,
                          const int colorChannels = RGB | HSV | LAB,
                          const bool applyBlur = false,
                          const cv::InputArray preLabels = cv::noArray());
} // namespace HHTSBaseline

#endif // HHTS_BASELINE_H
