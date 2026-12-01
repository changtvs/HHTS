// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hhts/hhts.h"
#include "hhts/labelutil.h"

namespace
{
    std::string resolveSamplePath(int argc, char *argv[])
    {
        if (argc > 1 && std::string(argv[1]) != "--no-gui")
        {
            return argv[1];
        }
        if (std::filesystem::exists("samples/247012.jpg"))
        {
            return "samples/247012.jpg";
        }
#ifdef HHTS_DEFAULT_SAMPLE
        if (std::filesystem::exists(HHTS_DEFAULT_SAMPLE))
        {
            return HHTS_DEFAULT_SAMPLE;
        }
#endif
        return "samples/247012.jpg";
    }

    bool hasFlag(int argc, char *argv[], const std::string &flag)
    {
        for (int i = 1; i < argc; ++i)
        {
            if (argv[i] == flag)
            {
                return true;
            }
        }
        return false;
    }
} // namespace

int main(int argc, char *argv[])
{
    const std::string imagePath = resolveSamplePath(argc, argv);
    const bool noGui = hasFlag(argc, argv, "--no-gui");

    const cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (image.empty())
    {
        std::cerr << "Error: Could not read image at '" << imagePath << "'.\n";
        return 1;
    }

    // 1. Single-level segmentation
    {
        cv::Mat labels;
        const auto t0 = std::chrono::steady_clock::now();
        const int labelCount = HHTS::hhts(
            image, labels, 500, 0.0, 32, 64,
            HHTS::ColorChannel::RGB | HHTS::ColorChannel::LAB | HHTS::ColorChannel::HSV,
            false, cv::noArray());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "[Single-level]  labels=" << labelCount
                  << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";

        if (!noGui)
        {
            cv::imshow("Single-level mean (" + std::to_string(labelCount) + ")", HHTS::getColoredLabels(labels, image));
            cv::imshow("Single-level contours (" + std::to_string(labelCount) + ")", HHTS::drawContours(image, labels));
        }
    }

    // 2. Multi-level segmentation
    {
        std::vector<cv::Mat> labels;
        const std::vector<int> spCounts{100, 250, 500};
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int> labelCounts = HHTS::hhts(
            image, labels, spCounts, 0.0, 32, 64,
            HHTS::ColorChannel::RGB | HHTS::ColorChannel::LAB | HHTS::ColorChannel::HSV,
            false, cv::noArray());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "[Multi-level]   counts={";
        for (size_t i = 0; i < labelCounts.size(); ++i)
        {
            std::cout << (i > 0 ? ", " : "") << labelCounts[i];
        }
        std::cout << "}, time=" << std::fixed << std::setprecision(2) << ms << " ms\n";
    }

    // 3. Auto-terminating segmentation (-1 runs until color information exhaustion)
    {
        HHTS::Params params;
        params.superpixels = {500, -1};
        params.histogramBins = 32;
        params.minSegmentSize = 64;

        std::vector<cv::Mat> labels;
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int> labelCounts = HHTS::hhts(image, labels, params);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "[Auto-term]     500 -> " << labelCounts[0]
                  << ", auto(-1) -> " << labelCounts[1]
                  << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";

        if (!noGui)
        {
            cv::imshow("Auto-terminated mean (" + std::to_string(labelCounts[1]) + ")",
                       HHTS::getColoredLabels(labels[1], image));
            cv::waitKey(0);
        }
    }

    return 0;
}
