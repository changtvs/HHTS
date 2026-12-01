// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.
//
// Demonstrates refining coarse pre-segmentation masks (e.g., from SAM or
// semantic segmentation models) using HHTS preLabels.

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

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

    // Construct a synthetic coarse 2-region pre-label map (CV_32SC1):
    // Region 1 = background, Region 2 = coarse central foreground box.
    // Pixels with label 0 are excluded from segmentation.
    cv::Mat preLabels = cv::Mat::ones(image.size(), CV_32SC1);
    const cv::Rect coarseFg(image.cols / 4, image.rows / 4, image.cols / 2, image.rows / 2);
    preLabels(coarseFg).setTo(2);

    cv::Mat refinedLabels;
    const auto t0 = std::chrono::steady_clock::now();
    const int labelCount = HHTS::hhts(
        image, refinedLabels, 400, 0.0, 32, 64,
        HHTS::ColorChannel::RGB | HHTS::ColorChannel::LAB | HHTS::ColorChannel::HSV,
        false, preLabels);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "[Pre-label refinement] initial regions=2 -> refined superpixels="
              << labelCount << ", time=" << std::fixed << std::setprecision(2) << ms << " ms\n";

    if (!noGui)
    {
        cv::imshow("Coarse pre-labels", HHTS::drawContours(image, preLabels, cv::Scalar(0, 255, 0)));
        cv::imshow("Refined HHTS contours (" + std::to_string(labelCount) + ")",
                   HHTS::drawContours(image, refinedLabels));
        cv::imshow("Refined HHTS mean (" + std::to_string(labelCount) + ")",
                   HHTS::getColoredLabels(refinedLabels, image));
        cv::waitKey(0);
    }

    return 0;
}
