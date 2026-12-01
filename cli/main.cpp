// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hhts/hhts.h"
#include "hhts/labelutil.h"

namespace
{
    struct CliOptions
    {
        std::string inputPath;
        std::string outputPath;
        std::string preLabelsPath;
        std::vector<int> superpixels = {500};
        double splitThreshold = 0.0;
        int histogramBins = 32;
        int minSegmentSize = 64;
        int colorChannels = HHTS::ColorChannel::RGB | HHTS::ColorChannel::HSV | HHTS::ColorChannel::LAB;
        bool applyBlur = false;
        int numThreads = 0;
        std::string vizMode = "mean";
        bool noGui = false;
        bool showHelp = false;
    };

    void printUsage(const char *progName)
    {
        std::cout
            << "HHTS - Hierarchical Histogram Threshold Segmentation CLI\n\n"
            << "Usage:\n"
            << "  " << progName << " [options]\n\n"
            << "Options:\n"
            << "  -i, --input <path>        Input BGR image path (default: samples/247012.jpg)\n"
            << "  -o, --output <path>       Save visualization image(s) to path\n"
            << "  -s, --superpixels <list>  Comma-separated target superpixel counts (default: 500)\n"
            << "                            Use -1 for auto-termination (e.g., 100,250,500 or 500,-1)\n"
            << "  --bins <int>              Histogram bins, >= 2 (default: 32)\n"
            << "  --min-size <int>          Minimum segment size in pixels, >= 1 (default: 64)\n"
            << "  --threshold <double>      Split criterion threshold (default: 0.0)\n"
            << "  --channels <list>         Comma-separated subset of rgb,hsv,lab (default: rgb,hsv,lab)\n"
            << "  --blur                    Apply 3x3 Gaussian blur before channel splitting\n"
            << "  --pre-labels <path>       Optional pre-label mask image (8-bit or 16-bit grayscale)\n"
            << "  -t, --threads <int>       Worker threads: 0 = auto, 1 = single-threaded (default: 0)\n"
            << "  --viz <mode>              Visualization: mean | random | contour (default: mean)\n"
            << "  --no-gui                  Run headless without opening OpenCV windows\n"
            << "  -h, --help                Show this help message\n";
    }

    std::string toLower(std::string s)
    {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    }

    std::vector<int> parseIntList(const std::string &arg)
    {
        std::vector<int> result;
        std::stringstream ss(arg);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            if (token.empty())
            {
                continue;
            }
            result.push_back(std::stoi(token));
        }
        if (result.empty())
        {
            throw std::invalid_argument("Expected at least one integer in --superpixels.");
        }
        return result;
    }

    int parseChannels(const std::string &arg)
    {
        int mask = 0;
        std::stringstream ss(arg);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            const std::string lower = toLower(token);
            if (lower == "rgb")
            {
                mask |= HHTS::ColorChannel::RGB;
            }
            else if (lower == "hsv")
            {
                mask |= HHTS::ColorChannel::HSV;
            }
            else if (lower == "lab")
            {
                mask |= HHTS::ColorChannel::LAB;
            }
            else if (!lower.empty())
            {
                throw std::invalid_argument("Unknown color channel: '" + token + "'. Expected rgb, hsv, or lab.");
            }
        }
        if (mask == 0)
        {
            throw std::invalid_argument("At least one color channel (rgb, hsv, lab) must be specified.");
        }
        return mask;
    }

    std::string resolveDefaultInput()
    {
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

    CliOptions parseArgs(int argc, char *argv[])
    {
        CliOptions opts;
        opts.inputPath = resolveDefaultInput();

        auto requireValue = [&](int &i, const std::string &flag) -> std::string
        {
            if (i + 1 >= argc)
            {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return argv[++i];
        };

        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help")
            {
                opts.showHelp = true;
                return opts;
            }
            else if (arg == "-i" || arg == "--input")
            {
                opts.inputPath = requireValue(i, arg);
            }
            else if (arg == "-o" || arg == "--output")
            {
                opts.outputPath = requireValue(i, arg);
            }
            else if (arg == "-s" || arg == "--superpixels")
            {
                opts.superpixels = parseIntList(requireValue(i, arg));
            }
            else if (arg == "--bins")
            {
                opts.histogramBins = std::stoi(requireValue(i, arg));
            }
            else if (arg == "--min-size")
            {
                opts.minSegmentSize = std::stoi(requireValue(i, arg));
            }
            else if (arg == "--threshold")
            {
                opts.splitThreshold = std::stod(requireValue(i, arg));
            }
            else if (arg == "--channels")
            {
                opts.colorChannels = parseChannels(requireValue(i, arg));
            }
            else if (arg == "--blur")
            {
                opts.applyBlur = true;
            }
            else if (arg == "--pre-labels")
            {
                opts.preLabelsPath = requireValue(i, arg);
            }
            else if (arg == "-t" || arg == "--threads")
            {
                opts.numThreads = std::stoi(requireValue(i, arg));
            }
            else if (arg == "--viz")
            {
                opts.vizMode = toLower(requireValue(i, arg));
                if (opts.vizMode != "mean" && opts.vizMode != "random" && opts.vizMode != "contour")
                {
                    throw std::invalid_argument("Invalid --viz mode: '" + opts.vizMode + "'. Expected mean, random, or contour.");
                }
            }
            else if (arg == "--no-gui")
            {
                opts.noGui = true;
            }
            else
            {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }
        return opts;
    }

    cv::Mat renderVisualization(const cv::Mat &image, const cv::Mat &labels, const std::string &vizMode)
    {
        if (vizMode == "random")
        {
            return HHTS::getColoredLabels(labels);
        }
        if (vizMode == "contour")
        {
            return HHTS::drawContours(image, labels);
        }
        return HHTS::getColoredLabels(labels, image);
    }

    std::filesystem::path buildOutputPath(const std::string &basePath, size_t levelIndex, size_t totalLevels, int labelCount)
    {
        std::filesystem::path p(basePath);
        if (totalLevels <= 1)
        {
            return p;
        }
        const std::string stem = p.stem().string();
        const std::string ext = p.has_extension() ? p.extension().string() : ".png";
        const std::string filename = stem + "_L" + std::to_string(levelIndex) + "_" + std::to_string(labelCount) + ext;
        return p.parent_path() / filename;
    }
} // namespace

int main(int argc, char *argv[])
{
    try
    {
        const CliOptions opts = parseArgs(argc, argv);
        if (opts.showHelp)
        {
            printUsage(argv[0]);
            return 0;
        }

        const cv::Mat image = cv::imread(opts.inputPath, cv::IMREAD_COLOR);
        if (image.empty())
        {
            std::cerr << "Error: Failed to load input image: " << opts.inputPath << "\n";
            return 1;
        }

        cv::Mat preLabels;
        if (!opts.preLabelsPath.empty())
        {
            const cv::Mat rawMask = cv::imread(opts.preLabelsPath, cv::IMREAD_UNCHANGED);
            if (rawMask.empty())
            {
                std::cerr << "Error: Failed to load pre-labels image: " << opts.preLabelsPath << "\n";
                return 1;
            }
            if (rawMask.channels() != 1)
            {
                std::cerr << "Error: Pre-labels image must be single-channel grayscale.\n";
                return 1;
            }
            rawMask.convertTo(preLabels, CV_32SC1);
        }

        HHTS::Params params;
        params.superpixels = opts.superpixels;
        params.splitThreshold = opts.splitThreshold;
        params.histogramBins = opts.histogramBins;
        params.minSegmentSize = opts.minSegmentSize;
        params.colorChannels = opts.colorChannels;
        params.applyBlur = opts.applyBlur;
        params.numThreads = opts.numThreads;

        std::vector<cv::Mat> labelMaps;
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int> labelCounts = HHTS::hhts(
            image, labelMaps, params, preLabels.empty() ? cv::noArray() : cv::InputArray(preLabels));
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "Image: " << opts.inputPath << " (" << image.cols << "x" << image.rows << ")\n";
        std::cout << "Elapsed: " << std::fixed << std::setprecision(2) << elapsedMs << " ms\n";

        for (size_t i = 0; i < labelMaps.size(); ++i)
        {
            std::cout << "Level " << i << " (target=" << opts.superpixels[i]
                      << "): " << labelCounts[i] << " superpixels\n";

            const cv::Mat viz = renderVisualization(image, labelMaps[i], opts.vizMode);

            if (!opts.outputPath.empty())
            {
                const std::filesystem::path outPath =
                    buildOutputPath(opts.outputPath, i, labelMaps.size(), labelCounts[i]);
                if (outPath.has_parent_path() && !outPath.parent_path().empty())
                {
                    std::filesystem::create_directories(outPath.parent_path());
                }
                if (!cv::imwrite(outPath.string(), viz))
                {
                    std::cerr << "Error: Failed to write output image: " << outPath.string() << "\n";
                    return 1;
                }
                std::cout << "  Saved: " << outPath.string() << "\n";
            }

            if (!opts.noGui)
            {
                const std::string title = "HHTS (" + opts.vizMode + ") - " + std::to_string(labelCounts[i]) + " labels";
                cv::imshow(title, viz);
            }
        }

        if (!opts.noGui && !labelMaps.empty())
        {
            cv::waitKey(0);
        }

        return 0;
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
