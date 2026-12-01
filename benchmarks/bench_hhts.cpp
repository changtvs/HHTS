#include <hhts/hhts.h>
#include "hhts_baseline.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;

    struct BenchResult
    {
        double medianMs = 0.0;
        double minMs = 0.0;
        int runs = 0;
        int labels = 0;
    };

    template <typename Fn>
    BenchResult measure(Fn &&fn, int warmups, int runs, bool adaptiveCap = false)
    {
        int actualWarmups = warmups;
        int actualRuns = runs;

        auto t0 = Clock::now();
        int labels = fn();
        double firstMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        // For very slow baseline runs (e.g. 4K), cap iterations so the benchmark finishes in reasonable time.
        if (adaptiveCap && firstMs > 2000.0)
        {
            actualWarmups = 1;
            actualRuns = 3;
        }
        else if (adaptiveCap && firstMs > 500.0)
        {
            actualWarmups = 2;
            actualRuns = 5;
        }

        for (int i = 1; i < actualWarmups; ++i)
        {
            labels = fn();
        }

        std::vector<double> times;
        times.reserve(actualRuns);
        for (int i = 0; i < actualRuns; ++i)
        {
            auto start = Clock::now();
            labels = fn();
            auto end = Clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }

        std::sort(times.begin(), times.end());
        BenchResult res;
        res.minMs = times.front();
        if (times.size() % 2 == 1)
        {
            res.medianMs = times[times.size() / 2];
        }
        else
        {
            res.medianMs = 0.5 * (times[times.size() / 2 - 1] + times[times.size() / 2]);
        }
        res.runs = actualRuns;
        res.labels = labels;
        return res;
    }

    struct ResolutionCase
    {
        std::string label;
        int width;
        int height;
    };
} // namespace

int main(int argc, char **argv)
try
{
    int warmups = 5;
    int runs = 15;
    int superpixels = 500;
    int bins = 32;
    int minSize = 64;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--warmups" && i + 1 < argc)
        {
            warmups = std::atoi(argv[++i]);
        }
        else if (arg == "--runs" && i + 1 < argc)
        {
            runs = std::atoi(argv[++i]);
        }
        else if (arg == "--superpixels" && i + 1 < argc)
        {
            superpixels = std::atoi(argv[++i]);
        }
    }

    const std::string samplePath = HHTS_SAMPLE_IMAGE;
    cv::Mat baseImg = cv::imread(samplePath, cv::IMREAD_COLOR);
    if (baseImg.empty())
    {
        std::cerr << "ERROR: Failed to load sample image: " << samplePath << "\n";
        return EXIT_FAILURE;
    }

    const unsigned int hwThreads = std::thread::hardware_concurrency();
    std::cout << "HHTS CPU Benchmark\n";
    std::cout << "Hardware threads: " << hwThreads << "\n";
    std::cout << "Config: superpixels=" << superpixels
              << ", histogramBins=" << bins
              << ", minSegmentSize=" << minSize
              << ", channels=RGB|HSV|LAB, warmups=" << warmups
              << ", runs=" << runs << "\n\n";

    const std::vector<ResolutionCase> resolutions = {
        {"481x321", 481, 321},
        {"640x480", 640, 480},
        {"1920x1080", 1920, 1080},
        {"3840x2160", 3840, 2160},
    };
    const std::vector<int> threadCounts = {1, 2, 4, 8, 16};

    std::cout << "### Single-Image Latency (Median ms, K=" << superpixels << ")\n\n";
    std::cout << "| Resolution | Baseline (ms) | Opt 1T (ms) | Opt 2T (ms) | Opt 4T (ms) | Opt 8T (ms) | Opt 16T (ms) | Speedup (1T vs Base) | Speedup (Best vs Base) |\n";
    std::cout << "|------------|---------------|-------------|-------------|-------------|-------------|--------------|----------------------|------------------------|" << std::endl;

    std::cout << std::fixed << std::setprecision(2);

    for (const auto &res : resolutions)
    {
        cv::Mat img;
        if (baseImg.cols == res.width && baseImg.rows == res.height)
        {
            img = baseImg;
        }
        else
        {
            cv::resize(baseImg, img, cv::Size(res.width, res.height), 0, 0, cv::INTER_CUBIC);
        }

        // Baseline
        BenchResult baseRes = measure([&]() {
            cv::Mat out;
            return HHTSBaseline::hhts(img, out, superpixels, 0.0, bins, minSize,
                                      HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB, false);
        }, warmups, runs, true);

        // Optimized across thread counts
        std::vector<BenchResult> optResults;
        double bestMs = 1e18;
        for (int t : threadCounts)
        {
            BenchResult r = measure([&]() {
                cv::Mat out;
                return HHTS::hhts(img, out, superpixels, 0.0, bins, minSize,
                                  HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), t);
            }, warmups, runs, false);
            bestMs = std::min(bestMs, r.medianMs);
            optResults.push_back(r);
        }

        double speedup1T = baseRes.medianMs / optResults[0].medianMs;
        double speedupBest = baseRes.medianMs / bestMs;

        std::cout << "| " << std::setw(10) << res.label
                  << " | " << std::setw(13) << baseRes.medianMs;
        for (const auto &r : optResults)
        {
            std::cout << " | " << std::setw(11) << r.medianMs;
        }
        std::cout << " | " << std::setw(19) << speedup1T << "x"
                  << " | " << std::setw(21) << speedupBest << "x |" << std::endl;
    }

    // Batch throughput benchmark
    std::cout << "\n### Batch Throughput (`HHTS::hhtsBatch`, 16 images, K=" << superpixels << ")\n\n";
    std::cout << "| Resolution | Threads | Total (ms) | Per-Image (ms) | Throughput (img/s) | Scaling vs 1T |\n";
    std::cout << "|------------|---------|------------|----------------|--------------------|---------------|\n";

    const std::vector<ResolutionCase> batchResolutions = {
        {"481x321", 481, 321},
        {"640x480", 640, 480},
    };
    const int batchSize = 16;

    for (const auto &res : batchResolutions)
    {
        cv::Mat img;
        if (baseImg.cols == res.width && baseImg.rows == res.height)
        {
            img = baseImg;
        }
        else
        {
            cv::resize(baseImg, img, cv::Size(res.width, res.height), 0, 0, cv::INTER_CUBIC);
        }

        std::vector<cv::Mat> batch(batchSize, img);
        double singleThreadMs = 0.0;

        for (int t : threadCounts)
        {
            BenchResult r = measure([&]() {
                std::vector<cv::Mat> outs;
                auto counts = HHTS::hhtsBatch(batch, outs, superpixels, 0.0, bins, minSize,
                                              HHTS::RGB | HHTS::HSV | HHTS::LAB, false, {}, t);
                return counts.empty() ? 0 : counts[0];
            }, 3, 10, false);

            if (t == 1)
            {
                singleThreadMs = r.medianMs;
            }
            double perImgMs = r.medianMs / static_cast<double>(batchSize);
            double imgPerSec = (1000.0 * static_cast<double>(batchSize)) / r.medianMs;
            double scaling = singleThreadMs / r.medianMs;

            std::cout << "| " << std::setw(10) << res.label
                      << " | " << std::setw(7) << t
                      << " | " << std::setw(10) << r.medianMs
                      << " | " << std::setw(14) << perImgMs
                      << " | " << std::setw(18) << imgPerSec
                      << " | " << std::setw(12) << scaling << "x |\n";
        }
    }

    return EXIT_SUCCESS;
}
catch (const std::exception &e)
{
    std::cerr << "BENCHMARK EXCEPTION: " << e.what() << std::endl;
    return EXIT_FAILURE;
}
