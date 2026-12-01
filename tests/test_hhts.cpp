#include <hhts/hhts.h>
#include "hhts_baseline.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    int g_passed = 0;
    int g_failed = 0;

    void reportPass(const std::string &name)
    {
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    }

    void reportFail(const std::string &name, const std::string &detail)
    {
        ++g_failed;
        std::cerr << "[FAIL] " << name << ": " << detail << "\n";
    }

    bool checkExactMatch(const std::string &name,
                         const cv::Mat &opt,
                         const cv::Mat &ref,
                         int optCount,
                         int refNextLabel)
    {
        if (opt.empty() || ref.empty())
        {
            reportFail(name, "empty output matrix");
            return false;
        }
        if (opt.size() != ref.size() || opt.type() != ref.type())
        {
            std::ostringstream oss;
            oss << "shape/type mismatch: opt=" << opt.cols << "x" << opt.rows << " type=" << opt.type()
                << " vs ref=" << ref.cols << "x" << ref.rows << " type=" << ref.type();
            reportFail(name, oss.str());
            return false;
        }

        double refMin = 0.0, refMax = 0.0, optMin = 0.0, optMax = 0.0;
        cv::minMaxLoc(ref, &refMin, &refMax);
        cv::minMaxLoc(opt, &optMin, &optMax);

        int expectedCount = static_cast<int>(refMax);
        if (optCount != expectedCount)
        {
            std::ostringstream oss;
            oss << "label count mismatch: optCount=" << optCount
                << ", optMax=" << static_cast<int>(optMax)
                << ", refMax=" << expectedCount
                << " (refNextLabel=" << refNextLabel << ")";
            reportFail(name, oss.str());
            return false;
        }

        if (static_cast<int>(optMin) != 1 || static_cast<int>(optMax) != optCount)
        {
            std::ostringstream oss;
            oss << "expected 1-based label range [1.." << optCount << "], got ["
                << static_cast<int>(optMin) << ".." << static_cast<int>(optMax) << "]";
            reportFail(name, oss.str());
            return false;
        }

        cv::Mat diff;
        cv::compare(opt, ref, diff, cv::CMP_NE);
        int nonZero = cv::countNonZero(diff);
        if (nonZero != 0)
        {
            std::ostringstream oss;
            oss << "pixel mismatch: " << nonZero << " / " << (opt.rows * opt.cols)
                << " pixels differ (optCount=" << optCount << ", refMax=" << expectedCount << ")";
            reportFail(name, oss.str());
            return false;
        }

        reportPass(name);
        return true;
    }

    template <typename Fn>
    void expectThrowsInvalidArg(const std::string &name, Fn &&fn)
    {
        try
        {
            fn();
            reportFail(name, "expected std::invalid_argument, but no exception was thrown");
        }
        catch (const std::invalid_argument &)
        {
            reportPass(name);
        }
        catch (const std::exception &e)
        {
            reportFail(name, std::string("expected std::invalid_argument, got: ") + e.what());
        }
    }

    void testSingleLevelExactness(const cv::Mat &img)
    {
        for (int bins : {32, 16})
        {
            cv::Mat ref;
            int refNext = HHTSBaseline::hhts(img, ref, 500, 0.0, bins, 64,
                                             HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB,
                                             false);

            for (int threads : {1, 0, 8})
            {
                cv::Mat opt;
                int optCount = HHTS::hhts(img, opt, 500, 0.0, bins, 64,
                                          HHTS::RGB | HHTS::HSV | HHTS::LAB,
                                          false, cv::noArray(), threads);

                std::ostringstream name;
                name << "exact_single_level_500_bins" << bins << "_t" << threads;
                checkExactMatch(name.str(), opt, ref, optCount, refNext);
            }
        }
    }

    void testMultiLevelExactness(const cv::Mat &img)
    {
        const std::vector<int> levels = {100, 250, 500};
        std::vector<cv::Mat> refOuts;
        std::vector<int> refNexts = HHTSBaseline::hhts(
            img, refOuts, levels, 0.0, 32, 64,
            HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB, false);

        for (int threads : {1, 0, 8})
        {
            std::vector<cv::Mat> optOuts;
            std::vector<int> optCounts = HHTS::hhts(
                img, optOuts, levels, 0.0, 32, 64,
                HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), threads);

            if (optOuts.size() != levels.size() || optCounts.size() != levels.size())
            {
                reportFail("exact_multilevel_t" + std::to_string(threads), "wrong output vector size");
                continue;
            }

            for (size_t i = 0; i < levels.size(); ++i)
            {
                std::ostringstream name;
                name << "exact_multilevel_" << levels[i] << "_t" << threads;
                checkExactMatch(name.str(), optOuts[i], refOuts[i], optCounts[i], refNexts[i]);
            }
        }

        // Also test Params overload
        HHTS::Params params;
        params.superpixels = levels;
        params.histogramBins = 32;
        params.minSegmentSize = 64;
        params.colorChannels = HHTS::RGB | HHTS::HSV | HHTS::LAB;
        params.applyBlur = false;
        params.numThreads = 8;

        std::vector<cv::Mat> paramsOuts;
        std::vector<int> paramsCounts = HHTS::hhts(img, paramsOuts, params);
        if (paramsOuts.size() != levels.size() || paramsCounts.size() != levels.size())
        {
            reportFail("exact_params_overload", "wrong output vector size");
        }
        else
        {
            for (size_t i = 0; i < levels.size(); ++i)
            {
                checkExactMatch("exact_params_overload_" + std::to_string(levels[i]),
                                paramsOuts[i], refOuts[i], paramsCounts[i], refNexts[i]);
            }
        }
    }

    void testAutoTerminationExactness(const cv::Mat &img)
    {
        const std::vector<int> levels = {500, -1};
        std::vector<cv::Mat> refOuts;
        std::vector<int> refNexts = HHTSBaseline::hhts(
            img, refOuts, levels, 0.0, 32, 64,
            HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB, false);

        for (int threads : {1, 0, 8})
        {
            std::vector<cv::Mat> optOuts;
            std::vector<int> optCounts = HHTS::hhts(
                img, optOuts, levels, 0.0, 32, 64,
                HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), threads);

            if (optOuts.size() != levels.size() || optCounts.size() != levels.size())
            {
                reportFail("exact_autoterm_t" + std::to_string(threads), "wrong output vector size");
                continue;
            }

            for (size_t i = 0; i < levels.size(); ++i)
            {
                std::ostringstream name;
                name << "exact_autoterm_level" << levels[i] << "_t" << threads;
                checkExactMatch(name.str(), optOuts[i], refOuts[i], optCounts[i], refNexts[i]);
            }
        }
    }

    void testApplyBlurExactness(const cv::Mat &img)
    {
        cv::Mat ref;
        int refNext = HHTSBaseline::hhts(img, ref, 500, 0.0, 32, 64,
                                         HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB,
                                         true);

        for (int threads : {1, 0, 8})
        {
            cv::Mat opt;
            int optCount = HHTS::hhts(img, opt, 500, 0.0, 32, 64,
                                      HHTS::RGB | HHTS::HSV | HHTS::LAB,
                                      true, cv::noArray(), threads);

            checkExactMatch("exact_applyBlur_t" + std::to_string(threads), opt, ref, optCount, refNext);
        }
    }

    void testIndividualColorSpaces(const cv::Mat &img)
    {
        struct SpaceCase
        {
            const char *name;
            int optFlags;
            int refFlags;
        };
        const std::vector<SpaceCase> cases = {
            {"RGB", HHTS::RGB, HHTSBaseline::RGB},
            {"HSV", HHTS::HSV, HHTSBaseline::HSV},
            {"LAB", HHTS::LAB, HHTSBaseline::LAB},
            {"RGB_LAB", HHTS::RGB | HHTS::LAB, HHTSBaseline::RGB | HHTSBaseline::LAB},
        };

        for (const auto &c : cases)
        {
            cv::Mat ref;
            int refNext = HHTSBaseline::hhts(img, ref, 300, 0.0, 32, 64, c.refFlags, false);

            for (int threads : {1, 8})
            {
                cv::Mat opt;
                int optCount = HHTS::hhts(img, opt, 300, 0.0, 32, 64, c.optFlags, false, cv::noArray(), threads);
                std::ostringstream name;
                name << "exact_colorspace_" << c.name << "_t" << threads;
                checkExactMatch(name.str(), opt, ref, optCount, refNext);
            }
        }
    }

    void testPreLabelsExactnessAndImmutability(const cv::Mat &img)
    {
        // Build a 4x4 grid of 1-based pre-labels (labels 1..16)
        cv::Mat preLabels(img.size(), CV_32SC1);
        const int gridRows = 4;
        const int gridCols = 4;
        for (int y = 0; y < img.rows; ++y)
        {
            int gy = std::min(gridRows - 1, (y * gridRows) / img.rows);
            int *row = preLabels.ptr<int>(y);
            for (int x = 0; x < img.cols; ++x)
            {
                int gx = std::min(gridCols - 1, (x * gridCols) / img.cols);
                row[x] = gy * gridCols + gx + 1;
            }
        }

        cv::Mat preLabelsSnapshot = preLabels.clone();

        // Baseline mutates preLabels in-place, so pass a clone to baseline
        cv::Mat ref;
        cv::Mat preLabelsForRef = preLabels.clone();
        int refNext = HHTSBaseline::hhts(img, ref, 300, 0.0, 32, 64,
                                         HHTSBaseline::RGB | HHTSBaseline::HSV | HHTSBaseline::LAB,
                                         false, preLabelsForRef);

        for (int threads : {1, 0, 8})
        {
            cv::Mat opt;
            int optCount = HHTS::hhts(img, opt, 300, 0.0, 32, 64,
                                      HHTS::RGB | HHTS::HSV | HHTS::LAB,
                                      false, preLabels, threads);

            checkExactMatch("exact_prelabels_t" + std::to_string(threads), opt, ref, optCount, refNext);

            // Verify preLabels was NOT mutated
            cv::Mat diff;
            cv::compare(preLabels, preLabelsSnapshot, diff, cv::CMP_NE);
            if (cv::countNonZero(diff) == 0)
            {
                reportPass("prelabels_immutable_t" + std::to_string(threads));
            }
            else
            {
                reportFail("prelabels_immutable_t" + std::to_string(threads), "preLabels was mutated!");
            }
        }
    }

    void testEdgeCasesAndValidation(const cv::Mat &img)
    {
        // 1. Empty Mat
        expectThrowsInvalidArg("validate_empty_mat", []() {
            cv::Mat empty, out;
            HHTS::hhts(empty, out, 100);
        });

        // 2. Wrong image type (grayscale CV_8UC1 and float CV_32FC3)
        expectThrowsInvalidArg("validate_wrong_type_8UC1", []() {
            cv::Mat gray(64, 64, CV_8UC1, cv::Scalar(128));
            cv::Mat out;
            HHTS::hhts(gray, out, 10);
        });
        expectThrowsInvalidArg("validate_wrong_type_32FC3", []() {
            cv::Mat fimg(64, 64, CV_32FC3, cv::Scalar(0.5f, 0.5f, 0.5f));
            cv::Mat out;
            HHTS::hhts(fimg, out, 10);
        });

        // 3. Invalid histogramBins
        expectThrowsInvalidArg("validate_bins_1", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 1);
        });
        expectThrowsInvalidArg("validate_bins_0", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 0);
        });

        // 4. Invalid minSegmentSize
        expectThrowsInvalidArg("validate_minSize_0", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 0);
        });
        expectThrowsInvalidArg("validate_minSize_neg", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, -10);
        });

        // 5. Invalid colorChannels
        expectThrowsInvalidArg("validate_channels_0", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 64, 0);
        });
        expectThrowsInvalidArg("validate_channels_unknown", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 64, 8);
        });

        // 6. Invalid numThreads
        expectThrowsInvalidArg("validate_threads_neg", [&]() {
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 64, HHTS::RGB, false, cv::noArray(), -1);
        });

        // 7. Invalid preLabels (wrong size / wrong type)
        expectThrowsInvalidArg("validate_prelabels_wrong_size", [&]() {
            cv::Mat badPre(10, 10, CV_32SC1, cv::Scalar(1));
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 64, HHTS::RGB, false, badPre);
        });
        expectThrowsInvalidArg("validate_prelabels_wrong_type", [&]() {
            cv::Mat badPre(img.size(), CV_8UC1, cv::Scalar(1));
            cv::Mat out;
            HHTS::hhts(img, out, 100, 0.0, 32, 64, HHTS::RGB, false, badPre);
        });

        // 8. Empty superpixels vector -> returns {} cleanly
        {
            std::vector<cv::Mat> outs;
            std::vector<int> counts = HHTS::hhts(img, outs, std::vector<int>{});
            if (counts.empty() && outs.empty())
            {
                reportPass("edge_empty_superpixels");
            }
            else
            {
                reportFail("edge_empty_superpixels", "expected empty outputs and counts");
            }
        }

        // 9. Uniform image (all identical pixels -> 1 label, no div-by-zero)
        {
            cv::Mat uniform(100, 100, CV_8UC3, cv::Scalar(42, 128, 200));
            cv::Mat out;
            int count = HHTS::hhts(uniform, out, 100, 0.0, 32, 64,
                                   HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 4);
            double minV = 0.0, maxV = 0.0;
            cv::minMaxLoc(out, &minV, &maxV);
            if (count == 1 && static_cast<int>(minV) == 1 && static_cast<int>(maxV) == 1)
            {
                reportPass("edge_uniform_image");
            }
            else
            {
                reportFail("edge_uniform_image", "expected single label 1");
            }
        }

        // 10. Tiny image (smaller than minSegmentSize -> 1 label)
        {
            cv::Mat tiny(8, 8, CV_8UC3);
            cv::randu(tiny, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
            cv::Mat out;
            int count = HHTS::hhts(tiny, out, 50, 0.0, 32, 64,
                                   HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 4);
            double minV = 0.0, maxV = 0.0;
            cv::minMaxLoc(out, &minV, &maxV);
            if (count == 1 && static_cast<int>(minV) == 1 && static_cast<int>(maxV) == 1)
            {
                reportPass("edge_tiny_image");
            }
            else
            {
                reportFail("edge_tiny_image", "expected single label 1");
            }
        }
    }

    void testMultiThreadDeterminism(const cv::Mat &img)
    {
        const int runs = 5;
        cv::Mat firstSingle;
        int firstCount = HHTS::hhts(img, firstSingle, 500, 0.0, 32, 64,
                                    HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 8);

        bool allEqual = true;
        for (int r = 1; r < runs; ++r)
        {
            cv::Mat cur;
            int count = HHTS::hhts(img, cur, 500, 0.0, 32, 64,
                                   HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 8);
            cv::Mat diff;
            cv::compare(cur, firstSingle, diff, cv::CMP_NE);
            if (count != firstCount || cv::countNonZero(diff) != 0)
            {
                allEqual = false;
                break;
            }
        }
        if (allEqual)
        {
            reportPass("determinism_mt_single_level_5runs");
        }
        else
        {
            reportFail("determinism_mt_single_level_5runs", "outputs differed across repeated runs");
        }

        // Auto-termination determinism across repeated runs
        std::vector<cv::Mat> firstAuto;
        std::vector<int> firstAutoCounts = HHTS::hhts(
            img, firstAuto, std::vector<int>{-1}, 0.0, 32, 64,
            HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 8);

        bool autoEqual = true;
        for (int r = 1; r < runs; ++r)
        {
            std::vector<cv::Mat> cur;
            std::vector<int> counts = HHTS::hhts(
                img, cur, std::vector<int>{-1}, 0.0, 32, 64,
                HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 8);
            cv::Mat diff;
            cv::compare(cur[0], firstAuto[0], diff, cv::CMP_NE);
            if (counts != firstAutoCounts || cv::countNonZero(diff) != 0)
            {
                autoEqual = false;
                break;
            }
        }
        if (autoEqual)
        {
            reportPass("determinism_mt_autoterm_5runs");
        }
        else
        {
            reportFail("determinism_mt_autoterm_5runs", "auto-termination outputs differed across repeated runs");
        }
    }

    void testBatchCorrectness(const cv::Mat &img)
    {
        // Empty batch
        {
            std::vector<cv::Mat> emptyIn, emptyOut;
            std::vector<int> counts = HHTS::hhtsBatch(emptyIn, emptyOut, 100);
            if (counts.empty() && emptyOut.empty())
            {
                reportPass("batch_empty");
            }
            else
            {
                reportFail("batch_empty", "expected empty outputs for empty batch");
            }
        }

        // Mismatched preLabels size throws
        expectThrowsInvalidArg("batch_mismatched_prelabels", [&]() {
            std::vector<cv::Mat> imgs = {img, img};
            std::vector<cv::Mat> pre = {cv::Mat(img.size(), CV_32SC1, cv::Scalar(1))};
            std::vector<cv::Mat> outs;
            HHTS::hhtsBatch(imgs, outs, 100, 0.0, 32, 64, HHTS::RGB, false, pre);
        });

        // Build diverse batch of 4 images
        cv::Mat flippedH, flippedV, resized;
        cv::flip(img, flippedH, 1);
        cv::flip(img, flippedV, 0);
        cv::resize(img, resized, cv::Size(320, 240));
        std::vector<cv::Mat> batch = {img, flippedH, flippedV, resized};

        // Compute single-image references
        std::vector<cv::Mat> expectedOuts(batch.size());
        std::vector<int> expectedCounts(batch.size());
        for (size_t i = 0; i < batch.size(); ++i)
        {
            expectedCounts[i] = HHTS::hhts(batch[i], expectedOuts[i], 300, 0.0, 32, 64,
                                           HHTS::RGB | HHTS::HSV | HHTS::LAB, false, cv::noArray(), 1);
        }

        for (int threads : {1, 0, 8})
        {
            std::vector<cv::Mat> batchOuts;
            std::vector<int> batchCounts = HHTS::hhtsBatch(
                batch, batchOuts, 300, 0.0, 32, 64,
                HHTS::RGB | HHTS::HSV | HHTS::LAB, false, {}, threads);

            if (batchOuts.size() != batch.size() || batchCounts.size() != batch.size())
            {
                reportFail("batch_correctness_t" + std::to_string(threads), "wrong batch output size");
                continue;
            }

            bool ok = true;
            for (size_t i = 0; i < batch.size(); ++i)
            {
                cv::Mat diff;
                cv::compare(batchOuts[i], expectedOuts[i], diff, cv::CMP_NE);
                if (batchCounts[i] != expectedCounts[i] || cv::countNonZero(diff) != 0)
                {
                    ok = false;
                    reportFail("batch_correctness_t" + std::to_string(threads),
                               "mismatch on batch image " + std::to_string(i));
                    break;
                }
            }
            if (ok)
            {
                reportPass("batch_correctness_t" + std::to_string(threads));
            }
        }
    }
} // namespace

int main()
{
    const std::string samplePath = HHTS_SAMPLE_IMAGE;
    cv::Mat img = cv::imread(samplePath, cv::IMREAD_COLOR);
    if (img.empty())
    {
        std::cerr << "ERROR: Failed to load sample image: " << samplePath << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "Running HHTS test suite on " << samplePath
              << " (" << img.cols << "x" << img.rows << ")\n";

    testSingleLevelExactness(img);
    testMultiLevelExactness(img);
    testAutoTerminationExactness(img);
    testApplyBlurExactness(img);
    testIndividualColorSpaces(img);
    testPreLabelsExactnessAndImmutability(img);
    testEdgeCasesAndValidation(img);
    testMultiThreadDeterminism(img);
    testBatchCorrectness(img);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
