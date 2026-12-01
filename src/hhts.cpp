// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include "hhts/hhts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace HHTS
{
    namespace
    {
        constexpr int kMaxChannels = 9;

        // ---------------------------------------------------------------------
        // Lightweight reusable thread pool for portable C++17 parallelism
        // ---------------------------------------------------------------------
        class ThreadPool
        {
        public:
            explicit ThreadPool(unsigned numWorkers)
            {
                workers_.reserve(numWorkers);
                for (unsigned i = 0; i < numWorkers; ++i)
                {
                    workers_.emplace_back([this]() { workerLoop(); });
                }
            }

            ~ThreadPool()
            {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    stop_ = true;
                }
                cv_.notify_all();
                for (auto &t : workers_)
                {
                    if (t.joinable())
                    {
                        t.join();
                    }
                }
            }

            unsigned size() const noexcept
            {
                return static_cast<unsigned>(workers_.size());
            }

            // Execute fn(i) for i in [0, count) using up to maxThreads (including caller thread).
            template <typename Fn>
            void parallelFor(int count, int maxThreads, Fn &&fn)
            {
                if (count <= 0)
                {
                    return;
                }
                if (count == 1 || maxThreads <= 1 || workers_.empty())
                {
                    for (int i = 0; i < count; ++i)
                    {
                        fn(i);
                    }
                    return;
                }

                const int activeWorkers = std::min({count - 1, maxThreads - 1, static_cast<int>(workers_.size())});
                std::atomic<int> nextIdx{0};
                int remaining = activeWorkers;
                std::mutex doneMutex;
                std::condition_variable doneCv;
                std::exception_ptr firstException = nullptr;
                std::mutex excMutex;

                auto runLoop = [&]()
                {
                    while (true)
                    {
                        const int idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= count)
                        {
                            break;
                        }
                        try
                        {
                            fn(idx);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(excMutex);
                            if (!firstException)
                            {
                                firstException = std::current_exception();
                            }
                        }
                    }
                };

                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (int w = 0; w < activeWorkers; ++w)
                    {
                        tasks_.push([&runLoop, &remaining, &doneMutex, &doneCv]()
                                    {
                                        runLoop();
                                        std::lock_guard<std::mutex> lk(doneMutex);
                                        if (--remaining == 0)
                                        {
                                            doneCv.notify_one();
                                        }
                                    });
                    }
                }
                cv_.notify_all();

                // Caller thread participates as worker 0
                runLoop();

                {
                    std::unique_lock<std::mutex> lk(doneMutex);
                    doneCv.wait(lk, [&]() { return remaining == 0; });
                }

                if (firstException)
                {
                    std::rethrow_exception(firstException);
                }
            }

        private:
            void workerLoop()
            {
                while (true)
                {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(mutex_);
                        cv_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
                        if (stop_ && tasks_.empty())
                        {
                            return;
                        }
                        task = std::move(tasks_.front());
                        tasks_.pop();
                    }
                    task();
                }
            }

            std::vector<std::thread> workers_;
            std::queue<std::function<void()>> tasks_;
            std::mutex mutex_;
            std::condition_variable cv_;
            bool stop_ = false;
        };

        ThreadPool &getGlobalPool()
        {
            static ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));
            return pool;
        }

        int resolveThreadCount(int numThreads)
        {
            if (numThreads < 0)
            {
                throw std::invalid_argument("HHTS: numThreads must be >= 0");
            }
            if (numThreads == 0)
            {
                return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
            }
            return numThreads;
        }

        // ---------------------------------------------------------------------
        // Internal data structures
        // ---------------------------------------------------------------------
        struct ChannelInfo
        {
            int minVal = 255;
            int maxVal = 0;
            int width = 0;
            double splitCriteria = -1.0;
        };

        struct ChannelAccum
        {
            uint8_t minVal = 255;
            uint8_t maxVal = 0;
            uint64_t sum = 0;
            uint64_t sumSq = 0;
        };

        struct Segment
        {
            int id = 0;
            cv::Rect bbox;
            int size = 0;
            int childMinSize = 64;
            int numChannels = 0;
            std::array<ChannelInfo, kMaxChannels> channelInfos{};
            double splitCriteria = -1.0;
            int splitChannel = -1;

            bool isSizeSplittable() const noexcept
            {
                return (size / 2) >= childMinSize;
            }

            bool isSplittable(double splitThreshold) const noexcept
            {
                return isSizeSplittable() && splitCriteria > splitThreshold;
            }

            void finalizeStats(const std::array<ChannelAccum, kMaxChannels> &acc, int nChannels) noexcept
            {
                numChannels = nChannels;
                splitCriteria = -1.0;
                splitChannel = -1;
                if (!isSizeSplittable() || size <= 0)
                {
                    return;
                }

                const double n = static_cast<double>(size);
                const double invN = 1.0 / n;
                const double sizeSq = n * n;

                for (int c = 0; c < nChannels; ++c)
                {
                    ChannelInfo &ci = channelInfos[c];
                    ci.minVal = acc[c].minVal;
                    ci.maxVal = acc[c].maxVal;
                    ci.width = ci.maxVal - ci.minVal;
                    if (ci.width < 2)
                    {
                        ci.splitCriteria = -1.0;
                        continue;
                    }
                    const double mean = static_cast<double>(acc[c].sum) * invN;
                    const double var = static_cast<double>(acc[c].sumSq) * invN - mean * mean;
                    const double stdDev = (var > 0.0) ? std::sqrt(var) : 0.0;
                    ci.splitCriteria = stdDev * sizeSq;

                    if (ci.splitCriteria > splitCriteria)
                    {
                        splitCriteria = ci.splitCriteria;
                        splitChannel = c;
                    }
                }
            }

            void invalidateCurrentChannel() noexcept
            {
                if (splitChannel >= 0 && splitChannel < numChannels)
                {
                    channelInfos[splitChannel].splitCriteria = -1.0;
                }
                splitCriteria = -1.0;
                splitChannel = -1;
                for (int c = 0; c < numChannels; ++c)
                {
                    if (channelInfos[c].splitCriteria > splitCriteria)
                    {
                        splitCriteria = channelInfos[c].splitCriteria;
                        splitChannel = c;
                    }
                }
            }
        };

        // Higher splitCriteria has higher priority; deterministic tie-break by smaller id.
        struct SegmentCompare
        {
            bool operator()(const Segment &a, const Segment &b) const noexcept
            {
                if (a.splitCriteria != b.splitCriteria)
                {
                    return a.splitCriteria < b.splitCriteria;
                }
                return a.id > b.id;
            }
        };

        // Reusable per-worker scratch buffers for zero-allocation splits.
        struct SplitScratch
        {
            std::vector<int32_t> ufParent;
            std::vector<int32_t> ufSize;
            std::vector<uint8_t> ufSide; // 0 = outside segment, 1 = low, 2 = high
            std::vector<uint8_t> rawFlood;
            std::vector<int32_t> bfsQueue;
            std::vector<int32_t> lowSeeds;
            std::vector<int32_t> highSeeds;
            std::vector<int32_t> rootList;
        };

        struct ChildDraft
        {
            cv::Rect bbox;
            int size = 0;
            std::array<ChannelAccum, kMaxChannels> acc{};
            std::vector<int32_t> pixels; // flat image indices (y * imgW + x)
        };

        struct SplitResult
        {
            bool interrupted = false;
            Segment updatedSegment; // used when interrupted == true
            std::vector<ChildDraft> children;
        };

        // ---------------------------------------------------------------------
        // Validation
        // ---------------------------------------------------------------------
        void validateInputs(const cv::Mat &image,
                            double /*splitThreshold*/,
                            int histogramBins,
                            int minSegmentSize,
                            int colorChannels,
                            const cv::Mat &preLabels,
                            int numThreads)
        {
            if (image.empty())
            {
                throw std::invalid_argument("HHTS: input image is empty");
            }
            if (image.type() != CV_8UC3)
            {
                throw std::invalid_argument("HHTS: input image must be CV_8UC3");
            }
            constexpr int validMask = RGB | HSV | LAB;
            if (colorChannels <= 0 || (colorChannels & ~validMask) != 0)
            {
                throw std::invalid_argument("HHTS: colorChannels must be a non-empty combination of RGB, HSV, LAB");
            }
            if (histogramBins < 2)
            {
                throw std::invalid_argument("HHTS: histogramBins must be >= 2");
            }
            if (minSegmentSize < 1)
            {
                throw std::invalid_argument("HHTS: minSegmentSize must be >= 1");
            }
            if (numThreads < 0)
            {
                throw std::invalid_argument("HHTS: numThreads must be >= 0");
            }
            if (!preLabels.empty())
            {
                if (preLabels.size() != image.size())
                {
                    throw std::invalid_argument("HHTS: preLabels size must match image size");
                }
                if (preLabels.type() != CV_32SC1)
                {
                    throw std::invalid_argument("HHTS: preLabels must be CV_32SC1");
                }
            }
        }

        // ---------------------------------------------------------------------
        // Channel extraction (planar + packed interleaved)
        // ---------------------------------------------------------------------
        struct ChannelData
        {
            int numChannels = 0;
            std::vector<cv::Mat> planar;         // numChannels x CV_8UC1 (contiguous)
            std::vector<uint8_t> packed;         // H * W * numChannels interleaved
        };

        ChannelData extractChannels(const cv::Mat &image, int colorChannels, bool applyBlur, int numThreads)
        {
            struct SpaceTask
            {
                int flag;
                int slotStart;
            };
            std::vector<SpaceTask> tasks;
            int totalChannels = 0;
            if (colorChannels & RGB)
            {
                tasks.push_back({RGB, totalChannels});
                totalChannels += 3;
            }
            if (colorChannels & HSV)
            {
                tasks.push_back({HSV, totalChannels});
                totalChannels += 3;
            }
            if (colorChannels & LAB)
            {
                tasks.push_back({LAB, totalChannels});
                totalChannels += 3;
            }

            ChannelData data;
            data.numChannels = totalChannels;
            data.planar.resize(totalChannels);

            auto runSpace = [&](int taskIdx)
            {
                const int flag = tasks[taskIdx].flag;
                const int slot = tasks[taskIdx].slotStart;
                cv::Mat img;
                if (flag == RGB)
                {
                    if (applyBlur)
                    {
                        cv::GaussianBlur(image, img, cv::Size(3, 3), 0, 0);
                    }
                    else
                    {
                        img = image;
                    }
                    cv::Mat chs[3];
                    cv::split(img, chs);
                    // Preserve exact baseline order: R, G, B
                    data.planar[slot + 0] = chs[2].isContinuous() ? chs[2] : chs[2].clone();
                    data.planar[slot + 1] = chs[1].isContinuous() ? chs[1] : chs[1].clone();
                    data.planar[slot + 2] = chs[0].isContinuous() ? chs[0] : chs[0].clone();
                }
                else if (flag == HSV)
                {
                    cv::cvtColor(image, img, cv::COLOR_BGR2HSV);
                    if (applyBlur)
                    {
                        cv::GaussianBlur(img, img, cv::Size(3, 3), 0, 0);
                    }
                    cv::Mat chs[3];
                    cv::split(img, chs);
                    data.planar[slot + 0] = chs[0].isContinuous() ? chs[0] : chs[0].clone();
                    data.planar[slot + 1] = chs[1].isContinuous() ? chs[1] : chs[1].clone();
                    data.planar[slot + 2] = chs[2].isContinuous() ? chs[2] : chs[2].clone();
                }
                else // LAB
                {
                    cv::cvtColor(image, img, cv::COLOR_BGR2Lab);
                    if (applyBlur)
                    {
                        cv::GaussianBlur(img, img, cv::Size(3, 3), 0, 0);
                    }
                    cv::Mat chs[3];
                    cv::split(img, chs);
                    data.planar[slot + 0] = chs[0].isContinuous() ? chs[0] : chs[0].clone();
                    data.planar[slot + 1] = chs[1].isContinuous() ? chs[1] : chs[1].clone();
                    data.planar[slot + 2] = chs[2].isContinuous() ? chs[2] : chs[2].clone();
                }
            };

            if (numThreads > 1 && tasks.size() > 1)
            {
                getGlobalPool().parallelFor(static_cast<int>(tasks.size()), numThreads, runSpace);
            }
            else
            {
                for (int i = 0; i < static_cast<int>(tasks.size()); ++i)
                {
                    runSpace(i);
                }
            }

            // Pack planar channels into interleaved buffer for single-cache-line 9-channel stats
            const int rows = image.rows;
            const int cols = image.cols;
            const int C = totalChannels;
            data.packed.resize(static_cast<size_t>(rows) * cols * C);

            std::array<const uint8_t *, kMaxChannels> ptrs{};
            for (int c = 0; c < C; ++c)
            {
                ptrs[c] = data.planar[c].ptr<uint8_t>(0);
            }

            auto packRows = [&](int stripeIdx, int numStripes)
            {
                const int yStart = (rows * stripeIdx) / numStripes;
                const int yEnd = (rows * (stripeIdx + 1)) / numStripes;
                const size_t pixStart = static_cast<size_t>(yStart) * cols;
                const size_t pixEnd = static_cast<size_t>(yEnd) * cols;
                uint8_t *dst = data.packed.data() + pixStart * C;
                for (size_t p = pixStart; p < pixEnd; ++p)
                {
                    for (int c = 0; c < C; ++c)
                    {
                        dst[c] = ptrs[c][p];
                    }
                    dst += C;
                }
            };

            const int numStripes = (numThreads > 1 && rows * cols >= 65536) ? std::min(numThreads, 8) : 1;
            if (numStripes > 1)
            {
                getGlobalPool().parallelFor(numStripes, numStripes,
                                            [&](int s) { packRows(s, numStripes); });
            }
            else
            {
                packRows(0, 1);
            }

            return data;
        }

        // ---------------------------------------------------------------------
        // Stack-based histogram threshold selection (bit-exact to baseline)
        // ---------------------------------------------------------------------
        int computeChannelThreshold(const uint8_t *channelData,
                                    const int32_t *labelsData,
                                    int imgW,
                                    const cv::Rect &bbox,
                                    int segId,
                                    const ChannelInfo &channelInfo,
                                    int histogramBins) noexcept
        {
            const int channelBins = std::min(histogramBins, channelInfo.width);
            const int minV = channelInfo.minVal;
            const int maxV = channelInfo.maxVal;

            // Exact same bin mapping as OpenCV cv::calcHist for CV_8U
            int valToBin[256];
            const double a = static_cast<double>(channelBins) / static_cast<double>(maxV + 1 - minV);
            const double bOff = -a * static_cast<double>(minV);
            for (int v = minV; v <= maxV; ++v)
            {
                int bin = static_cast<int>(std::floor(v * a + bOff));
                if (bin < 0)
                {
                    bin = 0;
                }
                else if (bin >= channelBins)
                {
                    bin = channelBins - 1;
                }
                valToBin[v] = bin;
            }

            uint32_t histInt[256] = {};
            const int x0 = bbox.x;
            const int y0 = bbox.y;
            const int x1 = x0 + bbox.width;
            const int y1 = y0 + bbox.height;

            for (int y = y0; y < y1; ++y)
            {
                const int rowOff = y * imgW;
                const int32_t *lRow = labelsData + rowOff;
                const uint8_t *cRow = channelData + rowOff;
                for (int x = x0; x < x1; ++x)
                {
                    if (lRow[x] == segId)
                    {
                        ++histInt[valToBin[cRow[x]]];
                    }
                }
            }

            float hist[256];
            float cum[256];
            float running = 0.0f;
            for (int b = 0; b < channelBins; ++b)
            {
                hist[b] = static_cast<float>(histInt[b]);
                running += hist[b];
                cum[b] = running;
            }

            const int totalCount = static_cast<int>(cum[channelBins - 1]);
            const int mean = totalCount / 2;

            float bestResp = -std::numeric_limits<float>::infinity();
            int bestBin = 0;

            for (int b = 0; b < channelBins; ++b)
            {
                // 1D Laplacian [1, -2, 1] with BORDER_REPLICATE
                const float left = (b > 0) ? hist[b - 1] : hist[0];
                const float center = hist[b];
                const float right = (b + 1 < channelBins) ? hist[b + 1] : hist[channelBins - 1];
                const float lap = left - 2.0f * center + right;

                float weight = 1.0f;
                if (mean > 0)
                {
                    const float val = cum[b];
                    const float ratio = (static_cast<float>(mean) - val) / static_cast<float>(mean) * 2.0f;
                    const double r2 = static_cast<double>(ratio) * static_cast<double>(ratio);
                    weight = static_cast<float>(1.0 / (r2 * r2 + 1.0));
                }

                const float resp = lap * weight;
                if (resp > bestResp)
                {
                    bestResp = resp;
                    bestBin = b;
                }
            }

            // histogramBinToThreshold
            const double threshD =
                static_cast<double>(minV) +
                0.5 * (((static_cast<double>(maxV - minV + 1) * (2.0 * bestBin + 1.0) / static_cast<double>(channelBins)) - 1.0));
            return static_cast<int>(threshD);
        }

        // ---------------------------------------------------------------------
        // Union-Find helpers for ROI-scoped single-pass 4-connected CCL
        // ---------------------------------------------------------------------
        inline int32_t ufFind(int32_t *parent, int32_t x) noexcept
        {
            int32_t root = x;
            while (parent[root] != root)
            {
                root = parent[root];
            }
            while (parent[x] != root)
            {
                int32_t next = parent[x];
                parent[x] = root;
                x = next;
            }
            return root;
        }

        inline int32_t ufUnion(int32_t *parent, int32_t *sz, int32_t a, int32_t b) noexcept
        {
            int32_t ra = ufFind(parent, a);
            int32_t rb = ufFind(parent, b);
            if (ra == rb)
            {
                return ra;
            }
            // Keep smaller raster index as root so component ordering matches raster order
            if (ra > rb)
            {
                std::swap(ra, rb);
            }
            parent[rb] = ra;
            sz[ra] += sz[rb];
            return ra;
        }

        // ---------------------------------------------------------------------
        // Pure read-only segment split (thread-safe on disjoint segments)
        // ---------------------------------------------------------------------
        SplitResult computeSegmentSplit(const Segment &seg,
                                        const ChannelData &channels,
                                        const cv::Mat &labels,
                                        int histogramBins,
                                        SplitScratch &scratch)
        {
            SplitResult result;
            const int imgW = labels.cols;
            const int32_t *labelsData = labels.ptr<int32_t>(0);
            const uint8_t *channelData = channels.planar[seg.splitChannel].ptr<uint8_t>(0);
            const uint8_t *packedData = channels.packed.data();
            const int C = channels.numChannels;

            const int thresholdValue = computeChannelThreshold(
                channelData, labelsData, imgW, seg.bbox, seg.id,
                seg.channelInfos[seg.splitChannel], histogramBins);

            const int bw = seg.bbox.width;
            const int bh = seg.bbox.height;
            const int bx0 = seg.bbox.x;
            const int by0 = seg.bbox.y;
            const int roiArea = bw * bh;

            scratch.ufParent.resize(roiArea);
            scratch.ufSize.resize(roiArea);
            scratch.ufSide.resize(roiArea);

            int32_t *ufParent = scratch.ufParent.data();
            int32_t *ufSize = scratch.ufSize.data();
            uint8_t *ufSide = scratch.ufSide.data();

            // Pass 1: Single-pass 4-connected Union-Find on bbox for both LOW (<= thresh) and HIGH (> thresh)
            for (int ry = 0; ry < bh; ++ry)
            {
                const int imgRow = (by0 + ry) * imgW + bx0;
                const int32_t *lRow = labelsData + imgRow;
                const uint8_t *cRow = channelData + imgRow;
                const int roiRow = ry * bw;

                for (int rx = 0; rx < bw; ++rx)
                {
                    const int idx = roiRow + rx;
                    if (lRow[rx] != seg.id)
                    {
                        ufSide[idx] = 0;
                        ufParent[idx] = -1;
                        ufSize[idx] = 0;
                        continue;
                    }

                    const uint8_t side = (cRow[rx] <= thresholdValue) ? 1 : 2;
                    ufSide[idx] = side;
                    ufParent[idx] = idx;
                    ufSize[idx] = 1;

                    int32_t curRoot = idx;
                    if (rx > 0 && ufSide[idx - 1] == side)
                    {
                        curRoot = ufUnion(ufParent, ufSize, curRoot, idx - 1);
                    }
                    if (ry > 0 && ufSide[idx - bw] == side)
                    {
                        curRoot = ufUnion(ufParent, ufSize, curRoot, idx - bw);
                    }
                }
            }

            // Pass 2: Classify roots and populate rawFlood (0=outside, 2=large low, 3=small, 4=large high)
            scratch.rawFlood.resize(roiArea);
            scratch.lowSeeds.clear();
            scratch.highSeeds.clear();
            uint8_t *rawFlood = scratch.rawFlood.data();

            bool hasLow = false;
            bool hasHigh = false;

            for (int idx = 0; idx < roiArea; ++idx)
            {
                const uint8_t side = ufSide[idx];
                if (side == 0)
                {
                    rawFlood[idx] = 0;
                    continue;
                }
                const int32_t root = ufFind(ufParent, idx);
                const int32_t area = ufSize[root];
                if (area < seg.childMinSize)
                {
                    rawFlood[idx] = 3;
                }
                else if (side == 1)
                {
                    rawFlood[idx] = 2;
                    if (idx == root)
                    {
                        scratch.lowSeeds.push_back(idx);
                        hasLow = true;
                    }
                }
                else
                {
                    rawFlood[idx] = 4;
                    if (idx == root)
                    {
                        scratch.highSeeds.push_back(idx);
                        hasHigh = true;
                    }
                }
            }

            if (!hasLow || !hasHigh)
            {
                result.interrupted = true;
                result.updatedSegment = seg;
                result.updatedSegment.invalidateCurrentChannel();
                return result;
            }

            // Pass 3: BFS flood fill from all lowSeeds first, then all highSeeds (exact baseline priority)
            // Simultaneously builds child bbox, pixel list, and 9-channel stats!
            auto floodFromSeeds = [&](const std::vector<int32_t> &seeds)
            {
                for (int32_t seed : seeds)
                {
                    const uint8_t seedVal = rawFlood[seed];
                    if (seedVal == 0)
                    {
                        continue; // already merged via a small-component bridge
                    }

                    ChildDraft child;
                    int minX = bx0 + (seed % bw);
                    int maxX = minX;
                    int minY = by0 + (seed / bw);
                    int maxY = minY;

                    scratch.bfsQueue.clear();
                    scratch.bfsQueue.push_back(seed);
                    rawFlood[seed] = 0;

                    size_t qHead = 0;
                    while (qHead < scratch.bfsQueue.size())
                    {
                        const int32_t cur = scratch.bfsQueue[qHead++];
                        const int rx = cur % bw;
                        const int ry = cur / bw;
                        const int gx = bx0 + rx;
                        const int gy = by0 + ry;

                        if (gx < minX) minX = gx;
                        if (gx > maxX) maxX = gx;
                        if (gy < minY) minY = gy;
                        if (gy > maxY) maxY = gy;

                        const int32_t flatIdx = gy * imgW + gx;
                        child.pixels.push_back(flatIdx);

                        // Accumulate all C channels in one contiguous cache-line read
                        const uint8_t *px = packedData + static_cast<size_t>(flatIdx) * C;
                        for (int c = 0; c < C; ++c)
                        {
                            const uint8_t v = px[c];
                            ChannelAccum &a = child.acc[c];
                            if (v < a.minVal) a.minVal = v;
                            if (v > a.maxVal) a.maxVal = v;
                            a.sum += v;
                            a.sumSq += static_cast<uint64_t>(v) * v;
                        }

                        // 4-connected neighbors: accept seedVal (2 or 4) or 3 (small component)
                        if (rx > 0)
                        {
                            const int32_t nb = cur - 1;
                            const uint8_t nv = rawFlood[nb];
                            if (nv == seedVal || nv == 3)
                            {
                                rawFlood[nb] = 0;
                                scratch.bfsQueue.push_back(nb);
                            }
                        }
                        if (rx + 1 < bw)
                        {
                            const int32_t nb = cur + 1;
                            const uint8_t nv = rawFlood[nb];
                            if (nv == seedVal || nv == 3)
                            {
                                rawFlood[nb] = 0;
                                scratch.bfsQueue.push_back(nb);
                            }
                        }
                        if (ry > 0)
                        {
                            const int32_t nb = cur - bw;
                            const uint8_t nv = rawFlood[nb];
                            if (nv == seedVal || nv == 3)
                            {
                                rawFlood[nb] = 0;
                                scratch.bfsQueue.push_back(nb);
                            }
                        }
                        if (ry + 1 < bh)
                        {
                            const int32_t nb = cur + bw;
                            const uint8_t nv = rawFlood[nb];
                            if (nv == seedVal || nv == 3)
                            {
                                rawFlood[nb] = 0;
                                scratch.bfsQueue.push_back(nb);
                            }
                        }
                    }

                    child.size = static_cast<int>(child.pixels.size());
                    child.bbox = cv::Rect(minX, minY, maxX - minX + 1, maxY - minY + 1);
                    result.children.push_back(std::move(child));
                }
            };

            floodFromSeeds(scratch.lowSeeds);
            floodFromSeeds(scratch.highSeeds);
            return result;
        }

        // ---------------------------------------------------------------------
        // O(N) initialization from empty or provided preLabels (non-mutating!)
        // ---------------------------------------------------------------------
        void initializeSegments(const ChannelData &channels,
                                const cv::Mat &preLabels,
                                const cv::Size &size,
                                int minSegmentSize,
                                double splitThreshold,
                                cv::Mat &labels,
                                int &nextLabel,
                                std::priority_queue<Segment, std::vector<Segment>, SegmentCompare> &pq,
                                int numThreads)
        {
            const int rows = size.height;
            const int cols = size.width;
            const int totalPixels = rows * cols;
            const int C = channels.numChannels;
            const uint8_t *packedData = channels.packed.data();

            labels = cv::Mat::zeros(size, CV_32SC1);
            int32_t *labelsData = labels.ptr<int32_t>(0);

            if (preLabels.empty())
            {
                // Single segment covering entire image: ID = 1
                const int segId = nextLabel++;
                labels.setTo(segId);

                Segment seg;
                seg.id = segId;
                seg.bbox = cv::Rect(0, 0, cols, rows);
                seg.size = totalPixels;
                seg.childMinSize = minSegmentSize;

                std::array<ChannelAccum, kMaxChannels> totalAcc{};
                const int stripes = (numThreads > 1 && totalPixels >= 65536) ? std::min(numThreads, 8) : 1;
                if (stripes > 1)
                {
                    std::vector<std::array<ChannelAccum, kMaxChannels>> localAcc(stripes);
                    getGlobalPool().parallelFor(stripes, stripes, [&](int s)
                                                {
                                                    const int pStart = (totalPixels * s) / stripes;
                                                    const int pEnd = (totalPixels * (s + 1)) / stripes;
                                                    auto &acc = localAcc[s];
                                                    const uint8_t *px = packedData + static_cast<size_t>(pStart) * C;
                                                    for (int p = pStart; p < pEnd; ++p)
                                                    {
                                                        for (int c = 0; c < C; ++c)
                                                        {
                                                            const uint8_t v = px[c];
                                                            if (v < acc[c].minVal) acc[c].minVal = v;
                                                            if (v > acc[c].maxVal) acc[c].maxVal = v;
                                                            acc[c].sum += v;
                                                            acc[c].sumSq += static_cast<uint64_t>(v) * v;
                                                        }
                                                        px += C;
                                                    }
                                                });
                    for (int s = 0; s < stripes; ++s)
                    {
                        for (int c = 0; c < C; ++c)
                        {
                            if (localAcc[s][c].minVal < totalAcc[c].minVal) totalAcc[c].minVal = localAcc[s][c].minVal;
                            if (localAcc[s][c].maxVal > totalAcc[c].maxVal) totalAcc[c].maxVal = localAcc[s][c].maxVal;
                            totalAcc[c].sum += localAcc[s][c].sum;
                            totalAcc[c].sumSq += localAcc[s][c].sumSq;
                        }
                    }
                }
                else
                {
                    const uint8_t *px = packedData;
                    for (int p = 0; p < totalPixels; ++p)
                    {
                        for (int c = 0; c < C; ++c)
                        {
                            const uint8_t v = px[c];
                            if (v < totalAcc[c].minVal) totalAcc[c].minVal = v;
                            if (v > totalAcc[c].maxVal) totalAcc[c].maxVal = v;
                            totalAcc[c].sum += v;
                            totalAcc[c].sumSq += static_cast<uint64_t>(v) * v;
                        }
                        px += C;
                    }
                }

                seg.finalizeStats(totalAcc, C);
                if (seg.isSplittable(splitThreshold))
                {
                    pq.push(std::move(seg));
                }
                return;
            }

            // Non-empty preLabels: preserve exact baseline descending-ID assignment without mutating preLabels!
            struct PreAccum
            {
                int minX = std::numeric_limits<int>::max();
                int maxX = -1;
                int minY = std::numeric_limits<int>::max();
                int maxY = -1;
                int size = 0;
                std::array<ChannelAccum, kMaxChannels> acc{};
            };

            std::unordered_map<int32_t, int> preToIdx;
            std::vector<int32_t> uniquePreIds;
            std::vector<PreAccum> accums;

            for (int y = 0; y < rows; ++y)
            {
                const int32_t *preRow = preLabels.ptr<int32_t>(y);
                const uint8_t *pxRow = packedData + static_cast<size_t>(y) * cols * C;
                for (int x = 0; x < cols; ++x)
                {
                    const int32_t pid = preRow[x];
                    if (pid <= 0)
                    {
                        continue;
                    }
                    auto it = preToIdx.find(pid);
                    int idx = 0;
                    if (it == preToIdx.end())
                    {
                        idx = static_cast<int>(uniquePreIds.size());
                        preToIdx.emplace(pid, idx);
                        uniquePreIds.push_back(pid);
                        accums.emplace_back();
                    }
                    else
                    {
                        idx = it->second;
                    }

                    PreAccum &pa = accums[idx];
                    if (x < pa.minX) pa.minX = x;
                    if (x > pa.maxX) pa.maxX = x;
                    if (y < pa.minY) pa.minY = y;
                    if (y > pa.maxY) pa.maxY = y;
                    ++pa.size;

                    const uint8_t *px = pxRow + static_cast<size_t>(x) * C;
                    for (int c = 0; c < C; ++c)
                    {
                        const uint8_t v = px[c];
                        if (v < pa.acc[c].minVal) pa.acc[c].minVal = v;
                        if (v > pa.acc[c].maxVal) pa.acc[c].maxVal = v;
                        pa.acc[c].sum += v;
                        pa.acc[c].sumSq += static_cast<uint64_t>(v) * v;
                    }
                }
            }

            // Sort distinct pre-label IDs descending to match baseline's minMaxLoc loop order
            std::vector<int> order(uniquePreIds.size());
            for (size_t i = 0; i < order.size(); ++i)
            {
                order[i] = static_cast<int>(i);
            }
            std::sort(order.begin(), order.end(),
                      [&](int a, int b) { return uniquePreIds[a] > uniquePreIds[b]; });

            std::unordered_map<int32_t, int32_t> preToNewId;
            preToNewId.reserve(order.size());

            for (int idx : order)
            {
                const int newId = nextLabel++;
                preToNewId.emplace(uniquePreIds[idx], newId);

                const PreAccum &pa = accums[idx];
                Segment seg;
                seg.id = newId;
                seg.bbox = cv::Rect(pa.minX, pa.minY, pa.maxX - pa.minX + 1, pa.maxY - pa.minY + 1);
                seg.size = pa.size;
                seg.childMinSize = minSegmentSize;
                seg.finalizeStats(pa.acc, C);
                if (seg.isSplittable(splitThreshold))
                {
                    pq.push(std::move(seg));
                }
            }

            // Write mapped IDs to labels in one pass
            for (int y = 0; y < rows; ++y)
            {
                const int32_t *preRow = preLabels.ptr<int32_t>(y);
                int32_t *lRow = labelsData + y * cols;
                for (int x = 0; x < cols; ++x)
                {
                    const int32_t pid = preRow[x];
                    if (pid > 0)
                    {
                        lRow[x] = preToNewId[pid];
                    }
                }
            }
        }
    } // anonymous namespace

    // =========================================================================
    // Public API implementations
    // =========================================================================

    std::vector<int> hhts(cv::InputArray image,
                          cv::OutputArrayOfArrays outputLabels,
                          const std::vector<int> &superpixels,
                          double splitThreshold,
                          int histogramBins,
                          int minSegmentSize,
                          int colorChannels,
                          bool applyBlur,
                          cv::InputArray preLabels,
                          int numThreads)
    {
        const cv::Mat imgMat = image.getMat();
        const cv::Mat preMat = preLabels.getMat();
        validateInputs(imgMat, splitThreshold, histogramBins, minSegmentSize, colorChannels, preMat, numThreads);

        if (superpixels.empty())
        {
            outputLabels.create(cv::Size(0, 1), CV_32SC1);
            return {};
        }

        const int effectiveThreads = resolveThreadCount(numThreads);
        const cv::Size size = imgMat.size();

        // Extract color channels (parallel across color spaces when effectiveThreads > 1)
        const ChannelData channels = extractChannels(imgMat, colorChannels, applyBlur, effectiveThreads);

        cv::Mat labels;
        int nextLabel = 1; // 1-based labels: actual label count is (nextLabel - 1)
        std::priority_queue<Segment, std::vector<Segment>, SegmentCompare> pq;

        initializeSegments(channels, preMat, size, minSegmentSize, splitThreshold,
                           labels, nextLabel, pq, effectiveThreads);

        std::vector<int> remainingTargets = superpixels;
        size_t targetIdx = 0;
        outputLabels.create(cv::Size(static_cast<int>(remainingTargets.size()), 1), CV_32SC1);
        std::vector<int> labelCounts;
        labelCounts.reserve(remainingTargets.size());

        auto recordReachedTargets = [&]()
        {
            while (targetIdx < remainingTargets.size() &&
                   remainingTargets[targetIdx] >= 0 &&
                   nextLabel > remainingTargets[targetIdx])
            {
                labels.copyTo(outputLabels.getMatRef(static_cast<int>(labelCounts.size())));
                labelCounts.push_back(nextLabel - 1);
                ++targetIdx;
            }
        };

        // Check if initial pre-labels already satisfy any targets (only after at least 0 splits?
        // Baseline checks after each split and in the trailing loop; keeping exact same timing.)

        int32_t *labelsData = labels.ptr<int32_t>(0);

        auto commitSplit = [&](const Segment &seg, SplitResult &&res)
        {
            if (res.interrupted)
            {
                if (res.updatedSegment.isSplittable(splitThreshold))
                {
                    pq.push(std::move(res.updatedSegment));
                }
                return;
            }

            bool floodedFirst = false;
            for (const ChildDraft &child : res.children)
            {
                const int childId = floodedFirst ? nextLabel++ : seg.id;
                if (floodedFirst)
                {
                    for (int32_t flatIdx : child.pixels)
                    {
                        labelsData[flatIdx] = childId;
                    }
                }

                Segment childSeg;
                childSeg.id = childId;
                childSeg.bbox = child.bbox;
                childSeg.size = child.size;
                childSeg.childMinSize = minSegmentSize;
                childSeg.finalizeStats(child.acc, channels.numChannels);
                if (childSeg.isSplittable(splitThreshold))
                {
                    pq.push(std::move(childSeg));
                }
                floodedFirst = true;
            }
        };

        // Determine max speculative batch size for Stage (b)
        const int maxBatch = (effectiveThreads <= 1)
                                 ? 1
                                 : std::min(effectiveThreads, (size.area() >= 500000) ? 16 : 8);

        if (maxBatch == 1)
        {
            // Fast single-threaded path (Stage (a)): zero threading or cache overhead
            SplitScratch scratch;
            while (targetIdx < remainingTargets.size() && !pq.empty())
            {
                Segment worst = pq.top();
                pq.pop();

                SplitResult res = computeSegmentSplit(worst, channels, labels, histogramBins, scratch);
                commitSplit(worst, std::move(res));
                recordReachedTargets();
            }
        }
        else
        {
            // Stage (b): Exact speculative multi-segment parallelism with split caching.
            // Provably 100% pixel-for-pixel identical to Stage (a)!
            std::vector<SplitScratch> threadScratches(static_cast<size_t>(maxBatch));
            std::unordered_map<int, SplitResult> splitCache;

            std::vector<Segment> batchSegs;
            std::vector<SplitResult> batchResults;
            batchSegs.reserve(static_cast<size_t>(maxBatch));
            batchResults.resize(static_cast<size_t>(maxBatch));

            while (targetIdx < remainingTargets.size() && !pq.empty())
            {
                // Drain any already-cached top segments in strict priority order
                while (targetIdx < remainingTargets.size() && !pq.empty())
                {
                    auto it = splitCache.find(pq.top().id);
                    if (it == splitCache.end())
                    {
                        break;
                    }
                    Segment topSeg = pq.top();
                    pq.pop();
                    SplitResult cachedRes = std::move(it->second);
                    splitCache.erase(it);
                    commitSplit(topSeg, std::move(cachedRes));
                    recordReachedTargets();
                }

                if (targetIdx >= remainingTargets.size() || pq.empty())
                {
                    break;
                }

                // Decide how many segments to speculate on in parallel
                int batchLimit = maxBatch;
                const int curTarget = remainingTargets[targetIdx];
                if (curTarget >= 0)
                {
                    // Avoid over-speculating right before reaching target superpixel count
                    const int remainingLabels = curTarget - (nextLabel - 1);
                    if (remainingLabels <= 2)
                    {
                        batchLimit = 1;
                    }
                    else
                    {
                        batchLimit = std::min(batchLimit, std::max(1, remainingLabels / 3));
                    }
                }

                // Pop up to batchLimit uncached segments from pq (remembering any skipped cached ones)
                batchSegs.clear();
                std::vector<Segment> skippedCached;
                while (static_cast<int>(batchSegs.size()) < batchLimit && !pq.empty())
                {
                    Segment s = pq.top();
                    pq.pop();
                    if (splitCache.find(s.id) != splitCache.end())
                    {
                        skippedCached.push_back(std::move(s));
                    }
                    else
                    {
                        batchSegs.push_back(std::move(s));
                    }
                }
                for (auto &s : skippedCached)
                {
                    pq.push(std::move(s));
                }

                const int batchCount = static_cast<int>(batchSegs.size());
                if (batchCount == 1)
                {
                    SplitResult res = computeSegmentSplit(batchSegs[0], channels, labels, histogramBins, threadScratches[0]);
                    commitSplit(batchSegs[0], std::move(res));
                    recordReachedTargets();
                }
                else
                {
                    // Compute all splits in parallel (read-only on labels & channels -> zero races)
                    getGlobalPool().parallelFor(batchCount, batchCount, [&](int i)
                                                {
                                                    batchResults[i] = computeSegmentSplit(
                                                        batchSegs[i], channels, labels, histogramBins, threadScratches[i]);
                                                });

                    // Commit batchSegs[0] unconditionally (it was the true highest-priority segment)
                    commitSplit(batchSegs[0], std::move(batchResults[0]));
                    recordReachedTargets();

                    // Cache remaining speculative splits and re-insert their segments into pq
                    for (int i = 1; i < batchCount; ++i)
                    {
                        const int segId = batchSegs[i].id;
                        splitCache.emplace(segId, std::move(batchResults[i]));
                        pq.push(std::move(batchSegs[i]));
                    }
                }
            }
        }

        // Record any remaining requested levels (e.g. -1 auto-termination or unreached high counts)
        while (targetIdx < remainingTargets.size())
        {
            labels.copyTo(outputLabels.getMatRef(static_cast<int>(labelCounts.size())));
            labelCounts.push_back(nextLabel - 1);
            ++targetIdx;
        }

        return labelCounts;
    }

    int hhts(cv::InputArray image,
             cv::OutputArray outputLabels,
             int superpixels,
             double splitThreshold,
             int histogramBins,
             int minSegmentSize,
             int colorChannels,
             bool applyBlur,
             cv::InputArray preLabels,
             int numThreads)
    {
        std::vector<cv::Mat> labelsVec;
        const std::vector<int> targets = {superpixels};
        const std::vector<int> counts = hhts(image, labelsVec, targets, splitThreshold, histogramBins,
                                             minSegmentSize, colorChannels, applyBlur, preLabels, numThreads);
        labelsVec[0].copyTo(outputLabels);
        return counts[0];
    }

    std::vector<int> hhts(cv::InputArray image,
                          cv::OutputArrayOfArrays outputLabels,
                          const Params &params,
                          cv::InputArray preLabels)
    {
        return hhts(image, outputLabels, params.superpixels, params.splitThreshold,
                    params.histogramBins, params.minSegmentSize, params.colorChannels,
                    params.applyBlur, preLabels, params.numThreads);
    }

    std::vector<int> hhtsBatch(const std::vector<cv::Mat> &images,
                               std::vector<cv::Mat> &outputLabels,
                               int superpixels,
                               double splitThreshold,
                               int histogramBins,
                               int minSegmentSize,
                               int colorChannels,
                               bool applyBlur,
                               const std::vector<cv::Mat> &preLabels,
                               int numThreads)
    {
        const int effectiveThreads = resolveThreadCount(numThreads);
        if (!preLabels.empty() && preLabels.size() != images.size())
        {
            throw std::invalid_argument("HHTS: preLabels batch size must be 0 or match images size");
        }

        const int count = static_cast<int>(images.size());
        outputLabels.resize(count);
        std::vector<int> labelCounts(count, 0);

        if (count == 0)
        {
            return labelCounts;
        }

        // Validate all images up front before parallel execution
        for (int i = 0; i < count; ++i)
        {
            const cv::Mat pre = preLabels.empty() ? cv::Mat() : preLabels[i];
            validateInputs(images[i], splitThreshold, histogramBins, minSegmentSize, colorChannels, pre, numThreads);
        }

        if (count == 1)
        {
            const cv::Mat pre = preLabels.empty() ? cv::Mat() : preLabels[0];
            labelCounts[0] = hhts(images[0], outputLabels[0], superpixels,
                                  splitThreshold, histogramBins, minSegmentSize,
                                  colorChannels, applyBlur, pre, effectiveThreads);
            return labelCounts;
        }

        const int imageWorkers = std::min(effectiveThreads, count);
        getGlobalPool().parallelFor(count, imageWorkers, [&](int i)
                                    {
                                        const cv::Mat pre = preLabels.empty() ? cv::Mat() : preLabels[i];
                                        labelCounts[i] = hhts(images[i], outputLabels[i], superpixels,
                                                              splitThreshold, histogramBins, minSegmentSize,
                                                              colorChannels, applyBlur, pre, 1);
                                    });

        return labelCounts;
    }
} // namespace HHTS
