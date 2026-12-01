// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include "hhts/labelutil.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace HHTS
{
    namespace
    {
        int findMaxLabel(const cv::Mat &labels)
        {
            int maxLabel = 0;
            for (int r = 0; r < labels.rows; ++r)
            {
                const int *row = labels.ptr<int>(r);
                for (int c = 0; c < labels.cols; ++c)
                {
                    if (row[c] > maxLabel)
                    {
                        maxLabel = row[c];
                    }
                }
            }
            return maxLabel;
        }
    } // namespace

    cv::Vec3b getRandomColor()
    {
        const int b = cv::theRNG().uniform(0, 256);
        const int g = cv::theRNG().uniform(0, 256);
        const int r = cv::theRNG().uniform(0, 256);

        return cv::Vec3b(static_cast<uchar>(b), static_cast<uchar>(g), static_cast<uchar>(r));
    }

    cv::Mat getColoredLabels(cv::InputArray inputLabels)
    {
        const cv::Mat labels = inputLabels.getMat();
        if (labels.empty() || labels.type() != CV_32SC1)
        {
            throw std::invalid_argument("getColoredLabels: inputLabels must be a non-empty CV_32SC1 matrix.");
        }

        const int maxLabel = findMaxLabel(labels);
        std::vector<cv::Vec3b> palette(static_cast<size_t>(maxLabel) + 1, cv::Vec3b(0, 0, 0));
        for (int label = 1; label <= maxLabel; ++label)
        {
            palette[static_cast<size_t>(label)] = getRandomColor();
        }

        cv::Mat labelImage(labels.size(), CV_8UC3);
        for (int r = 0; r < labels.rows; ++r)
        {
            const int *srcRow = labels.ptr<int>(r);
            cv::Vec3b *dstRow = labelImage.ptr<cv::Vec3b>(r);
            for (int c = 0; c < labels.cols; ++c)
            {
                const int id = srcRow[c];
                dstRow[c] = (id > 0 && id <= maxLabel) ? palette[static_cast<size_t>(id)] : cv::Vec3b(0, 0, 0);
            }
        }

        return labelImage;
    }

    cv::Mat getColoredLabels(cv::InputArray inputLabels, cv::InputArray inputImage)
    {
        const cv::Mat labels = inputLabels.getMat();
        const cv::Mat image = inputImage.getMat();
        if (labels.empty() || labels.type() != CV_32SC1)
        {
            throw std::invalid_argument("getColoredLabels: inputLabels must be a non-empty CV_32SC1 matrix.");
        }
        if (image.empty() || image.type() != CV_8UC3)
        {
            throw std::invalid_argument("getColoredLabels: inputImage must be a non-empty CV_8UC3 matrix.");
        }
        if (labels.size() != image.size())
        {
            throw std::invalid_argument("getColoredLabels: inputLabels and inputImage must have the same dimensions.");
        }

        const int maxLabel = findMaxLabel(labels);
        // Accumulate [sumB, sumG, sumR, count] per label in a single pass
        std::vector<std::array<uint64_t, 4>> accum(static_cast<size_t>(maxLabel) + 1, {0, 0, 0, 0});

        for (int r = 0; r < labels.rows; ++r)
        {
            const int *lblRow = labels.ptr<int>(r);
            const cv::Vec3b *imgRow = image.ptr<cv::Vec3b>(r);
            for (int c = 0; c < labels.cols; ++c)
            {
                const int id = lblRow[c];
                if (id > 0 && id <= maxLabel)
                {
                    auto &entry = accum[static_cast<size_t>(id)];
                    entry[0] += imgRow[c][0];
                    entry[1] += imgRow[c][1];
                    entry[2] += imgRow[c][2];
                    entry[3] += 1;
                }
            }
        }

        std::vector<cv::Vec3b> palette(static_cast<size_t>(maxLabel) + 1, cv::Vec3b(0, 0, 0));
        for (int label = 1; label <= maxLabel; ++label)
        {
            const auto &entry = accum[static_cast<size_t>(label)];
            if (entry[3] > 0)
            {
                palette[static_cast<size_t>(label)] = cv::Vec3b(
                    static_cast<uchar>((entry[0] + entry[3] / 2) / entry[3]),
                    static_cast<uchar>((entry[1] + entry[3] / 2) / entry[3]),
                    static_cast<uchar>((entry[2] + entry[3] / 2) / entry[3]));
            }
        }

        cv::Mat labelImage(labels.size(), CV_8UC3);
        for (int r = 0; r < labels.rows; ++r)
        {
            const int *srcRow = labels.ptr<int>(r);
            cv::Vec3b *dstRow = labelImage.ptr<cv::Vec3b>(r);
            for (int c = 0; c < labels.cols; ++c)
            {
                const int id = srcRow[c];
                dstRow[c] = (id > 0 && id <= maxLabel) ? palette[static_cast<size_t>(id)] : cv::Vec3b(0, 0, 0);
            }
        }

        return labelImage;
    }

    cv::Mat drawContours(cv::InputArray inputImage, cv::InputArray inputLabels, const cv::Scalar &color)
    {
        const cv::Mat image = inputImage.getMat();
        const cv::Mat labels = inputLabels.getMat();
        if (image.empty() || image.type() != CV_8UC3)
        {
            throw std::invalid_argument("drawContours: inputImage must be a non-empty CV_8UC3 matrix.");
        }
        if (labels.empty() || labels.type() != CV_32SC1)
        {
            throw std::invalid_argument("drawContours: inputLabels must be a non-empty CV_32SC1 matrix.");
        }
        if (image.size() != labels.size())
        {
            throw std::invalid_argument("drawContours: inputImage and inputLabels must have the same dimensions.");
        }

        cv::Mat output = image.clone();
        const cv::Vec3b contourColor(
            cv::saturate_cast<uchar>(color[0]),
            cv::saturate_cast<uchar>(color[1]),
            cv::saturate_cast<uchar>(color[2]));

        const int rows = labels.rows;
        const int cols = labels.cols;
        for (int r = 0; r < rows; ++r)
        {
            const int *curRow = labels.ptr<int>(r);
            const int *nextRow = (r + 1 < rows) ? labels.ptr<int>(r + 1) : nullptr;
            cv::Vec3b *outRow = output.ptr<cv::Vec3b>(r);
            for (int c = 0; c < cols; ++c)
            {
                const int id = curRow[c];
                const bool diffRight = (c + 1 < cols) && (curRow[c + 1] != id);
                const bool diffDown = (nextRow != nullptr) && (nextRow[c] != id);
                if (diffRight || diffDown)
                {
                    outRow[c] = contourColor;
                }
            }
        }

        return output;
    }
} // namespace HHTS
