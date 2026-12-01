// Copyright (c) Technische Hochschule Nürnberg, Game Tech Lab.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#ifndef HHTS_LABELUTIL_H
#define HHTS_LABELUTIL_H

#include <opencv2/core.hpp>

namespace HHTS
{
    /**
     * @brief Generate a random BGR color using OpenCV's global RNG.
     */
    cv::Vec3b getRandomColor();

    /**
     * @brief Colorize a 32-bit integer label map with random colors in O(N) time.
     *
     * Label 0 is always rendered black.
     *
     * @param inputLabels CV_32SC1 label map.
     * @return CV_8UC3 BGR visualization image.
     */
    cv::Mat getColoredLabels(cv::InputArray inputLabels);

    /**
     * @brief Colorize a 32-bit integer label map using the mean BGR color of each
     *        segment from the original image in O(N) time.
     *
     * Label 0 is always rendered black.
     *
     * @param inputLabels CV_32SC1 label map.
     * @param inputImage  CV_8UC3 BGR source image of the same size as inputLabels.
     * @return CV_8UC3 BGR mean-colored visualization image.
     */
    cv::Mat getColoredLabels(cv::InputArray inputLabels, cv::InputArray inputImage);

    /**
     * @brief Overlay 1-pixel superpixel boundary contours onto a BGR image in O(N) time.
     *
     * @param inputImage  CV_8UC3 BGR source image.
     * @param inputLabels CV_32SC1 label map of the same size as inputImage.
     * @param color       BGR contour color (default: red).
     * @return CV_8UC3 BGR image with superpixel boundaries drawn.
     */
    cv::Mat drawContours(cv::InputArray inputImage,
                         cv::InputArray inputLabels,
                         const cv::Scalar &color = cv::Scalar(0, 0, 255));
} // namespace HHTS

#endif // HHTS_LABELUTIL_H
