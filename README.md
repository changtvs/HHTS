# Hierarchical Histogram Threshold Segmentation - Auto-terminating High-detail Oversegmentation

**[Technische Hochschule Nuernberg, Game Tech Lab](https://www.th-nuernberg.de/fakultaeten/in/forschung/game-tech-labor/)**  
[Thomas V. Chang](https://www.th-nuernberg.de/person/chang-thomas/), Simon Seibt, Bartosz von Rymon Lipinski

[[`Paper`](https://openaccess.thecvf.com/content/CVPR2024/html/Chang_Hierarchical_Histogram_Threshold_Segmentation_Auto-terminating_High-detail_Oversegmentation_CVPR_2024.html)] [[`Project page`](https://changtvs.github.io/hierarchical-histogram-threshold-segmentation/)] [[`BibTeX`](#citing-hhts)]

![HHTS samples](assets/HHTS-teaser.png?raw=true)

**Hierarchical Histogram Threshold Segmentation (HHTS)** generates high-detail oversegmentation labels with minimal parameter fine-tuning and built-in auto-termination.

---

## Requirements

- C++17 compiler (GCC, Clang, or MSVC)
- CMake >= 3.16
- OpenCV 4 (`core`, `imgproc`; plus `imgcodecs` and `highgui` for the CLI and examples)

> No Boost dependency is required. The core `hhts` library is headless and only depends on `opencv_core`, `opencv_imgproc`, and standard C++ threads.

## Building

### Linux / macOS

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Windows (MSVC + vcpkg)

```powershell
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `HHTS_BUILD_CLI` | `ON` | Build the `hhts_cli` command-line tool |
| `HHTS_BUILD_EXAMPLES` | `ON` | Build `example_basic_usage` and `example_prelabels_refinement` |
| `HHTS_BUILD_TESTS` | `ON` | Build and register `test_hhts` (exactness & unit tests) with CTest |
| `HHTS_BUILD_BENCHMARKS` | `OFF` | Build `bench_hhts` performance benchmark |

### Using HHTS in Your CMake Project

```cmake
add_subdirectory(path/to/HHTS)
target_link_libraries(your_target PRIVATE hhts::hhts)
```

---

## CLI Usage

Sample image `samples/247012.jpg` is part of the [BSDS500 dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/).

```bash
# Single-level segmentation (500 superpixels), headless, saved to disk
./build/hhts_cli --input samples/247012.jpg --superpixels 500 --viz contour --no-gui --output out.png

# Multi-level segmentation with auto-termination (-1)
./build/hhts_cli --input samples/247012.jpg --superpixels 100,250,500,-1 --viz mean --no-gui --output levels.png

# Control thread count (0 = auto, 1 = single-threaded)
./build/hhts_cli --input samples/247012.jpg --superpixels 500 --threads 4 --no-gui
```

Run `./build/hhts_cli --help` to see all available flags (`--bins`, `--min-size`, `--threshold`, `--channels`, `--blur`, `--pre-labels`, `--viz mean|random|contour`, `--no-gui`).

---

## C++ API Usage

See [examples/basic_usage.cpp](examples/basic_usage.cpp) and [examples/prelabels_refinement.cpp](examples/prelabels_refinement.cpp) for complete runnable examples.

```cpp
#include <opencv2/imgcodecs.hpp>
#include "hhts/hhts.h"
#include "hhts/labelutil.h"
```

### Single-level segmentation

```cpp
cv::Mat image = cv::imread("samples/247012.jpg", cv::IMREAD_COLOR);
cv::Mat labels; // CV_32SC1 with 1-based label IDs [1..labelCount]
int labelCount = HHTS::hhts(
    image, labels, 500, 0.0, 32, 64,
    HHTS::ColorChannel::RGB | HHTS::ColorChannel::LAB | HHTS::ColorChannel::HSV,
    false, cv::noArray());

cv::Mat meanViz = HHTS::getColoredLabels(labels, image);
cv::Mat contourViz = HHTS::drawContours(image, labels);
```

### Multi-level segmentation

```cpp
std::vector<cv::Mat> labels;
std::vector<int> spCounts{100, 250, 500};
std::vector<int> labelCounts = HHTS::hhts(
    image, labels, spCounts, 0.0, 32, 64,
    HHTS::ColorChannel::RGB | HHTS::ColorChannel::LAB | HHTS::ColorChannel::HSV,
    false, cv::noArray());
```

### Auto-terminating segmentation (with `HHTS::Params`)

```cpp
HHTS::Params params;
params.superpixels = {500, -1}; // -1 runs until color information exhaustion
params.histogramBins = 32;
params.minSegmentSize = 64;
params.numThreads = 0;          // 0 = auto, 1 = single-threaded

std::vector<cv::Mat> labels;
std::vector<int> labelCounts = HHTS::hhts(image, labels, params);
```

### Batch processing (parallel across images)

```cpp
std::vector<cv::Mat> images = {img1, img2, img3};
std::vector<cv::Mat> outLabels;
std::vector<int> counts = HHTS::hhtsBatch(images, outLabels, 500);
```

### Parameter Reference

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `image` | `cv::InputArray` | — | Input BGR image (`CV_8UC3`, non-empty) |
| `outputLabels` | `cv::OutputArray` / `OutputArrayOfArrays` | — | Output `CV_32SC1` label map(s) with 1-based IDs `1..K` |
| `superpixels` | `int` or `std::vector<int>` | `{500}` | Target superpixel count(s) in ascending order; `-1` enables auto-termination |
| `splitThreshold` | `double` | `0.0` | Minimum split criterion ($\sigma \cdot |s|^2$) required to split a segment |
| `histogramBins` | `int` | `32` | Maximum number of histogram bins ($\ge 2$) |
| `minSegmentSize` | `int` | `64` | Minimum allowed segment area in pixels ($\ge 1$) |
| `colorChannels` | `int` | `RGB \| HSV \| LAB` | Bitmask of `HHTS::ColorChannel` spaces used for splitting |
| `applyBlur` | `bool` | `false` | Apply 3×3 Gaussian blur to each color space before splitting |
| `preLabels` | `cv::InputArray` | `cv::noArray()` | Optional `CV_32SC1` coarse pre-segmentation mask (not modified; label `0` is ignored) |
| `numThreads` | `int` | `0` | Worker thread count: `0` = auto, `1` = single-threaded, `>1` = explicit threads |

---

## Performance

HHTS uses ROI-scoped statistics, LUT-based connected components, priority-queue scheduling, and deterministic CPU multi-threading while producing pixel-exact output identical to the original CVPR 2024 implementation.

Benchmarked on Windows x64 (Intel i9-13900HX, MSVC 17.14 Release, OpenCV 4.7.0, `K=500`, `histogramBins=32`, `minSegmentSize=64`, `RGB|HSV|LAB`, 5 warmups, median of 15 runs):

### Single-Image Latency (Median ms, K=500)

| Resolution | Baseline (ms) | Opt 1T (ms) | Opt 2T (ms) | Opt 4T (ms) | Opt 8T (ms) | Opt 16T (ms) | Speedup (1T vs Base) | Speedup (Best vs Base) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 481×321 | 1924.51 | 41.78 | 47.80 | 40.78 | 44.08 | 42.64 | 46.07× | **47.19×** |
| 640×480 | 2136.47 | 59.33 | 50.77 | 38.83 | 42.61 | 41.52 | 36.01× | **55.02×** |
| 1920×1080 | 10790.62 | 220.83 | 202.65 | 140.32 | 133.95 | 135.79 | 48.86× | **80.56×** |
| 3840×2160 | 56125.60 | 692.61 | 628.54 | 616.51 | 588.61 | 577.90 | 81.03× | **97.12×** |

### Batch Throughput (`HHTS::hhtsBatch`, 16 images, K=500)

| Resolution | Threads | Total (ms) | Per-Image (ms) | Throughput (img/s) | Scaling vs 1T |
| --- | ---: | ---: | ---: | ---: | ---: |
| 481×321 | 1 | 630.82 | 39.43 | 25.36 | 1.00× |
| 481×321 | 2 | 324.18 | 20.26 | 49.36 | 1.95× |
| 481×321 | 4 | 178.27 | 11.14 | 89.75 | 3.54× |
| 481×321 | 8 | 103.53 | 6.47 | 154.54 | 6.09× |
| 481×321 | 16 | 68.70 | 4.29 | **232.89** | **9.18×** |
| 640×480 | 1 | 951.05 | 59.44 | 16.82 | 1.00× |
| 640×480 | 2 | 483.64 | 30.23 | 33.08 | 1.97× |
| 640×480 | 4 | 270.15 | 16.88 | 59.23 | 3.52× |
| 640×480 | 8 | 162.07 | 10.13 | 98.72 | 5.87× |
| 640×480 | 16 | 107.93 | 6.75 | **148.25** | **8.81×** |

---

## Abstract

Superpixels play a crucial role in image processing by partitioning an image into clusters of pixels with similar visual attributes. This facilitates subsequent image processing tasks, offering computational advantages over the manipulation of individual pixels. While numerous oversegmentation techniques have emerged in recent years, many rely on predefined initialization and termination criteria. In this paper, a novel top-down superpixel segmentation algorithm called Hierarchical Histogram Threshold Segmentation (HHTS) is introduced. It eliminates the need for initialization and implements auto-termination, outperforming state-of-the-art methods w.r.t boundary recall. This is achieved by iteratively partitioning individual pixel segments into foreground and background and applying intensity thresholding across multiple color channels. The underlying iterative process constructs a superpixel hierarchy that adapts to local detail distributions until color information exhaustion. Experimental results demonstrate the superiority of the proposed approach in terms of boundary adherence, while maintaining competitive runtime performance on the BSDS500 and NYUV2 datasets. Furthermore, an application of HHTS in refining machine learning-based semantic segmentation masks produced by the Segment Anything Foundation Model (SAM) is presented.

![HHTS samples](assets/hhts-mean-random-more.svg?raw=true)

![HHTS samples](assets/hhts-mean-random-detail.svg?raw=true)

## Evaluation

Our [Evaluation Repository](https://github.com/changtvs/hhts-evaluation) contains an implementation for the [Superpixel Benchmark](https://github.com/davidstutz/superpixel-benchmark) by Stutz et al. The current implementation may yield slightly different results as stated in our paper. The metrics used for Figure 4 can be found in the file [output/hhts/data-from-paper-figure4.csv](https://github.com/changtvs/hhts-evaluation/blob/master/output/hhts/data-from-paper-figure4.csv).

## License

The code is licensed under the [Apache 2.0 license](LICENSE).

## Citing HHTS

If you use HHTS in your research, please use the following BibTeX entry.

```bibtex
@InProceedings{Chang_2024_CVPR,
  title     = {Hierarchical Histogram Threshold Segmentation – Auto-terminating High-detail Oversegmentation},
  author    = {Chang, Thomas V. and Seibt, Simon and von Rymon Lipinski, Bartosz},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2024},
  pages     = {3195-3204}
}
```
