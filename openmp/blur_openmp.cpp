


#include <opencv2/opencv.hpp>
#include <omp.h>
#include <iostream>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

int main() {
    cv::Mat image = loadImage("/home/chanuka/parallel-image-toolkit/images/sample.jpg");
    if (image.empty()) {
        std::cerr << "Failed to load image.\n";
        return -1;
    }

    cv::Mat output(image.rows, image.cols, image.type());

    float kernel[5][5] = {
        {1, 4, 6, 4, 1},
        {4,16,24,16,4},
        {6,24,36,24,6},
        {4,16,24,16,4},
        {1, 4, 6, 4, 1}
    };
    int kernelSize = 5;
    float kernelSum = 273.0;

    #pragma omp parallel
    {
        if (omp_get_thread_num() == 0) {
            std::cout << "Using OpenMP with " << omp_get_num_threads() << " threads.\n";
        }
    }

    START_TIMER
    #pragma omp parallel for
    for (int y = 2; y < image.rows - 2; y++) {
        for (int x = 2; x < image.cols - 2; x++) {
            cv::Vec3f sum = {0, 0, 0};
            for (int ky = 0; ky < kernelSize; ky++) {
                for (int kx = 0; kx < kernelSize; kx++) {
                    int ix = x + kx - 2;
                    int iy = y + ky - 2;
                    cv::Vec3b pixel = image.at<cv::Vec3b>(iy, ix);
                    sum[0] += pixel[0] * kernel[ky][kx];
                    sum[1] += pixel[1] * kernel[ky][kx];
                    sum[2] += pixel[2] * kernel[ky][kx];
                }
            }
            output.at<cv::Vec3b>(y, x) = cv::Vec3b(sum[0]/kernelSum, sum[1]/kernelSum, sum[2]/kernelSum);
        }
    }
    END_TIMER("Gaussian Blur OpenMP")

    saveImage("build/blur_openmp.jpg", output);
    return 0;
}
