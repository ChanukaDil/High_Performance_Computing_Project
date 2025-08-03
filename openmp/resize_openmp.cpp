

#include <opencv2/opencv.hpp>
#include <omp.h>
#include <iostream>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

int main() {
    std::string img_path = "/home/chanuka/parallel-image-toolkit/images/sample.jpg";
    std::cout << "Loading image: " << img_path << std::endl;

    cv::Mat image = loadImage(img_path);
    if (image.empty()) {
        std::cerr << "Error: Could not load image." << std::endl;
        return -1;
    }

    cv::Mat resized;

    #pragma omp parallel
    {
        if (omp_get_thread_num() == 0) {
            std::cout << "OpenMP Threads: " << omp_get_num_threads() << std::endl;
        }
    }

    START_TIMER
    // Note: Resize is not parallelizable per pixel easily via OpenCV,
    // so we wrap it in single-thread block to match OpenMP structure.
    #pragma omp parallel
    {
        #pragma omp single
        cv::resize(image, resized, cv::Size(image.cols / 2, image.rows / 2));
    }
    END_TIMER("Resize OpenMP")

    saveImage("build/resize_openmp.jpg", resized);
    std::cout << "Resized image saved.\n";
    return 0;
}
