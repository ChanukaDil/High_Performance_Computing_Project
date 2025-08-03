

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

    cv::Mat gray, edges;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    edges = cv::Mat::zeros(gray.size(), CV_8U);

    int sobelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    int sobelY[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    #pragma omp parallel
    {
        if (omp_get_thread_num() == 0) {
            std::cout << "OpenMP Threads: " << omp_get_num_threads() << std::endl;
        }
    }

    START_TIMER
    #pragma omp parallel for
    for (int y = 1; y < gray.rows - 1; y++) {
        for (int x = 1; x < gray.cols - 1; x++) {
            int gx = 0, gy = 0;
            for (int ky = 0; ky < 3; ky++) {
                for (int kx = 0; kx < 3; kx++) {
                    int px = x + kx - 1;
                    int py = y + ky - 1;
                    uchar val = gray.at<uchar>(py, px);
                    gx += val * sobelX[ky][kx];
                    gy += val * sobelY[ky][kx];
                }
            }
            int magnitude = std::sqrt(gx * gx + gy * gy);
            edges.at<uchar>(y, x) = cv::saturate_cast<uchar>(magnitude);
        }
    }
    END_TIMER("Edge Detection OpenMP")

    saveImage("build/edge_openmp.jpg", edges);
    return 0;
}
