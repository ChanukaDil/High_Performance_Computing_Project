

#include <opencv2/opencv.hpp>
#include <iostream>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

int main() {
    std::string img_path = "/home/chanuka/parallel-image-toolkit/images/sample.jpg";
    std::cout << "Trying to load: " << img_path << std::endl;

    cv::Mat image = loadImage(img_path);

    if (image.empty()) {
        std::cerr << "Error: Could not load image at " << img_path << std::endl;
        return -1;
    }

    std::cout << "Image loaded successfully. Size: " 
              << image.cols << "x" << image.rows << std::endl;

    // Allocate output grayscale image
    cv::Mat gray(image.rows, image.cols, CV_8UC1);

    START_TIMER

    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            gray.at<uchar>(y, x) = (pixel[0] + pixel[1] + pixel[2]) / 3;
        }
    }

    END_TIMER("Grayscale Sequential")

    std::string out_path = "build/gray_seq.jpg";
    std::cout << "Saving to: " << out_path << std::endl;
    saveImage(out_path, gray);
    return 0;
}
