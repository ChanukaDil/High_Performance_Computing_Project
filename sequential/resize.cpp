

#include <opencv2/opencv.hpp>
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

    START_TIMER
    cv::resize(image, resized, cv::Size(image.cols / 2, image.rows / 2));
    END_TIMER("Resize Sequential")

    saveImage("build/resize_seq.jpg", resized);
    std::cout << "Resized image saved.\n";
    return 0;
}
