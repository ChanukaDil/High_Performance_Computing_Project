

#include <opencv2/opencv.hpp>
cv::Mat loadImage(const std::string &path) {
    return cv::imread(path, cv::IMREAD_COLOR);
}
void saveImage(const std::string &path, const cv::Mat &img) {
    cv::imwrite(path, img);
}
