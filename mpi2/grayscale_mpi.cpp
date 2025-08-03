


#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

namespace fs = std::filesystem;

void process_grayscale(const std::string& input, const std::string& output) {
    cv::Mat image = loadImage(input);
    if (image.empty()) return;

    cv::Mat gray(image.rows, image.cols, CV_8UC1);
    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            gray.at<uchar>(y, x) = (pixel[0] + pixel[1] + pixel[2]) / 3;
        }
    }

    saveImage(output, gray);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<std::string> files;
    if (rank == 0) {
        for (auto& entry : fs::directory_iterator("images"))
            if (entry.path().extension() == ".jpg")
                files.push_back(entry.path().string());
    }

    int total = files.size();
    MPI_Bcast(&total, 1, MPI_INT, 0, MPI_COMM_WORLD);
    files.resize(total);

    for (int i = 0; i < total; ++i) {
        char buf[256] = {};
        if (rank == 0) strncpy(buf, files[i].c_str(), 255);
        MPI_Bcast(buf, 256, MPI_CHAR, 0, MPI_COMM_WORLD);
        files[i] = std::string(buf);
    }

    START_TIMER
    for (int i = rank; i < total; i += size) {
        std::string fname = fs::path(files[i]).filename().string();
        std::string out = "build/gray_mpi_" + std::to_string(rank) + "_" + fname;
        process_grayscale(files[i], out);
    }
    END_TIMER("MPI Grayscale")
    MPI_Finalize();
    return 0;
}
