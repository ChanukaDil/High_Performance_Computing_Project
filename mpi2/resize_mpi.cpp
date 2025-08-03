

#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <vector>
#include "../utils/io.cpp"
#include "../utils/benchmark.h"

namespace fs = std::filesystem;

void process_resize(const std::string& input, const std::string& output) {
    cv::Mat image = loadImage(input);
    if (image.empty()) return;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(image.cols / 2, image.rows / 2));
    saveImage(output, resized);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::vector<std::string> images;
    if (rank == 0) {
        for (const auto& entry : fs::directory_iterator("images"))
            if (entry.path().extension() == ".jpg" || entry.path().extension() == ".png")
                images.push_back(entry.path().string());
    }

    int total = images.size();
    MPI_Bcast(&total, 1, MPI_INT, 0, MPI_COMM_WORLD);
    images.resize(total);
    for (int i = 0; i < total; ++i) {
        char buffer[256] = {};
        if (rank == 0) strncpy(buffer, images[i].c_str(), 255);
        MPI_Bcast(buffer, 256, MPI_CHAR, 0, MPI_COMM_WORLD);
        images[i] = std::string(buffer);
    }

    START_TIMER
    for (int i = rank; i < total; i += size) {
        std::string filename = fs::path(images[i]).filename().string();
        std::string output = "build/resize_mpi_" + std::to_string(rank) + "_" + filename;
        process_resize(images[i], output);
    }
    END_TIMER("MPI Resize")
    MPI_Finalize();
    return 0;
}
