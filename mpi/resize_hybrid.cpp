

#include <mpi.h>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cstring>

#include "../utils/io.cpp"
#include "../utils/benchmark.h"

namespace fs = std::filesystem;

void process_resize(const std::string &input_path, const std::string &output_path) {
    cv::Mat image = loadImage(input_path);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << input_path << std::endl;
        return;
    }

    cv::Mat resized;
    #pragma omp parallel
    {
        #pragma omp single
        cv::resize(image, resized, cv::Size(image.cols / 2, image.rows / 2));
    }

    saveImage(output_path, resized);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (!fs::exists("build")) fs::create_directory("build");

    std::vector<std::string> images;
    if (rank == 0) {
        if (!fs::exists("images")) {
            std::cerr << "ERROR: 'images/' folder not found!" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (const auto& entry : fs::directory_iterator("images")) {
            if (entry.path().extension() == ".jpg")
                images.push_back(entry.path().string());
        }
    }

    int total = images.size();
    MPI_Bcast(&total, 1, MPI_INT, 0, MPI_COMM_WORLD);
    images.resize(total);
    for (int i = 0; i < total; i++) {
        char buffer[256] = {0};
        if (rank == 0) strncpy(buffer, images[i].c_str(), 255);
        MPI_Bcast(buffer, 256, MPI_CHAR, 0, MPI_COMM_WORLD);
        images[i] = std::string(buffer);
    }

    #pragma omp parallel
    {
        if (omp_get_thread_num() == 0)
            std::cout << "Rank " << rank << " using OpenMP with " << omp_get_num_threads() << " threads.\n";
    }

    START_TIMER
    for (int i = rank; i < total; i += size) {
        std::string name = fs::path(images[i]).filename().string();
        std::string out = "build/resize_hybrid_" + std::to_string(rank) + "_" + name;
        process_resize(images[i], out);
    }
    END_TIMER("Hybrid Resize Filter")

    MPI_Finalize();
    return 0;
}
