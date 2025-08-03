

#include <mpi.h>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cstring>   // for strncpy()

#include "../utils/io.cpp"
#include "../utils/benchmark.h"

namespace fs = std::filesystem;

void process_grayscale(const std::string &input_path, const std::string &output_path) {
    cv::Mat image = loadImage(input_path);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << input_path << std::endl;
        return;
    }

    cv::Mat gray(image.rows, image.cols, CV_8UC1);

    #pragma omp parallel for
    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            gray.at<uchar>(y, x) = (pixel[0] + pixel[1] + pixel[2]) / 3;
        }
    }

    saveImage(output_path, gray);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //  'build/' folder exists on all processes
    if (!fs::exists("build")) {
        fs::create_directory("build");
    }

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
            std::cout << "Rank " << rank << " using OpenMP with "
                      << omp_get_num_threads() << " threads.\n";
    }

    START_TIMER
    for (int i = rank; i < total; i += size) {
        std::string in = images[i];
        std::string name = fs::path(in).filename().string();
        std::string out = "build/gray_hybrid_" + std::to_string(rank) + "_" + name;
        process_grayscale(in, out);
    }
    END_TIMER("Hybrid Grayscale Filter")

    MPI_Finalize();
    return 0;
}
