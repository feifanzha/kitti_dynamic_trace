# pragma once

# include <fstream>
# include <iomanip>
# include <iostream>
# include <iostream>
# include <fstream>
# include <opencv2/opencv.hpp>
# include <eigen3/Eigen/Dense>
# include "opencv2/core/core.hpp"
# include "opencv2/highgui/highgui.hpp"
# include "opencv2/imgproc/imgproc.hpp"
# include "opencv2/features2d/features2d.hpp"
# include "opencv2/core/eigen.hpp"

class PointCloud_process;

class Camera
{
    public:
    Eigen::Matrix3f K;
    Eigen::Matrix<float,5,1> dist;
    int fps;
    int img_width,img_height; 
    bool whether_distortion;
};

class TextReader
{
    public:
    std::string image_file,pcd_file,result_file,timestamp,seg_model;
    bool whether_oneframe;
    float torlence;
    int min_size,max_size;
    Camera param_cam;
    void readParameters(std::string filename);
    Eigen::Matrix<float,4,4> extrinsic_T_l2c;
};

struct PointXYZI {
    float x, y, z, intensity;
};

void LoadKitti(
    const std::string &image_pth,
    const std::string &lidar_pth,
    const std::string &time_pth,
    std::vector<std::string> &ImageFilesnames,
    std::vector<std::string> &LidarFilesnames,
    std::vector<float> &vTimestamps
);

void LoadKitti_oneframe(
    const std::string &image_pth,
    const std::string &lidar_pth,
    std::string &ImageFilesnames,
    std::string &LidarFilesnames
);

cv::Mat loadImage(const std::string& image_path);

std::vector<PointCloud_process> loadPointCloud(const std::string& bin_path);


void loadFile(
    std::string &ImageFilesnames,
    std::string &LidarFilesnames,
    cv::Mat &image,
    std::vector<PointCloud_process> &cloud
);
