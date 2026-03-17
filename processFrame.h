# pragma once

# include <fstream>
# include <iomanip>
# include <iostream>
# include <iostream>
# include <fstream>
# include <torch/torch.h>
# include <torch/script.h>
# include <opencv2/opencv.hpp>
# include <eigen3/Eigen/Dense>
# include "opencv2/core/core.hpp"
# include "opencv2/highgui/highgui.hpp"
# include "opencv2/imgproc/imgproc.hpp"
# include "opencv2/features2d/features2d.hpp"
# include "opencv2/core/eigen.hpp"

class PointCloud_process
{
    public:
        Eigen::Vector4f Point_lidar;
        //cv::Point2f P_uv_fram;
        int label = -1;

        PointCloud_process(float x, float y,float z)
            : Point_lidar(x,y,z,1.0f)
            {}

        Eigen::Vector4f lidar2cam();
        cv::Point2f lidar2fram();
        bool whether_proj = true;
        void match_segment(cv::Mat &semantic);
};

bool isInFrame(const cv::Point2f& pt);

cv::Point2f cam2fram(
    const Eigen::Vector3f &pt_cam,
    const bool is_distortion, 
    const Eigen::Matrix3f K, 
    const Eigen::Matrix<float,5,1> dist);


torch::jit::script::Module loadSegmentationModel(const std::string &model_path);

cv::Mat semanticSegmentation(const cv::Mat &img,
    torch::jit::Module &semantic_model);

void visualizePointCloud(std::vector<PointCloud_process>& pointcloud);
void visualizePointCloud(std::vector<PointCloud_process>& pointcloud,const cv::Mat &img);