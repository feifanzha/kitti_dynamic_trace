# include <fstream>
# include <iomanip>
# include <iostream>
# include "processFrame.h"
# include "clustering.h"
# include "parameters.h"
# include "opencv2/core/core.hpp"
# include "opencv2/highgui/highgui.hpp"
# include "opencv2/imgproc/imgproc.hpp"
# include "opencv2/features2d/features2d.hpp"
# include "opencv2/core/eigen.hpp"

extern TextReader param;

//std::string yaml_file= "/home/feifan/Project/DemoGraduate/config/parameters.yaml";

int main(int argc, char **argv)
{
    if(argc != 2)
    {
        std::cerr << std::endl << "Usage: ./mono_tum yaml_path" << std::endl;
        return 1;
    }
    std::string config_file = std::string(argv[1]);
    param.readParameters(config_file);
    torch::jit::script::Module model;
    model = loadSegmentationModel(param.seg_model);

    if(param.whether_oneframe)
    {
        cv::Mat result;
        cv::Mat img;
        std::string ImageFilesnames;
        std::string LidarFilesnames;
        std::vector<PointCloud_process> pointcloud;
        LoadKitti_oneframe(param.image_file,
                           param.pcd_file,
                           ImageFilesnames,
                           LidarFilesnames);
        loadFile(ImageFilesnames,
                 LidarFilesnames,
                 img,
                 pointcloud);
        cv::Mat seg_result;
        visualizePointCloud(pointcloud);
        visualizePointCloud(pointcloud,img);
        seg_result = semanticSegmentation(img, model);
        auto tmp_result =segmentation(pointcloud,seg_result);
        result = CalandVisualize(img,tmp_result);
        cv::imshow("Result",result);
        cv::waitKey();
        cv::imwrite(param.result_file+"/result.png",result);
    }
    else
    {
        cv::VideoWriter result_video;
        cv::Size frame_size(param.param_cam.img_width,
                            param.param_cam.img_height);

        result_video.open(param.result_file+"/result.mp4",
                          cv::VideoWriter::fourcc('H', '2', '6', '4'),
                          param.param_cam.fps, 
                          frame_size, 
                          true);
        if(!result_video.isOpened())
        {
            std::cerr << "Could not open video file and wrtie!"<< std::endl;
            return -1;
        }
        std::vector<std::string>  ImageFilestream;
        std::vector<std::string>  LidarFilestream;
        std::vector<float> vTimestamps;
        LoadKitti(param.image_file,
                  param.pcd_file,param.
                  timestamp,ImageFilestream,
                  LidarFilestream,
                  vTimestamps);
        for(int i =0; i < vTimestamps.size(); i++)
        {
            cv::Mat result;
            cv::Mat img;
            std::string ImageFilesnames;
            std::string LidarFilesnames;
            std::vector<PointCloud_process> pointcloud;
            ImageFilesnames = ImageFilestream[i];
            LidarFilesnames = LidarFilestream[i];
            loadFile(ImageFilesnames,
                    LidarFilesnames,
                    img,
                    pointcloud);
            cv::Mat seg_result;
            seg_result = semanticSegmentation(img, model);
            auto tmp_result =segmentation(pointcloud,seg_result);
            result = CalandVisualize(img,tmp_result);
            cv::imshow("Result",result);
            int time = 30; // 默认值
            if (param.param_cam.fps > 0.1) {  // 防止除以0
                time = static_cast<int>(1000.0 / param.param_cam.fps);
            }
            cv::waitKey(time);
            result_video.write(result);
        }
        result_video.release();
    }   
    return 0;
}
