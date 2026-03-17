# include "parameters.h"
# include "processFrame.h"

TextReader param;

void TextReader::readParameters(std::string filename)
{
    cv::FileStorage fsSetting(filename, cv::FileStorage::READ);
    if(!fsSetting.isOpened())
    {
        std::cerr<<"ERROR: Wrong path to setting"<<std::endl;
    }

    std::cout<<"read file paths"<<std::endl;
    cv::FileNode commonNode = fsSetting["common"];
    commonNode["image_file"] >> image_file;
    commonNode["pcd_file"] >> pcd_file;
    commonNode["timestamp"] >> timestamp;
    commonNode["result_file"] >> result_file;
    commonNode["segment_model"] >> seg_model;
    commonNode["whether_oneframe"] >> whether_oneframe;

    std::cout<<"read camera's instrinction"<<std::endl;
    cv::FileNode cameraNode = fsSetting["camera"];
    cv::Mat instrin,distortion_para;
    cameraNode["camera_matrix"] >> instrin;
    cameraNode["dist_coeffs"] >> distortion_para;
    cameraNode["fps"] >> param_cam.fps;
    cameraNode["img_width"] >> param_cam.img_width;
    cameraNode["img_height"] >> param_cam.img_height;
    cameraNode["wheter_distortion"] >> param_cam.whether_distortion;
    instrin = instrin.reshape(1,3);
    cv::cv2eigen(instrin,param_cam.K);
    cv::cv2eigen(distortion_para,param_cam.dist);

    std::cout << "read extrintic between lidar and camera"<<std::endl;
    cv::Mat extrinsic;
    fsSetting["extrinsic"] >> extrinsic;
    extrinsic = extrinsic.reshape(1,4);
    cv::cv2eigen(extrinsic,extrinsic_T_l2c);

    std::cout << "read clustering parameters" << std::endl;
    cv::FileNode clusterNode = fsSetting["clustering"];
    clusterNode["clusterTolerance"] >> torlence;
    clusterNode["minClusterSize"] >> min_size;
    clusterNode["maxClusterSize"] >> max_size;

    std::cout<< torlence<<","<<min_size<<","<<max_size<<std::endl;
    std::cout<<"parameters has been read!"<<std::endl;
    std::cout<<"K : "<< param_cam.K<<std::endl;
    std::cout<<"distortion : "<<param_cam.dist<<std::endl;
    std::cout<<"extrinsic : "<< extrinsic_T_l2c <<std::endl;
    
    fsSetting.release();
}

void LoadKitti(
    const std::string &image_pth,
    const std::string &lidar_pth,
    const std::string &time_pth,
    std::vector<std::string> &ImageFilesnames,
    std::vector<std::string> &LidarFilesnames,
    std::vector<float> &vTimestamps)
{
    std::ifstream fTimes;
    fTimes.open(time_pth + "/timestamps.txt");

    if(!fTimes.is_open())
    {
        std::cerr <<"Cannot open time stamp files at: " 
        << time_pth +"/timestamps.txt"<< std::endl;
        return;   
    }

    while(!fTimes.eof())
    {
        std::string s;
        std::getline(fTimes, s);
        if(!s.empty())
        {
            size_t pos = s.find(' ');
            if (pos != std::string::npos)
            {
                std::string timePart = s.substr(pos + 1); // 从空格后截取
                // 进一步可以分离出 "14:18:15.074973833"
                // 这里也可以继续拆成小时、分钟、秒
                int hour = std::stoi(timePart.substr(0, 2));
                int minute = std::stoi(timePart.substr(3, 2));
                float second = std::stod(timePart.substr(6)); // 秒+小数部分

                // 统一换算成秒数（一天内的）
                float timestamp = hour * 3600 + minute * 60 + second;
                vTimestamps.push_back(timestamp);
            }
        }
    }
    for(size_t i = 0; i < vTimestamps.size(); i++)
    {
        std::stringstream ssImg, ssLidar;
        ssImg << image_pth + "/" << std::setfill('0') << std::setw(6) << i << ".png";
        ssLidar << lidar_pth + "/" << std::setfill('0') << std::setw(6) << i << ".bin";
        ImageFilesnames.push_back(ssImg.str());
        LidarFilesnames.push_back(ssLidar.str());
    }
    std::cout << "file paths for lidar and camera has been loaded!" << std::endl;
};

void LoadKitti_oneframe(
    const std::string &image_pth,
    const std::string &lidar_pth,
    std::string &ImageFilesnames,
    std::string &LidarFilesnames
    )
{
    ImageFilesnames = image_pth + "/" + "000010" + ".png";
    LidarFilesnames = lidar_pth + "/" + "000010" + ".bin";
}

std::vector<PointCloud_process> loadPointCloud(const std::string& bin_path) {
    std::vector<PointCloud_process> cloud;
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open lidar file at: " << bin_path << std::endl;
        return cloud;
    }
    PointXYZI point;
    while (ifs.read(reinterpret_cast<char*>(&point), sizeof(PointXYZI))) {
        cloud.emplace_back(point.x, point.y, point.z);
    }
    std::cout<< "lidar has been loaded"<<std::endl;
    return cloud;
}

cv::Mat loadImage(const std::string& image_path) {
    cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Failed to load image at: " << image_path << std::endl;
    }
    return image;
}

void loadFile(
    std::string &ImageFilesnames,
    std::string &LidarFilesnames,
    cv::Mat &image,
    std::vector<PointCloud_process> &cloud)
{
    std::cout << "loadImage: " << std::endl;
    image = loadImage(ImageFilesnames);
    std::cout << "loadLidar: " << std::endl;
    cloud = loadPointCloud(LidarFilesnames);
    std::cout << "file has been loaded!" << std::endl;
}