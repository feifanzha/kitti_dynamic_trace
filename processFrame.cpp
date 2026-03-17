# include "processFrame.h"
# include "parameters.h"

extern TextReader param;

bool isInFrame(const cv::Point2f& pt)
{
    return (pt.x >= 0 && pt.x < param.param_cam.img_width &&
        pt.y >= 0 && pt.y < param.param_cam.img_height);
}

Eigen::Vector4f PointCloud_process::lidar2cam()
{
    return param.extrinsic_T_l2c * Point_lidar;
}

cv::Point2f PointCloud_process::lidar2fram()
{
    Eigen::Vector4f tmp = lidar2cam();
    if(tmp(2) <= 0)
    {
        whether_proj = false;
        return cv::Point2f(-1.0f,-1.0f);
    }
    else
    {
        return cam2fram(Eigen::Vector3f(tmp(0),tmp(1),tmp(2)), param.param_cam.whether_distortion, 
            param.param_cam.K, param.param_cam.dist);   
    }
    
}

cv::Point2f cam2fram(
    const Eigen::Vector3f &pt_cam,
    const bool is_distortion, 
    const Eigen::Matrix3f K, 
    const Eigen::Matrix<float,5,1> dist)
{
    cv::Point2f p_uv;
    if(is_distortion)
    {
        float k1 = dist(0);
        float k2 = dist(1);
        float p1 = dist(2);
        float p2 = dist(3);
        float k3 = dist(4);
        float x = pt_cam(0) / pt_cam(2);
        float y = pt_cam(1) / pt_cam(2);
        float r2 = x * x + y * y;
        float radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        float x_distorted = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        float y_distorted = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        float u = K(0,0) * x_distorted + K(0,2);
        float v = K(1,1) * y_distorted + K(1,2);
        return cv::Point2f(u, v);
    }
    else
    {
        Eigen::Vector3f pt_norm = pt_cam / pt_cam(2); // 归一化
        Eigen::Vector3f pt_img = K * pt_norm;          // 乘内参矩阵

        return cv::Point2f(pt_img(0), pt_img(1));
    }
}

void PointCloud_process::match_segment(cv::Mat &semantic)
{
    cv::Point2f P_uv_fram;
    P_uv_fram = lidar2fram();
    if(!whether_proj)
    {
        P_uv_fram = cv::Point2f(-1.0f,-1.0f);
        return ;
    }
    if(isInFrame(P_uv_fram))
    {
        int u = static_cast<int>(P_uv_fram.x);
        int v = static_cast<int>(P_uv_fram.y);
        label = semantic.at<uchar>(v,u);
        if(label >= 21)
        {
            label  = -1;
        }
    }
}

torch::jit::script::Module loadSegmentationModel(const std::string &model_path) 
{
    std::cout << "load segmentation model:" << std::endl;
    torch::jit::script::Module model;
    std::cout << model_path << std::endl;
    //auto device = at::kCPU;
    try {
        model = torch::jit::load(model_path,torch::kCUDA);
    } catch (const c10::Error& e) {
        std::cerr << "Error loading the model.\n";
        exit(EXIT_FAILURE);
    }
    return model;
}

cv::Mat semanticSegmentation(const cv::Mat &img,
                            torch::jit::Module &semantic_model)
{
    torch::Tensor input_tensor = torch::from_blob(img.data, {1, img.rows, img.cols, 3}, torch::kByte);
    input_tensor = input_tensor.permute({0, 3, 1, 2}).to(torch::kFloat).div(255.0).to(torch::kCUDA);

    torch::Tensor output = semantic_model.forward({input_tensor}).toTensor();
    output = output.argmax(1).squeeze().to(torch::kCPU).to(torch::kU8);

    cv::Mat seg_map(img.rows, img.cols, CV_8UC1, output.data_ptr());
    // cv::imshow("segmentation_result :", seg_map);
    // cv::waitKey();
    double minVal, maxVal;
    cv::minMaxLoc(seg_map, &minVal, &maxVal); 
    std::cout << "Max value: " << maxVal 
              <<";"
              << "Min value: "<< minVal
              <<std::endl;
    return seg_map.clone();
}


void visualizePointCloud(std::vector<PointCloud_process>& pointcloud) 
{
    // 创建一个黑色背景的图像
    cv::Mat vis_img = cv::Mat::zeros(param.param_cam.img_height,
                                     param.param_cam.img_width, 
                                     CV_8UC3);
    //std::vector<cv::Point> valid_uv_points;
    for (auto& point : pointcloud) 
    {
        if (!point.whether_proj) continue; // 如果设置了是否投影开关
        // 投影到图像坐标系
        cv::Point2f uv = point.lidar2fram();
        int u = static_cast<int>(std::round(uv.x));
        int v = static_cast<int>(std::round(uv.y));

        // 检查点是否在图像内
        if (isInFrame(uv)) 
        {
            vis_img.at<cv::Vec3b>(v, u) = cv::Vec3b(0, 0, 255);
            // 绘制一个小圆点，颜色根据标签变化（这里只用红色示例）
            //cv::circle(vis_img, uv, 2, cv::Scalar(0, 0, 255), -1); 
        }
    }
    cv::imshow("project pointcloud:", vis_img);
    cv::waitKey();
}

void visualizePointCloud(std::vector<PointCloud_process>& pointcloud,const cv::Mat &img)
{
    // 创建一个黑色背景的图像
    cv::Mat vis_img = img.clone();
    //std::vector<cv::Point> valid_uv_points;
    for (auto& point : pointcloud) 
    {
        if (!point.whether_proj) continue; // 如果设置了是否投影开关
        // 投影到图像坐标系
        cv::Point2f uv = point.lidar2fram();
        int u = static_cast<int>(std::round(uv.x));
        int v = static_cast<int>(std::round(uv.y));

        // 检查点是否在图像内
        if (isInFrame(uv)) 
        {
            vis_img.at<cv::Vec3b>(v, u) = cv::Vec3b(0, 0, 255);
            // 绘制一个小圆点，颜色根据标签变化（这里只用红色示例）
            //cv::circle(vis_img, uv, 2, cv::Scalar(0, 0, 255), -1); 
        }
    }
    cv::imshow("project pointcloud:", vis_img);
    cv::waitKey();
}