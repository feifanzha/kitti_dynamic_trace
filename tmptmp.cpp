void visualizePointCloud(std::vector<PointCloud_process>& pointcloud) 
{
    // 创建一个黑色背景的图像
    cv::Mat vis_img = cv::Mat::zeros(param.param_cam.img_height,
                                     param.param_cam.img_width, 
                                     CV_8UC3);
    std::vector<cv::Point> valid_uv_points;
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
            // 绘制一个小圆点，颜色根据标签变化（这里只用红色示例）
            cv::circle(vis_img, uv, 2, cv::Scalar(0, 0, 255), -1); 
        }
    }
    cv::imshow("project pointcloud:", vis_img);
    cv::waitKey();
}