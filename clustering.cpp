# include "clustering.h"
# include "processFrame.h"
# include "parameters.h"

extern TextReader param;

// static float clusterTolerance = param.torlence;
// static int minClusterSize = param.min_size;
// static int maxClusterSize = param.max_size;

const cv::Vec3b VOC_COLORMAP[21] = {
    {  0,   0,   0}, // 背景
    {128,   0,   0}, // 飞机
    {  0, 128,   0}, // 自行车
    {128, 128,   0}, // 鸟
    {  0,   0, 128}, // 船
    {128,   0, 128}, // 瓶子
    {  0, 128, 128}, // 公共汽车
    {128, 128, 128}, // 汽车
    { 64,   0,   0}, // 猫
    {192,   0,   0}, // 椅子
    { 64, 128,   0}, // 牛
    {192, 128,   0}, // 餐桌
    { 64,   0, 128}, // 狗
    {192,   0, 128}, // 马
    { 64, 128, 128}, // 摩托车
    {192, 128, 128}, // 人
    {  0,  64,   0}, // 盆栽植物
    {128,  64,   0}, // 羊
    {  0, 192,   0}, // 沙发
    {128, 192,   0}, // 火车
    {  0,  64, 128}  // 电视/显示器
};


std::unordered_map<int, 
                   std::unordered_map<int, 
                   std::vector<PointCloud_process>>> segmentation(std::vector<PointCloud_process> P_lidar,
                                                                                cv::Mat segment_result)
{
    //std::cout<< clusterTolerance<<","<<minClusterSize<<","<<maxClusterSize<<std::endl;
    std::unordered_map<int, std::vector<PointCloud_process>> labelToPoints;
    std::unordered_map<std::pair<int,int>, 
                       PointCloud_process*, 
                       pair_hash> uv_to_point;

    std::cout<< "clustering related points"<<std::endl;
    for( auto &cloud : P_lidar)
    {
        cloud.match_segment(segment_result);
        if(cloud.label == -1||!cloud.whether_proj) continue;
        auto uv = cloud.lidar2fram();
        if (uv.x <= 0 || uv.y <= 0) continue;
        else if(cloud.label >=0 && cloud.label <21 )
        {
            labelToPoints[cloud.label].push_back(cloud);
            int u = static_cast<int>(uv.x);
            int v = static_cast<int>(uv.y);
            uv_to_point[{v,u}] = &cloud;
        }
    }

    cv::Mat mask = cv::Mat::zeros(segment_result.size(), CV_8UC1);
    for ( int pu = 0;  pu < mask.rows; pu++ )
    {
        for( int pv = 0; pv < mask.cols; pv++)
        {
            auto p_label =  segment_result.at<uchar>(pu,pv);
            if(p_label >0 && p_label < 21)
            {
                mask.at<uchar>(pu, pv) = 255;
            }
        }
    }
    // cv::imshow("mask results",mask);
    // cv::waitKey();
    cv::Mat cluster_lab;

    int num_components = cv::connectedComponents(mask, cluster_lab, 8); 

    // cv::Mat cluster_lab_norm;
    // cluster_lab.convertTo(cluster_lab_norm, CV_8U, 255.0 / (num_components - 1));
    // cv::imshow("connected components results", cluster_lab_norm);
    // cv::waitKey();

    std::cout <<"label to points' size:" << labelToPoints.size() << std::endl;
    std::unordered_map<int, 
                    std::unordered_map<int, 
                    std::vector<PointCloud_process>>> result;
    std::vector<std::vector<int>> index(21);
    int pos;          
    for ( int pu = 0;  pu < mask.rows; pu++ )
    {
        for( int pv = 0; pv < mask.cols; pv++)
        {
            auto p_label =  segment_result.at<uchar>(pu,pv);
            if(p_label >0 && p_label < 21)
            {
                auto n_label = segment_result.at<uchar>(pu, pv);
                auto n_id = cluster_lab.at<int>(pu,pv);
                auto it = std::find(index[n_label].begin(),
                          index[n_label].end(),
                          n_id);
                //std::vector<PointCloud_process> cluster_points;
                if(it != index[n_label].end())
                {
                    pos = std::distance(index[n_label].begin(), it);
                }
                else
                {
                    index[n_label].push_back(n_id);
                    pos = index[n_label].size() -1;
                }
                //std::cout << n_id;
                
                auto aa = uv_to_point.find({pu,pv});
                if(aa != uv_to_point.end())
                {
                    result[n_label][pos].push_back(*(aa->second));
                }
                else continue;
            }
        }
    }
    
    size_t total_points = 0;
    for (const auto& [n_label, cluster_map] : result) {
        for (const auto& [cluster_id, points_vec] : cluster_map) {
            total_points += points_vec.size();
        }
    }

    std::cout<< "result_finished" <<std::endl;
    std::cout<< "result size" << total_points <<std::endl;
    return result;
}

void calBBoxAndCentroid(std::vector<PointCloud_process> &cluster,
    PointCloud_process &centroid,
    cv::Point2f &top_left,
    cv::Point2f &bottom_right) 
{
    float min_u = 1e9, min_v = 1e9, max_u = -1, max_v = -1;
    int count = 0;

    for (auto& p : cluster) 
    {
        if(p.label <0 || p.label >= 21 ) continue;
        cv::Point2f uv = p.lidar2fram();
        if(isInFrame(p.lidar2fram()) && p.whether_proj)
        {
            centroid.Point_lidar.head<3>() += p.Point_lidar.head<3>();
            count ++;
            min_u = std::min(min_u, uv.x);
            min_v = std::min(min_v, uv.y);
            max_u = std::max(max_u, uv.x);
            max_v = std::max(max_v, uv.y);
        }
    
    }

    centroid.Point_lidar.head<3>() /= count;
    top_left = cv::Point2f(min_u, min_v);
    bottom_right = cv::Point2f(max_u, max_v);
}

cv::Mat CalandVisualize(const cv::Mat &img, std::unordered_map<int, 
                                         std::unordered_map<int, 
                                         std::vector<PointCloud_process>>> &clusterPoints)
{
    cv::Mat vis_img = img.clone();
    //std::cout << clusterPoints.size() <<std::endl;
    for (auto& [label, cluster_map] : clusterPoints) {
        
        for (auto& [cid, clustered_pts] : cluster_map) {
            PointCloud_process centroid(0.0f,0.0f,0.0f);
            if(label ==0 || label >=21 ) continue;
            if (clustered_pts.empty()) continue;

            
            cv::Point2f top_left, bottom_right;
            calBBoxAndCentroid(clustered_pts, centroid, top_left, bottom_right);

            Eigen::Vector3f tmp_point = centroid.Point_lidar.head<3>();
            float distance = tmp_point.norm();
            float azimuth = std::atan2(tmp_point(0), tmp_point(2)) * 180.0 / M_PI;
                cv::rectangle(vis_img, cv::Point(top_left),
                          cv::Point(bottom_right),
                          cv::Scalar(0, 0, 255), 2);
                cv::Point2f uv = centroid.lidar2fram();
                cv::circle(vis_img, uv, 4, cv::Scalar(0, 255, 0), -1);
                std::stringstream ss;
                ss << "D:" << std::fixed << std::setprecision(2) 
                        << distance << "m, "
                << "A:" << std::setprecision(1) 
                        << azimuth << " deg";

                cv::putText(vis_img, ss.str(), cv::Point(top_left.x, top_left.y - 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            
        }
    }
    return vis_img;
}

