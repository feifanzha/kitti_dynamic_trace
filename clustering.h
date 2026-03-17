# pragma once

# include <pcl/point_cloud.h>
# include <pcl/point_types.h>
# include <pcl/filters/extract_indices.h>
# include <pcl/segmentation/extract_clusters.h>
# include <pcl/search/kdtree.h>
# include <unordered_map>
# include <vector>
# include <Eigen/Dense>
# include <opencv2/opencv.hpp>
# include <eigen3/Eigen/Dense>
# include "opencv2/core/core.hpp"
# include "opencv2/highgui/highgui.hpp"
# include "opencv2/imgproc/imgproc.hpp"
# include "opencv2/features2d/features2d.hpp"
# include "opencv2/core/eigen.hpp"

class PointCloud_process;
class TextReader;

std::unordered_map<int, 
                   std::unordered_map<int, 
                   std::vector<PointCloud_process>>> segmentation(std::vector<PointCloud_process> P_lidar,
                                                                                cv::Mat segment_result);
void calBBoxAndCentroid(std::vector<PointCloud_process> &cluster,
                        PointCloud_process &centroid,
                        cv::Point2f &top_left,
                        cv::Point2f &bottom_right);
            
cv::Mat CalandVisualize(const cv::Mat &img, std::unordered_map<int, 
                        std::unordered_map<int, 
                        std::vector<PointCloud_process>>> &clusterPoints);

struct pair_hash {
    template <class T1, class T2>
    std::size_t operator() (const std::pair<T1, T2>& p) const {
        auto h1 = std::hash<T1>{}(p.first);
        auto h2 = std::hash<T2>{}(p.second);
        return h1 ^ (h2 << 1);
    }
};

                            