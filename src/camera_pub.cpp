#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <opencv2/opencv.hpp>

#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
#include <cstring>
#include <stdexcept>

class CameraPubCpp : public rclcpp::Node
{
public:
    CameraPubCpp()
    : Node("camera_pub_cpp")
    {
        /*
        ============================================================
        参数说明

        camera_id:
            摄像头编号。一般内置摄像头是 0，外接 USB 可能是 2 / 4。

        image_topic:
            发布图像的 topic。MediaPipe 节点订阅这个。

        width / height / fps:
            相机请求分辨率和帧率。

        show_window:
            是否显示原始相机窗口。
            注意：为了速度，默认 false。

        use_mjpeg:
            USB 摄像头建议 true。
            MJPG 一般比 YUYV 更容易跑到 30fps。

        print_fps:
            是否每秒打印实际发布帧率。
        ============================================================
        */

        this->declare_parameter<int>("camera_id", 0);
        this->declare_parameter<std::string>("image_topic", "/camera/image_raw");
        this->declare_parameter<std::string>("frame_id", "camera_frame");

        // 为了 MediaPipe 实时性，默认先用 320x240
        this->declare_parameter<int>("width", 320);
        this->declare_parameter<int>("height", 240);
        this->declare_parameter<double>("fps", 30.0);

        this->declare_parameter<bool>("show_window", false);
        this->declare_parameter<bool>("use_mjpeg", true);
        this->declare_parameter<bool>("print_fps", true);

        camera_id_ = this->get_parameter("camera_id").as_int();
        image_topic_ = this->get_parameter("image_topic").as_string();
        frame_id_ = this->get_parameter("frame_id").as_string();

        width_ = this->get_parameter("width").as_int();
        height_ = this->get_parameter("height").as_int();
        fps_ = this->get_parameter("fps").as_double();

        show_window_ = this->get_parameter("show_window").as_bool();
        use_mjpeg_ = this->get_parameter("use_mjpeg").as_bool();
        print_fps_ = this->get_parameter("print_fps").as_bool();

        if (fps_ <= 0.0) {
            fps_ = 30.0;
        }

        /*
        ============================================================
        打开摄像头

        cv::CAP_V4L2:
            Linux 下用 V4L2。
        ============================================================
        */

        cap_.open(camera_id_, cv::CAP_V4L2);

        if (!cap_.isOpened()) {
            RCLCPP_ERROR(
                this->get_logger(),
                "Failed to open camera_id=%d",
                camera_id_
            );
            throw std::runtime_error("camera open failed");
        }

        /*
        ============================================================
        重要：先设置 FOURCC，再设置分辨率和 FPS

        很多摄像头如果先设置 width/height，再设置 MJPG，
        参数可能不会按预期生效。
        ============================================================
        */

        if (use_mjpeg_) {
            cap_.set(
                cv::CAP_PROP_FOURCC,
                cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
            );
        }

        cap_.set(cv::CAP_PROP_FRAME_WIDTH, width_);
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height_);
        cap_.set(cv::CAP_PROP_FPS, fps_);

        // 尽量减少缓存，降低延迟
        cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);

        real_width_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
        real_height_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
        real_fps_ = cap_.get(cv::CAP_PROP_FPS);

        /*
        ============================================================
        Publisher

        SensorDataQoS:
            图像流推荐。
            best_effort，延迟低，不阻塞。
        ============================================================
        */

        image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            image_topic_,
            rclcpp::SensorDataQoS()
        );

        running_.store(true);

        /*
        ============================================================
        高速发布线程

        不使用 create_wall_timer。
        原因：
            timer 回调里面 cap_.read() 如果阻塞，会影响调度。
            独立线程可以直接按摄像头实际速度发布。
        ============================================================
        */

        capture_thread_ = std::thread(&CameraPubCpp::capture_loop, this);

        RCLCPP_INFO(this->get_logger(), "============================================");
        RCLCPP_INFO(this->get_logger(), "camera_pub_cpp fast version started");
        RCLCPP_INFO(this->get_logger(), "camera_id    : %d", camera_id_);
        RCLCPP_INFO(this->get_logger(), "image_topic  : %s", image_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "frame_id     : %s", frame_id_.c_str());
        RCLCPP_INFO(this->get_logger(), "request size : %d x %d", width_, height_);
        RCLCPP_INFO(this->get_logger(), "real size    : %d x %d", real_width_, real_height_);
        RCLCPP_INFO(this->get_logger(), "request fps  : %.2f", fps_);
        RCLCPP_INFO(this->get_logger(), "camera fps   : %.2f", real_fps_);
        RCLCPP_INFO(this->get_logger(), "use_mjpeg    : %s", use_mjpeg_ ? "true" : "false");
        RCLCPP_INFO(this->get_logger(), "show_window  : %s", show_window_ ? "true" : "false");
        RCLCPP_INFO(this->get_logger(), "============================================");
    }

    ~CameraPubCpp()
    {
        running_.store(false);

        if (capture_thread_.joinable()) {
            capture_thread_.join();
        }

        if (cap_.isOpened()) {
            cap_.release();
        }

        if (show_window_) {
            cv::destroyAllWindows();
        }
    }

private:
    void capture_loop()
    {
        cv::Mat frame_bgr;

        int frame_count = 0;
        auto fps_start_time = std::chrono::steady_clock::now();

        const auto sleep_when_fail = std::chrono::milliseconds(2);

        while (rclcpp::ok() && running_.load()) {
            /*
            ========================================================
            读一帧

            cap_.read() = grab + decode。
            如果这里慢，说明瓶颈在摄像头/驱动/USB/格式，不在 ROS publish。
            ========================================================
            */

            bool ok = cap_.read(frame_bgr);

            if (!ok || frame_bgr.empty()) {
                RCLCPP_WARN_THROTTLE(
                    this->get_logger(),
                    *this->get_clock(),
                    1000,
                    "Failed to read frame from camera"
                );

                std::this_thread::sleep_for(sleep_when_fail);
                continue;
            }

            /*
            ========================================================
            保证图像连续

            大多数情况下 cap_.read() 已经是连续内存。
            如果不是连续内存，clone 一次。
            ========================================================
            */

            if (!frame_bgr.isContinuous()) {
                frame_bgr = frame_bgr.clone();
            }

            /*
            ========================================================
            手动构造 sensor_msgs::msg::Image

            不用 cv_bridge::toImageMsg()，减少一点封装和动态分配开销。
            ========================================================
            */

            auto msg = sensor_msgs::msg::Image();

            msg.header.stamp = this->now();
            msg.header.frame_id = frame_id_;

            msg.height = static_cast<uint32_t>(frame_bgr.rows);
            msg.width = static_cast<uint32_t>(frame_bgr.cols);

            msg.encoding = "bgr8";
            msg.is_bigendian = false;

            msg.step = static_cast<uint32_t>(frame_bgr.cols * frame_bgr.elemSize());

            const size_t image_size = static_cast<size_t>(msg.step) * frame_bgr.rows;
            msg.data.resize(image_size);

            std::memcpy(
                msg.data.data(),
                frame_bgr.data,
                image_size
            );

            image_pub_->publish(msg);

            /*
            ========================================================
            可选显示

            为了速度，建议一直 false。
            真要看图，用 rqt_image_view 看 /camera/image_raw。
            ========================================================
            */

            if (show_window_) {
                cv::imshow("camera_pub_cpp_raw", frame_bgr);
                cv::waitKey(1);
            }

            /*
            ========================================================
            每秒打印实际发布 FPS
            ========================================================
            */

            frame_count++;

            auto now = std::chrono::steady_clock::now();
            double elapsed_sec =
                std::chrono::duration<double>(now - fps_start_time).count();

            if (print_fps_ && elapsed_sec >= 1.0) {
                double pub_fps = static_cast<double>(frame_count) / elapsed_sec;

                RCLCPP_INFO(
                    this->get_logger(),
                    "publish fps: %.2f, image size: %d x %d",
                    pub_fps,
                    frame_bgr.cols,
                    frame_bgr.rows
                );

                frame_count = 0;
                fps_start_time = now;
            }
        }
    }

private:
    int camera_id_;
    std::string image_topic_;
    std::string frame_id_;

    int width_;
    int height_;
    double fps_;

    int real_width_;
    int real_height_;
    double real_fps_;

    bool show_window_;
    bool use_mjpeg_;
    bool print_fps_;

    cv::VideoCapture cap_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;

    std::atomic<bool> running_;
    std::thread capture_thread_;
};


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    try {
        auto node = std::make_shared<CameraPubCpp>();
        rclcpp::spin(node);
    }
    catch (const std::exception &e) {
        std::cerr << "camera_pub_cpp exception: " << e.what() << std::endl;
    }

    rclcpp::shutdown();
    return 0;
}