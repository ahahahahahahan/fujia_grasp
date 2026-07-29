"""RealSense D435 相机模块，基于 hil-serl RSCapture 适配"""
import numpy as np
import pyrealsense2 as rs


class RealSenseCamera:
    """RealSense D435 RGB-D 相机采集，带深度后处理"""

    def __init__(
        self,
        serial_number: str,
        resolution: tuple = (640, 480),
        fps: int = 15,
        exposure: int = 40000,
        depth_scale_override: float = None,
    ):
        self.serial_number = serial_number
        self.pipe = rs.pipeline()
        self.cfg = rs.config()
        self.cfg.enable_device(serial_number)
        self.cfg.enable_stream(rs.stream.color, resolution[0], resolution[1], rs.format.bgr8, fps)
        self.cfg.enable_stream(rs.stream.depth, resolution[0], resolution[1], rs.format.z16, fps)

        self.profile = self.pipe.start(self.cfg)

        # 设置曝光
        sensor = self.profile.get_device().query_sensors()[0]
        sensor.set_option(rs.option.exposure, exposure)

        # 深度对齐到彩色
        self.align = rs.align(rs.stream.color)

        # 深度比例
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_scale_override or depth_sensor.get_depth_scale()

        # 深度后处理滤波器
        self.spatial_filter = rs.spatial_filter()
        self.spatial_filter.set_option(rs.option.filter_magnitude, 2)
        self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
        self.spatial_filter.set_option(rs.option.filter_smooth_delta, 20)
        self.temporal_filter = rs.temporal_filter()
        self.hole_filter = rs.hole_filling_filter()

        # 提取内参
        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self.intrinsics = intr
        self.K = np.array([
            [intr.fx, 0, intr.ppx],
            [0, intr.fy, intr.ppy],
            [0, 0, 1],
        ])

        # 预热几帧
        for _ in range(10):
            self.pipe.wait_for_frames()

    def capture(self) -> tuple:
        """采集一帧 RGB-D
        
        Returns:
            rgb: (H, W, 3) uint8, RGB 格式
            depth: (H, W) float32, 单位米
            K: (3, 3) 内参矩阵
        """
        frames = self.pipe.wait_for_frames()
        aligned = self.align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        # 深度后处理
        depth_frame = self.spatial_filter.process(depth_frame)
        depth_frame = self.temporal_filter.process(depth_frame)
        depth_frame = self.hole_filter.process(depth_frame)

        rgb = np.asarray(color_frame.get_data())[..., ::-1].copy()  # BGR -> RGB
        depth_raw = np.asarray(depth_frame.get_data()).astype(np.float32)
        depth_m = depth_raw * self.depth_scale  # 转为米

        return rgb, depth_m, self.K.copy()

    def get_intrinsics(self) -> np.ndarray:
        """返回 3x3 内参矩阵"""
        return self.K.copy()

    def close(self):
        """关闭相机"""
        self.pipe.stop()
