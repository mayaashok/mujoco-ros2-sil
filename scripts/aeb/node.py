import time
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy

from std_msgs.msg import String, ColorRGBA, Header
from rosgraph_msgs.msg import Clock
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import LaserScan, Image, CameraInfo, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster


from core import Scenario, Plant, AEBController
import numpy as np
import mujoco

TF_HZ = 100.0
MARKER_HZ = 1.0
SCAN_HZ = 10.0
CAM_HZ = 10.0

# lidar rays
HIT_COLOR = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0) # red
NO_HIT_COLOR = ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.2) # light cyan
# semantic segmentation
COLOR_UNKNOWN = np.array([255, 0, 255], dtype=np.uint8) # magenta
COLOR_GROUND = np.array([0, 128, 128], dtype=np.uint8) # teal
COLOR_SKY = np.array([15, 30, 80], dtype=np.uint8) # dark blue
COLOR_OBSTACLE = np.array([230, 50, 50], dtype=np.uint8) # red
COLOR_VEHICLE = np.array([40, 140, 255], dtype=np.uint8) # blue


class MujocoSim(Node):

    def __init__(self):
        super().__init__('mujoco_sim')
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        self.rays_pub = self.create_publisher(Marker, '/scan_rays', 10)
        self.aeb_scenario = Scenario()
        self.plant = Plant(self.aeb_scenario)
        self.controller = AEBController(self.aeb_scenario.v_target, self.aeb_scenario.d_brake)
        self.adr = self.plant.m.jnt_qposadr[self.plant.m.joint("root").id]
        # foxglove visualization
        self.latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, "/markers", self.latched)
        self.renderer = mujoco.Renderer(self.plant.m, height=240, width=320)
        self.scene_option = mujoco.MjvOption()
        self.scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.camera_pub = self.create_publisher(Image, "/front_camera/rgb", 10)
        self.depth_far_threshold = 0.99 * self.plant.m.vis.map.zfar * self.plant.m.stat.extent
        self.depth_pub = self.create_publisher(Image, "/front_camera/depth", 10)
        # semantic seg table
        self.geom_color_lut = np.tile(COLOR_UNKNOWN, (self.plant.m.ngeom, 1))
        self.geom_color_lut[self.plant.floor_geomid] = COLOR_GROUND
        self.geom_color_lut[self.plant.obs_geomid] = COLOR_OBSTACLE
        geom_root_bodies = self.plant.m.body_rootid[self.plant.m.geom_bodyid]
        self.geom_color_lut[geom_root_bodies == self.plant.chassis_bodyid] = COLOR_VEHICLE
        self.seg_pub = self.create_publisher(Image, "/front_camera/seg", 10)
        # camera calibration / info
        self.cam_info = CameraInfo()
        self.cam_info.height, self.cam_info.width = 240, 320
        self.cam_info.distortion_model = "plumb_bob"
        self.cam_info.d = [0.0,0.0,0.0,0.0,0.0]
        fy = (self.cam_info.height/2) / np.tan(np.deg2rad(self.plant.m.cam_fovy[self.plant.cam_id]/2))
        fx = fy
        cx = self.cam_info.width/2
        cy = self.cam_info.height/2
        self.cam_info.r = [1,0,0,0,1,0,0,0,1]
        self.cam_info.k = [fx,0,cx,0,fy,cy,0,0,1]
        self.cam_info.p = [fx,0,cx,0,0,fy,cy,0,0,0,1,0]
        self.cam_info.header.frame_id = "front_camera_optical_frame"
        self.cam_info_pub = self.create_publisher(CameraInfo, "/front_camera/camera_info", 10)
        # point cloud
        u, v = np.meshgrid(np.arange(self.cam_info.width), np.arange(self.cam_info.height), indexing='xy')
        self.x_factor = (u - cx) / fx
        self.y_factor = (v - cy) / fy
        self.point_pub = self.create_publisher(PointCloud2, "/front_camera/points", 10)        

    def sim_time_msg(self):
        time_ns = round(self.plant.d.time * 1_000_000_000)
        msg = Time()
        msg.sec = time_ns // 1_000_000_000
        msg.nanosec = time_ns % 1_000_000_000
        return msg
    
    def publish_clock(self):
        msg = Clock()
        msg.clock = self.sim_time_msg()
        # self.get_logger().info(f'Publishing (s): "{msg.clock.sec}.{msg.clock.nanosec:09d}"')
        self.clock_pub.publish(msg)

    def publish_tf(self):
        t = TransformStamped()
        t.header.stamp = self.sim_time_msg()
        t.header.frame_id = "odom"
        t.child_frame_id = "base_link"
        # gt from sim not estimate
        t.transform.translation.x = float(self.plant.d.qpos[self.adr+0])
        t.transform.translation.y = float(self.plant.d.qpos[self.adr+1])
        t.transform.translation.z = float(self.plant.d.qpos[self.adr+2])
        t.transform.rotation.w = float(self.plant.d.qpos[self.adr+3])
        t.transform.rotation.x = float(self.plant.d.qpos[self.adr+4])
        t.transform.rotation.y = float(self.plant.d.qpos[self.adr+5])
        t.transform.rotation.z = float(self.plant.d.qpos[self.adr+6])
        self.tf_broadcaster.sendTransform(t)
    
    def publish_static_tf(self):
        t = TransformStamped()
        t.header.stamp = self.sim_time_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "lidar_link"
        t.transform.translation.x = float(self.plant.m.site_pos[self.plant.lc_siteid][0])
        t.transform.translation.y = float(self.plant.m.site_pos[self.plant.lc_siteid][1])
        t.transform.translation.z = float(self.plant.m.site_pos[self.plant.lc_siteid][2])
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)
        c = TransformStamped()
        c.header.stamp = self.sim_time_msg()
        c.header.frame_id = "base_link"
        c.child_frame_id = "front_camera_optical_frame"
        pos, quat = self.base_to_camera()
        c.transform.translation.x = float(pos[0])
        c.transform.translation.y = float(pos[1])
        c.transform.translation.z = float(pos[2])
        c.transform.rotation.w = float(quat[0])
        c.transform.rotation.x = float(quat[1])
        c.transform.rotation.y = float(quat[2])
        c.transform.rotation.z = float(quat[3])
        self.static_tf_broadcaster.sendTransform(c)

    def geom_to_base(self, geom_id):
        p_chassis = self.plant.d.xpos[self.plant.chassis_bodyid]
        R_chassis = self.plant.d.xmat[self.plant.chassis_bodyid].reshape(3,3)
        p_geom = self.plant.d.geom_xpos[geom_id]
        R_geom = self.plant.d.geom_xmat[geom_id].reshape(3,3)
        rel_pos = R_chassis.T @ (p_geom - p_chassis)
        rel_rot = R_chassis.T @ R_geom
        rel_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(rel_quat, rel_rot.ravel())
        return rel_pos, rel_quat

    def base_to_camera(self):
        assert self.plant.cam_bodyid == self.plant.chassis_bodyid
        rel_pos = self.plant.m.cam_pos[self.plant.cam_id]
        rel_rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rel_rot, self.plant.m.cam_quat[self.plant.cam_id])
        rel_rot = rel_rot.reshape(3,3)
        rel_rot = rel_rot @ np.diag([1,-1,-1])
        rel_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(rel_quat, rel_rot.ravel())
        return rel_pos, rel_quat


    def set_marker_shape(self, marker, geom_id):
        geom_type = self.plant.m.geom_type[geom_id]
        size = self.plant.m.geom_size[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            marker.type = Marker.CUBE
            marker.scale.x = float(2.0 * size[0])
            marker.scale.y = float(2.0 * size[1])
            marker.scale.z = float(2.0 * size[2])
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            marker.type = Marker.CYLINDER
            diameter = float(2.0 * size[0])
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = float(2.0 * size[1])
        else:
            raise ValueError(f"invalid geom type {geom_type} for geom_id {geom_id}")
        
    def build_marker(self, geom_id, frame, ns, frame_locked: bool = False):
        if frame == "base_link":
            pos, quat = self.geom_to_base(geom_id)
        elif frame == "odom":
            pos = self.plant.d.geom_xpos[geom_id]
            quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, self.plant.d.geom_xmat[geom_id])
        else:
            raise ValueError(f"{geom_id}: invalid frame {frame!r}")
        marker = Marker()
        marker.frame_locked = frame_locked
        marker.header.frame_id = frame
        marker.header.stamp = self.sim_time_msg()
        marker.ns = ns
        marker.id = geom_id
        marker.action = Marker.ADD
        marker.pose.position.x = float(pos[0])
        marker.pose.position.y = float(pos[1])
        marker.pose.position.z = float(pos[2])
        marker.pose.orientation.w = float(quat[0])
        marker.pose.orientation.x = float(quat[1])
        marker.pose.orientation.y = float(quat[2])
        marker.pose.orientation.z = float(quat[3])
        self.set_marker_shape(marker, geom_id) # type and scale
        marker.color.r = float(self.plant.m.geom_rgba[geom_id][0])
        marker.color.g = float(self.plant.m.geom_rgba[geom_id][1])
        marker.color.b = float(self.plant.m.geom_rgba[geom_id][2])
        marker.color.a = float(self.plant.m.geom_rgba[geom_id][3])
        return marker

    def publish_markers(self):
        obs_marker = self.build_marker(self.plant.obs_geomid, "odom", "obs")
        chassis_marker = self.build_marker(self.plant.chassis_geomid, "base_link", "chassis", True)
        markers = [obs_marker, chassis_marker]
        for wheel_id in self.plant.wheel_geomids:
            wheel_marker = self.build_marker(wheel_id, "base_link", "wheels", True)
            markers.append(wheel_marker)
        msg = MarkerArray(markers=markers)
        self.marker_pub.publish(msg)

    def publish_scan(self, stamp, ranges):
        scan = LaserScan()
        scan.header.frame_id = "lidar_link"
        scan.header.stamp = stamp
        scan.angle_min = math.radians(-20)
        scan.angle_max = math.radians(20)
        scan.angle_increment = math.radians(10)
        scan.time_increment = 0.0
        scan.scan_time = 1 / SCAN_HZ
        scan.range_min = 0.0
        scan.range_max = 30.0
        scan.ranges = ranges
        self.scan_pub.publish(scan)

    def publish_ray(self, stamp, ranges):
        marker = Marker()
        marker.frame_locked = True
        marker.header.frame_id = "lidar_link"
        marker.header.stamp = stamp
        marker.ns = "scan_rays"
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.015

        for i, r in enumerate(ranges):
            is_hit = math.isfinite(r)
            r = float(r) if is_hit else float(30.0)
            r_color = HIT_COLOR if is_hit else NO_HIT_COLOR
            theta = -20 + i * 10
            p1 = Point(x=0.0, y=0.0, z=0.05)
            p2 = Point(x=float(r*np.cos(np.deg2rad(theta))), y=float(r*np.sin(np.deg2rad(theta))), z=0.0)
            marker.points.extend([p1, p2])
            marker.colors.extend([r_color, r_color])
        self.rays_pub.publish(marker)

    def publish_lidar(self):
        ranges = self.plant.read_scan_lidar()
        stamp = self.sim_time_msg()
        self.publish_scan(stamp, ranges)
        self.publish_ray(stamp, ranges)

    def publish_cameras(self):
        stamp = self.sim_time_msg()
        self.renderer.update_scene(self.plant.d, camera="front_camera", scene_option=self.scene_option)
        # rgb camera
        rgb = self.renderer.render()
        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = "front_camera_optical_frame"
        rgb_msg.height, rgb_msg.width = rgb.shape[:2]
        rgb_msg.encoding = "rgb8"
        rgb_msg.is_bigendian = False
        rgb_msg.step = rgb_msg.width * 3
        rgb_msg.data = rgb.tobytes()
        self.camera_pub.publish(rgb_msg)
        # depth camera
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        self.renderer.disable_depth_rendering()
        depth[depth >= self.depth_far_threshold] = np.nan
        depth_msg = Image() 
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = "front_camera_optical_frame"
        depth_msg.height, depth_msg.width = depth.shape[:2]
        depth_msg.encoding = "32FC1"
        depth_msg.is_bigendian = False
        depth_msg.step = depth_msg.width * 4
        depth_msg.data = depth.tobytes()
        self.depth_pub.publish(depth_msg)
        # point cloud
        d_sub = depth[::2, ::2]
        fx_sub = self.x_factor[::2, ::2]
        fy_sub = self.y_factor[::2, ::2]
        valid = np.isfinite(d_sub)
        z = d_sub[valid]
        x = fx_sub[valid] * z
        y = fy_sub[valid] * z
        points = np.column_stack((x, y, z)).astype(np.float32)
        header = Header()
        header.stamp = stamp
        header.frame_id = "front_camera_optical_frame"
        cloud_msg = point_cloud2.create_cloud_xyz32(header, points)
        self.point_pub.publish(cloud_msg)
        # semantic segmentation camera
        self.renderer.enable_segmentation_rendering()
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        seg_ids = seg[:, :, 0]
        seg_types = seg[:, :, 1]
        seg_rgb = np.full((*seg_ids.shape, 3), COLOR_SKY, dtype=np.uint8)
        valid_mask = (seg_types == mujoco.mjtObj.mjOBJ_GEOM) & (seg_ids >= 0)
        seg_rgb[valid_mask] = self.geom_color_lut[seg_ids[valid_mask]]
        seg_msg = Image()
        seg_msg.header.stamp = stamp
        seg_msg.header.frame_id = "front_camera_optical_frame"
        seg_msg.height, seg_msg.width = seg_rgb.shape[:2]
        seg_msg.encoding = "rgb8"
        seg_msg.is_bigendian = False
        seg_msg.step = seg_msg.width * 3
        seg_msg.data = seg_rgb.tobytes()
        self.seg_pub.publish(seg_msg)
        # camera calibration / info
        self.cam_info.header.stamp = stamp
        self.cam_info_pub.publish(self.cam_info)

    def destroy_node(self):
        self.renderer.close()
        super().destroy_node()


def hz_to_n(rate, timestep, name):
    assert rate > 0, f"{name}: rate {rate} <= 0"
    N = round((1.0/rate) / timestep)
    assert N >= 1, f"{name}: timestep ({timestep} s) slower than rate ({rate} Hz)"
    assert math.isclose(N*timestep, 1.0/rate, rel_tol=1e-9, abs_tol=1e-12), f"{name}: timestep doesn't evenly divide rate period"
    return N

def main(args=None):
    rclpy.init(args=args)
    node = MujocoSim()
    step_counter = 0
    finished = False

    N_TF = hz_to_n(TF_HZ, node.plant.m.opt.timestep, "/tf")
    N_MARKER = hz_to_n(MARKER_HZ, node.plant.m.opt.timestep, "/markers")
    N_SCAN = hz_to_n(SCAN_HZ, node.plant.m.opt.timestep, "/scan")
    N_CAMERA = hz_to_n(CAM_HZ, node.plant.m.opt.timestep, "/front_camera/rgb")

    try:
        start = time.perf_counter()
        node.publish_tf()
        node.publish_markers()
        node.publish_static_tf()
        while rclpy.ok():
            # read lidar → controller → actuate → step
            raw_lidar, rcvd_lidar = node.plant.read_lidar()
            v_cmd = node.controller.step(rcvd_lidar)
            node.plant.actuate(v_cmd)
            node.plant.step()

            if not finished and node.plant.d.time >= node.aeb_scenario.t_end:
                finished = True
                node.get_logger().info(f'scenario complete at {node.plant.d.time:.3f}, holding')

            step_counter += 1 
            node.publish_clock()
            if step_counter % N_TF == 0:
                node.publish_tf()
            if step_counter % N_MARKER == 0:
                node.publish_markers()
            if step_counter % N_SCAN == 0:
                node.publish_lidar()
            if step_counter % N_CAMERA == 0:
                node.publish_cameras()

            rclpy.spin_once(node, timeout_sec=0.0)
            # fixes drift
            target = start + node.plant.d.time # wall-clock time when sim moment occurs
            wait = target - time.perf_counter() # earliness / time to wait
            if wait > 0: time.sleep(wait)
            
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
