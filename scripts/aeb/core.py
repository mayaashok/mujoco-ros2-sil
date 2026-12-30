from dataclasses import dataclass
import mujoco
from pathlib import Path
import numpy as np

WHEEL_NAMES = ["act_fl_drive", "act_fr_drive", "act_rl_drive", "act_rr_drive"] 
WHEEL_BODY_NAMES = ["fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel"]
STEER_NAMES = ["act_fl_steer", "act_fr_steer"]
LIDAR_NAMES = ["rf_right2", "rf_right1", "rf_center", "rf_left1", "rf_left2"]
DIST_MAX = 1000
# read the sensor → controller decides → plant actuates → plant steps → check ground truth → log

@dataclass(frozen=True)
class Scenario:
    v_target: float = 3.75
    t_end: float = 4.0
    t_dropout: float = 1.0
    fault: bool = False
    d_brake: float = 1.161 # stop dist + safety margin for v_target

class Plant:
    def __init__(self, settings: Scenario, xml_rel_path: str = "../../models/ackermann_car.xml"):
        # loads m, d
        aeb_dir = Path(__file__).resolve().parent
        xml_path = (aeb_dir / xml_rel_path).resolve()
        assert xml_path.exists(), f"xml not found: {xml_path}"
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        # looks up every id & wheel radius
        self.drive_id = list(int(self.m.actuator(name).id) for name in WHEEL_NAMES)
        self.steer_id = list(int(self.m.actuator(name).id) for name in STEER_NAMES)
        self.wheel_geomids = list(int(self.m.body_geomadr[self.m.body(name).id]) for name in WHEEL_BODY_NAMES)
        self.chassis_geomid = self.m.geom("chassis_body").id
        self.chassis_bodyid = self.m.body("chassis").id
        self.obs_geomid = self.m.geom("obstacle_body").id
        self.lc_siteid = self.m.site("lidar_center").id
        self.floor_geomid = self.m.geom("floor").id
        self.cam_id = self.m.camera("front_camera").id
        self.cam_bodyid: int = int(self.m.cam_bodyid[self.cam_id])
        self.whl_r = self.m.geom_size[self.wheel_geomids[0], 0]
        # call forward
        self.settings = settings
        mujoco.mj_forward(self.m, self.d)

    def read_lidar(self):
        lidar_gap = self.d.sensor("rf_center").data[0]
        if lidar_gap < 0: lidar_gap = np.inf
        raw = lidar_gap
        if self.settings.fault and self.d.time >= self.settings.t_dropout:
            rcvd = np.inf
        else:
            rcvd = raw
        return raw, rcvd

    def read_scan_lidar(self):
        lidar_gaps = list(np.inf if (val := float(self.d.sensor(name).data[0])) < 0 else val for name in LIDAR_NAMES)
        return lidar_gaps

    def actuate(self, v_cmd):
        w_cmd = v_cmd / self.whl_r
        self.d.ctrl[self.drive_id] = w_cmd
        self.d.ctrl[self.steer_id] = 0

    def step(self):
        mujoco.mj_step(self.m, self.d)

    def ground_truth(self):
        gap = mujoco.mj_geomDistance(self.m, self.d, self.chassis_geomid, self.obs_geomid, DIST_MAX, None)
        hit = False
        for i, c in enumerate(self.d.contact[: self.d.ncon]):
            if c.geom1 == self.obs_geomid or c.geom2 == self.obs_geomid:
                hit = True
                break
        return gap, hit


class AEBController:
    def __init__(self, v_target, d_brake):
        self.v_target = v_target
        self.d_brake = d_brake
        self.brake_active = False

    def step(self, lidar_recv_gap):
        # brake if obs in sensor distance brake range 
        if not self.brake_active and lidar_recv_gap != np.inf and lidar_recv_gap <= self.d_brake:
            self.brake_active = True
        if self.brake_active: v_cmd = 0
        else: v_cmd = self.v_target
        return v_cmd