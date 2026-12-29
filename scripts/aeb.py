import time
from pathlib import Path
import mujoco
import mujoco.viewer

import numpy as np

script_dir = Path(__file__).resolve().parent
xml_path = script_dir / "../models/ackermann_car.xml"
m = mujoco.MjModel.from_xml_path(str(xml_path))
d = mujoco.MjData(m)

V_TARGET = 3.75
T_END = 4.0
D_BRAKE = 1.161 # stop dist + safety margin for V_TARGET
DISTMAX = 1000

# fault injection
FAULT = False
T_DROPOUT = 1.0

logs = {}
for key in ['time', 'vel_cmd', 'vel_fwd', 'vel_whl', 'gt_gap', 'hit', 'lidar_gap_raw', 'lidar_gap_recv', 'brake']:
  logs.setdefault(key, [])
  
with mujoco.viewer.launch_passive(m, d) as viewer:
  wheel_radius = m.geom_size[m.body_geomadr[m.body("rl_wheel").id], 0]
  wheel_names = ["act_fl_drive", "act_fr_drive", "act_rl_drive", "act_rr_drive"] 
  drive_id = [m.actuator(name).id for name in wheel_names]
  steer_names = ["act_fl_steer", "act_fr_steer"] 
  steer_id = [m.actuator(name).id for name in steer_names]

  chassis_id = m.geom("chassis_body").id
  obs_id = m.geom("obstacle_body").id
  # tracking camera
  with viewer.lock():
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = m.body("chassis").id
    viewer.cam.distance = 7
    viewer.cam.azimuth = 10.0
    viewer.cam.elevation = -30.0

  mujoco.mj_forward(m,d)
  brake_active = False
  # Close the viewer automatically after time.
  while viewer.is_running() and d.time < T_END:
    step_start = time.time()

    lidar_gap = d.sensor("rf_center").data[0]
    if lidar_gap < 0: lidar_gap = np.inf
    logs['lidar_gap_raw'].append(lidar_gap)

    if FAULT and d.time >= T_DROPOUT: lidar_gap = np.inf

    # brake if obs in sensor distance brake range 
    if not brake_active and lidar_gap != np.inf and lidar_gap <= D_BRAKE: brake_active = True
    if brake_active: w_cmd = 0
    else: w_cmd = V_TARGET / wheel_radius 

    # mj_step can be replaced with code that also evaluates
    # a policy and applies a control signal before stepping the physics.
    d.ctrl[drive_id] = w_cmd
    d.ctrl[steer_id] = 0
    plot_time = d.time
    mujoco.mj_step(m, d)

    logs['time'].append(plot_time)
    logs['vel_cmd'].append(w_cmd * wheel_radius)
    logs['vel_fwd'].append(d.sensor("imu_vel").data[0])
    logs['vel_whl'].append(d.sensor("enc_rl_vel").data[0] * wheel_radius)
    
    dist = mujoco.mj_geomDistance(m, d, chassis_id, obs_id, DISTMAX, None)
    logs['gt_gap'].append(dist)
    hit = False
    for i, c in enumerate(d.contact[: d.ncon]):
      if c.geom1 == obs_id or c.geom2 == obs_id:
        hit = True
        break
    logs['hit'].append(int(hit))
    logs['lidar_gap_recv'].append(lidar_gap)
    logs['brake'].append(brake_active)

    # Example modification of a viewer option: toggle contact points every two seconds.
    with viewer.lock():
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(d.time % 2)

    # Pick up changes to the physics state, apply perturbations, update options from GUI.
    viewer.sync()

    # Rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)

assert logs['time'], "empty logs"
assert not np.any(np.isclose(logs['gt_gap'], DISTMAX)), "gap >= distmax cap"
lengths = {k: len(v) for k, v in logs.items()}
assert len(set(lengths.values())) == 1, f"log length mismatch: {lengths}"
assert logs['time'][-1] >= T_END - 1.5 * m.opt.timestep, f"log ended early at t = {logs['time'][-1]:.3f}"

out_dir = script_dir / "../logs/aeb_data.npz"
out_dir.parent.mkdir(parents=True, exist_ok=True)
np.savez(out_dir, **logs, threshold=D_BRAKE, fault=FAULT, t_fault=T_DROPOUT)

assert not np.any(np.asarray(logs['hit']) == 1), "collision"