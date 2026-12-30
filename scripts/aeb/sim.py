import time
from pathlib import Path
import mujoco
import mujoco.viewer

import numpy as np
from core import Scenario, Plant, AEBController


logs = {}
for key in ['time', 'vel_cmd', 'vel_fwd', 'vel_whl', 'gt_gap', 'hit', 'lidar_gap_raw', 'lidar_gap_recv', 'brake']:
  logs.setdefault(key, [])

aeb_scenario = Scenario()
plant = Plant(aeb_scenario)

with mujoco.viewer.launch_passive(plant.m, plant.d) as viewer:
  
  # tracking camera
  with viewer.lock():
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = plant.m.body("chassis").id
    viewer.cam.distance = 7
    viewer.cam.azimuth = 10.0
    viewer.cam.elevation = -30.0
  # initialize controller
  controller = AEBController(aeb_scenario.v_target, aeb_scenario.d_brake)

  # close the viewer automatically after time
  while viewer.is_running() and plant.d.time < aeb_scenario.t_end:
    step_start = time.time()
    # read lidar from plant
    raw_lidar, rcvd_lidar = plant.read_lidar()
    logs['lidar_gap_raw'].append(raw_lidar)
    # pass rcvd lidar to controller step
    v_cmd = controller.step(rcvd_lidar)
    # actuate with control signal before stepping the physics
    plant.actuate(v_cmd)
    plot_time = plant.d.time
    plant.step()

    logs['time'].append(plot_time)
    logs['vel_cmd'].append(v_cmd)
    logs['vel_fwd'].append(plant.d.sensor("imu_vel").data[0])
    logs['vel_whl'].append(plant.d.sensor("enc_rl_vel").data[0] * plant.whl_r)
    
    gap, hit = plant.ground_truth()
    logs['gt_gap'].append(gap)
    logs['hit'].append(int(hit))
    logs['lidar_gap_recv'].append(rcvd_lidar)
    logs['brake'].append(controller.brake_active)

    # example modification of a viewer option: toggle contact points every two seconds.
    with viewer.lock():
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(plant.d.time % 2)

    # pick up changes to the physics state, apply perturbations, update options from GUI
    viewer.sync()

    # rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = plant.m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)

assert logs['time'], "empty logs"
assert not np.any(np.isclose(logs['gt_gap'], 1000)), "gap >= distmax cap"
lengths = {k: len(v) for k, v in logs.items()}
assert len(set(lengths.values())) == 1, f"log length mismatch: {lengths}"
assert logs['time'][-1] >= aeb_scenario.t_end - 1.5 * plant.m.opt.timestep, f"log ended early at t = {logs['time'][-1]:.3f}"

aeb_dir = Path(__file__).resolve().parent
out_dir = aeb_dir / "../../logs/aeb_data.npz"
out_dir.parent.mkdir(parents=True, exist_ok=True)
np.savez(out_dir, **logs, threshold=aeb_scenario.d_brake, fault=aeb_scenario.fault, t_fault=aeb_scenario.t_dropout)

assert not np.any(np.asarray(logs['hit']) == 1), "collision"