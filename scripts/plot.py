import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

script_dir = Path(__file__).resolve().parent
data = np.load(script_dir / "../logs/aeb_data.npz")
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 7))

# plot vel vs time
t = np.array(data['time'])
v_cmd = np.array(data['vel_cmd'])
v_fwd = np.array(data['vel_fwd'])
v_whl = np.array(data['vel_whl'])
brake_flag = np.array(data['brake'])

brake = (brake_flag == 1).any()
if brake:
    brake_idx = np.argmax((brake_flag == 1))
    t_brake = t[brake_idx]

ax1.plot(t, v_cmd, label="commanded")
ax1.plot(t, v_fwd, label="forward")
ax1.plot(t, v_whl, label="wheel")
if brake:
    ax1.axvline(t_brake, color="c", linestyle="--", label="brake cmd")
ax1.legend()
ax1.set_ylabel("Velocity (m/s)")
ax1.set_title("Velocities Over Time")
ax1.grid(True)

# plot gap
hit_flag = np.array(data['hit'])
gt_gap = np.array(data['gt_gap'])
lidar_gap_raw = np.array(data['lidar_gap_raw'])
lidar_gap_recv = np.array(data['lidar_gap_recv'])
d_brake = np.array(data['threshold'])
fault = np.array(data['fault'])
t_fault = np.array(data['t_fault'])

ax2.plot(t, brake_flag, label="brake flag")
ax2.plot(t, hit_flag, label="collision flag")
ax2.plot(t, gt_gap, label="gt")
ax2.plot(t, lidar_gap_raw, label="raw lidar")
ax2.plot(t, lidar_gap_recv, label="rcvd lidar")
if brake:
    ax2.axvline(t_brake, color="c", linestyle="--", label="brake cmd")
if fault:
    ax2.axvline(t_fault, color="r", linestyle="--", label="lidar fault")
ax2.axhline(d_brake, color="m", linestyle="--", label="brake dist/thresh")
ax2.legend()
ax2.set_ylabel("Gap (m)")
ax2.set_title("Gap Over Time")
ax2.grid(True)

# plot deceleration
a = np.gradient(v_fwd, t)
ax3.plot(t, a, label="accel")
if brake:
    ax3.axvline(t_brake, color="c", linestyle="--", label="brake cmd")
ax3.legend()
ax3.set_ylabel("Acceleration (m/s^2)")
ax3.set_title("Acceleration Over Time")
ax3.grid(True)

ax3.set_xlabel("Time (s)")
plt.tight_layout()

if brake:
    stop_dist = gt_gap[brake_idx] - gt_gap[-1]
    ax3.text(
        0.75, 0.1, 
        f"Stopping Distance: {stop_dist:.3f} m\nSuggested Thresh: {(stop_dist+0.5):.3f} m\n D_BRAKE Thresh: {d_brake:.3f} m", 
        transform=ax3.transAxes,
        fontsize=11,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.4')
    )
plt.gcf().canvas.manager.set_window_title("Mujoco Logs")
plt.show()