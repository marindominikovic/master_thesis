import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import rtde_receive
import cv2
import numpy as np


ROBOT_IP = "192.168.40.18"  
MAX_POINTS = 220
UPDATE_INTERVAL_MS = 30     
ALPHA = 0.15                
DEADBAND_N = 2.0            

# State variables
filtered_ft = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
first_read = True

t_data = []
fx_data = []
fy_data = []
fz_data = []

fig, ax_force = plt.subplots(figsize=(10, 6))
fig.canvas.manager.set_window_title("Live UR5 TCP Forces (Tool Frame)")
fig.tight_layout(pad=3.0)

ax_force.set_title("Live TCP Forces (Newtons)")
ax_force.set_xlabel("Time (seconds)")
ax_force.set_ylabel("Force (N)")
ax_force.grid(True, linestyle='--', alpha=0.7)

line_fx, = ax_force.plot([], [], label='Fx (Red)', color='red', linewidth=1.5)
line_fy, = ax_force.plot([], [], label='Fy (Green)', color='green', linewidth=1.5)
line_fz, = ax_force.plot([], [], label='Fz (Blue)', color='blue', linewidth=1.5)
ax_force.legend(loc="upper left")

def update_plot(frame):
    global first_read, filtered_ft
    
    try:
        raw_ft_base = rtde_r.getActualTCPForce()
        current_pose = rtde_r.getActualTCPPose()
        current_time = time.time() - start_time
        
        R_tool_to_base, _ = cv2.Rodrigues(np.array(current_pose[3:6], dtype=np.float64))
        
        force_base = np.array(raw_ft_base[:3])
        torque_base = np.array(raw_ft_base[3:6]) 
        
        force_tool = np.dot(R_tool_to_base.T, force_base)
        torque_tool = np.dot(R_tool_to_base.T, torque_base)
        
        raw_ft_tool = list(force_tool) + list(torque_tool)
        
        if first_read:
            filtered_ft = list(raw_ft_tool)
            first_read = False
        else:
            for i in range(6):
                filtered_ft[i] = (ALPHA * raw_ft_tool[i]) + ((1.0 - ALPHA) * filtered_ft[i])
        
        plot_fx = filtered_ft[0] if abs(filtered_ft[0]) >= DEADBAND_N else 0.0
        plot_fy = filtered_ft[1] if abs(filtered_ft[1]) >= DEADBAND_N else 0.0
        plot_fz = filtered_ft[2] if abs(filtered_ft[2]) >= DEADBAND_N else 0.0

        t_data.append(current_time)
        fx_data.append(plot_fx)
        fy_data.append(plot_fy)
        fz_data.append(plot_fz)
        
        line_fx.set_data(t_data, fx_data)
        line_fy.set_data(t_data, fy_data)
        line_fz.set_data(t_data, fz_data)
        
        ax_force.relim()
        ax_force.autoscale_view(scalex=True, scaley=True)
        ax_force.set_xlim(max(0, current_time - (MAX_POINTS * UPDATE_INTERVAL_MS / 1000.0)), current_time + 0.1)

    except Exception as e:
        print(f"Error reading RTDE data: {e}")

    return line_fx, line_fy, line_fz

if __name__ == "__main__":
    print(f"Connecting to UR via RTDE at {ROBOT_IP}...")
    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        print("Connected! Close the window to stop.")
        
        start_time = time.time()
        
        ani = animation.FuncAnimation(
            fig, update_plot, interval=UPDATE_INTERVAL_MS, blit=False, cache_frame_data=False
        )
        
        plt.show()

    except Exception as e:
        print(f"Failed to connect or plot: {e}")
        
    finally:
        if 'rtde_r' in locals() and rtde_r is not None:
            rtde_r.disconnect()
            print("RTDE connection stopped.")
            
        if len(t_data) > 0:
            print("Saving the plot...")
            
            fig_full, ax_full = plt.subplots(figsize=(12, 6))
            ax_full.set_title("TCP Forces (Tool Frame)")
            ax_full.set_xlabel("Time (seconds)")
            ax_full.set_ylabel("Force (N)")
            ax_full.grid(True, linestyle='--', alpha=0.7)

            ax_full.plot(t_data, fx_data, label='Fx (Red)', color='red', linewidth=1.5)
            ax_full.plot(t_data, fy_data, label='Fy (Green)', color='green', linewidth=1.5)
            ax_full.plot(t_data, fz_data, label='Fz (Blue)', color='blue', linewidth=1.5)
            ax_full.legend(loc="upper left")

            filename = "insertion_forces_complete.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Plot saved successfully as '{filename}'.")