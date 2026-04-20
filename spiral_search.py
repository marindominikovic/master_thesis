import time
import math
import numpy as np
import cv2
import rtde_control
import rtde_receive
import dashboard_client

class PortInserter:
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_c = None
        self.rtde_r = None
        
        self.limits_approach = [0.01, 0.01, 0.05, 0.1, 0.1, 0.1]
        self.limits_final = [0.05, 0.05, 0.08, 0.1, 0.1, 0.1]

    @staticmethod
    def pose_trans(p_base, p_local):
        R_base, _ = cv2.Rodrigues(np.array(p_base[3:6], dtype=np.float64))
        T_base = np.eye(4)
        T_base[:3, :3] = R_base
        T_base[:3, 3] = p_base[:3]
        
        R_local, _ = cv2.Rodrigues(np.array(p_local[3:6], dtype=np.float64))
        T_local = np.eye(4)
        T_local[:3, :3] = R_local
        T_local[:3, 3] = p_local[:3]
        
        T_target = np.dot(T_base, T_local)
        rvec_target, _ = cv2.Rodrigues(T_target[:3, :3])
        
        return [T_target[0, 3], T_target[1, 3], T_target[2, 3], 
                rvec_target[0][0], rvec_target[1][0], rvec_target[2][0]]

    def connect(self):
        dash = dashboard_client.DashboardClient(self.robot_ip)
        dash.connect()
        dash.stop()
        dash.disconnect()
        self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
        self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)

    def disconnect(self):
        if self.rtde_c: self.rtde_c.disconnect()
        if self.rtde_r: self.rtde_r.disconnect()

    def execute(self):
        if not self.rtde_c or not self.rtde_r:
            return False
        time.sleep(2)
        task_frame = self.rtde_r.getActualTCPPose()
        start_pose = list(task_frame)

        selection_vector_approach = [0, 0, 1, 0, 0, 0]
        wrench_approach = [0.0, 0.0, 20.0, 0.0, 0.0, 0.0] 

        self.rtde_c.forceMode(task_frame, selection_vector_approach, wrench_approach, 2, self.limits_approach)
        time.sleep(0.1)

        contact_detected = False
        travel_distance = 0.0

        while True:
            current_pose = self.rtde_r.getActualTCPPose()
            tcp_speeds = self.rtde_r.getActualTCPSpeed()
            
            travel_distance = math.sqrt(sum((a - b)**2 for a, b in zip(start_pose[:3], current_pose[:3])))
            absolute_speed = math.sqrt(sum(v**2 for v in tcp_speeds[:3]))
            
            if absolute_speed < 0.5:
                contact_detected = True
                break
                
            if travel_distance > 0.03:
                break
                
            self.rtde_c.speedL([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.1)
            time.sleep(0.01)

        self.rtde_c.forceModeStop()
        time.sleep(0.1) 
        
        inserted = False

        if contact_detected and travel_distance <= 0.03:
            spiral_frame = self.rtde_r.getActualTCPPose()
            R_tool_to_base, _ = cv2.Rodrigues(np.array(spiral_frame[3:6], dtype=np.float64))
            
            selection_vector_spiral = [0, 0, 1, 0, 0, 1]
            wrench_spiral = [0.0, 0.0, 20.0, 0.0, 0.0, 0.0]
            
            self.rtde_c.forceMode(spiral_frame, selection_vector_spiral, wrench_spiral, 2, self.limits_approach)
            
            t = 0.0
            dt = 0.005
            spiral_speed = 1.0
            max_radius = 0.015
            growth_rate = 0.0005
            Kp = 1.0 
            
            try:
                while True:
                    radius = growth_rate * t
                    if radius > max_radius:
                        break
                        
                    angle = spiral_speed * t
                    dx = radius * math.cos(angle)
                    dy = radius * math.sin(angle)
                    
                    target_pose = self.pose_trans(spiral_frame, [dx, dy, 0, 0, 0, 0])
                    current_pose = self.rtde_r.getActualTCPPose()
                    
                    error_base = np.array(target_pose[:3]) - np.array(current_pose[:3])
                    error_tool = np.dot(R_tool_to_base.T, error_base)
                    error_tool[2] = 0.0 
                    
                    V_tool = error_tool * Kp
                    V_base = np.dot(R_tool_to_base, V_tool)
                    
                    self.rtde_c.speedL([V_base[0], V_base[1], V_base[2], 0.0, 0.0, 0.0], 0.25)
                    
                    displacement_base = np.array(current_pose[:3]) - np.array(spiral_frame[:3])
                    displacement_tool = np.dot(R_tool_to_base.T, displacement_base)
                    depth_change = displacement_tool[2]
                    
                    if depth_change > 0.008: 
                        time.sleep(0.5) 
                        inserted = True
                        
                        self.rtde_c.speedL([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 10.0)
                        time.sleep(0.1)
                        self.rtde_c.speedStop()
                        time.sleep(0.05)
                        self.rtde_c.forceModeStop()
                        break
                        
                    t += dt
                    time.sleep(dt)
                    
            finally:
                if not inserted:
                    time.sleep(0.05)
                    self.rtde_c.forceModeStop()
                    time.sleep(0.1)
        
        if inserted:
            time.sleep(1.0)
            
            self.rtde_c.zeroFtSensor()
            time.sleep(0.1) 
            
            push_frame = self.rtde_r.getActualTCPPose()
            R_tool_to_base, _ = cv2.Rodrigues(np.array(push_frame[3:6], dtype=np.float64))
            
            selection_vector_final = [0, 0, 1, 1, 1, 1]
            wrench_final = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
            
            self.rtde_c.forceMode(push_frame, selection_vector_final, wrench_final, 2, self.limits_final)
            
            t = 0.0
            dt = 0.01
            push_duration = 10.0
            
            Kp_force = 1.5 
            deadband = 5.0
            max_vel = 0.01 
            
            try:
                while t < push_duration:
                    force_base = self.rtde_r.getActualTCPForce()
                    force_tool = np.dot(R_tool_to_base.T, np.array(force_base[:3]))
                    
                    v_x = 0.0
                    v_y = 0.0
                    
                    if abs(force_tool[0]) > deadband:
                        excess_force = abs(force_tool[0]) - deadband
                        v_x = Kp_force * np.sign(force_tool[0]) * excess_force
                        
                    if abs(force_tool[1]) > deadband:
                        excess_force = abs(force_tool[1]) - deadband
                        v_y = Kp_force * np.sign(force_tool[1]) * excess_force

                    v_x = max(min(v_x, max_vel), -max_vel)
                    v_y = max(min(v_y, max_vel), -max_vel)

                    V_tool = np.array([v_x, v_y, 0.0])
                    V_base = np.dot(R_tool_to_base, V_tool)

                    self.rtde_c.speedL([V_base[0], V_base[1], 0.0, 0.0, 0.0, 0.0], 0.2)
                    
                    t += dt
                    time.sleep(dt)
                    
            finally:

                self.rtde_c.speedL([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 10.0)
                time.sleep(0.1)
                self.rtde_c.speedStop()
                time.sleep(0.05)
                self.rtde_c.forceModeStop()
                time.sleep(0.1)
                
            return True

        return False