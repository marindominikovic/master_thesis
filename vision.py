import os
import copy
import numpy as np
import open3d as o3d
import cv2
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
import pyrealsense2 as rs
import time
import math
from robodk import robolink, robomath
from spiral_search import PortInserter

REF_CAD_PATH = "charger_port.stl"
REF_IMG_PATH = "CCSTYPE2_13.png"

CAD_SCALE_FACTOR = 0.001 

class EdgeCorrelationMatcher:
    def __init__(self, blur_size=5, noise_threshold=20.0, use_polarity_invariance=True, use_clahe=False):
        self.noise_threshold = noise_threshold
        self.blur_ksize = (blur_size, blur_size) 
        self.use_polarity = use_polarity_invariance
        self.use_clahe = use_clahe

    def preprocess(self, img):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img.copy()
        
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4,4))
            gray = clahe.apply(gray)
        
        if self.blur_ksize[0] > 1:
            gray = cv2.GaussianBlur(gray, self.blur_ksize, 0)
        
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)

        mag = cv2.magnitude(gx, gy)
        
        mask_edge = mag > self.noise_threshold
        
        gx_norm = np.zeros_like(gx)
        gy_norm = np.zeros_like(gy)
        
        np.divide(gx, mag, out=gx_norm, where=mask_edge)
        np.divide(gy, mag, out=gy_norm, where=mask_edge)
        
        return gx_norm, gy_norm, mask_edge

    def rotate_padding(self, image, angle):
        h, w = image.shape[:2]
        cx, cy = w / 2, h / 2
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        
        cos_a = np.abs(M[0, 0])
        sin_a = np.abs(M[0, 1])
        new_w = int((h * sin_a) + (w * cos_a))
        new_h = int((h * cos_a) + (w * sin_a))
        
        M[0, 2] += (new_w / 2) - cx
        M[1, 2] += (new_h / 2) - cy
        
        return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC)

    def match(self, scene_img, template_img, scales=[1.0], angles=[0]):

        s_gx, s_gy, s_mask = self.preprocess(scene_img)
        
        best_score = -1.0
        best_rect = None
        
        s_h, s_w = s_gx.shape
        t_raw_h, t_raw_w = template_img.shape[:2]
        max_possible_dim = int(np.sqrt(t_raw_w**2 + t_raw_h**2) * max(scales))
        
        pad = max_possible_dim
        s_gx_pad = cv2.copyMakeBorder(s_gx, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        s_gy_pad = cv2.copyMakeBorder(s_gy, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

        for scale in scales:
            t_w = int(t_raw_w * scale)
            t_h = int(t_raw_h * scale)
            
            if t_w > s_w or t_h > s_h: 
                continue
            
            scaled_templ = cv2.resize(template_img, (t_w, t_h), interpolation=cv2.INTER_CUBIC)
            
            for angle in angles:
               
                rotated_templ = self.rotate_padding(scaled_templ, angle)
                rot_h, rot_w = rotated_templ.shape[:2]
             
                
                t_gx, t_gy, t_mask = self.preprocess_ngf(rotated_templ)
                
                num_edge_pixels = cv2.countNonZero(t_mask.astype(np.uint8))
                if num_edge_pixels < 8: 
                    continue

                score_x = cv2.matchTemplate(s_gx_pad, t_gx, cv2.TM_CCORR)
                score_y = cv2.matchTemplate(s_gy_pad, t_gy, cv2.TM_CCORR)
                
            
                raw_score = score_x + score_y
                
                if self.use_polarity:
                    
                    avg_score = np.abs(raw_score) / num_edge_pixels
                else:
                    avg_score = raw_score / num_edge_pixels
                
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(avg_score)
                
                if max_val > best_score:
                    best_score = max_val
                    cx = max_loc[0] - pad + rot_w // 2
                    cy = max_loc[1] - pad + rot_h // 2
                    
                    best_rect = ((cx, cy), (t_w, t_h), float(-angle))
                    
        print(f"Best Score: {best_score:.3f}")
        return best_score, best_rect

def get_rotation_matrix_from_vectors(vec1, vec2):

    a, b = (vec1 / np.linalg.norm(vec1)).reshape(3), (vec2 / np.linalg.norm(vec2)).reshape(3)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    
    if s < 1e-6:
        return -np.eye(3) if c < 0 else np.eye(3)

    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
    return rotation_matrix

def crop_point_cloud(pcd, rect, intrinsics):

    (cx, cy), (w, h), angle_deg = rect
    
    points_3d = np.asarray(pcd.points)
    
    if len(points_3d) == 0:
        print("Warning: Point cloud is empty.")
        return o3d.geometry.PointCloud()

    points_2d_homogeneous = intrinsics @ points_3d.T
    
    z_coords = points_2d_homogeneous[2, :]
    z_coords[z_coords == 0] = 0.0001
    
    u = points_2d_homogeneous[0, :] / z_coords
    v = points_2d_homogeneous[1, :] / z_coords
    
    u_shifted = u - cx
    v_shifted = v - cy

    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    
    u_rotated = u_shifted * cos_a + v_shifted * sin_a
    v_rotated = -u_shifted * sin_a + v_shifted * cos_a

    half_w = w / 2.0
    half_h = h / 2.0
    
    mask = (
        (u_rotated >= -half_w) & (u_rotated <= half_w) & 
        (v_rotated >= -half_h) & (v_rotated <= half_h) & 
        (z_coords > 0)
    )

    cropped_points = points_3d[mask]
    
    cropped_pcd = o3d.geometry.PointCloud()
    cropped_pcd.points = o3d.utility.Vector3dVector(cropped_points)
    
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
        cropped_pcd.colors = o3d.utility.Vector3dVector(colors[mask])
        
    return cropped_pcd

def fit_plane_to_points(pcd, distance_threshold=0.002):
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=3,
                                             num_iterations=1200)
    
    [a, b, c, d] = plane_model
    
    return plane_model, inliers

def place_model(cad_model, target_pos, plane_model, angle_deg, model_facing_axis='z'):
    a, b, c, d = plane_model

    scene_z = np.array([a, b, c])
    scene_z = scene_z / np.linalg.norm(scene_z)

    if np.dot(scene_z, -target_pos) < 0:
        scene_z = -scene_z

    rad = np.radians(angle_deg)

    temp_x = np.array([np.cos(rad), np.sin(rad), 0])
    
    scene_x = temp_x - (np.dot(temp_x, scene_z) * scene_z)

    norm_x = np.linalg.norm(scene_x)
    if norm_x < 1e-6:
        scene_x = np.array([1, 0, 0]) 
    else:
        scene_x = scene_x / norm_x
        
    scene_y = np.cross(scene_z, scene_x)
    
    R_world = np.column_stack((scene_x, scene_y, scene_z))
    
    aligned_model = copy.deepcopy(cad_model)
    
    center = aligned_model.get_center()
    aligned_model.translate(-center)
    max_bound = aligned_model.get_max_bound()
    face_z_offset = max_bound[2] 
    
    aligned_model.translate([0, 0, -face_z_offset])
    
    if model_facing_axis == 'y':
        R_fix = aligned_model.get_rotation_matrix_from_xyz((-np.pi/2, 0, 0))
        aligned_model.rotate(R_fix, center=(0,0,0))

    aligned_model.rotate(R_world, center=(0,0,0))
    aligned_model.translate(target_pos)
    
    return aligned_model, R_world

def get_3d_pos_on_plane(pixel_u, pixel_v, plane_model, intrinsics):
    a, b, c, d = plane_model
    
    if isinstance(intrinsics, dict):
        fx, fy = intrinsics['fx'], intrinsics['fy']
        cx, cy = intrinsics['cx'], intrinsics['cy']
    else:
        fx, fy = intrinsics.get_focal_length()
        cx, cy = intrinsics.get_principal_point()

    x_norm = (pixel_u - cx) / fx
    y_norm = (pixel_v - cy) / fy
    
    denominator = (a * x_norm + b * y_norm + c)
    
    if abs(denominator) < 1e-6:
        print("[Error] Ray is parallel to plane! Returning 0,0,0")
        return np.array([0, 0, 0])

    Z = -d / denominator
    X = Z * x_norm
    Y = Z * y_norm
    
    return np.array([X, Y, Z])

def send_mesh_to_robodk(open3d_geometry, item_name="Aligned_Connector", format="obj"):

    if isinstance(open3d_geometry, o3d.geometry.PointCloud):
        print(f"[Info] {item_name} is a PointCloud. Running Poisson reconstruction...")

        if not open3d_geometry.has_normals():
            print("  -> Estimating normals...")
            open3d_geometry.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
            open3d_geometry.orient_normals_consistent_tangent_plane(100)

        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(open3d_geometry, depth=8)
        geometry_to_save = mesh
        
    elif isinstance(open3d_geometry, o3d.geometry.TriangleMesh):
        geometry_to_save = open3d_geometry
    else:
        print("Unsupported geometry type!")
        return

    temp_filepath = os.path.abspath(f"{item_name}.{format}")
    o3d.io.write_triangle_mesh(temp_filepath, geometry_to_save)
    print(f"Saved local file: {temp_filepath}")

    RDK = robolink.Robolink()
    robot = RDK.Item('', robolink.ITEM_TYPE_ROBOT)
    
    if not robot.Valid():
        print("Error: No robot found in RoboDK!")
        return

    R_cam2gripper = np.array([
        [ 0.72359055,  0.60851839,  0.32576385],
        [-0.68994021,  0.62400048,  0.36688677],
        [ 0.01998055, -0.49023338,  0.87136216]
    ])
    T_cam2gripper_m = np.array([
        [-0.10245462],
        [-0.06258188],
        [-0.10623356]
    ])

    T_mm = T_cam2gripper_m * 1000.0
    camera_wrt_flange = robomath.Mat([
        [float(R_cam2gripper[0,0]), float(R_cam2gripper[0,1]), float(R_cam2gripper[0,2]), float(T_mm[0,0])],
        [float(R_cam2gripper[1,0]), float(R_cam2gripper[1,1]), float(R_cam2gripper[1,2]), float(T_mm[1,0])],
        [float(R_cam2gripper[2,0]), float(R_cam2gripper[2,1]), float(R_cam2gripper[2,2]), float(T_mm[2,0])],
        [0.0,                       0.0,                       0.0,                       1.0]
    ])
    
    current_tcp_pose = robot.Pose() 
    camera_world_pose = current_tcp_pose * camera_wrt_flange

    print(f"Importing {item_name} into RoboDK...")
    mesh_item = RDK.AddFile(temp_filepath)
    mesh_item.setName(item_name)
    
    mesh_item.setPose(camera_world_pose)
    print(f"{item_name} placed in RoboDK.")

def create_targets(target_pos_m, plane_model, angle):
    RDK = robolink.Robolink()
    robot = RDK.Item('', robolink.ITEM_TYPE_ROBOT)
    robot_base_frame = robot.Parent()
    RDK.setSimulationSpeed(1)
    RDK.setRunMode(6)
    
    normal_vector = np.array(plane_model[:3])
    z_axis = normal_vector / np.linalg.norm(normal_vector)
    
    if z_axis[2] > 0:
        z_axis = -z_axis

    ref_x = np.array([1.0, 0.0, 0.0])
    y_axis = np.cross(z_axis, ref_x)
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)

    target_pos_mm = np.array(target_pos_m) * 1000.0
    
    pose_obj_wrt_cam = robomath.Mat([
        [float(x_axis[0]), float(y_axis[0]), float(z_axis[0]), float(target_pos_mm[0])],
        [float(x_axis[1]), float(y_axis[1]), float(z_axis[1]), float(target_pos_mm[1])],
        [float(x_axis[2]), float(y_axis[2]), float(z_axis[2]), float(target_pos_mm[2])],
        [0.0,              0.0,              0.0,              1.0]
    ])

    R_cam2gripper = np.array([
        [ 0.72359055,  0.60851839,  0.32576385],
        [-0.68994021,  0.62400048,  0.36688677],
        [ 0.01998055, -0.49023338,  0.87136216]
    ])
    T_cam2gripper_m = np.array([
        [-0.10245462],
        [-0.06258188],
        [-0.10623356]
    ])
    T_mm = T_cam2gripper_m * 1000.0
    
    camera_wrt_flange = robomath.Mat([
        [float(R_cam2gripper[0,0]), float(R_cam2gripper[0,1]), float(R_cam2gripper[0,2]), float(T_mm[0,0])],
        [float(R_cam2gripper[1,0]), float(R_cam2gripper[1,1]), float(R_cam2gripper[1,2]), float(T_mm[1,0])],
        [float(R_cam2gripper[2,0]), float(R_cam2gripper[2,1]), float(R_cam2gripper[2,2]), float(T_mm[2,0])],
        [0.0,                       0.0,                       0.0,                       1.0]
    ])

    current_tcp_pose = robot.Pose() 
    target_world_pose = current_tcp_pose * camera_wrt_flange * pose_obj_wrt_cam

    gripper_alignment = robomath.rotx(180 * robomath.pi / 180.0)
    pick_pose = target_world_pose * gripper_alignment

    z_twist_rad = angle * robomath.pi / 180.0
    pick_pose = pick_pose * robomath.rotz(z_twist_rad)

    pick_pose = pick_pose * robomath.transl(0, 0, 5)
    approach_pose = pick_pose * robomath.transl(0, 0, -42)
    
    pick_target_name = "FINAL"
    existing_pick = RDK.Item(pick_target_name, robolink.ITEM_TYPE_TARGET)
    if existing_pick.Valid():
        existing_pick.Delete()

    pick_target = RDK.AddTarget(pick_target_name, itemparent=robot_base_frame)
    pick_target.setAsCartesianTarget()
    pick_target.setPose(pick_pose)
    pick_target.setRobot(robot)

    approach_target_name = "APPROACH"
    existing_approach = RDK.Item(approach_target_name, robolink.ITEM_TYPE_TARGET)
    if existing_approach.Valid():
        existing_approach.Delete()

    approach_target = RDK.AddTarget(approach_target_name, itemparent=robot_base_frame)
    approach_target.setAsCartesianTarget()
    approach_target.setPose(approach_pose)
    approach_target.setRobot(robot)
    
    robot.MoveJ(approach_target, True)
    robot.WaitMove()
    robot.Disconnect()
    time.sleep(0.2)
    robot.Disconnect()
    
    print("Created targets.")
    return pick_target

def create_camera_target(target_pos_m, plane_model, angle, standoff_mm=400.0):
    RDK = robolink.Robolink()
    robot = RDK.Item('', robolink.ITEM_TYPE_ROBOT)
    robot_base_frame = robot.Parent()
    RDK.setSimulationSpeed(1)
    RDK.setRunMode(6)
    
    normal_vector = np.array(plane_model[:3])
    plane_z = normal_vector / np.linalg.norm(normal_vector)
    
    if plane_z[2] > 0:
        plane_z = -plane_z

    new_cam_z = -plane_z
    
    current_y = np.array([0.0, 1.0, 0.0])
    new_cam_y = current_y - np.dot(current_y, new_cam_z) * new_cam_z
    new_cam_y = new_cam_y / np.linalg.norm(new_cam_y)
    
    new_cam_x = np.cross(new_cam_y, new_cam_z)
    new_cam_x = new_cam_x / np.linalg.norm(new_cam_x)

    target_pos_mm = np.array(target_pos_m) * 1000.0

    new_cam_pos = target_pos_mm - (new_cam_z * standoff_mm)

    T_new_cam_local = robomath.Mat([
        [float(new_cam_x[0]), float(new_cam_y[0]), float(new_cam_z[0]), float(new_cam_pos[0])],
        [float(new_cam_x[1]), float(new_cam_y[1]), float(new_cam_z[1]), float(new_cam_pos[1])],
        [float(new_cam_x[2]), float(new_cam_y[2]), float(new_cam_z[2]), float(new_cam_pos[2])],
        [0.0,                0.0,                0.0,                1.0]
    ])

    R_cam2gripper = np.array([
        [ 0.72359055,  0.60851839,  0.32576385],
        [-0.68994021,  0.62400048,  0.36688677],
        [ 0.01998055, -0.49023338,  0.87136216]
    ])
    T_cam2gripper_m = np.array([
        [-0.10245462],
        [-0.06258188],
        [-0.10623356]
    ])

    T_mm = T_cam2gripper_m * 1000.0
    
    camera_wrt_flange = robomath.Mat([
        [float(R_cam2gripper[0,0]), float(R_cam2gripper[0,1]), float(R_cam2gripper[0,2]), float(T_mm[0,0])],
        [float(R_cam2gripper[1,0]), float(R_cam2gripper[1,1]), float(R_cam2gripper[1,2]), float(T_mm[1,0])],
        [float(R_cam2gripper[2,0]), float(R_cam2gripper[2,1]), float(R_cam2gripper[2,2]), float(T_mm[2,0])],
        [0.0,                       0.0,                       0.0,                       1.0]
    ])

    z_twist_rad = angle * robomath.pi / 180.0
    T_new_cam_twisted = T_new_cam_local * robomath.rotz(z_twist_rad)

    current_tcp_pose = robot.Pose() 
    
    current_cam_world = current_tcp_pose * camera_wrt_flange
    
    new_cam_world = current_cam_world * T_new_cam_twisted

    new_tcp_pose = new_cam_world * camera_wrt_flange.inv()

    target_name = "Camera_View"
    
    existing_target = RDK.Item(target_name, robolink.ITEM_TYPE_TARGET)
    if existing_target.Valid():
        existing_target.Delete()

    cam_target = RDK.AddTarget(target_name, itemparent=robot_base_frame)
    cam_target.setAsCartesianTarget()
    cam_target.setPose(new_tcp_pose)
    cam_target.setRobot(robot)
    robot.MoveJ(cam_target, True)
    robot.WaitMove()
    
    return cam_target

def run_localization(img_scene, template, full_pcd, pcd_ref, o3d_intrinsics, K, isFine=False):
    
    custom_configuration = InferenceConfiguration(confidence_threshold=0.5)
    CLIENT = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key="" #insert API key
    )

    CLIENT.configure(custom_configuration)
    result = CLIENT.infer(cv2.cvtColor(img_scene, cv2.COLOR_BGR2RGB), model_id="ccs-type-2-eiegd/4")
    print(result)
    for prediction in result['predictions']:
        x = prediction['x']
        y = prediction['y']
        width = prediction['width']
        height = prediction['height']
        class_name = prediction['class']
        confidence = prediction['confidence']

        x1 = x - (width / 2)
        y1 = y - (height / 2)
        x2 = x + (width / 2)
        y2 = y + (height / 2)
        angle = 0

        print(f"Detected: {class_name} ({confidence:.2f})")
        print(f"Box Coordinates: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
        rect = ((prediction['x'], prediction['y']), (prediction['width'], prediction['height']), 0.0)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        viz = img_scene.copy()
        cv2.drawContours(viz, [box], 0, (0, 0, 255), 2)
        cv2.imshow("YOLO Match", viz)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        break

    crop = img_scene[int(y1):int(y2), int(x1):int(x2)]
   

    crop_was_rotated = False
    if crop.shape[1] > crop.shape[0]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        crop_was_rotated = True

    crop_h, crop_w = crop.shape[:2]
    tpl_h, tpl_w = template.shape[:2]

    if isFine:
        angles = np.arange(0, 12, 0.5)
        matcher = EdgeCorrelationMatcher(blur_size=3)
        max_scale = min(crop_w / tpl_w, crop_h / tpl_h)*1
        min_scale = max_scale * 0.65
        scales = np.linspace(min_scale, max_scale, 10)
        angle2 = get_port_orientation(crop)
    else:
        angles = np.arange(0, 360, 10)
        matcher = EdgeCorrelationMatcher(blur_size=5)
        max_scale = min(crop_w / tpl_w, crop_h / tpl_h)*1.05
        min_scale = max_scale * 0.7
        scales = np.linspace(min_scale, max_scale, 5)
        angle2 = None
    
    score, rect = matcher.match(crop, template, scales=scales, angles=angles)

    (local_cx, local_cy), (w, h), match_angle = rect

    if crop_was_rotated:
        orig_cx = local_cy
        orig_cy = crop_w - local_cx
        
        match_angle = (match_angle - 90) % 360
        
        local_cx = orig_cx
        local_cy = orig_cy

    global_cx = local_cx + int(x1)
    global_cy = local_cy + int(y1)

    if isFine and angle2 is not None:
        global_rect = ((global_cx, global_cy), (w, h), angle2)
        print(angle2)
    else:
        global_rect = ((global_cx, global_cy), (w, h), match_angle)
        print(match_angle)
    
    if rect is not None and not isFine:
        box = cv2.boxPoints(global_rect)
        box = np.int32(box)
        viz = img_scene.copy()
        cv2.drawContours(viz, [box], 0, (0, 0, 255), 2)
        cv2.imshow("Template Match", viz)
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    
    object_pcd = crop_point_cloud(full_pcd, global_rect, K)
    # o3d.visualization.draw_geometries([object_pcd])
    plane, inliers = fit_plane_to_points(object_pcd, distance_threshold=0.006)
    target_pos = get_3d_pos_on_plane(global_cx, global_cy, plane, o3d_intrinsics)

    if isFine:
        match_angle = angle2
    
    final_model, R_world = place_model(
        pcd_ref, 
        target_pos, 
        plane, 
        match_angle, 
        model_facing_axis='z'
    )

    return target_pos, plane, match_angle, final_model

def get_port_orientation(image_bgr, min_radius=15, max_radius=30):
    h, w = image_bgr.shape[:2]
    image_bgr = image_bgr[int(h/2) : int(h), 0 : int(w)]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (13, 13), 0)

    circles = cv2.HoughCircles(
        blurred, 
        cv2.HOUGH_GRADIENT, 
        dp=1.5, 
        minDist=27,
        param1=120, 
        param2=40, 
        minRadius=min_radius, 
        maxRadius=max_radius
    )

    if circles is None:
        print("No circles detected.")
        return None, image_bgr

    circles = np.uint16(np.around(circles[0, :]))

    merged_circles = []
    
    for current_circle in circles:
        cx, cy, r = current_circle
        is_concentric = False
        
        for i, kept_circle in enumerate(merged_circles):
            kx, ky, kr = kept_circle
            dist = math.hypot(cx - kx, cy - ky)
            
            if dist < min(r, kr):
                is_concentric = True
                break
                
        if not is_concentric:
            merged_circles.append((cx, cy, r))

    merged_circles = sorted(merged_circles, key=lambda x: x[2], reverse=True)
    
    if len(merged_circles) < 2:
        print("Could not find two distinct circles after merging.")
        return None, image_bgr
    
    target_circles = merged_circles[:2]

    c1 = target_circles[0]
    c2 = target_circles[1]
    
    if c1[0] > c2[0]:
        c1, c2 = c2, c1

    dx = int(c2[0]) - int(c1[0])
    dy = int(c2[1]) - int(c1[1])

    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    
    if angle_deg > 20 or angle_deg < -20:
        angle_rad = math.atan2(dx, dy)
        angle_deg = math.degrees(angle_rad)

    vis_img = image_bgr.copy()
    
    for cx, cy, r in merged_circles:
        color = (0, 255, 0) if (cx, cy, r) in target_circles else (0, 100, 100)
        cv2.circle(vis_img, (cx, cy), r, color, 2)
        cv2.circle(vis_img, (cx, cy), 2, (0, 0, 255), -1)
        
    cv2.line(vis_img, (c1[0], c1[1]), (c2[0], c2[1]), (255, 0, 0), 2)
    cv2.putText(vis_img, f"Angle: {angle_deg:.2f} deg", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.imshow("circles", vis_img)
    cv2.waitKey(2000)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return angle_deg

def capture():
    print("RealSense capture...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 6)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 6)

    profile = pipeline.start(config)
    decimation = rs.decimation_filter()
    decimation.set_option(rs.option.filter_magnitude, 2)

    spatial = rs.spatial_filter()
    spatial.set_option(rs.option.filter_magnitude, 2)
    spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
    spatial.set_option(rs.option.holes_fill, 0)

    temporal = rs.temporal_filter()
    hole_filling = rs.hole_filling_filter()
    device = profile.get_device()
    rgb_sensor = None
    depth_sensor = None

    for sensor in device.query_sensors():
        for item in sensor.get_stream_profiles():
            if item.stream_type() == rs.stream.depth:
                depth_sensor = sensor  
            if item.stream_type() == rs.stream.color: 
                rgb_sensor = sensor
    rgb_sensor.set_option(rs.option.saturation, 64)
    rgb_sensor.set_option(rs.option.auto_exposure_priority, 0)
    rgb_sensor.set_option(rs.option.enable_auto_white_balance, 1)
    rgb_sensor.set_option(rs.option.enable_auto_exposure, 0)
    rgb_sensor.set_option(rs.option.exposure, 78)
    rgb_sensor.set_option(rs.option.sharpness, 50)
    rgb_sensor.set_option(rs.option.backlight_compensation, 0)
    threshold_filter = rs.threshold_filter()

    depth_sensor.set_option(rs.option.exposure, 2089)

    align_to = rs.stream.color
    align = rs.align(align_to)
    for i in range(30):
        pipeline.wait_for_frames()
    try:
        while True:
            frames = pipeline.wait_for_frames()
            threshold_filter.set_option(rs.option.min_distance, 0.15)
            threshold_filter.set_option(rs.option.max_distance, 1.5)
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue

            filtered = spatial.process(depth_frame)
            filtered = temporal.process(filtered)
            filtered = hole_filling.process(filtered)

            depth_image = np.asanyarray(filtered.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color_image), 
                o3d.geometry.Image(depth_image),
                depth_scale=1000.0, 
                depth_trunc=1.8, 
                convert_rgb_to_intensity=False
            )

            intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            w = intrinsics.width
            h = intrinsics.height
            fx = intrinsics.fx
            fy = intrinsics.fy
            cx = intrinsics.ppx
            cy = intrinsics.ppy
            
            
            K = np.array([
                [fx,  0, cx],
                [ 0, fy, cy],
                [ 0,  0,  1]
            ])
                        
            o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)

            full_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd_image, 
                o3d_intrinsics
            )
            
            break 

    finally:
        pipeline.stop()

    return color_image, full_pcd, o3d_intrinsics, K, w, h

def undistort(color_image, w, h):
    cam_mtx = np.array([
            [917.82975612, 0, 626.28890328],
            [0, 914.48195996, 393.68985607],
            [0, 0, 1]])
    cam_dst = np.array([[0.11350949, -0.13847113,  0.00488508, -0.00988436, -0.09690933]])
    newcameramatrix, _ = cv2.getOptimalNewCameraMatrix(cam_mtx, cam_dst, (w, h), 1, (w, h))
    img = cv2.undistort(color_image, cam_mtx, cam_dst, None, newcameramatrix)
    return img

def main():

    #Coarse
    color_image, full_pcd, o3d_intrinsics, K, w, h = capture()
    directory = os.path.dirname(__file__)
    img_path = os.path.join(directory, REF_IMG_PATH)
    template = cv2.imread(img_path,0)

    if len(full_pcd.points) == 0: 
        return
    
    cad_path = os.path.join(directory, REF_CAD_PATH)
    if os.path.exists(cad_path):
        pcd_ref = o3d.io.read_triangle_mesh(cad_path).sample_points_poisson_disk(10000)
        pcd_ref.scale(CAD_SCALE_FACTOR, center=(0,0,0))
        pcd_ref.translate(-pcd_ref.get_center())
    else:
        print("CAD not found. Using dummy.")
        pcd_ref = o3d.geometry.TriangleMesh.create_box(0.15, 0.15, 0.05).sample_points_poisson_disk(2000)

    target_pos, plane, match_angle, final_model =  run_localization(color_image, template, full_pcd, pcd_ref, o3d_intrinsics, K)

    create_camera_target(target_pos, plane, match_angle, standoff_mm=410.00)

    #Fine
    color_image, full_pcd, o3d_intrinsics, K, w, h = capture()
    target_pos, plane, match_angle, final_model =  run_localization(color_image, template, full_pcd, pcd_ref, o3d_intrinsics, K, isFine=True)

    # o3d.visualization.draw_geometries([full_pcd, final_model])

    send_mesh_to_robodk(final_model, item_name="Target_Connector", format="obj")
    create_targets(target_pos, plane, match_angle+38)
    inserter = PortInserter("192.168.40.18")
    try:
        inserter.connect()
        inserter.execute()
    finally:
        inserter.disconnect()
   
if __name__ == "__main__":
    main()
