import time
import pyrealsense2 as rs
import cv2
import numpy as np
import urx as robot
import os
from math import sin, cos

def initialize_camera():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    rgb_sensor = None
    device = profile.get_device()

    for sensor in device.query_sensors():
        if sensor.get_stream_profiles()[0].stream_type() == rs.stream.color:
            rgb_sensor = sensor
            break

    # default is 64
    rgb_sensor.set_option(rs.option.saturation, 64)
    rgb_sensor.set_option(rs.option.auto_exposure_priority, 0)
    rgb_sensor.set_option(rs.option.enable_auto_white_balance, 1)
    rgb_sensor.set_option(rs.option.enable_auto_exposure, 1)
    rgb_sensor.set_option(rs.option.brightness, 5)
    rgb_sensor.set_option(rs.option.sharpness, 50)

    rgb_sensor.set_option(rs.option.backlight_compensation, 0)
    return pipeline

def initialize_robot(ip_address="192.168.40.18"):
    my_robot = robot.Robot(ip_address)
    return my_robot

def capture_calibration_images(pipeline, robot, chessboard_size, square_size, num_images=10):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((np.prod(chessboard_size), 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []  # 3d points in real world space
    imgpoints = []  # 2d points in image plane
    robot_poses = []

    for i in range(num_images):
        input("Move the robot to a new position and press Enter...")
        robot_pose = robot.get_pose()
        time.sleep(1)
        robot_pose = robot.get_pose()
        
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())

        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
        cv2.imshow("view", gray)
        cv2.waitKey(500)
        
        if ret:
            robot_poses.append(robot_pose)
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            cv2.drawChessboardCorners(color_image, chessboard_size, corners2, ret)
            cv2.imshow('Calibration Image', color_image)
            cv2.waitKey(500)
        else:
            print(f"Failed to detect chessboard at position {i+1}")

    cv2.destroyAllWindows()
    return objpoints, imgpoints, robot_poses

def capture_charuco_images(pipeline, robot, board, dictionary, num_images=10):
    objpoints = []  
    imgpoints = []  
    robot_poses = []
    
    charuco_detector = cv2.aruco.CharucoDetector(board)
    board_3d_corners = board.getChessboardCorners() 

    successful_captures = 0

    while successful_captures < num_images:
        input(f"Capture {successful_captures + 1}/{num_images}: Move the robot to a new position and press Enter...")
        
        time.sleep(1) 
        robot_pose = robot.get_pose()
        
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())
        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        debug_image = color_image.copy()

        charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)
        
        if marker_corners is not None and len(marker_corners) > 0:
            cv2.aruco.drawDetectedMarkers(debug_image, marker_corners, marker_ids)

        if charuco_corners is not None and charuco_ids is not None and len(charuco_corners) >= 4:
            
            cv2.aruco.drawDetectedCornersCharuco(debug_image, charuco_corners, charuco_ids, (0, 255, 0))
            
            current_objpoints = np.array([board_3d_corners[corner_id[0]] for corner_id in charuco_ids])

            robot_poses.append(robot_pose)
            imgpoints.append(charuco_corners)
            objpoints.append(current_objpoints)
            
            successful_captures += 1
            print(f"Success! Detected {len(charuco_corners)} corners.")
        else:
            print("Failed: Not enough ChArUco corners detected (need at least 4).")

        cv2.imshow('ChArUco Detection', debug_image)
        cv2.waitKey(500)

    cv2.destroyAllWindows()
    return objpoints, imgpoints, robot_poses

def calibrate_camera(objpoints, imgpoints, image_shape):
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_shape, None, None
    )
    return camera_matrix, dist_coeffs, rvecs, tvecs

def ur_pose_to_opencv(pose):
    print(pose)
    translation = np.array(pose.pos.list).reshape(3, 1)

    rot = np.array(pose.orient.list)

    rotation, _ = cv2.Rodrigues(rot)
    print(translation)
    print(rotation)
    return rotation, translation

def perform_hand_eye_calibration(robot_poses, rvecs, tvecs):

    robot_rotations = []
    robot_translations = []

    for pose in robot_poses:
        rot, trans = ur_pose_to_opencv(pose)
        robot_rotations.append(rot)
        robot_translations.append(trans)

    R_cam2gripper, T_cam2gripper = cv2.calibrateHandEye(
        robot_rotations, robot_translations, rvecs, tvecs, method=cv2.CALIB_HAND_EYE_TSAI
    )

    return R_cam2gripper, T_cam2gripper

def main():
    # Initialize the camera and robot
    pipeline = initialize_camera()
    # time.sleep(1)
    robot = initialize_robot()

    # Chessboard parameters
    chessboard_size = (7,9)
    square_size = 0.025  # Size of a square in meters
    squares_x = 5  # Number of squares in the X direction
    squares_y = 7  # Number of squares in the Y direction
    square_length = 0.0292  # Physical size of the square in meters (e.g., 30mm)
    marker_length = 0.0145  # Physical size of the ArUco marker inside the square (e.g., 22mm)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_100)

    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), 
        square_length, 
        marker_length, 
        dictionary
    )

    objpoints, imgpoints, robot_poses = capture_charuco_images(
        pipeline, 
        robot, 
        board, 
        dictionary, 
        num_images=15
    )
    
    pipeline.stop()

    camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_camera(
        objpoints, imgpoints, (1280,720)
    )

    R_cam2gripper, T_cam2gripper = perform_hand_eye_calibration(
        robot_poses, rvecs, tvecs
    )

    print(f"R_cam2gripper:\n{R_cam2gripper}")
    # 3x3 rotation matrix from camera to gripper.
    
    print(f"T_cam2gripper:\n{T_cam2gripper}")
    # 3x1 translation vector from camera to gripper.

    print(f"Camera Matrix:\n{camera_matrix}")
    # Camera intrinsic matrix

    print(f"Distortion Coefficients:\n{dist_coeffs}")
    # Distortion coefficients

if __name__ == "__main__":
    main()