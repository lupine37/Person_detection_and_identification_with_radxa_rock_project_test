import cv2
import os
import time
import threading
import subprocess
from PIL import Image
import numpy as np

class CameraConfig:
    def __init__(self):
        self.logging_enabled = True

        # Threading and camera handling
        self.lock = threading.Lock()
        self.fault = 0
        self.processing_paused = False
        self.detected_cameras = []
        self.caps = []
        self.camera_index = None
        self.reconnection_delay = 5
        self.rotation = 0
        self.running = True
        self.initial_camera_count = 0  # Track initial number of cameras
        self.accelaration_status = False
        self.camera_rotations = {}

    def setup_output_directories(self):
        self.output_dir_images = 'datasets/images'
        self.output_dir_labels = 'datasets/labels'
        os.makedirs(self.output_dir_images, exist_ok=True)
        os.makedirs(self.output_dir_labels, exist_ok=True)
        self.log("Output directories created.")

    def log(self, message):
        if self.logging_enabled:
            print(f"[Camera_Config] {message}")
    
    def camera_detected(self, index):
        try:
            camera_info = {'index': index, 'bus_info': None}
            device_path = f'/dev/video{index}'
            
            cap = cv2.VideoCapture(index)
            time.sleep(0.1)
            if not cap.isOpened():
                return None
                
            ret, frame = cap.read()
            if not ret:
                cap.release()
                return None
                
            try:
                cmd = ['v4l2-ctl', '--device=' + device_path, '--all']
                output = subprocess.check_output(cmd, universal_newlines=True)
                for line in output.split('\n'):
                    # self.log(f"Camera info line: {line.strip()}")
                    if 'Bus info' in line:
                        camera_info['bus_info'] = line.split(':', 1)[1].strip()
                    elif 'Card type' in line:
                        camera_info['card'] = line.split(':', 1)[1].strip()

                if camera_info['bus_info']:
                    self.log(f"Camera detected at index {index} of bus info: {camera_info['bus_info']}")

                    if camera_info['card'] and 'Brio 305' in camera_info['card']:
                        self.camera_rotations[index] = 0
                    else:
                        self.camera_rotations[index] = 0

                    return camera_info

            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                self.log(f"Error getting camera info: {str(e)}")
            finally:
                cap.release()
        except Exception as e:
            self.log(f"Camera detection error: {str(e)}")
        return None

    def auto_detect_camera(self):
        """Scan for available cameras and update camera_index dynamically."""
        cameras = []
        for i in range(5):
            camera_info = self.camera_detected(i)
            if camera_info is not None and camera_info['bus_info'] is not None:
                cameras.append(camera_info)
                self.log(f"Camera detected at index {i}.")
        
        if len(cameras) >= 2:
            # Rearrange cameras list based on bus_info
            cameras.sort(
                key=lambda cam: (cam['bus_info'] != 'usb-xhci-hcd.7.auto-1', 
                                 cam['bus_info'] != 'usb-fc800000.usb-1.2'))
            self.detected_cameras = [cam['index'] for cam in cameras]
            return True
        elif len(cameras) == 1:
            self.detected_cameras = [cameras[0]['index']]
            self.log(f"Single camera detected at index {cameras[0]['index']}.")
            return True
        else:
            self.fault = 2
            self.log("No cameras detected.")
        return False
    
    def initialize_camera(self):
        try:
            # Clear previous camera data
            self.cleanup()  # Properly release cameras before re-initializing
            self.caps = []
            self.detected_cameras = []

            # Detect cameras
            camera_status = self.auto_detect_camera()

            #debug logging
            self.log(f"Camera status: {camera_status}")
            self.log(f"Detected cameras: {self.detected_cameras}")

            if camera_status and self.detected_cameras: # Check if cameras are detected
                caps = []
                for idx in self.detected_cameras:
                    cap = cv2.VideoCapture(idx)
                    if not cap.isOpened():
                        self.log(f"Failed to open camera {idx}")
                        continue
                    
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
                    caps.append(cap)
                    self.log(f"Camera {idx} opened successfully.")
            
            if not caps:
                self.fault = 2
                self.log("No cameras detected.")
                return []
                
            if self.initial_camera_count == 0:
                self.initial_camera_count = len(caps)  # Set initial camera count

            return caps
        except Exception as e:
            self.log(f"Camera initialization error: {str(e)}")
            self.fault = 2
            return []

    

    def update_acceleration_status(self, status):
        """Update the acceleration status."""
        self.accelaration_status = status

    def reconnect_camera(self):
        self.log("Attempting to reconnect the cameras...")
        while self.fault == 2 and self.running:
            time.sleep(self.reconnection_delay)
            # Re-detect cameras
            camera_status = self.auto_detect_camera()
            if not camera_status:
                self.log("No cameras detected during reconnection.")
                continue
            # Re-initialize cameras
            self.caps = self.initialize_camera()
            if self.caps:
                self.log("Cameras reconnected successfully.")
                self.fault = 0
                return True
            else:
                self.log("Failed to reconnect cameras. Retrying...")
        return False
    
    def frame_processing(self, cap, camera_idx):
        if cap and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                self.log("Failed to read the camera.")
                self.fault = 2

            if camera_idx is not None and camera_idx in self.camera_rotations:
                rotation_angle = self.camera_rotations[camera_idx]
                if rotation_angle == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif rotation_angle == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif rotation_angle == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
            # Convert frame from to PIL image
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Convert back to numpy
            converted_frame = np.array(frame_pil)
            return converted_frame
            
            
        

    def main(self):
        """
        Main processing loop that handles camera initialization, 
        """
        try:
            while self.running:
                try:
                    # Initialize camera if None or empty
                    if not self.caps:
                        self.caps = self.initialize_camera()
                        if not self.caps:
                            self.log("No cameras detected. Retrying...")
                            time.sleep(self.reconnection_delay)
                            continue

                    # Check if any camera are working
                    if not any(cap and cap.isOpened() for cap in self.caps):
                        self.log("No cameras are opening, reinstalling...")
                        self.fault = 2
                        time.sleep(self.reconnection_delay)
                        continue

                    if (len(self.caps) != len(self.detected_cameras)):
                        self.log("Some cameras are not working.")
                        self.fault = 2

                    if self.fault == 2:
                        if not self.reconnect_camera():
                            time.sleep(1)
                            continue

                    # Process frames only if cameras are working and not paused
                    if self.caps and not self.processing_paused:
                        current_camera_count = len([cap for cap in self.caps if cap and cap.isOpened()])
                        if current_camera_count < self.initial_camera_count:
                            self.fault = 2
                            self.log("A camera has been disconnected.")
                        else:
                            if self.fault == 2:
                                self.fault = 0  # Reset fault if cameras are reconnected

                        frames = []
                        for i, cap in enumerate(self.caps):
                            camera_idx = self.detected_cameras[i] if i < len(self.detected_cameras) else None
                            frame = self.frame_processing(cap, camera_idx)
                            if frame is not None:
                                frames.append(frame)

                            
                except Exception as e: 
                    self.log(f"Main loop error: {str(e)}") 
                    time.sleep(1)
            
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        try:
            if self.caps:
                for cap in self.caps:
                    if cap and cap.isOpened():
                        cap.release()
            self.caps = []
        except Exception as e:
            self.log(f"Cleanup error: {str(e)}")

    def stop(self):
        self.running = False
        self.log("Stopping the detector.")
