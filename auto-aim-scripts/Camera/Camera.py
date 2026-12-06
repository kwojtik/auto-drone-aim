import os
import sys
import time
import cv2
import glob
import logging
import numpy as np

log = logging.getLogger(__name__)


class EndOfVideo(Exception):
    """The video file has no more frames - the normal end of a run on a video."""


class Camera:
    def __init__(self, source_path, resolution=False, record=False):
        self.cam_idx = 0
        self.resize = False
        self.capture_time = None    # time.monotonic() of the last frame, set by get_cap()
        self.video_time = None      # position of the last frame in the video file (s)
        self.video_fps = None
        self.video_frames = None

        # Checked first, so a file name containing e.g. "usb" is not taken for a camera
        if os.path.isfile(source_path):
            self.source_type = 'video'
        elif 'usb' in source_path:
            self.source_type = 'usb'
            self.cam_idx = int(source_path[3:])
        elif 'picamera' in source_path:
            self.source_type = 'picamera'
            self.cam_idx = int(source_path[8:])
        elif 'webcam' in source_path:
            self.source_type = 'webcam'
            self.cam_idx = int(source_path[6:])
        else:
            log.error(f'Input {source_path} is invalid. Please try again.')
            sys.exit(0)

        if resolution:
            self.resize = True
            self.resW, self.resH = int(resolution.split('x')[0]), int(resolution.split('x')[1])

        if record:
            if self.source_type not in ['video', 'usb', 'webcam']:
                log.error('Recording only works for video and camera sources. Please try again.')
                sys.exit(0)
            if not resolution:
                log.error('Please specify resolution to record video at.')
                sys.exit(0)
            
            # Set up recording
            record_name = 'demo1.avi'
            record_fps = 30
            self.recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (self.resW, self.resH))

        if self.source_type == 'video':
            # Read frame by frame, never skipped - every model processes exactly the same frames
            self.cap = cv2.VideoCapture(source_path)
            if not self.cap.isOpened():
                log.error(f'Unable to open video file {source_path}.')
                sys.exit(0)
            self.video_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.video_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not resolution:
                self.resW = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.resH = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        elif self.source_type == 'usb' or self.source_type == 'webcam':
                self.cap = cv2.VideoCapture(self.cam_idx)

                # Set camera or video resolution if specified by user
                if resolution:
                    ret = self.cap.set(3, self.resW)
                    ret = self.cap.set(4, self.resH)
        
        elif self.source_type == 'picamera':
            from picamera2 import Picamera2
            
            self.cap = Picamera2()
            self.cap.configure(self.cap.create_video_configuration(main={"format": 'XRGB8888', "size": (self.resW, self.resH)}))
            self.cap.start()

    def get_cap(self):
        if self.source_type == 'picamera':
            request = self.cap.capture_request()
            try:
                frame = request.make_array('main')
                # Start of the frame on the sensor, in ns of CLOCK_MONOTONIC - the same clock
                # as time.monotonic() on Linux
                sensor_timestamp = request.get_metadata().get('SensorTimestamp')
            finally:
                request.release()
            self.capture_time = sensor_timestamp / 1e9 if sensor_timestamp is not None else time.monotonic()
            return frame
        frame = self.cap.read()
        # OpenCV gives no reliable sensor timestamp - the time the frame was received is used
        self.capture_time = time.monotonic()
        return frame
    
    def get_frame(self):
        if self.source_type == 'video':
            ret, frame = self.get_cap()
            if (frame is None) or (not ret):
                raise EndOfVideo()
            # Timestamp of the frame just read, within the video
            self.video_time = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        elif self.source_type == 'usb' or self.source_type == 'webcam': # If source is a USB camera, grab frame from camera
            ret, frame = self.get_cap()
            if (frame is None) or (not ret):
                raise Exception('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')

        elif self.source_type == 'picamera': # If source is a Picamera, grab frames using picamera interface
            frame_bgra = self.get_cap()
            frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)
            if (frame is None):
                raise Exception('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
        
        return frame