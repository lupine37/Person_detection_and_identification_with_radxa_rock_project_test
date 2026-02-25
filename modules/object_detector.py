from .rknn_executor import RKNN_model_container
from .onnx_executor import ONNX_model_container
import numpy as np
from .coco_utils import COCO_test_helper
import cv2
import os
import time
import logging
from typing import Dict, List, Any, Tuple
from datetime import datetime
from pathlib import Path
import uuid
import configparser
from .rolling_timer import RollingTimer
import cython
from .c_post.yolo_post import post_process_c

# CLASSES = ("person", "chair", "handbag", "backpack", "suitcase", "Mirror", "cell phone")


CLASSES = ("person", "bicycle", "car","motorbike ","aeroplane ","bus ","train","truck ","boat","traffic light",
           "fire hydrant","stop sign ","parking meter","bench","bird","cat","dog ","horse ","sheep","cow","elephant",
           "bear","zebra ","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
           "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife ",
           "spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza ","donut","cake","chair","sofa",
           "pottedplant","bed","diningtable","toilet ","tvmonitor","laptop	","mouse	","remote ","keyboard ","cell phone","microwave ",
           "oven ","toaster","sink","refrigerator ","book","clock","vase","scissors ","teddy bear ","hair drier", "toothbrush ", "Mirror")


coco_id_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
         64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


class ObjectDetector:
    def __init__(self, args) -> None:
        self.logging_enable = True
        self.use_cython = False
        self.timer_py = RollingTimer("Python post_process")
        self.timer_cy = RollingTimer("Cython post_process")
        anchors_path = args.anchors
        if not os.path.exists(anchors_path):
            raise FileNotFoundError(f"Anchors file not found: {anchors_path}")
        self.model_path = args.model_path
        self.IMG_SIZE = (640, 640)
        self.OBJ_THRESH = 0.25
        self.NMS_THRESH = 0.45
        self.anchors_path = anchors_path
        self.load_anchors()
        self.init_model()

    def log(self, message):
        if self.logging_enable:
            print(f"[PERSON_DETECTOR] {message}")


    def load_anchors(self):
        with open(self.anchors_path, 'r') as f:
            values = [float(_v) for _v in f.readlines()]
            self.anchors = np.array(values).reshape(3, -1, 2)
        # print(f"use anchors from '{self.anchors_path}', which is {self.anchors}")

    def init_model(self):
        try:
            if self.model_path.endswith('.rknn'):
                self.platform = 'rknn'
                self.model = RKNN_model_container(self.model_path, 'rk3588', None)
            elif self.model_path.endswith('.onnx'):
                self.platform = 'onnx'
                self.model = ONNX_model_container(self.model_path)
            # print(f'Model: {self.model}')
            self.co_helper = COCO_test_helper(enable_letter_box=True)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize model {str(e)}")

    def filter_boxes(self, boxes, box_conficences, box_class_probs):
        """Filter boxes with object threshold."""
        box_conficences = box_conficences.reshape(-1)
        class_max_score = np.max(box_class_probs, axis=-1)
        classes = np.argmax(box_class_probs, axis=-1)

        _class_pos = np.where(class_max_score*box_conficences >= self.OBJ_THRESH)
        scores = (class_max_score*box_conficences)[_class_pos]

        boxes = boxes[_class_pos]
        classes = classes[_class_pos]

        return boxes, classes, scores
    

    def nms_boxes(self, boxes, scores):
        """Suppress non-maximal boxes.
        # Returns
            Kepp: ndarray, index of effective boxes."""

        x = boxes[:, 0]
        y = boxes[:, 1]
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]

        areas = w * h
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x[i], x[order[1:]])
            yy1 = np.maximum(y[i], y[order[1:]])
            xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
            yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

            w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
            h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
            inter = w1 * h1

            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.NMS_THRESH)[0]
            order = order[inds + 1]
        keep = np.array(keep)
        return keep

    def box_process(self, position, anchors):
        grid_h, grid_w = position.shape[2:4]
        col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
        col = col.reshape(1, 1, grid_h, grid_w)
        row = row.reshape(1, 1, grid_h, grid_w)
        grid = np.concatenate((col, row), axis=1)
        stride = np.array([self.IMG_SIZE[1]//grid_h, self.IMG_SIZE[0]//grid_w]).reshape(1,2,1,1)

        col = col.repeat(len(anchors), axis=0)
        row = row.repeat(len(anchors), axis=0)
        anchors = np.array(anchors)
        anchors = anchors.reshape(*anchors.shape, 1, 1)

        box_xy = position[:,:2,:,:]*2 - 0.5
        box_wh = pow(position[:,2:4,:,:]*2, 2) * anchors

        box_xy += grid
        box_xy *= stride
        box = np.concatenate((box_xy, box_wh), axis=1)

        # Convert [c_x, c_y, w, h] to [x1, y1, x2, y2]
        xyxy = np.copy(box)
        xyxy[:, 0, :, :] = box[:, 0, :, :] - box[:, 2, :, :]/ 2  # top left x
        xyxy[:, 1, :, :] = box[:, 1, :, :] - box[:, 3, :, :]/ 2  # top left y
        xyxy[:, 2, :, :] = box[:, 0, :, :] + box[:, 2, :, :]/ 2  # bottom right x
        xyxy[:, 3, :, :] = box[:, 1, :, :] + box[:, 3, :, :]/ 2  # bottom right y

        return xyxy

    def post_process(self, input_data):
        boxes, scores, classes_conf = [], [], []
        # 1*255*h*w -> 3*85*h*w
        input_data = [_in.reshape([len(self.anchors[0]),-1]+list(_in.shape[-2:])) for _in in input_data]
        for i in range(len(input_data)):
            boxes.append(self.box_process(input_data[i][:,:4,:,:], self.anchors[i]))
            scores.append(input_data[i][:,4:5,:,:])
            classes_conf.append(input_data[i][:,5:,:,:])

        def sp_flatten(_in):
            ch = _in.shape[1]
            _in = _in.transpose(0,2,3,1)
            return _in.reshape(-1, ch)

        boxes = [sp_flatten(_v) for _v in boxes]
        classes_conf = [sp_flatten(_v) for _v in classes_conf]
        scores = [sp_flatten(_v) for _v in scores]

        boxes = np.concatenate(boxes)
        classes_conf = np.concatenate(classes_conf)
        scores = np.concatenate(scores)

        # filter according to threshold
        boxes, classes, scores = self.filter_boxes(boxes, scores, classes_conf)

        # nms
        nboxes, nclasses, nscores = [], [], []

        for c in set(classes):
            inds = np.where(classes == c)
            b = boxes[inds]
            c = classes[inds]
            s = scores[inds]
            keep = self.nms_boxes(b, s)

            if len(keep) != 0:
                nboxes.append(b[keep])
                nclasses.append(c[keep])
                nscores.append(s[keep])

        if not nclasses and not nscores:
            # self.log("No objects detected")
            return None, None, None

        boxes = np.concatenate(nboxes)
        classes = np.concatenate(nclasses)
        scores = np.concatenate(nscores)

        # self.log(f"Detected {len(boxes)} objects after post-processing")
        return boxes, classes, scores

    
    def convert_to_yolo_format(self, box, img_width, img_height):
        """Convert (x1, y1, x2, y2) to YOLO format (x_center, y_center, width, height)
        
        Args:
            box: Array of [x1, y1, x2, y2] coordinates in pixel space
            img_width: Width of the original image
            img_height: Height of the original image

        Return:
            tuple: (x_center, y_center, width height) in normalized YOLO format
        """
        x1, y1, x2, y2 = box

        # Handle potentiol coordinate swapping if needed
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        # Calculate width and height in pixels
        width_pixels = x2 - x1
        height_pixels = y2 - y1

        # Calculate center coordinates in pixels
        x_center_pixels = x1 + (width_pixels / 2)
        y_center_pixels = y1 + (height_pixels / 2)
        
        # Normalize to YOLO format in pixels
        x_center = x_center_pixels / img_width
        y_center = y_center_pixels / img_height
        width = width_pixels / img_width
        height = height_pixels / img_height

        # Ensure values are within bounds
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        return x_center, y_center, width, height 

    def img_check(path):
        img_type = ['.jpg', '.jpeg', '.png', '.bmp']
        for _type in img_type:
            if path.endswith(_type) or path.endswith(_type.upper()):
                return True
        return False

    def draw_boxes(self, frame, boxes, classes, scores):
        
        for box, cl, score in zip(boxes, classes, scores):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{CLASSES[cl]} {score:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return frame

    
    def __del__(self):
        if hasattr(self, 'model'):
            self.model.release()
            # self.reid_model.release()\

    def run(self, frames):
        annotated_frames = []
        try:
            for frame in frames:
                pad_color = (0, 0, 0)
                reshaped_frame = self.co_helper.letter_box(im=frame.copy(), new_shape=(640, 640), pad_color=pad_color)
                # self.log(f"Reshaped frame shape: {reshaped_frame.shape}")
                converted_frame = cv2.cvtColor(np.array(reshaped_frame), cv2.COLOR_BGR2RGB)

                if self.platform == 'onnx':
                    yolo_input_data = converted_frame.transpose((2, 0, 1))  # Convert to CHW format
                    yolo_input_data = (
                        yolo_input_data.reshape(1, *yolo_input_data.shape).astype(np.float32))  # Add batch dimension and convert to float32
                    yolo_input_data = yolo_input_data / 255.0  # Normalize to [0, 1]
                elif self.platform == 'rknn':
                    yolo_input_data = converted_frame

                outputs = self.model.run([np.expand_dims(yolo_input_data, axis=0)])
                # print(f"Model output shape: {outputs.shape}")
                if self.use_cython:
                    t0 = time.perf_counter()
                    boxes, classes, scores= post_process_c(
                        outputs, self.anchors, 640, 640, self.OBJ_THRESH, self.NMS_THRESH
                    )
                    self.timer_cy.add(time.perf_counter() - t0)
                else:
                    t0 = time.perf_counter()
                    boxes, classes, scores = self.post_process(outputs)
                    self.timer_py.add(time.perf_counter() - t0)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                if boxes is not None and len(boxes) > 0:
                    real_boxes = self.co_helper.get_real_box(boxes)
                    frame_bgr = self.draw_boxes(frame_bgr, real_boxes, classes, scores)
                    
                annotated_frames.append(frame_bgr)

        except Exception as e:
            self.log(f"Detection failed: {str(e)}")
            raise RuntimeError(f"Detection failed:{str(e)}")

        return annotated_frames
    
