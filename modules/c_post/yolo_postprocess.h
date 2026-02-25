#ifndef YOLO_POSTPROCESS_H
#define YOLO_POSTPROCESS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
} bbox_t;

typedef struct {
    bbox_t* boxes;
    int count;
    int capacity;
} detection_result_t;

/**
 * Yolov5 post processing (person class only)
 * 
 * @param output array of 3 pointers to float output tensors
 * @param grid_h grid height for each output
 * @param grid_w grid widths for each output
 * @param anchors pointer to anchor [3][3][2]
 * @param img_w input image width (640)
 * @param img_h input image height (640)
 * @param obj_thr objectness threshold
 * @param nms_thr NMS IoU threshold
 * @param result output detection result (preallocated)
 * 
 * 
 * @return number of detections
 */

int  yolo_postprocess(
float ** output,
int* grid_h,
int* grid_w,
const float* anchors,
int img_w,
int img_h,
float obj_thr,
float nms_thr,
detection_result_t* result
);

#ifdef __cplusplus
}
#endif

#endif
