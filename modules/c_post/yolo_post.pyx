# distutils: language = c
# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
# cython: boundscheck=False, wraparound=False

cimport cython
import numpy as np
cimport numpy as np

ctypedef np.float32_t float32_t



cdef extern from "yolo_postprocess.h":
    ctypedef struct bbox_t:
        float x1
        float y1
        float x2
        float y2
        float score

    ctypedef struct detection_result_t:
        bbox_t* boxes
        int count
        int capacity

    int yolo_postprocess(
        float** outputs,
        int* grid_h,
        int* grid_w,
        const float* anchors,
        int img_w,
        int img_h,
        float obj_thr,
        float nms_thr,
        detection_result_t* result
    )

@cython.boundscheck(False)
@cython.wraparound(False)
def post_process_c(list outputs,
                    np.ndarray[float32_t, ndim=4, mode="c"] anchors,
                    int img_w,
                    int img_h,
                    float obj_thr,
                    float nms_thr
                    ):

    cdef int i
    cdef float* out_ptrs[3]
    cdef int grid_h[3]
    cdef int grid_w[3]

    cdef np.ndarray[float32_t, ndim=4, mode="c"] out
    for i in range(3):
        out = outputs[i]
        out_ptrs[i] = &out[0, 0, 0, 0]
        grid_h[i] = outputs[i].shape[2]
        grid_w[i] = outputs[i].shape[3]

    cdef bbox_t boxes[1024]
    cdef detection_result_t result
    result.boxes = boxes
    result.capacity = 1024
    result.count = 0

    yolo_postprocess(
        out_ptrs,
        grid_h,
        grid_w,
        <float*> anchors.data,
        img_w,
        img_h,
        obj_thr,
        nms_thr,
        &result
    )

    # Convert to Numpy (minimal overhead)
    if result.count == 0:
        return None, None

    np_boxes = np.zeros((result.count, 4), dtype=np.float32)
    np_scores = np.zeros((result.count,), dtype=np.float32)

    for i in range(result.count):
        np_boxes[i, 0] = boxes[i].x1
        np_boxes[i, 1] = boxes[i].y1
        np_boxes[i, 2] = boxes[i].x2
        np_boxes[i, 3] = boxes[i].y2
        np_scores[i] = boxes[i].score

    return np_boxes, np_scores