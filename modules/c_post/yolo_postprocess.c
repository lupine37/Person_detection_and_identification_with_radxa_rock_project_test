#include "yolo_postprocess.h"
#include <math.h>

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

int yolo_postprocess(
    float** outputs,
    int* grid_h,
    int* grid_w,
    const float* anchors,
    int img_w,
    int img_h,
    float obj_thresh,
    float nms_thresh,
    detection_result_t* result
) {
    (void)nms_thresh;

    for (int scale = 0; scale < 3; scale++) {
        float* out = outputs[scale];
        int H = grid_h[scale];
        int W = grid_w[scale];
        int HW = H * W;
    
        float stride_x = (float)img_w / W;
        float stride_y = (float)img_h / H;

        for (int a = 0; a < 3; a++) {
            float anchor_w = anchors[scale * 6 + a * 2 + 0];
            float anchor_h = anchors[scale * 6 + a * 2 + 1];

            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int base = a * 85 * HW + y * W + x;

                    float tx = out[base + 0 * HW];
                    float ty = out[base + 1 * HW];
                    float tw = out[base + 2 * HW];
                    float th = out[base + 3 * HW];
                    float obj = sigmoid(out[base + 4 * HW]);

                    /* person clasee = index 0 */
                    float cls = sigmoid(out[base + 5 * HW]);
                    float score = obj * cls;

                    if (score < obj_thresh)
                        continue;

                    if (result->count >= result->capacity)
                        return result->count;

                    float cx = (sigmoid(tx) + x) * stride_x;
                    float cy = (sigmoid(ty) + y) * stride_y;
                    float bw = powf(sigmoid(tw) * 2.0f, 2.0f) * anchor_w;
                    float bh = powf(sigmoid(th) * 2.0f, 2.0f) * anchor_h;

                    bbox_t* b = &result->boxes[result->count++];
                    b->x1 = cx - bw * 0.5f;
                    b->y1 = cy - bh * 0.5f;
                    b->x2 = cx + bw * 0.5f;
                    b->y2 = cy + bh * 0.5f;
                    b->score = score;
                }
            }
        }
    }
    return result->count;
}