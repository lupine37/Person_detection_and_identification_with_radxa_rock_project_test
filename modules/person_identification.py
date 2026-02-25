from .rknn_executor import RKNN_model_container
from .onnx_executor import ONNX_model_container
import cv2
import numpy as np

class PersonIdentification:
    def __init__(self, args):
        self.reid_platform = None
        self.reid_model_path = args.reid_model_path
        self.init_reid_model()
        # Tracking
        self.person_database = {}
        self.next_person_id = 0
        self.similarity_threshold = 0.75

    def log(self, message):
        print(f"[PersonIdentification] {message}")

    def cosine_similarity(self, vec1, vec2):
        return np.dot(vec1, vec2)

    def init_reid_model(self):
        try:
            if self.reid_model_path.endswith('.rknn'):
                self.reid_platform = 'rknn'
                self.reid_model = RKNN_model_container(self.reid_model_path, 'rk3588', None)
            elif self.reid_model_path.endswith('.onnx'):
                self.reid_platform = 'onnx'
                self.reid_model = ONNX_model_container(self.reid_model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize REID model {str(e)}")

    def draw_person_ids(self, frame, boxes, person_ids):
        for box, pid in zip(boxes, person_ids):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID {pid}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 + 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        return frame
        
    def extract_features(self, boxes, frame):
        feature_vectors = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            if x2 <= x1 or y2 <= y1:
                self.log(f"Invalid bounding box: ({x1}, {y1}, {x2}, {y2})")
                continue

            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))

            cropped_frame = frame[y1:y2, x1:x2]
            if cropped_frame.size == 0:
                self.log(f"Empty cropped frame for box: ({x1}, {y1}, {x2}, {y2})")
                continue
            cropped_converted_frame = (
                cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
            )
            cropped_resized_frame = cv2.resize(
                cropped_converted_frame, (128, 256))
            if self.reid_platform == 'rknn':
                reid_inputs = np.expand_dims(cropped_resized_frame, axis=0)

            elif self.reid_platform == 'onnx':
                reid_inputs = np.transpose(cropped_resized_frame, (2, 0, 1))
                reid_inputs = (
                    reid_inputs.reshape(1, *reid_inputs.shape).astype(np.float32) / 255.0)

            reid_outputs = self.reid_model.run([reid_inputs])
            if reid_outputs is not None:
                feature_vector = reid_outputs[0].flatten()
                feature_vector = feature_vector / np.linalg.norm(feature_vector)

                if len(feature_vector) == 0:
                    self.log(f"Empty feature vector for box: ({x1}, {y1}, {x2}, {y2})")
                    continue

                feature_vectors.append(feature_vector)
        return feature_vectors   

    def assign_ids(self, feature_vectors):
        assigned_ids = []

        for feature in feature_vectors:
            best_id = None
            best_score = -1

            for pid, stored_feature in self.person_database.items():
                score = self.cosine_similarity(feature, stored_feature)

                if score > best_score:
                    best_score = score
                    best_id = pid

                if best_score > self.similarity_threshold:
                    assigned_ids.append(best_id)

                    self.person_database[best_id] = (
                        0.9 * self.person_database[best_id] + 0.1 * feature
                    )

                else:
                    new_id = self.next_person_id
                    self.person_database[new_id] = feature
                    assigned_ids.append(new_id)
                    self.next_person_id += 1

        return assigned_ids

    def identify_and_annotate(self, frame, boxes):
        features = self.extract_features(boxes, frame)

        if len(features) == 0:
            self.log("No valid features extracted, skipping ID assignment")
            return frame, []
        person_ids = self.assign_ids(features)
        annotated_frame = self.draw_person_ids(frame, boxes, person_ids)
        return annotated_frame, person_ids