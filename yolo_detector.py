
import os
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict
# 사전에 정의하는 각 라인과 교차로 영역의 다각형 좌표
POLYGONS_ALL = [
    { # Camera 0
      "lane_0_1": [(280, 390), (370, 230), (390, 230), (340, 390)],
      "lane_0_2": [(340, 390), (390, 230), (410, 230), (405, 390)],
      "lane_0_3": [(410, 390), (415, 230), (430, 230), (470, 390)],
      "lane_0_4": [(470, 390), (430, 230), (455, 230), (535, 390)],
      "crosswalk_0_main": [(185, 445), (215, 410), (600, 415), (645, 450)],
      "crosswalk_wait_0_area1": [(50, 470),  (115, 395), (230, 395), (165, 470)],
      "crosswalk_wait_0_area2": [(580, 390), (650, 390), (725, 495), (630, 455)],
      "intersection_area_0": [(80, 600),  (200, 450), (625, 460), (800, 550), (800, 600)]
    },
    { # Camera 1
      "lane_1_1": [(280, 370), (365, 210), (390, 210), (345, 370)],
      "lane_1_2": [(345, 370), (390, 210), (410, 210), (405, 370)],
      "lane_1_3": [(415, 370), (415, 210), (435, 210), (480, 370)],
      "lane_1_4": [(480, 370), (435, 210), (460, 210), (550, 370)],
      "crosswalk_1_main": [(180, 430), (225, 385), (600, 385), (640, 430)],
      "crosswalk_wait_1_area1": [(110, 455), (156, 360), (235, 360), (200, 405)],
      "crosswalk_wait_1_area2": [(675, 455), (630, 430), (590, 360), (670, 360), (745, 480)],
      "intersection_area_1": [(0, 600),   (0, 510),   (180, 430), (635, 430), (800, 520), (800, 600)]
    },
    { # Camera 2
      "lane_2_1": [(280, 370), (315, 300), (305, 270), (345, 270), (360, 300), (350, 370)],
      "lane_2_2": [(350, 370), (360, 300), (345, 270), (375, 270), (400, 300), (410, 370)],
      "lane_2_3": [(415, 370), (405, 300), (385, 270), (415, 270), (450, 300), (480, 370)],
      "lane_2_4": [(480, 370), (450, 300), (415, 270), (455, 270), (495, 300), (540, 370)],
      "crosswalk_2_main": [(210, 425), (235, 390), (600, 390), (630, 425)],
      "crosswalk_wait_2_area1": [(140, 450), (170, 370), (235, 370), (215, 410)],
      "crosswalk_wait_2_area2": [(650, 450), (590, 370), (670, 370), (730, 450)],
      "intersection_area_2": [(0, 550),   (150, 500), (250, 420), (630, 430), (760, 600), (0, 600)]
    }
]

def point_in_polygon(x, y, polygon_vertices):
    num = len(polygon_vertices)
    inside = False
    p1x, p1y = polygon_vertices[0]
    for i in range(num + 1):
        p2x, p2y = polygon_vertices[i % num]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

class YoloDetector:
    def __init__(self, model_path=None, device='cuda', conf_threshold=0.25, iou_threshold=0.45, batch_size=8):
        self.model_path = model_path
        self.device = device if isinstance(device, str) else f'cuda:{device[0]}'
        self.model = None
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.batch_size = batch_size
        self.countable_classes = ['heavy', 'light', 'bike', 'person']

        if self.model_path and os.path.exists(self.model_path):
            try:
                self.model = YOLO(self.model_path)
                self.model.to(self.device)
                print(f"YOLO model loaded from {self.model_path} on {self.device}.")
            except Exception as e:
                print(f"Error loading YOLO model from {self.model_path}: {e}")
                self.model = None
        
        if not self.model:
            print(f"YOLO Detector: Model NOT LOADED or path invalid. Using placeholder logic (returning 0 counts).")

    def _preprocess_carla_image_to_rgb_numpy(self, carla_image):
        if carla_image is None: return None
        img_data = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
        img_bgra = np.reshape(img_data, (carla_image.height, carla_image.width, 4))
        img_rgb = img_bgra[:, :, :3] 
        return img_rgb

    def get_all_polygon_counts(self, carla_image, camera_id):
        """
        단일 CARLA 이미지에서 해당 카메라의 모든 정의된 폴리곤 내 객체들을 클래스별로 카운트.
        'intersection_area_X' 폴리곤의 경우, 차량 중심 좌표 리스트('centers')도 반환합니다.
        모델/이미지 부재 또는 오류 시 0을 반환합니다.
        Args:
            carla_image: carla.Image 객체.
            camera_id: 현재 카메라의 ID (0, 1, 또는 2).
        Returns:
            dict: {'polygon_name_1': {'class_name_1': count, ...}, 
                   'intersection_area_X': {'class_name_1': count, ..., 'centers': [(cx,cy),...]}, ...}
        """
        if not (0 <= camera_id < len(POLYGONS_ALL)):
            print(f"Warning: Invalid camera_id {camera_id} for polygon lookup. Returning empty counts.")
            return {}

        polygons_for_camera = POLYGONS_ALL[camera_id]
        final_counts_for_this_camera = defaultdict(lambda: defaultdict(int))
        # intersection_area 폴리곤을 위해 'centers' 리스트 미리 초기화
        for poly_name in polygons_for_camera.keys():
            if poly_name.startswith("intersection_area_"):
                final_counts_for_this_camera[poly_name]['centers'] = []


        if not self.model or carla_image is None:
            for poly_name in polygons_for_camera.keys():
                if poly_name.startswith("intersection_area_"):
                    for vehicle_class in ['heavy', 'light', 'bike']:
                         final_counts_for_this_camera[poly_name][vehicle_class] = 0 # 0으로 변경
                elif "crosswalk" in poly_name:
                    final_counts_for_this_camera[poly_name]['person'] = 0 # 0으로 변경
                elif "lane" in poly_name:
                    for vehicle_class in ['heavy', 'light', 'bike']:
                        final_counts_for_this_camera[poly_name][vehicle_class] = 0 # 0으로 변경
            return dict(final_counts_for_this_camera)
            
        img_rgb = self._preprocess_carla_image_to_rgb_numpy(carla_image)
        
        try:
            results = self.model(img_rgb, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)[0]
            if self.device == 'cuda': torch.cuda.empty_cache()

            if results and results.boxes is not None:
                for box in results.boxes.data: 
                    x1, y1, x2, y2, conf, cls_id = box.tolist()
                    class_name = self.model.names[int(cls_id)].lower()
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2

                    for poly_name, vertices in polygons_for_camera.items():
                        if point_in_polygon(cx, cy, vertices):
                            if class_name in self.countable_classes:
                                final_counts_for_this_camera[poly_name][class_name] += 1
                                if poly_name.startswith("intersection_area_") and \
                                   class_name in ['heavy', 'light', 'bike']:
                                    final_counts_for_this_camera[poly_name]['centers'].append((round(cx, 2), round(cy, 2)))
        except Exception as e:
            print(f"Error during YOLO inference or polygon check for camera {camera_id}: {e}. Returning 0 counts.")
            placeholder_counts = defaultdict(lambda: defaultdict(int))
            for poly_name_ph in polygons_for_camera.keys():
                if poly_name_ph.startswith("intersection_area_"):
                    placeholder_counts[poly_name_ph]['centers'] = [] 
                    for vehicle_class_ph in ['heavy', 'light', 'bike']:
                         placeholder_counts[poly_name_ph][vehicle_class_ph] = 0 
                elif "crosswalk" in poly_name_ph:
                    placeholder_counts[poly_name_ph]['person'] = 0
                elif "lane" in poly_name_ph:
                    for vehicle_class_ph in ['heavy', 'light', 'bike']:
                        placeholder_counts[poly_name_ph][vehicle_class_ph] = 0 
            return dict(placeholder_counts)

        return dict(final_counts_for_this_camera)

if __name__ == '__main__':
    print("Testing YoloDetector (True Center Point for polygon check, WITH 'centers' list in output for intersection_area, placeholder returns 0 counts)...")
    detector = YoloDetector(model_path=None) 
    class DummyCarlaImage:
        def __init__(self, width=800, height=600):
            self.width = width
            self.height = height
            self.raw_data = (np.zeros((height, width, 4), dtype=np.uint8)).tobytes() 
    dummy_image = DummyCarlaImage()
    for cam_id_test in range(len(POLYGONS_ALL)):
        print(f"\n--- Testing Camera ID: {cam_id_test} ---")
        detailed_counts = detector.get_all_polygon_counts(dummy_image, cam_id_test)
        if detailed_counts:
            for poly_name, data in detailed_counts.items():
                print(f"  Polygon '{poly_name}':")
                has_content = False
                for key, value in data.items():
                    if key == 'centers':
                        print(f"    - centers: {value if value else '[]'}")
                        if value: has_content = True
                    elif value > 0 : 
                        print(f"    - {key}: {value}")
                        has_content = True
                if not has_content and not (poly_name.startswith("intersection_area_") and 'centers' in data): 
                     is_intersection_empty_centers = poly_name.startswith("intersection_area_") and 'centers' in data and not data['centers']
                     all_counts_zero = all(v == 0 for k, v in data.items() if k != 'centers')
                     if not (is_intersection_empty_centers and all_counts_zero) :
                         pass 
                     elif not is_intersection_empty_centers :
                         pass
                     else: 
                         pass


        else:
            print(f"  No counts returned for camera {cam_id_test}.")