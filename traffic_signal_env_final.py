# traffic_signal_env.py
import gymnasium as gym
import numpy as np
import carla
import time
import threading
import logging
from numpy import random
from gymnasium import spaces
from yolo_detector import YoloDetector

class TrafficSignalEnv(gym.Env):
    """
    myCarla8.py 완전 통합 환경 - 차량/보행자 생성 및 신호 제어
    """
    metadata = {'render_modes': ['human'], 'render_fps': 30}

    def __init__(self, carla_world, controlled_light_coords, num_approaches=3,
                 decision_interval=10.0, fixed_delta_seconds=0.05,
                 yolo_model_config=None, spawn_vehicles=True, spawn_pedestrians=True,use_visualization_cameras=False):
        """
        초기화 (myCarla8.py 완전 통합)
        """
        super(TrafficSignalEnv, self).__init__()
        
        self.world = carla_world
        self.client = None  
        self.controlled_light_coords = controlled_light_coords
        self.num_approaches = num_approaches
        self.decision_interval = decision_interval
        self.fixed_delta_seconds = fixed_delta_seconds
        self.spawn_vehicles = spawn_vehicles
        self.spawn_pedestrians = spawn_pedestrians
        self.stop_event = threading.Event()
        self.world_lock = threading.Lock()
        self.background_threads = []
        self.current_step = 0
        self.max_episode_steps = float('inf') 
        self.continuous_learning = True
        self.recent_rewards = []
       
        self.PEDESTRIAN_CROSSING_ALLOWED = False
        self.pedestrian_lock = threading.Lock()
        self.VEH_NUM = 30
        self.PED_NUM = 70

        self.peds_at_phase_start = 0
        
      
        self.CROSSWALK_COORDS = {
            "cw1": [(-32.236, -53.4), (-32.454, -72.43), (-29.825, -72.4), (-29.895, -53.63)],
            "cw2": [(-56.69, -48.94), (-36.91, -49.1), (-36.58, -46.569), (-53.94, -46.591)],
            "cw3": [(-64.106, -53.74), (-63.704, -72.79), (-61.475, -72.81), (-61.545, -53.68)]
            }
        
        # 횡단보도 바운딩 박스
        self.CROSSWALK_BBOXES = {}
        for cw_name, pts in self.CROSSWALK_COORDS.items():
            xs, ys = zip(*pts)
            self.CROSSWALK_BBOXES[cw_name] = {
                "min_x": min(xs), "max_x": max(xs),
                "min_y": min(ys), "max_y": max(ys),
            }
        
        # 횡단보도 입구
        self.ALL_CROSSWALK_ENTRIES = [
            self._mid(self.CROSSWALK_COORDS["cw1"][0], self.CROSSWALK_COORDS["cw1"][3]),
            self._mid(self.CROSSWALK_COORDS["cw1"][1], self.CROSSWALK_COORDS["cw1"][2]),
            self._mid(self.CROSSWALK_COORDS["cw2"][0], self.CROSSWALK_COORDS["cw2"][3]),
            self._mid(self.CROSSWALK_COORDS["cw2"][1], self.CROSSWALK_COORDS["cw2"][2]),
            self._mid(self.CROSSWALK_COORDS["cw3"][0], self.CROSSWALK_COORDS["cw3"][3]),
            self._mid(self.CROSSWALK_COORDS["cw3"][1], self.CROSSWALK_COORDS["cw3"][2]),
        ]
        
        self.yolo_detector = YoloDetector(**yolo_model_config) if yolo_model_config else None
        
      
        state_size = num_approaches + 1
        self.observation_space = spaces.Box(
            low=0, high=50, shape=(state_size,), dtype=np.int32
        )
        self.action_space = spaces.Discrete(2)
        
        # 신호 페이즈 정의
        self.phases = [
            {
                "name": "Phase 1 (TL1 Green)",
                "light_states": [carla.TrafficLightState.Green, carla.TrafficLightState.Red, carla.TrafficLightState.Red],
                "type": "vehicle"
            },
            {
                "name": "Phase 2 (TL2 Green)", 
                "light_states": [carla.TrafficLightState.Red, carla.TrafficLightState.Green, carla.TrafficLightState.Red],
                "type": "vehicle"
            },
            {
                "name": "Phase 3 (TL3 Green)",
                "light_states": [carla.TrafficLightState.Red, carla.TrafficLightState.Red, carla.TrafficLightState.Green],
                "type": "vehicle"
            },
            {
                "name": "Pedestrian Phase (All Red)",
                "light_states": [carla.TrafficLightState.Red, carla.TrafficLightState.Red, carla.TrafficLightState.Red],
                "type": "pedestrian"
            }
        ]
        
       
        self.vehicles = []
        self.walkers_info = []
        self.tm = None
        
        self.current_phase_index = 0
        self.time_in_current_phase = 0.0
        self.vehicle_counts = np.zeros(num_approaches, dtype=np.int32)
        self.total_pedestrian_count = 0
        self.last_action = None
        self.last_reward = None
        
        # 카메라 및 신호등
        self.use_visualization_cameras = use_visualization_cameras
        self.cameras = []
        self.camera_listeners = []
        self.controlled_traffic_lights = []

        # 보행자 전역 신호 제어 구역 정의
        self.PEDESTRIAN_SAFETY_ZONES = {
            "crosswalk_buffer": 5.0,  # 횡단보도 주변 5m 버퍼 구역
            "signal_control_radius": 50.0,  # 신호등 중심 50m 반경
            "pedestrian_spawn_exclusion": 30.0  # 보행자 생성 금지 반경 30m
        }

        self.VEHICLE_SAFETY_ZONES = {
            "signal_control_radius": 50.0,
            "vehicle_spawn_exclusion": 50.0,
            "crosswalk_buffer": 8.0,
            "intersection_buffer": 15.0
        }

        self.INTEGRATED_CONTROL_ZONES = self._calculate_integrated_control_zones()
        
        print(f"TrafficSignalEnv 초기화 완료 - myCarla8.py 완전 통합")
    
    def _calculate_integrated_control_zones(self):
        """차량 및 보행자 통합 안전 제어 구역 계산"""
        control_zones = []
        
        for i, signal_coord in enumerate(self.controlled_light_coords):
            control_zones.append({
                "type": "vehicle_signal_control",
                "center": signal_coord,
                "radius": self.VEHICLE_SAFETY_ZONES["vehicle_spawn_exclusion"],
                "priority": "critical",
                "applies_to": ["vehicle", "pedestrian"],
                "name": f"vehicle_signal_zone_{i+1}"
            })
            
            # 보행자용 구역
            control_zones.append({
                "type": "pedestrian_signal_control", 
                "center": signal_coord,
                "radius": self.PEDESTRIAN_SAFETY_ZONES["pedestrian_spawn_exclusion"],
                "priority": "high",
                "applies_to": ["pedestrian"],
                "name": f"pedestrian_signal_zone_{i+1}"
            })
        
        # 2. 교차로 확장 제어 구역 (차량 전용)
        intersection_centers = self._calculate_intersection_centers()
        for i, center in enumerate(intersection_centers):
            control_zones.append({
                "type": "intersection_extended",
                "center": center,
                "radius": self.VEHICLE_SAFETY_ZONES["intersection_buffer"],
                "priority": "medium",
                "applies_to": ["vehicle"],
                "name": f"intersection_buffer_{i+1}"
            })
        
        # 3. 횡단보도 확장 제어 구역 (차량 및 보행자 공통)
        for cw_name, coords in self.CROSSWALK_COORDS.items():
            xs, ys = zip(*coords)
            center_x, center_y = sum(xs)/len(xs), sum(ys)/len(ys)
            control_zones.append({
                "type": "crosswalk_extended",
                "center": carla.Location(x=center_x, y=center_y, z=1.0),
                "radius": self.VEHICLE_SAFETY_ZONES["crosswalk_buffer"],
                "priority": "medium",
                "applies_to": ["vehicle", "pedestrian"],
                "name": f"crosswalk_buffer_{cw_name}"
            })
        
        return control_zones

    def _calculate_intersection_centers(self):
        """신호등 좌표를 기반으로 교차로 중심점들 계산"""
        intersection_centers = []
        
        if len(self.controlled_light_coords) >= 3:
            center_x = sum(coord.x for coord in self.controlled_light_coords) / len(self.controlled_light_coords)
            center_y = sum(coord.y for coord in self.controlled_light_coords) / len(self.controlled_light_coords)
            center_z = sum(coord.z for coord in self.controlled_light_coords) / len(self.controlled_light_coords)
            
            main_intersection = carla.Location(x=center_x, y=center_y, z=center_z)
            intersection_centers.append(main_intersection)
        
        for i in range(len(self.controlled_light_coords)):
            for j in range(i+1, len(self.controlled_light_coords)):
                coord1, coord2 = self.controlled_light_coords[i], self.controlled_light_coords[j]
                mid_x = (coord1.x + coord2.x) / 2
                mid_y = (coord1.y + coord2.y) / 2 
                mid_z = (coord1.z + coord2.z) / 2
                
                intersection_centers.append(carla.Location(x=mid_x, y=mid_y, z=mid_z))
        
        return intersection_centers
    
    def _is_safe_vehicle_spawn_location(self, spawn_point):
        """차량 스폰 위치가 통합 안전 제어 구역에서 안전한지 검증"""
        location = spawn_point.location
        
        for zone in self.INTEGRATED_CONTROL_ZONES:
            if "vehicle" not in zone["applies_to"]:
                continue
                
            distance = location.distance(zone["center"])
            
            if zone["priority"] == "critical":
                if distance <= zone["radius"]:
                    return False
            elif zone["priority"] == "high":
                if distance <= zone["radius"]:
                    return False
            elif zone["priority"] == "medium":
                if distance <= zone["radius"]:
                    current_phase = self.phases[self.current_phase_index]
                    if current_phase["type"] == "pedestrian":
                        return False  # 보행자 신호 중에는 더 엄격하게 제한
        
        return True

    def _filter_safe_spawn_points(self, spawn_points):
        """통합 안전 제어 구역을 고려한 안전한 스폰 포인트 필터링"""
        safe_points = []
        
        for sp in spawn_points:
            if self._is_safe_vehicle_spawn_location(sp):
                safe_points.append(sp)
        
        print(f"전체 스폰 포인트 {len(spawn_points)}개 중 안전한 포인트 {len(safe_points)}개 선별")
        return safe_points

    def setup_carla_environment(self, client):
        """★ CARLA 환경 설정 (myCarla8.py 방식)"""
        self.client = client
        
    
        self.tm = client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)
        self.tm.set_global_distance_to_leading_vehicle(1.0)
        self.tm.set_boundaries_respawn_dormant_vehicles(25, 60)
        self.tm.set_respawn_dormant_vehicles(True)
        self.tm.set_hybrid_physics_mode(True)  
        self.tm.set_hybrid_physics_radius(50.0)  
        self._setup_cameras()
        

        self._setup_traffic_light_controller_dynamic()
        
        if self.spawn_vehicles:
            self._spawn_vehicles()
        if self.spawn_pedestrians:
            self._spawn_pedestrians()
        

        self._start_background_threads()
        
        print("CARLA 환경 설정 완료 (myCarla8.py 방식)")

    def _mid(self, p1, p2):
        """중점 계산"""
        return carla.Location(x=(p1[0] + p2[0]) / 2, y=(p1[1] + p2[1]) / 2, z=1.0)

    def _in_crosswalk_bbox(self, loc: carla.Location) -> bool:
        """보행자가 횡단보도 내부에 있는지 판단"""
        for box in self.CROSSWALK_BBOXES.values():
            if (box["min_x"] <= loc.x <= box["max_x"] and 
                box["min_y"] <= loc.y <= box["max_y"]):
                return True
        return False

    def _near_crosswalk_entry(self, loc, th=5.0):
        """횡단보도 입구 근처인지 판단"""
        return any(loc.distance(entry) <= th for entry in self.ALL_CROSSWALK_ENTRIES)

    def _get_actor_blueprints(self, fltr, generation):
        """myCarla8.py의 get_actor_blueprints"""
        bps = self.world.get_blueprint_library().filter(fltr)
        if generation.lower() == "all":
            return bps
        if len(bps) == 1:
            return bps
        try:
            g = int(generation)
            return [bp for bp in bps if int(bp.get_attribute("generation")) == g]
        except Exception:
            print("Warning! Actor Generation is not valid.")
            return []

    def _spawn_vehicles(self):
        """안전한 차량 생성 (원본 _add 함수 로직 통합)"""
        print("=== 안전한 차량 생성 시작 ===")
        
        bp_lib = self.world.get_blueprint_library()
        veh_bps = self._get_actor_blueprints("vehicle.*", "All")
        
        excluded = {
            "vehicle.bh.crossbike", "vehicle.diamondback.century",
            "vehicle.gazelle.omafiets", "vehicle.carlamotors.firetruck"
        }
        veh_bps = [bp for bp in veh_bps if bp.id not in excluded]
        

        trucks = [bp_lib.find(x) for x in [
            "vehicle.carlamotors.european_hgv", "vehicle.carlamotors.carlacola"
        ] if bp_lib.find(x)]
        
        buses = [bp_lib.find(x) for x in [
            "vehicle.mitsubishi.fusorosa", "vehicle.mercedes.sprinter"
        ] if bp_lib.find(x)]
        
        spawn_points = self.world.get_map().get_spawn_points()
        num_vehicles = min(50, len(spawn_points))
        random.shuffle(spawn_points)
        
        # ★ 원본 _add 함수 로직을 안전한 배치로 
        def _safe_add_vehicles(bp_list, count, vehicle_type_name):
            """안전한 차량 추가 함수"""
            if not bp_list or count <= 0:
                return 0
            
            added_count = 0
            current_spawn_idx = len(self.vehicles) 
            
            batch_size = 5
            for i in range(0, count, batch_size):
                batch = []
                end_idx = min(i + batch_size, count)
                
                for j in range(i, end_idx):
                    if current_spawn_idx + added_count >= len(spawn_points):
                        break
                        
                    bp = random.choice(bp_list)
                    tf = spawn_points[current_spawn_idx + added_count]
                    bp.set_attribute("role_name", "autopilot")
                    
                    # 색상 설정
                    if bp.has_attribute('color'):
                        color = random.choice(bp.get_attribute('color').recommended_values)
                        bp.set_attribute('color', color)
                    if bp.has_attribute('driver_id'):
                        driver_id = random.choice(bp.get_attribute('driver_id').recommended_values)
                        bp.set_attribute('driver_id', driver_id)
                    
                    batch.append(carla.command.SpawnActor(bp, tf))
                    added_count += 1
                
                # 안전한 배치 적용
                try:
                    results = self.client.a구현pply_batch_sync(batch, True)
                    successful_vehicles = []
                    
                    for k, r in enumerate(results):
                        if not r.error:
                            successful_vehicles.append(r.actor_id)
                        else:
                            print(f"{vehicle_type_name} 생성 실패: {r.error}")
                    
                    if successful_vehicles:
                        time.sleep(0.2)  
                        
                        autopilot_batch = []
                        for vehicle_id in successful_vehicles:
                            try:
                                vehicle = self.world.get_actor(vehicle_id)
                                if vehicle and vehicle.is_alive:
                                    _ = vehicle.get_location()
                                    autopilot_batch.append(
                                        carla.command.SetAutopilot(vehicle_id, True, self.tm.get_port())
                                    )
                                    self.vehicles.append(vehicle_id)
                            except RuntimeError:
                                continue
                        
                        if autopilot_batch:
                            try:
                                self.client.apply_batch_sync(autopilot_batch, False)
                            except Exception as e:
                                print(f"{vehicle_type_name} autopilot 설정 중 오류 (무시됨): {e}")
                    
                except RuntimeError as e:
                    print(f"{vehicle_type_name} 배치 실패: {e}")
                    continue
                time.sleep(0.1)
            
            return len([v for v in self.vehicles if v]) 
        
        initial_count = len(self.vehicles)
        
        truck_count = _safe_add_vehicles(trucks, 5, "트럭")
        print(f"트럭 {truck_count}대 생성 완료")
        

        bus_count = _safe_add_vehicles(buses, 5, "버스")
        print(f"버스 {bus_count}대 생성 완료")

        remaining_slots = num_vehicles - len(self.vehicles)
        if remaining_slots > 0:
            general_count = _safe_add_vehicles(veh_bps, remaining_slots, "일반차량")
            print(f"일반차량 {general_count}대 생성 완료")
        
        total_created = len(self.vehicles) - initial_count
        print(f"총 차량 {total_created}대 생성 완료 (트럭: {truck_count}, 버스: {bus_count}, 일반: {total_created - truck_count - bus_count})")

    def _spawn_pedestrians(self):
        """myCarla8.py 방식 보행자 생성"""
        print("=== myCarla8.py 방식 보행자 생성 시작 ===")
        
        bp_lib = self.world.get_blueprint_library()
        walk_bps = self._get_actor_blueprints("walker.pedestrian.*", "2")
        
        spawn_pts_w = []
        num_walkers = 100
        
        for _ in range(num_walkers):
            loc = self.world.get_random_location_from_navigation()
            if loc:
                spawn_pts_w.append(carla.Transform(loc))
        
        batch_w = []
        init_speed_map = {}
        
        for i, tf in enumerate(spawn_pts_w[:num_walkers]):
            bp = random.choice(walk_bps)
            if not bp:
                continue
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            init_speed_map[i] = float(bp.get_attribute("speed").recommended_values[1])
            batch_w.append(carla.command.SpawnActor(bp, tf))
        
        res_w = self.client.apply_batch_sync(batch_w, True)
        walkers = []
        for i, r in enumerate(res_w):
            if not r.error:
                walkers.append(r.actor_id)
        
        batch_ctrl = []
        ctrl_bp = bp_lib.find("controller.ai.walker")
        for walker_id in walkers:
            batch_ctrl.append(carla.command.SpawnActor(ctrl_bp, carla.Transform(), walker_id))
        
        res_ctrl = self.client.apply_batch_sync(batch_ctrl, True)
        for i, r in enumerate(res_ctrl):
            if not r.error:
                self.walkers_info.append({
                    "id": walkers[i],
                    "con_id": r.actor_id,
                    "init_speed": init_speed_map.get(i, 1.4)
                })
        
        for info in self.walkers_info:
            ctrl = self.world.get_actor(info["con_id"])
            act = self.world.get_actor(info["id"])
            if ctrl and act:
                ctrl.start()
                ctrl.go_to_location(self.world.get_random_location_from_navigation())
                ctrl.set_max_speed(info["init_speed"])
                
                th_w = threading.Thread(
                    target=self._control_walker,
                    args=(ctrl, act, info["init_speed"]),
                    daemon=True
                )
                th_w.start()
        
        print(f"보행자 {len(self.walkers_info)}명 생성 및 제어 시작 완료")

    def _control_walker(self, controller, actor, init_speed):
        """개선된 보행자 제어 로직 (신호 준수)"""
        waiting = False
        crossing = False
        
        idle_ctrl = carla.WalkerControl()
        idle_ctrl.speed = 0.0
        idle_ctrl.direction = carla.Vector3D(0, 0, 0)
        idle_ctrl.jump = False
        
        while not self.stop_event.is_set():
            try:
                if not actor or not controller:
                    break
                    
                try:
                    actor_alive = actor.is_alive
                    controller_alive = controller.is_alive
                    if not actor_alive or not controller_alive:
                        break
                except RuntimeError:
                    break
                    
                try:
                    loc = actor.get_location()
                except RuntimeError:
                    break
                    
                with self.pedestrian_lock:
                    can_cross = self.PEDESTRIAN_CROSSING_ALLOWED
                
                inside_cross = self._in_crosswalk_bbox(loc)
                
                if crossing:
                    if not inside_cross:
                        crossing = False  
                    time.sleep(0.05)
                    continue
                
                near_entry = self._near_crosswalk_entry(loc)
                
                
                if waiting:
                    if can_cross:
                        try:
                            controller.set_max_speed(init_speed)
                            controller.start()
                            waiting = False
                            crossing = True
                        except RuntimeError:
                            break
                    else:
                        try:
                            actor.apply_control(idle_ctrl)
                        except RuntimeError:
                            break
                else:
                    #횡단보도 근처에서 신호 확인
                    if near_entry and not can_cross:
                        # 횡단보도 근처이고 신호가 빨간불이면 '대기' 상태로 전환
                        try:
                            controller.stop()
                            actor.apply_control(idle_ctrl)
                            waiting = True
                        except RuntimeError:
                            break
                    elif near_entry and can_cross:
                        # 횡단보도 근처이고 신호가 허용이면 '횡단 중' 상태로 전환
                        crossing = True
                
                time.sleep(0.05)
            except Exception:
                break


    

    def _setup_cameras(self):
        """카메라 설정 (중복 방지)"""
        if self.use_visualization_cameras:
            print("시각화 카메라를 사용하므로 환경 카메라는 생성하지 않습니다.")
            return
            
        print("=== 환경용 카메라 설정 시작 ===")
        camera_transforms = [
            carla.Transform(carla.Location(x=-46.50, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-19.19, yaw=-1.70, roll=0.00)),
            carla.Transform(carla.Location(x=-46.69, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-23.08, yaw=88.66, roll=0.00)),
            carla.Transform(carla.Location(x=-46.69, y=-62.79, z=11.72),
                          carla.Rotation(pitch=-21.40, yaw=179.61, roll=0.00))
        ]
        
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '800')
        bp.set_attribute('image_size_y', '600')
        bp.set_attribute('fov', '90')
        
        for i, transform in enumerate(camera_transforms[:self.num_approaches]):
            camera = self.world.spawn_actor(bp, transform)
            self.cameras.append(camera)
            print(f"환경 카메라 {i} 생성 완료")

    def _setup_traffic_light_controller_dynamic(self):
        """좌표 기반 동적 신호등 찾기"""
        print("=== 좌표 기반 신호등 동적 검색 시작 ===")
        
        controlled_ids = set()
        for i, target_coord in enumerate(self.controlled_light_coords, 1):
            tl, d = self._find_nearest_traffic_light(target_coord, 15.0)
            if tl:
                controlled_ids.add(tl.id)
                self.controlled_traffic_lights.append(tl)
                tl.freeze(True)
                tl.set_state(carla.TrafficLightState.Red)
                print(f"신호등 {i} (ID: {tl.id}) 동적 발견 및 제어 설정 완료")
            else:
                self.controlled_traffic_lights.append(None)
        
        # 나머지 신호등은 녹색으로 고정
        all_lights = self.world.get_actors().filter('traffic.traffic_light')
        for light in all_lights:
            if light.id not in controlled_ids:
                try:
                    light.set_state(carla.TrafficLightState.Green)
                    light.freeze(True)
                except:
                    pass

    def _find_nearest_traffic_light(self, target_location, max_distance=15.0):
        """가장 가까운 신호등 찾기"""
        tls = self.world.get_actors().filter("traffic.traffic_light")
        nearest, min_d = None, float("inf")
        for tl in tls:
            d = tl.get_location().distance(target_location)
            if d < min_d and d <= max_distance:
                nearest, min_d = tl, d
        return nearest, min_d

    def _start_background_threads(self):
        """백그라운드 스레드 시작"""
        self.stop_event.clear()
        
        # 차량 정리 스레드
        vehicle_cleanup_thread = threading.Thread(
            target=self._cleanup_distant_vehicles,
            daemon=True
        )
        vehicle_cleanup_thread.start()
        self.background_threads.append(vehicle_cleanup_thread)
        
        # 보행자 정리 스레드
        pedestrian_cleanup_thread = threading.Thread(
            target=self._cleanup_and_respawn_pedestrians,
            daemon=True
        )
        pedestrian_cleanup_thread.start()
        self.background_threads.append(pedestrian_cleanup_thread)
        
        print("백그라운드 정리 스레드들 시작됨")

    def _cleanup_distant_vehicles(self):
        while not self.stop_event.is_set():
            time.sleep(30.0)
            
           
            try:
                spectator_loc = self._get_spectator_location()
                current_vehicle_ids = self.vehicles[:]
                vehicles_to_remove = []

                for v_id in current_vehicle_ids:
                    try:
                        vehicle = self.world.get_actor(v_id)
                        if not vehicle or not vehicle.is_alive or spectator_loc.distance(vehicle.get_location()) > 100.0:
                            vehicles_to_remove.append(v_id)
                    except:
                        vehicles_to_remove.append(v_id) 
                
                
                if vehicles_to_remove:
                    valid_vehicle_ids = []
                    for v_id in vehicles_to_remove:
                        try:
                            vehicle = self.world.get_actor(v_id)
                            if vehicle and vehicle.is_alive:
                                valid_vehicle_ids.append(v_id)
                        except:
                            continue
                    
                    if valid_vehicle_ids:
                        try:
                            self.client.apply_batch([carla.command.DestroyActor(v_id) for v_id in valid_vehicle_ids])
                            print(f"차량 {len(valid_vehicle_ids)}대 정리 완료")
                        except Exception as e:
                            print(f"차량 정리 중 오류 (무시됨): {e}")
                    
                    # 리스트에서 제거
                    self.vehicles = [v_id for v_id in self.vehicles if v_id not in vehicles_to_remove]
                    
                    # 새로운 차량 생성
                    needed = self.VEH_NUM - len(self.vehicles)
                    if needed > 0:
                        self._respawn_vehicles(needed)
                        
            except Exception as e:
                print(f"차량 정리 중 전체 오류 발생: {e}")
                continue

    def _cleanup_and_respawn_pedestrians(self):
        """보행자 정리 및 재생성"""
        while not self.stop_event.is_set():
            time.sleep(45.0)
            
            try:
                spectator_loc = self._get_spectator_location()
                current_walkers_info = self.walkers_info[:]
                walkers_to_remove_info = []

                for info in current_walkers_info:
                    try:
                        walker = self.world.get_actor(info['id'])
                        if not walker or not walker.is_alive or walker.get_location().distance(spectator_loc) > 120.0:
                            walkers_to_remove_info.append(info)
                    except:
                        walkers_to_remove_info.append(info)
                
                # 안전한 액터 제거
                if walkers_to_remove_info:
                    destroy_ids = [item for info in walkers_to_remove_info for item in (info['id'], info['con_id']) if item]
                    
                    valid_destroy_ids = []
                    for actor_id in destroy_ids:
                        try:
                            actor = self.world.get_actor(actor_id)
                            if actor and actor.is_alive:
                                valid_destroy_ids.append(actor_id)
                        except:
                            continue
                    
                    if valid_destroy_ids:
                        try:
                            self.client.apply_batch([carla.command.DestroyActor(w_id) for w_id in valid_destroy_ids])
                        except Exception as e:
                            print(f"보행자 정리 중 오류 (무시됨): {e}")
                    
                    removed_ids = {info['id'] for info in walkers_to_remove_info}
                    self.walkers_info = [info for info in self.walkers_info if info['id'] not in removed_ids]
                    
                    needed = self.PED_NUM - len(self.walkers_info)
                    if needed > 0:
                        self._respawn_pedestrians(needed)

            except Exception as e:
                print(f"보행자 정리 중 전체 오류: {e}")
                continue   

    def _respawn_pedestrians(self, count):
        """보행자 리스폰 (차량 방식과 동일한 패턴)"""
        print(f"=== 보행자 {count}명 리스폰 시작 ===")
        
        bp_lib = self.world.get_blueprint_library()
        walk_bps = self._get_actor_blueprints("walker.pedestrian.*", "2")
        
        if not walk_bps:
            print("보행자 블루프린트를 찾을 수 없습니다.")
            return
        
        # 스폰 포인트 생성
        spawn_pts_w = []
        for _ in range(count):
            loc = self.world.get_random_location_from_navigation()
            if loc:
                spawn_pts_w.append(carla.Transform(loc))
        
        # 보행자 스폰
        batch_w = []
        init_speed_map = {}
        
        for i, tf in enumerate(spawn_pts_w[:count]):
            bp = random.choice(walk_bps)
            if not bp:
                continue
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            init_speed_map[i] = float(bp.get_attribute("speed").recommended_values[1])
            batch_w.append(carla.command.SpawnActor(bp, tf))
        
        res_w = self.client.apply_batch_sync(batch_w, True)
        walkers = []
        for i, r in enumerate(res_w):
            if not r.error:
                walkers.append(r.actor_id)
        
        # 보행자 컨트롤러 생성
        batch_ctrl = []
        ctrl_bp = bp_lib.find("controller.ai.walker")
        for walker_id in walkers:
            batch_ctrl.append(carla.command.SpawnActor(ctrl_bp, carla.Transform(), walker_id))
        
        res_ctrl = self.client.apply_batch_sync(batch_ctrl, True)
        respawned = 0
        for i, r in enumerate(res_ctrl):
            if not r.error:
                walker_info = {
                    "id": walkers[i],
                    "con_id": r.actor_id,
                    "init_speed": init_speed_map.get(i, 1.4)
                }
                self.walkers_info.append(walker_info)
                
                # 보행자 제어 시작
                ctrl = self.world.get_actor(r.actor_id)
                act = self.world.get_actor(walkers[i])
                if ctrl and act:
                    ctrl.start()
                    ctrl.go_to_location(self.world.get_random_location_from_navigation())
                    ctrl.set_max_speed(walker_info["init_speed"])
                    
                    th_w = threading.Thread(
                        target=self._control_walker,
                        args=(ctrl, act, walker_info["init_speed"]),
                        daemon=True
                    )
                    th_w.start()
                    respawned += 1
        
        print(f"보행자 {respawned}명 리스폰 완료")
     
    def _respawn_vehicles(self, count):
        """안전한 차량 리스폰"""
        print(f"=== 안전한 차량 {count}대 리스폰 시작 ===")
        
        spawn_points = self.world.get_map().get_spawn_points()
        safe_spawn_points = self._filter_safe_spawn_points(spawn_points)
        if not safe_spawn_points:
            print("리스폰용 안전한 스폰 포인트가 없습니다!")
            return
        random.shuffle(safe_spawn_points)

        bp_lib = self.world.get_blueprint_library()
        veh_bps = self._get_actor_blueprints("vehicle.*", "All")
        
        # 1단계: 차량 생성
        spawn_batch = []
        actual_spawn_count = min(count, len(safe_spawn_points))
        
        for i in range(actual_spawn_count):
            bp = random.choice(veh_bps)
            bp.set_attribute("role_name", "autopilot")
            spawn_batch.append(carla.command.SpawnActor(bp, spawn_points[i]))
            tf = safe_spawn_points[i]
            
            # 이중 안전 검증
            if self._is_safe_vehicle_spawn_location(tf):
                spawn_batch.append(carla.command.SpawnActor(bp, tf))
            else:
                print(f"리스폰 위치 재검증 실패: {tf.location}")
        
        if not spawn_batch:
            print("생성 가능한 안전한 리스폰 배치가 없습니다!")
            return
        
        try:
            spawn_results = self.client.apply_batch_sync(spawn_batch, True)
            successful_vehicles = [r.actor_id for r in spawn_results if not r.error]
            
            if not successful_vehicles:
                return
            
            # 대기 시간
            time.sleep(0.3)
            
            autopilot_batch = []
            valid_vehicles = []
            
            for vehicle_id in successful_vehicles:
                try:
                    vehicle = self.world.get_actor(vehicle_id)
                    if vehicle and vehicle.is_alive:
                        _ = vehicle.get_location() 
                        autopilot_batch.append(carla.command.SetAutopilot(vehicle_id, True, self.tm.get_port()))
                        valid_vehicles.append(vehicle_id)
                except:
                    continue
            
            if autopilot_batch:
                try:
                    self.client.apply_batch_sync(autopilot_batch, False)
                except Exception as e:
                    print(f"리스폰 autopilot 설정 중 오류 (무시됨): {e}")
            
            self.vehicles.extend(valid_vehicles)
            print(f"안전 구역 고려 차량 {len(valid_vehicles)}대 리스폰 완료 (요청: {count}대, 안전 포인트: {len(safe_spawn_points)}개)")
            
        except Exception as e:
            print(f"차량 리스폰 중 오류: {e}")

    def _get_spectator_location(self):
        """관찰자 위치 반환"""
        try:
            spectator = self.world.get_spectator()
            return spectator.get_location()
        except:
            return carla.Location(x=-45.49, y=-57.45, z=47.10)

    def _update_vehicle_counts(self):
        """YOLO 기반 차량 수 업데이트 (안전한 카메라 처리)"""
        if not self.cameras or not self.yolo_detector:
            self.vehicle_counts = np.random.randint(0, 10, size=self.num_approaches)
            return

        try:
            for i, camera in enumerate(self.cameras):
                if camera and camera.is_alive:
                    if i < len(self.camera_listeners) and self.camera_listeners[i]:
                        try:
                            camera.stop()
                        except:
                            pass
                    
                    camera.listen(lambda data, cam_idx=i: setattr(self, f'_temp_image_{cam_idx}', data))
                    if i >= len(self.camera_listeners):
                        self.camera_listeners.extend([None] * (i + 1 - len(self.camera_listeners)))
                    self.camera_listeners[i] = True
                
            self.world.tick()
            
            for i, camera in enumerate(self.cameras):
                if hasattr(self, f'_temp_image_{i}'):
                    image = getattr(self, f'_temp_image_{i}')
                    delattr(self, f'_temp_image_{i}')
                    
                    if image:
                        polygon_counts = self.yolo_detector.get_all_polygon_counts(image, i)
                        
                        vehicle_count = 0
                        for poly_name, class_counts in polygon_counts.items():
                            if 'lane' in poly_name or 'intersection_area' in poly_name:
                                vehicle_count += class_counts.get('heavy', 0)
                                vehicle_count += class_counts.get('light', 0)
                                vehicle_count += class_counts.get('bike', 0)
                        
                        self.vehicle_counts[i] = vehicle_count
                    else:
                        self.vehicle_counts[i] = 0
                        
        except Exception as e:
            print(f"차량 수 업데이트 중 오류: {e}")
            self.vehicle_counts = np.random.randint(0, 10, size=self.num_approaches)

    def _update_pedestrian_counts(self):
        """기존 차량 카운트와 동일한 방식으로 보행자 수 집계"""
        if not self.cameras or not self.yolo_detector:
            self.total_pedestrian_count = np.random.randint(0, 5)
            return

        total_pedestrians = 0
        
        for i, camera in enumerate(self.cameras):
            if hasattr(self, f'_temp_image_{i}'):
                image = getattr(self, f'_temp_image_{i}')
                
                if image:
                    polygon_counts = self.yolo_detector.get_all_polygon_counts(image, i)
                    
                    for poly_name, class_counts in polygon_counts.items():
                        if 'crosswalk' in poly_name:
                            pedestrian_count = class_counts.get('person', 0)
                            total_pedestrians += pedestrian_count
        
        self.total_pedestrian_count = total_pedestrians

    def _apply_phase_action(self, action):
        """myCarla8.py 기반 페이즈 변경 (보행자 신호 제어 추가)"""
        if action == 1:  # 다음 신호 페이즈로 변경
            if self.time_in_current_phase < 15.0:
                print("현재 페이즈 유지 중 (15초 미만)")
                return
            self.current_phase_index = (self.current_phase_index + 1) % len(self.phases)
            self.time_in_current_phase = 0.0

            current_phase_definition = self.phases[self.current_phase_index]
            target_light_states = current_phase_definition["light_states"]
        
            if current_phase_definition["type"] == "pedestrian":
                # 보행자 페이즈: 모든 신호등이 빨간불
                with self.pedestrian_lock:
                    self.PEDESTRIAN_CROSSING_ALLOWED = True
                print("✅ 보행자 통행 허용 - 모든 신호등 RED")
            else:
                # 차량 페이즈: 보행자 통행 금지
                with self.pedestrian_lock:
                    self.PEDESTRIAN_CROSSING_ALLOWED = False
                print("❌ 보행자 통행 금지 - 차량 신호 단계")

            for i, tl_object in enumerate(self.controlled_traffic_lights):
                if tl_object and i < len(target_light_states):
                    new_state = target_light_states[i]
                    if tl_object.get_state() != new_state:
                        tl_object.set_state(new_state)
                        print(f"[RL Control] TL{i+1} (ID:{tl_object.id}): {new_state}")
        else:
            print("현재 페이즈 유지")

    def _calculate_reward(self):
        #보상함수.

        # --- 초기화 및 유예 기간 ---
        # 에피소드 시작 직후에는 상태가 불안정하여 150동안 보상을 계산하지 않음.
        if not hasattr(self, 'start_time') or self.start_time is None:
            self.start_time, self.peds_at_phase_start = time.time(), 0
            return 0.0
        if time.time() - self.start_time < 150.0:
            return 0.0

        reward = 0.0
        positive_utility, waiting_penalty, action_score, safety_penalty = 0.0, 0.0, 0.0, 0.0
        utility_detail, waiting_detail, action_detail, safety_detail = "(N/A)", "(N/A)", "(N/A)", "(N/A)"

        current_phase = self.phases[self.current_phase_index]
        previous_phase_index = (self.current_phase_index - 1 + len(self.phases)) % len(self.phases)
        previous_phase = self.phases[previous_phase_index]

        if current_phase["type"] == "vehicle":
            green_vehicles = sum(self.vehicle_counts[i] for i, s in enumerate(current_phase["light_states"]) if s == carla.TrafficLightState.Green and i < len(self.vehicle_counts))
            positive_utility = green_vehicles * 1.0
            utility_detail = f"(Vehicle Service: {green_vehicles} veh * 1.0)"
        
        elif current_phase["type"] == "pedestrian":
            if self.total_pedestrian_count > 0:
                base_score = 2.0  
                per_ped_score = self.total_pedestrian_count * 2.0 # 서비스한 보행자 수에 비례한 추가 보상
                positive_utility = base_score + per_ped_score
                utility_detail = f"(Ped Service: Base {base_score} + {self.total_pedestrian_count} peds * 2.0)"
                
                # 보행자 임무 시작 시, 서비스 대상 수를 기록
                if self.peds_at_phase_start == 0: 
                    self.peds_at_phase_start = self.total_pedestrian_count
            else: # 보행자 페이즈지만 서비스할 보행자가 없는 경우 0점을
                positive_utility = 0.0
                utility_detail = "(No Peds to Serve)"
                
        # --- 2. 보편적 대기 패널티 (Universal Waiting Penalty) 계산 ---
        # 목적: 신호 제어의 본질적인 비용, 즉 '빨간불에서의 대기'에 대한 패널티를 항상 부과합니다.
        red_vehicles = sum(self.vehicle_counts[i] for i, s in enumerate(current_phase["light_states"]) if s != carla.TrafficLightState.Green and i < len(self.vehicle_counts))
        waiting_penalty = red_vehicles * 0.4
        waiting_detail = f"(Waiting Veh: {red_vehicles} veh * 0.4)"

        # --- 3. 전환 기대 및 행동 평가 (Anticipation & Action Evaluation) ---
        # 목적: 에이전트의 '유지' 또는 '전환' 결정의 시의적절성을 평가하여 타이밍 감각을 훈련시킵니다.
        action_detail_parts = []

        # 3-1. 전환 기대 보상: 다음 페이즈의 수요를 미리 점수로 환산하여, 전환에 대한 기대감을 형성합니다.
        next_phase_index = (self.current_phase_index + 1) % len(self.phases)
        next_phase = self.phases[next_phase_index]
        next_phase_demand = 0
        if next_phase["type"] == "vehicle":
            next_phase_demand = sum(self.vehicle_counts[i] for i, s in enumerate(next_phase["light_states"]) if s == carla.TrafficLightState.Green and i < len(self.vehicle_counts))
        elif next_phase["type"] == "pedestrian":
            next_phase_demand = self.total_pedestrian_count
        anticipated_switch_reward = next_phase_demand * 0.2
        action_detail_parts.append(f"Anticipate Switch: +{anticipated_switch_reward:.1f}")

        # 3-2. 행동 평가 점수: 실제 '유지/전환' 행동에 대한 보너스 또는 패널티를 부여합니다.
        if self.last_action == 1: # '전환' 액션을 했을 때
            if previous_phase["type"] == "pedestrian" and self.peds_at_phase_start > 0:
                mission_bonus = 3.0 + (self.peds_at_phase_start * 1.0)
                action_score += mission_bonus
                action_detail_parts.append(f"Ped Mission Bonus! +{mission_bonus:.1f}")
                self.peds_at_phase_start = 0

            # 수요가 많고 안전한 상황으로 전환했다면, '현명하고 안전한 전환 보너스'를 줍니다.
            current_demand = sum(self.vehicle_counts[i] for i, s in enumerate(current_phase["light_states"]) if s == carla.TrafficLightState.Green and i < len(self.vehicle_counts)) if current_phase["type"] == "vehicle" else self.total_pedestrian_count
            if current_demand > 2 and self.total_pedestrian_count == 0:
                action_score += 5.0 
                action_detail_parts.append(f"Safe & Smart Switch +5.0")
                
        elif self.last_action == 0: # '유지' 액션을 했을 때
            # 현재 페이즈가 할 일이 없는데도(비생산적) 유지했다면, '어리석은 유지 패널티'를 줍니다.
            is_unproductive = (sum(self.vehicle_counts[i] for i, s in enumerate(current_phase["light_states"]) if s == carla.TrafficLightState.Green and i < len(self.vehicle_counts)) == 0) if current_phase["type"] == "vehicle" else (self.total_pedestrian_count == 0)
            if is_unproductive and np.sum(self.vehicle_counts) + self.total_pedestrian_count > 0:
                action_score = -4.0
                action_detail_parts.append("Bad Extend Penalty -4.0")
        action_detail = f"({', '.join(action_detail_parts)})"

        # --- 4. 핵심 안전장치 (Core Safety Mechanisms) ---
        # 목적: 안전과 최소한의 공정성이라는 절대 규칙을 위반 시, 다른 모든 보상을 무의미하게 만드는 강력한 패널티를 부과합니다.
        safety_detail_parts = []
        # 4-1. 보행자 안전 위협 패널티
        if self.last_action == 1 and current_phase["type"] == "vehicle" and self.total_pedestrian_count > 0:
            safety_penalty -= 15.0
            safety_detail_parts.append("Ped Safety:-15.0")
        # 4-2. 독점 방지 패널티
        is_yellow_phase = any(s == carla.TrafficLightState.Yellow for s in current_phase["light_states"])
        time_limit = 5.0 if is_yellow_phase else 60.0
        if self.time_in_current_phase > time_limit:
            over_time = self.time_in_current_phase - time_limit
            starvation_penalty_val = - (over_time ** 2) * 0.04
            if is_yellow_phase: starvation_penalty_val *= 5
            safety_penalty += starvation_penalty_val
            safety_detail_parts.append(f"Timeout:-{abs(starvation_penalty_val):.1f}")
        safety_detail = f"({', '.join(safety_detail_parts)})" if safety_detail_parts else "(None)"

        # --- 최종 보상 합산 및 로그 출력 ---
        reward = positive_utility - waiting_penalty + anticipated_switch_reward + action_score + safety_penalty

        print("---[ Reward Calculation | Step: {:<4} ]----------------------------------".format(self.current_step))
        print("  - Phase: {:<25} | Time: {:.1f}s".format(current_phase['name'], self.time_in_current_phase))
        print("----------------------------------------------------------------------")
        print("  - Positive Utility  : {:>8.2f}   {}".format(positive_utility, utility_detail))
        print("  - Waiting Penalty   : {:>8.2f}   {}".format(-waiting_penalty, waiting_detail))
        print("  - Action & Expectation: {:>8.2f}   {}".format(anticipated_switch_reward + action_score, action_detail))
        print("  - Safety/Time Penalty: {:>8.2f}   {}".format(safety_penalty, safety_detail))
        print("----------------------------------------------------------------------")
        print("  >>> Final Reward    : {:>8.2f}".format(reward))
        print("----------------------------------------------------------------------\n")
        
        return reward

    def step(self, action):
        """환경에서 한 스텝 진행"""
        
        self._update_pedestrian_counts()
        self._apply_phase_action(action)
        
        num_ticks = int(self.decision_interval / self.fixed_delta_seconds)
        for _ in range(num_ticks):
            try:
                self.world.tick()
                self.time_in_current_phase += self.fixed_delta_seconds
            except RuntimeError as e:
                if "Actor could not be found" in str(e):
                    print(f"액터 레지스트리 오류 무시: {e}")
                    continue  # 에러 무시하고 계속 진행
                else:
                    raise e

        self._update_vehicle_counts()
        self._update_pedestrian_counts()
        reward = self._calculate_reward()

        self.last_action = action
        self.last_reward = reward
        next_state = self._get_state()

        done = False
        truncated = False
        terminated = False    

        # 에피소드 정지 없는 주기적 성능 로깅
        if self.current_step % 100 == 0:  
            self._log_performance_metrics()
            if len(self.recent_rewards) >= 200:
                recent_avg = np.mean(self.recent_rewards[-100:])
                older_avg = np.mean(self.recent_rewards[-200:-100])
                improvement = recent_avg - older_avg
                print(f"📈 보상 개선: {improvement:.2f} (양수면 개선)")
        

        if not hasattr(self, 'recent_rewards'):
            self.recent_rewards = []
        self.recent_rewards.append(reward)

        if len(self.recent_rewards) > 5000:
            self.recent_rewards = self.recent_rewards[-5000:]

        
        info = {
            "vehicle_counts": list(self.vehicle_counts),
            "total_pedestrian_count": int(self.total_pedestrian_count),
            "phase": self.current_phase_index,
            "phase_name": self.phases[self.current_phase_index]["name"],
            "phase_type": self.phases[self.current_phase_index]["type"],
            "time_in_phase": self.time_in_current_phase,
            "pedestrian_crossing_allowed": self.PEDESTRIAN_CROSSING_ALLOWED,
            "controlled_light_ids": [tl.id if tl else None for tl in self.controlled_traffic_lights],
            "integrated_control_zones": len(self.INTEGRATED_CONTROL_ZONES),
            "vehicle_safety_status": self._get_vehicle_safety_status(),
            "continuous_learning": True,
            "total_steps": self.current_step,
            "recent_avg_reward": np.mean(self.recent_rewards[-100:]) if len(self.recent_rewards) >= 100 else np.mean(self.recent_rewards)
        }
        
        self.current_step += 1

        
        return next_state, reward, done, truncated, info
    
    def _get_vehicle_safety_status(self):
        """현재 차량 안전 상태 종합 정보 반환"""
        status = {
            "total_vehicles_in_control_zones": 0,
            "vehicles_in_critical_zones": 0,
            "vehicles_in_high_priority_zones": 0,
            "vehicles_in_medium_priority_zones": 0,
            "safety_violations": 0
        }
        
        for vehicle_id in self.vehicles:
            try:
                vehicle = self.world.get_actor(vehicle_id)
                if vehicle and vehicle.is_alive:
                    loc = vehicle.get_location()
                    zone_info = self._get_vehicle_control_zone_info(loc)
                    
                    if zone_info["in_zone"]:
                        status["total_vehicles_in_control_zones"] += 1
                        
                        if zone_info["priority"] == "critical":
                            status["vehicles_in_critical_zones"] += 1
                            status["safety_violations"] += 1
                        elif zone_info["priority"] == "high":
                            status["vehicles_in_high_priority_zones"] += 1
                        elif zone_info["priority"] == "medium":
                            status["vehicles_in_medium_priority_zones"] += 1
            except:
                continue
        
        return status

    def _get_vehicle_control_zone_info(self, location):
        """차량 위치의 제어 구역 정보 반환"""
        for zone in self.INTEGRATED_CONTROL_ZONES:
            if "vehicle" not in zone["applies_to"]:
                continue
                
            distance = location.distance(zone["center"])
            if distance <= zone["radius"]:
                return {
                    "in_zone": True,
                    "zone_type": zone["type"],
                    "zone_name": zone["name"],
                    "priority": zone["priority"],
                    "distance_from_center": distance
                }
        return {"in_zone": False}
    
    def _log_performance_metrics(self):
        """주기적 성능 로깅 (에피소드 리셋 없이)"""
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if hasattr(self, 'recent_rewards') and len(self.recent_rewards) > 0:
            if len(self.recent_rewards) >= 1000:
                avg_reward = np.mean(self.recent_rewards[-1000:])
            else:
                avg_reward = np.mean(self.recent_rewards)
            print(f"📊 Step {self.current_step}: 최근 평균 보상 {avg_reward:.2f}, 경과시간 {elapsed/60:.1f}분")
        
        total_vehicles = sum(self.vehicle_counts)
        print(f"🚗 현재 교통 상황: 차량 {total_vehicles}대, 보행자 {self.total_pedestrian_count}명")
        print(f"🚦 현재 페이즈: {self.phases[self.current_phase_index]['name']}")
        
        print(f"🔄 페이즈 시간: {self.time_in_current_phase:.1f}초")


    def _safe_destroy_actors(self, actor_ids):
        """더욱 안전한 액터 제거 함수"""
        if not actor_ids:
            return
            
        valid_actors = []
        for actor_id in actor_ids:
            try:
                actor = self.world.get_actor(actor_id)
                if actor and actor.is_alive:
                    try:
                        _ = actor.get_location() 
                        valid_actors.append(actor_id)
                    except RuntimeError:
                        continue  
            except Exception:
                continue
        
        if valid_actors:
            try:
                batch_size = 5
                for i in range(0, len(valid_actors), batch_size):
                    batch = valid_actors[i:i+batch_size]
                    self.client.apply_batch([carla.command.DestroyActor(aid) for aid in batch])
                    time.sleep(0.05)  
            except Exception as e:
                print(f"액터 제거 중 오류 (무시됨): {e}")

    def reset(self, seed=None, options=None):
        """환경 초기화"""
        super().reset(seed=seed)
        self.current_step = 0
        self.start_time = time.time()
        
        print("이전 에피소드의 백그라운드 스레드를 정리합니다...")
        self.stop_event.set()
        for thread in self.background_threads:
            thread.join(timeout=1.0)
        self.background_threads.clear()
        
        if self.tm:
            try:
                self.tm.shut_down()
                time.sleep(0.2)
                self.tm = self.client.get_trafficmanager(8000)
                self.tm.set_synchronous_mode(True)
            except Exception as e:
                print(f"TrafficManager 리셋 중 오류 (무시됨): {e}")

        if self.client:
            print("이전 에피소드의 모든 액터를 정리합니다...")
            all_actor_ids = []
            all_actor_ids.extend(self.vehicles)
            for info in self.walkers_info:
                if info.get('id'):
                    all_actor_ids.append(info['id'])
                if info.get('con_id'):
                    all_actor_ids.append(info['con_id'])
            valid_actor_ids = []
            for actor_id in set(filter(None, all_actor_ids)):
                try:
                    actor = self.world.get_actor(actor_id)
                    if actor and actor.is_alive:
                        valid_actor_ids.append(actor_id)
                except:
                    continue
            
            if valid_actor_ids:
                try:
                    self.client.apply_batch([carla.command.DestroyActor(aid) for aid in valid_actor_ids])
                    print(f"액터 {len(valid_actor_ids)}개 정리 완료")
                except Exception as e:
                    print(f"액터 정리 중 오류 (무시됨): {e}")

        self.vehicles.clear()
        self.walkers_info.clear()
        
        self._setup_traffic_light_controller_dynamic()
        
        self.current_phase_index = 0
        self.time_in_current_phase = 0.0
        
        with self.pedestrian_lock:
            self.PEDESTRIAN_CROSSING_ALLOWED = False
        
        self._apply_phase(0)
        
        if self.spawn_vehicles:
            self._spawn_vehicles()
        if self.spawn_pedestrians:
            self._spawn_pedestrians()
        
        self._start_background_threads()
        
        with self.world_lock:
            self.world.tick()
        
        self._update_vehicle_counts()
        self._update_pedestrian_counts()
        
        state = self._get_state()
        
        info = {
            "vehicle_counts": list(self.vehicle_counts),
            "total_pedestrian_count": int(self.total_pedestrian_count),
            "phase": self.current_phase_index,
            "phase_name": self.phases[self.current_phase_index]["name"],
            "phase_type": self.phases[self.current_phase_index]["type"],
            "time_in_phase": self.time_in_current_phase,
            "controlled_light_ids": [tl.id if tl else None for tl in self.controlled_traffic_lights]
        }
        time.sleep(1.0)
        return state, info


    def _apply_phase(self, phase_index):
        """특정 페이즈 적용"""
        if 0 <= phase_index < len(self.phases):
            phase = self.phases[phase_index]
            light_states = phase["light_states"]
            
            if phase["type"] == "pedestrian":
                with self.pedestrian_lock:
                    self.PEDESTRIAN_CROSSING_ALLOWED = True
            else:
                with self.pedestrian_lock:
                    self.PEDESTRIAN_CROSSING_ALLOWED = False
            
            for i, tl_object in enumerate(self.controlled_traffic_lights):
                if tl_object and i < len(light_states):
                    tl_object.set_state(light_states[i])

    def _get_state(self):
        """확장된 현재 환경 상태 반환: 차량수 + 전체보행자수"""
        combined_state = np.concatenate([self.vehicle_counts, [self.total_pedestrian_count]])
        return combined_state.astype(np.int32)

    def close(self):
        """환경 자원 정리"""

        for i, camera in enumerate(self.cameras):
            if camera and camera.is_alive:
                try:
                    camera.stop() 
                    print(f"환경 카메라 {i} listen 중지")
                except Exception as e:
                    print(f"환경 카메라 {i} listen 중지 중 오류: {e}")
                
                try:
                    camera.destroy()  
                    print(f"환경 카메라 {i} 삭제 완료")
                except Exception as e:
                    print(f"환경 카메라 {i} 삭제 중 오류: {e}")
        
        self.cameras = []
        self.camera_listeners = []

        for tl in self.controlled_traffic_lights:
            if tl and tl.is_alive:
                try:
                    tl.freeze(False)
                except Exception:
                    pass
        
        if self.vehicles and self.client:
            destroy_commands = [carla.command.DestroyActor(v_id) for v_id in self.vehicles]
            self.client.apply_batch(destroy_commands)
        
        if self.walkers_info and self.client:
            walker_ids = []
            for info in self.walkers_info:
                walker_ids.extend([info["id"], info["con_id"]])
            destroy_commands = [carla.command.DestroyActor(w_id) for w_id in walker_ids]
            self.client.apply_batch(destroy_commands)
        
        
        
        print("TrafficSignalEnv 자원 정리 완료 (myCarla7.py 방식)")
