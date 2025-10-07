#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------
#  CARLA Town10HD – Global Traffic Light Controller
#  * 2025-05-26 Final solution (pedestrian logic and intersection pattern improvements)
# ---------------------------------------------------------------------


import glob, os, sys, time, argparse, logging, math
from numpy import random


try:
    sys.path.append(
        glob.glob(
            "../carla/dist/carla-*%d.%d-%s.egg"
            % (
                sys.version_info.major,
                sys.version_info.minor,
                "win-amd64" if os.name == "nt" else "linux-x86_64",
            )
        )[0]
    )
except IndexError:
    pass


import carla
from carla import VehicleLightState as vls



PEDESTRIAN_CROSSING_ALLOWED = False


def get_actor_blueprints(world, fltr, generation):
    bps = world.get_blueprint_library().filter(fltr)
    if generation.lower() == "all": return bps
    try:
        g = int(generation)
        return [bp for bp in bps if int(bp.get_attribute("generation")) == g]
    except: return []


CROSSWALK_COORDS = {
    "cw1": [(-32.25, -54.65), (-32.44, -71.18), (-29.83, -71.15), (-29.89, -54.88)],
    "cw2": [(-55.44, -48.95), (-38.16, -49.09), (-37.83, -46.57), (-55.19, -46.59)],
    "cw3": [(-64.08, -54.99), (-63.73, -71.54), (-61.48, -71.56), (-61.55, -54.93)],
}
CROSSWALK_BBOXES = {k: {"min_x": min(p[0] for p in v), "max_x": max(p[0] for p in v), "min_y": min(p[1] for p in v), "max_y": max(p[1] for p in v)} for k, v in CROSSWALK_COORDS.items()}


def in_crosswalk_bbox(loc: carla.Location) -> bool:
    return any(box["min_x"] <= loc.x <= box["max_x"] and box["min_y"] <= loc.y <= box["max_y"] for box in CROSSWALK_BBOXES.values())


def mid(p1, p2): return carla.Location(x=(p1[0] + p2[0]) / 2, y=(p1[1] + p2[1]) / 2, z=1.0)
ALL_CROSSWALK_ENTRIES = [mid(v[0], v[3]) for v in CROSSWALK_COORDS.values()] + [mid(v[1], v[2]) for v in CROSSWALK_COORDS.values()]


def near_crosswalk_entry(loc, th=5.0):
    return any(loc.distance(entry) <= th for entry in ALL_CROSSWALK_ENTRIES)


# Global control
class GlobalTrafficManager:
    def __init__(self, world):
        self.world = world
        self.delta_seconds = world.get_settings().fixed_delta_seconds
        self.primary_intersection = None
        self.secondary_intersections = []
        self._initialize_intersections()
        self._define_primary_logic()
        self._define_secondary_logic()


    def _initialize_intersections(self):
        all_lights = list(self.world.get_actors().filter('traffic.traffic_light'))
        for tl in all_lights: tl.freeze(True)
        primary_center = carla.Location(x=-48.0, y=-62.0, z=2.0)
        primary_radius = 35.0
        primary_lights = {tl for tl in all_lights if tl.get_location().distance(primary_center) < primary_radius}
        self.primary_intersection = self.Intersection(primary_lights, is_primary=True)
        print(f"Primary intersection group created. {len(primary_lights)} traffic lights included.")
        remaining_lights = set(all_lights) - primary_lights
        while remaining_lights:
            ref_light = remaining_lights.pop()
            new_group = {tl for tl in remaining_lights if tl.get_location().distance(ref_light.get_location()) < primary_radius}
            new_group.add(ref_light)
            remaining_lights -= new_group
            self.secondary_intersections.append(self.Intersection(new_group))
        print(f"Remaining {len(self.secondary_intersections)} intersection groups created.")


    def _define_primary_logic(self):
        if not self.primary_intersection: return
        target_coords = {'light_1': carla.Location(x=-46.19, y=-73.60, z=1.16), 'light_2': carla.Location(x=-34.52, y=-50.99, z=1.13), 'light_3': carla.Location(x=-59.28, y=-51.51, z=1.14)}
        l1 = min(self.primary_intersection.lights, key=lambda tl: tl.get_location().distance(target_coords['light_1']))
        l2 = min(self.primary_intersection.lights, key=lambda tl: tl.get_location().distance(target_coords['light_2']))
        l3 = min(self.primary_intersection.lights, key=lambda tl: tl.get_location().distance(target_coords['light_3']))
        base_state = {tl.id: 'Red' for tl in self.primary_intersection.lights}
        G, Y, R, P = 10.0, 3.0, 2.0, 30.0
        phases = [
            {'d': G, 'p': False, 's': {l1.id: 'Green'}}, {'d': Y, 'p': False, 's': {l1.id: 'Yellow'}}, {'d': R, 'p': False, 's': {}},
            {'d': G, 'p': False, 's': {l2.id: 'Green'}}, {'d': Y, 'p': False, 's': {l2.id: 'Yellow'}}, {'d': R, 'p': False, 's': {}},
            {'d': G, 'p': False, 's': {l3.id: 'Green'}}, {'d': Y, 'p': False, 's': {l3.id: 'Yellow'}}, {'d': P, 'p': True,  's': {}},
        ]
        self.primary_intersection.phases = [{'duration': p['d'], 'ped': p['p'], 'states': {**base_state, **p['s']}} for p in phases]


    def _define_secondary_logic(self):
       
        G, Y, R = 15.0, 3.0, 2.0
        for intersection in self.secondary_intersections:
            directional_lights = {0: set(), 1: set()}
            for tl in intersection.lights:
                yaw = tl.get_transform().rotation.yaw
                if -45 <= yaw <= 45 or 135 <= yaw <= 225 or -225 <= yaw <= -135: directional_lights[0].add(tl)
                else: directional_lights[1].add(tl)
            
            base_state = {tl.id: 'Red' for tl in intersection.lights}
            phase1_green = {tl.id: 'Green' for tl in directional_lights[0]}
            phase1_yellow = {tl.id: 'Yellow' for tl in directional_lights[0]}
            phase2_green = {tl.id: 'Green' for tl in directional_lights[1]}
            phase2_yellow = {tl.id: 'Yellow' for tl in directional_lights[1]}
            
            intersection.phases = [
                {'duration': G, 'states': {**base_state, **phase1_green}},
                {'duration': Y, 'states': {**base_state, **phase1_yellow}},
                {'duration': R, 'states': base_state},
                {'duration': G, 'states': {**base_state, **phase2_green}},
                {'duration': Y, 'states': {**base_state, **phase2_yellow}},
                {'duration': R, 'states': base_state},
            ]


    def tick(self):
        if self.primary_intersection: self.primary_intersection.tick(self.delta_seconds, self.world)
        for intersection in self.secondary_intersections: intersection.tick(self.delta_seconds, self.world)


    class Intersection:
        def __init__(self, lights, is_primary=False):
            self.lights, self.is_primary, self.phases, self.current_phase_index, self.timer = lights, is_primary, [], -1, 0.0
        def tick(self, delta_seconds, world):
            if not self.phases: return
            if self.current_phase_index == -1: self._set_phase(0, world)
            self.timer += delta_seconds
            if self.timer >= self.phases[self.current_phase_index]['duration']:
                self._set_phase((self.current_phase_index + 1) % len(self.phases), world)
        def _set_phase(self, phase_index, world):
            global PEDESTRIAN_CROSSING_ALLOWED
            phase = self.phases[phase_index]
            self.current_phase_index, self.timer = phase_index, 0.0
            if self.is_primary: PEDESTRIAN_CROSSING_ALLOWED = phase.get('ped', False)
            for light_id, state_str in phase['states'].items():
                if light := world.get_actor(light_id): light.set_state(getattr(carla.TrafficLightState, state_str))


class WalkerManager:
    def __init__(self, world, walker_info_list):
        self.world, self.walkers_data, self.timer = world, [], 0.0
        self.delta_seconds = world.get_settings().fixed_delta_seconds
        for info in walker_info_list:
            if (actor := self.world.get_actor(info["id"])) and (controller := self.world.get_actor(info["con_id"])):
                # Improved logic (added crossing state)
                self.walkers_data.append({'actor': actor, 'controller': controller, 'init_speed': info['init_speed'], 'waiting': False, 'crossing': False, 'idle_ctrl': carla.WalkerControl(speed=0.0)})


    def tick(self):
        self.timer += self.delta_seconds
        if self.timer < 0.1: return
        self.timer = 0.0
        self.walkers_data = [data for data in self.walkers_data if data['actor'] and data['actor'].is_alive]
        for data in self.walkers_data: self.update_walker_state(data)


    def update_walker_state(self, data):
     
        actor, controller = data['actor'], data['controller']
        loc = actor.get_location()


      
        if data['crossing']:
            if not in_crosswalk_bbox(loc):
                data['crossing'] = False 
            return 


        # Logic when in 'waiting' state
        if data['waiting']:
            if PEDESTRIAN_CROSSING_ALLOWED:
                controller.set_max_speed(data['init_speed'])
                controller.start()
                data['waiting'] = False
                data['crossing'] = True
            else:
                # If the signal continues to be red, control to stop walking animation
                actor.apply_control(data['idle_ctrl'])
        elif near_crosswalk_entry(loc) and not PEDESTRIAN_CROSSING_ALLOWED:
            controller.stop()
            actor.apply_control(data['idle_ctrl'])
            data['waiting'] = True
        


# Main execution part
def main():
    parser = argparse.ArgumentParser(description="CARLA Global Traffic Light Control Script")
    parser.add_argument("--host", default="localhost", help="IP of the host server")
    parser.add_argument("-p", "--port", default=2000, type=int, help="TCP port to listen to")
    parser.add_argument("-n", "--number-of-vehicles", default=100, type=int, help="Number of vehicles")
    parser.add_argument("--num_trucks", default=5, type=int, help="Number of trucks to spawn")
    parser.add_argument("--num_buses", default=5, type=int, help="Number of buses to spawn")
    parser.add_argument("-w", "--number-of-walkers", default=100, type=int, help="Number of walkers")
    parser.add_argument("--tm-port", default=8000, type=int, help="Port for Traffic Manager")
    args, _ = parser.parse_known_args()


    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)
    client, world, all_actor_ids = None, None, []


    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(30.0)
        world = client.load_world("Town10HD_Opt")
        
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(carla.Location(x=-45.49, y=-57.45, z=47.10), carla.Rotation(pitch=-86.18, yaw=-88.45)))


        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        
        tm = client.get_trafficmanager(args.tm_port)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)
        world.tick()


        # Vehicle spawning
        print("Spawning vehicles...")
        bp_lib = world.get_blueprint_library()
        veh_bps = get_actor_blueprints(world, "vehicle.*", "All")
        excluded_filters = {"vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets"}
        veh_bps = [bp for bp in veh_bps if bp.id not in excluded_filters]
        truck_bps = [bp for bp in [bp_lib.find(x) for x in ["vehicle.carlamotors.european_hgv", "vehicle.carlamotors.carlacola"]] if bp]
        bus_bps = [bp for bp in [bp_lib.find(x) for x in ["vehicle.mitsubishi.fusorosa", "vehicle.mercedes.sprinter"]] if bp]
        sp_pts = world.get_map().get_spawn_points()
        random.shuffle(sp_pts)
        SpawnActor, SetAutopilot, FutureActor = carla.command.SpawnActor, carla.command.SetAutopilot, carla.command.FutureActor
        batch = []
        spawn_requests = []
        if truck_bps: spawn_requests.extend(random.choice(truck_bps, size=min(len(truck_bps), args.num_trucks)))
        if bus_bps: spawn_requests.extend(random.choice(bus_bps, size=min(len(bus_bps), args.num_buses)))
        num_remaining = args.number_of_vehicles - len(spawn_requests)
        if num_remaining > 0 and veh_bps: spawn_requests.extend(random.choice(veh_bps, size=num_remaining))
        for bp in spawn_requests:
            if not sp_pts: break
            batch.append(SpawnActor(bp, sp_pts.pop()).then(SetAutopilot(FutureActor, True, tm.get_port())))
        vehicle_ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
        all_actor_ids.extend(vehicle_ids)
        print(f"Vehicle spawn complete: {len(vehicle_ids)} vehicles.")
        
        # Pedestrian spawning
        print("Spawning pedestrians...")
        walkers_info = []
        walk_bps = get_actor_blueprints(world, "walker.pedestrian.*", "2")
        batch_w, spawn_points_w = [], []
        for i in range(args.number_of_walkers):
            if loc := world.get_random_location_from_navigation():
                spawn_points_w.append(carla.Transform(loc))
        for spawn_point in spawn_points_w:
            if not walk_bps: break
            walker_bp = random.choice(walk_bps)
            if walker_bp.has_attribute('is_invincible'): walker_bp.set_attribute('is_invincible', 'false')
            batch_w.append(SpawnActor(walker_bp, spawn_point))
        results_w = client.apply_batch_sync(batch_w, True)
        walker_ids = {r.actor_id for r in results_w if not r.error}
        batch_ctrl = [SpawnActor(bp_lib.find('controller.ai.walker'), carla.Transform(), walker_id) for walker_id in walker_ids]
        results_ctrl = client.apply_batch_sync(batch_ctrl, True)
        controller_ids = {r.actor_id for r in results_ctrl if not r.error}
        world.tick()
        for con_id in controller_ids:
            if (controller := world.get_actor(con_id)) and (walker := controller.parent) and walker.id in walker_ids:
                speed = next((float(bp.get_attribute('speed').recommended_values[1]) for bp in walk_bps if bp.id == walker.type_id), 2.0)
                walkers_info.append({'id': walker.id, 'con_id': con_id, 'init_speed': speed})
        all_actor_ids.extend([info['id'] for info in walkers_info])
        all_actor_ids.extend([info['con_id'] for info in walkers_info])
        print(f"Pedestrian spawn complete: {len(walkers_info)} walkers and controllers.")
        
        # Controller instance creation and execution
        global_traffic_manager = GlobalTrafficManager(world)
        walker_manager = WalkerManager(world, walkers_info)
        for data in walker_manager.walkers_data:
            data['controller'].start()
            data['controller'].go_to_location(world.get_random_location_from_navigation())
            data['controller'].set_max_speed(data['init_speed'])


        print("\nSimulation main loop started (press Ctrl+C to exit)")
        
        while True:
            world.tick()
            global_traffic_manager.tick()
            walker_manager.tick()


    except KeyboardInterrupt:
        print("\nSimulation interrupted by user request...")
    except Exception as e:
        logging.exception(f"Unexpected error occurred in main loop: {e}")
    finally:
        print("\nCleaning up simulation...")
        if world:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
            for tl in world.get_actors().filter("*.traffic_light"):
                try: tl.freeze(False)
                except: pass
        if client and all_actor_ids:
            print(f"Attempting to destroy {len(all_actor_ids)} actors...")
            client.apply_batch([carla.command.DestroyActor(x) for x in all_actor_ids])
        print("Cleanup complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception(f"Top-level error occurred during script execution: {e}")
    finally:
        print("Done.")
