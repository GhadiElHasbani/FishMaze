# gymnasium_env/envs/grid_world.py
from enum import Enum

import numpy as np
import pygame

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from pygame_screen_record import ScreenRecorder

import utils
from utils import *
import shapely

from gymnasium.envs.registration import register

from distribution_generator import Distribution

register(
    id="environment-v0",
    entry_point="environment:MazeEnv",
)

N_ACTIONS = 5


class Actions(Enum):
    RIGHT = 0
    FORWARD = 1
    LEFT = 2
    STOP = 3
    ALONG = 4


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 100}

    def __init__(self,
                 walls: Tuple[List[List[float]]],
                 obstacles: Tuple[List[List[float]]] = None,
                 render_mode=None, size=5,
                 walls_form_polygon: bool = True, #does not support False yet
                 initial_steps_away_from_border: int = 5,
                 initial_steps_away_from_arc: int = 5,
                 step_length: float = 2.,
                 field_of_view: Tuple[float, float] = (0, 180.),
                 sight_line_length: float = 1000.,
                 fov_resolution: int = 12,
                 include_distance_to_wall: bool = False,
                 distinguish_wall_from_arc: bool = False,
                 distinguish_arc_inside_outside: bool = False,
                 distinguish_wall_from_wall: List[int] = None,
                 fixed_target_location: NDArray[float] = None,
                 fixed_agent_reset_location: NDArray[float] = None,
                 arcs: Tuple[Tuple[Tuple[float, float], Tuple[float, float], float]] = None,
                 draw_sightlines: bool = True,
                 reward_radius: float = 6., #make sure it is bigger than step_length/2
                 include_along_action: bool = True,
                 stay_in_along_for_n_steps: int = 1,
                 probability_obtuse: float = 0.8,
                 along_action_epsilon: float = 0,
                 smart_forward_action: bool = True,
                 smart_forward_duration_dist: Distribution = None,
                 terminate_at_reward: bool = False,
                 terminate_after_n_steps: int = 10000,
                 do_not_terminate: bool = False,
                 introduce_pot_at_rollout: int = None,
                 n_steps_per_rollout: int = 2048,
                 reset_after_n_steps: int = None,
                 reset_after_n_consecutive_rewards: int = None,
                 reset_after_max_n_steps_since_last_reset: int = None,
                 stochastic_reward: bool = False,
                 stochastic_reward_each_n_steps: int = 2048*16,
                 novelty_reward: bool = False,
                 curiosity_reward: bool = False,
                 add_text: bool = False,
                 record_distances: bool = False,
                 distances_threshold_for_object_metrics: float = 10.,
                 testing: bool = False
                 ):
        self.positions = []

        self.reset_at_step = []

        self.draw_sightlines = draw_sightlines

        self.reward_radius = reward_radius
        self.reward = 0
        self.reward_tracker = []
        self.reward_tracker_rollouts = []

        self.include_along_action = include_along_action
        self.stay_in_along_for_n_steps = stay_in_along_for_n_steps
        self.started_along_action = False
        self.only_along_possible = False
        self.probability_obtuse = probability_obtuse
        self.stay_along_count = 0
        self.epsilon = along_action_epsilon

        self.smart_forward_action = smart_forward_action
        if not self.smart_forward_action:
            self.smart_forward_duration_dist = smart_forward_duration_dist
        elif smart_forward_duration_dist is None:
            self.smart_forward_duration_dist = Distribution(binomial_distribution,
                                                            {'n': 15, 'p': 0.5, 'bounds': (1, np.inf)},
                                                            None).generator()
        else:
            self.smart_forward_duration_dist = smart_forward_duration_dist.generator()
        self.started_forward_action = False
        self.stay_forward_count = 0
        self.current_forward_duration = 1

        self.terminate_at_reward = terminate_at_reward
        self.terminate_after_n_steps = terminate_after_n_steps
        self.do_not_terminate = do_not_terminate
        self.steps_taken = 0
        self.n_steps_per_rollout = n_steps_per_rollout

        self.window_size = 512  # The size of the PyGame window

        self.step_length = step_length
        self.sight_line_length = sight_line_length
        self.fov_resolution = fov_resolution
        self.field_of_view = field_of_view

        self.include_distance_to_wall = include_distance_to_wall
        self.distinguish_wall_from_arc = distinguish_wall_from_arc
        self.distinguish_arc_inside_outside = distinguish_arc_inside_outside
        self.distinguish_wall_from_wall = distinguish_wall_from_wall

        self.walls = walls
        self.segments = [shapely.LineString(self.walls[segment_id]) for segment_id in range(len(self.walls))] if self.walls is not None else None
        self.walls_form_polygon = walls_form_polygon
        self.initial_steps_away_from_border = initial_steps_away_from_border
        self.initial_steps_away_from_arc = initial_steps_away_from_arc

        self.time_spent_near_walls = []
        self.n_visits_near_walls = []
        self.n_exits_away_from_walls = []
        self.near_wall = False

        self.obstacles = obstacles
        self.obstacle_segments = [shapely.LineString(self.obstacles[segment_id]) for segment_id in range(len(self.obstacles))] if self.obstacles is not None else None

        self.all_segments = self.segments + self.obstacle_segments if self.obstacles is not None else self.segments

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2, i.e. MultiDiscrete([size, size]).
        max_bound = 1
        obs_dim = 2 if not novelty_reward and not curiosity_reward else 1
        if self.distinguish_wall_from_arc:
            max_bound += 1
        if self.distinguish_arc_inside_outside:
            max_bound += 1
        if self.distinguish_wall_from_wall is not None:
            max_bound += len(np.unique(self.distinguish_wall_from_wall)) - 1
        if self.include_distance_to_wall:
            box = shapely.polygonize(self.segments).geoms[0]
            x, y = box.exterior.coords.xy
            edge_length = (shapely.Point(x[0], y[0]).distance(shapely.Point(x[1], y[1])),
                           shapely.Point(x[1], y[1]).distance(shapely.Point(x[2], y[2])))
            max_bound = max(edge_length)
            obs_dim += 1
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(0, max_bound, shape=(fov_resolution * obs_dim,))
            }
        )
        self.fixed_target_location = fixed_target_location
        self.fixed_agent_reset_location = fixed_agent_reset_location

        # We have 3 actions, corresponding to "right", "forward", "left", "stop"
        self.action_space = spaces.Discrete(N_ACTIONS)

        if self.walls is not None:
            self.arena_size = [min(flatten_tll(self.walls)), max(flatten_tll(self.walls))]
        else:
            self.arena_size = [0, size]  # The size of the square grid

        self.initialize_arcs(arcs)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.add_text = add_text

        self.introduce_pot_at_rollout = introduce_pot_at_rollout
        self.reset_after_n_steps = reset_after_n_steps
        self.reset_after_n_consecutive_rewards = reset_after_n_consecutive_rewards
        self.consecutive_rewards = 0

        self.stochastic_reward = stochastic_reward
        self.stochastic_reward_each_n_steps = stochastic_reward_each_n_steps
        self.remove_reward = False
        self.reward_present_sequence = [False]
        self.reset_after_max_n_steps_since_last_reset = reset_after_max_n_steps_since_last_reset

        self.novelty_reward = novelty_reward
        self.curiosity_reward = curiosity_reward
        self.state_tracker = {}

        self.record_distances = record_distances
        self.distances = []

        self.angular_speeds = []

        self.distance_threshold_for_object_metrics = distances_threshold_for_object_metrics

        self.testing = testing

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None

        self.reset()

    def initialize_arcs(self, arcs: Tuple[Tuple[Tuple[float, float], Tuple[float, float], float]] = None):
        self.arcs_info = arcs
        if arcs is not None:
            numsegments = 1000
            self.arcs = []
            self.arc_polygons = []
            self.smaller_arcs = []
            self.smaller_arc_polygons = []
            for arc in arcs:
                # The coordinates of the arc
                theta = np.radians(np.linspace(arc[0][0], arc[0][1], numsegments))
                x = arc[1][0] + arc[2] * np.cos(theta)
                y = arc[1][1] + arc[2] * np.sin(theta)

                self.arcs.append(shapely.geometry.LineString(np.column_stack([x, y])))
                self.arc_polygons.append(shapely.geometry.Polygon(np.column_stack([x, y])))

                x_smaller = arc[1][0] + 0.9 * arc[2] * np.cos(theta)
                y_smaller = arc[1][1] + 0.9 * arc[2] * np.sin(theta)

                self.smaller_arcs.append(shapely.geometry.LineString(np.column_stack([x_smaller, y_smaller])))
                self.smaller_arc_polygons.append(shapely.geometry.Polygon(np.column_stack([x_smaller, y_smaller])))
            self.arc_entered_step = [[] for _ in range(len(self.arcs))]
            self.in_arc_duration = [[] for _ in range(len(self.arcs))]
            self.reward_acheived_while_in_arc = [[] for _ in range(len(self.arcs))]
            self.in_arc = [False for _ in range(len(self.arcs))]

            self.time_spent_near_arcs = [[] for _ in range(len(self.arcs))]
            self.n_visits_near_arcs = [[] for _ in range(len(self.arcs))]
            self.n_exits_away_from_arcs = [[] for _ in range(len(self.arcs))]
            self.near_arc = [False for _ in range(len(self.arcs))]

        else:
            self.arcs = None

    def update_proximity_to_objects(self):
        if self.arcs is not None:
            for i, arc in enumerate(self.arcs):
                proximal_to_arc = 1 if arc.distance(shapely.Point(*self._agent_location)) <= self.distance_threshold_for_object_metrics else 0
                self.time_spent_near_arcs[i].append(proximal_to_arc)
                near_arc = self.near_arc[i]
                if not near_arc and proximal_to_arc == 1:
                    self.n_visits_near_arcs[i].append(1)
                    self.n_exits_away_from_arcs[i].append(0)
                    self.near_arc[i] = True
                elif near_arc and proximal_to_arc == 0:
                    self.n_visits_near_arcs[i].append(0)
                    self.n_exits_away_from_arcs[i].append(1)
                    self.near_arc[i] = False
                else:
                    self.n_visits_near_arcs[i].append(0)
                    self.n_exits_away_from_arcs[i].append(0)

    def update_proximity_to_walls(self):
        if self.walls is not None:
            proximal_to_wall = 1 if shapely.polygonize(self.segments).geoms[0].exterior.distance(shapely.Point(*self._agent_location)) <= self.distance_threshold_for_object_metrics else 0
            self.time_spent_near_walls.append(proximal_to_wall)
            if not self.near_wall and proximal_to_wall == 1:
                self.n_visits_near_walls.append(1)
                self.n_exits_away_from_walls.append(0)
                self.near_wall = True
            elif self.near_wall and proximal_to_wall == 0:
                self.n_visits_near_walls.append(0)
                self.n_exits_away_from_walls.append(1)
                self.near_wall = False
            else:
                self.n_visits_near_walls.append(0)
                self.n_exits_away_from_walls.append(0)

    def get_tangent_angle_to_nearest_bound(self, probability_obtuse: float = 0.8) -> float:
        current_position = shapely.Point(*self.tmp_agent_location)
        extension = get_point_on_circle(center=self.tmp_agent_location,
                                        radius=self.sight_line_length,
                                        angle=np.pi / 2,
                                        reference_point=self.tmp_previous_position) - self.tmp_agent_location
        extended_current_position = self.tmp_agent_location + extension
        current_trajectory = shapely.geometry.LineString([shapely.Point(*self.tmp_agent_location), shapely.Point(*extended_current_position)])
        polygon = shapely.polygonize(self.segments).geoms[0]

        if self.only_along_possible:
            distance_walls = polygon.exterior.intersection(current_trajectory).distance(current_position)
            if self.obstacle_segments is not None:
                distances_obstacles = np.array([obstacle.intersection(current_trajectory).distance(current_position) for obstacle in self.obstacle_segments])
            distances_arcs = np.array([arc.intersection(current_trajectory).distance(current_position) for arc in self.arcs])
        else:
            distance_walls = polygon.exterior.distance(current_position)
            if self.obstacle_segments is not None:
                distances_obstacles = np.array([obstacle.distance(current_position) for obstacle in self.obstacle_segments])
            if self.arcs is not None:
                distances_arcs = np.array([arc.distance(current_position) for arc in self.arcs])
            else:
                distances_arcs = np.array([np.nan])

        if self.obstacle_segments is not None:
            distances_obstacles[np.argwhere(np.isnan(distances_obstacles))] = self.sight_line_length
            min_distance_obstacles = np.argmin(distances_obstacles)

        distances_arcs[np.argwhere(np.isnan(distances_arcs))] = self.sight_line_length
        min_distance_arcs = np.argmin(distances_arcs)

        if distance_walls < distances_arcs[min_distance_arcs] or (self.obstacle_segments is not None and distances_obstacles[min_distance_obstacles] < distances_arcs[min_distance_arcs]):
            if self.only_along_possible:
                distances_walls = np.array([segment.intersection(current_trajectory).distance(current_position) for segment in self.all_segments])
                distances_walls[np.argwhere(np.isnan(distances_walls))] = self.sight_line_length
                bound = self.segments[np.argmin(distances_walls)]
                intersection_point = np.array(shapely.intersection(current_trajectory, bound).coords[0])
            else:
                distances_walls = np.array([segment.distance(current_position) for segment in self.all_segments])
                bound = self.all_segments[np.argmin(distances_walls)]
                intersection_point = np.array(bound.interpolate(bound.project(current_position)).coords[0])#fill this
            previous_point = bound.coords[0]
            next_point = bound.coords[1]
        elif distances_arcs[min_distance_arcs] < self.sight_line_length:
            bound = self.arcs[min_distance_arcs]
            if self.only_along_possible:
                intersection_point = shapely.intersection(current_trajectory, bound)
            else:
                intersection_point = bound.interpolate(bound.project(current_position))
            try:
                intersection_point = np.array(intersection_point.geoms[0].coords[0])
            except AttributeError:
                intersection_point = np.array(intersection_point.coords[0])
            index = np.argmin([np.sum(np.abs(np.array(bound.coords[i]) - intersection_point)) for i in range(len(bound.coords))])
            previous_point = bound.coords[int(index - 1)] if index > 0 else None
            next_point = bound.coords[int((index + 1) % len(bound.coords))] if index + 1 < len(bound.coords) else None
        else:
            previous_point = None
            next_point = None
            intersection_point = None

        if previous_point is not None and next_point is not None:
            previous_point_angle = get_angle(self.tmp_previous_position, intersection_point, previous_point)
            next_point_angle = get_angle(self.tmp_previous_position, intersection_point, next_point)
            if previous_point_angle == next_point_angle:
                adjacent_point = [previous_point, next_point][np.random.choice([0, 1])]
            else:
                if previous_point_angle > next_point_angle:
                    obtuse_point = previous_point
                    acute_point = next_point
                else:
                    obtuse_point = next_point
                    acute_point = previous_point
                if np.all(obtuse_point == intersection_point):
                    adjacent_point = acute_point
                elif np.all(acute_point == intersection_point):
                    adjacent_point = obtuse_point
                else:
                    adjacent_point = [obtuse_point, acute_point][np.random.choice([0, 1], p=[probability_obtuse, 1-probability_obtuse])]
        elif previous_point is not None or next_point is not None:
            if previous_point is None:
                adjacent_point = next_point
            else:
                adjacent_point = previous_point
        else:
            adjacent_point = None
        if intersection_point is not None:
            return get_angle(self.tmp_previous_position, intersection_point, adjacent_point)
        else:
            return None

    def compute_along_action(self):
        self.tmp_previous_position = self.previous_position
        self.tmp_agent_location = self._agent_location
        along_action = get_point_on_circle(center=self._agent_location,
                                           radius=self.sight_line_length,
                                           angle=np.pi / 2,
                                           reference_point=self.previous_position) - self._agent_location
        current_trajectory = shapely.geometry.LineString([shapely.Point(*self._agent_location),
                                                          shapely.Point(*self._agent_location + along_action)])
        polygon = shapely.polygonize(self.segments).geoms[0].exterior
        count = 0
        while current_trajectory.intersects(polygon) or (self.arcs is not None and np.any(
                [current_trajectory.intersects(arc) for arc in self.arcs])) or (self.obstacle_segments is not None and np.any([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])) or np.all(np.isnan(along_action)):
            count += 1
            if count > 50000:
                print(count)
            if np.all(np.isnan(along_action)):
                print(f"It happened, mysterious error undetected: {along_action}")
            tangent_angle = self.get_tangent_angle_to_nearest_bound(probability_obtuse=self.probability_obtuse)
            along_action = get_point_on_circle(center=self._agent_location,
                                               radius=self.step_length,
                                               angle=tangent_angle - np.pi / 2,
                                               reference_point=self.previous_position) - self._agent_location if tangent_angle is not None else np.array([0, 0])

            try:
                current_trajectory = shapely.geometry.LineString([shapely.Point(*self._agent_location),
                                                                  shapely.Point(*self._agent_location + along_action)])
            except IndexError:
                print(f"Mysterious error. Along action: {along_action}")
                tangent_angle = np.pi
                along_action = get_point_on_circle(center=self._agent_location,
                                                   radius=self.step_length,
                                                   angle=tangent_angle - np.pi / 2,
                                                   reference_point=self.previous_position) - self._agent_location if tangent_angle is not None else np.array([0, 0])
                current_trajectory = shapely.geometry.LineString([shapely.Point(*self._agent_location),
                                                                  shapely.Point(*self._agent_location + along_action)])

            if current_trajectory.intersects(polygon) or (self.arcs is not None and np.any(
                    [current_trajectory.intersects(arc) for arc in self.arcs])) or (self.obstacle_segments is not None and np.any([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])):
                along_action = get_point_on_circle(center=self._agent_location,
                                                   radius=self.step_length,
                                                   angle=3 * np.pi / 2 - tangent_angle,
                                                   reference_point=self.previous_position) - self._agent_location if tangent_angle is not None else np.array([0, 0])
                current_trajectory = shapely.geometry.LineString([shapely.Point(*self._agent_location),
                                                                  shapely.Point(*self._agent_location + along_action)])
            self.tmp_previous_position = self._agent_location
            if current_trajectory.intersects(polygon):
                self.tmp_agent_location = np.array(current_trajectory.intersection(polygon).coords[0])
            elif self.arcs is not None and np.any([current_trajectory.intersects(arc) for arc in self.arcs]):
                try:
                    self.tmp_agent_location = np.array(current_trajectory.intersection(self.arcs[np.argwhere([current_trajectory.intersects(arc) for arc in self.arcs])[0][0]]).coords[0])
                except NotImplementedError:
                    self.tmp_agent_location = np.array(current_trajectory.intersection(self.arcs[np.argwhere([current_trajectory.intersects(arc) for arc in self.arcs])[0][0]]).geoms[0].coords[0])
            elif (self.obstacle_segments is not None and np.any([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])):
                try:
                    self.tmp_agent_location = np.array(current_trajectory.intersection(self.obstacle_segments[np.argwhere([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])[0][0]]).coords[0])
                except NotImplementedError:
                    self.tmp_agent_location = np.array(current_trajectory.intersection(self.obstacle_segments[np.argwhere([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])[0][0]]).geoms[0].coords[0])
            else:
                self.tmp_agent_location = None
        if current_trajectory.intersects(shapely.polygonize(self.segments).geoms[0].exterior) or (self.arcs is not None and np.any(
                [current_trajectory.intersects(arc) for arc in self.arcs])) or (self.obstacle_segments is not None and np.any([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])):
            raise (ValueError("Crosses boundary"))

        return along_action

    def update_actions(self):
        if not self.started_along_action and self.stay_along_count < self.stay_in_along_for_n_steps:
            along_action = self.compute_along_action()
        else:
            along_action = self._action_to_direction[4]
            current_trajectory = shapely.geometry.LineString([shapely.Point(*self._agent_location),
                                                              shapely.Point(*self._agent_location + along_action)])
            if current_trajectory.intersects(shapely.polygonize(self.segments).geoms[0].exterior) or (self.arcs is not None and np.any(
                    [current_trajectory.intersects(arc) for arc in self.arcs])) or (self.obstacle_segments is not None and np.any([current_trajectory.intersects(obstacle) for obstacle in self.obstacle_segments])):
                along_action = self.compute_along_action()

        self._action_to_direction = {
            Actions.RIGHT.value: get_point_on_circle(center=self._agent_location,
                                                     radius=self.step_length,
                                                     angle=np.deg2rad(90-10),
                                                     reference_point=self.previous_position) - self._agent_location,
            Actions.FORWARD.value: get_point_on_circle(center=self._agent_location,
                                                       radius=self.step_length,
                                                       angle=np.pi / 2,
                                                       reference_point=self.previous_position) - self._agent_location,
            Actions.LEFT.value: get_point_on_circle(center=self._agent_location,
                                                    radius=self.step_length,
                                                    angle=np.deg2rad(10+90),
                                                    reference_point=self.previous_position) - self._agent_location,
            Actions.STOP.value: np.array([0, 0]),
            Actions.ALONG.value: np.array([0, 0]) if self.walls is None and self.arcs is None else along_action
        }

    def update_sightlines(self):
        self.sightlines = [shapely.LineString([shapely.Point(*self._agent_location),
                                               shapely.Point(*get_point_on_circle(center=self._agent_location,
                                                                                  radius=self.sight_line_length,
                                                                                  angle=angle,
                                                                                  reference_point=self.previous_position))])
                           for angle in np.deg2rad(np.linspace(self.field_of_view[0], self.field_of_view[1], self.fov_resolution))]

    def update_agent_position(self, action):
        # Map the action (element of {0,1,2,3}) to the direction we walk in
        self.positions.append(self._agent_location)
        if isinstance(action, np.ndarray):
            try:
                action = int(action[0])
            except IndexError:
                action = int(action)
        direction = self._action_to_direction[action]
        # We use `np.clip` to make sure we don't leave the grid
        new_agent_location = self._agent_location + direction
        #new_agent_location = np.clip(
        #    self._agent_location + direction, self.arena_size[0], self.arena_size[1]
        #)

        if not np.array_equal(self._agent_location, new_agent_location):
            self.previous_previous_position = self.previous_position
            self.previous_position = self._agent_location
        self._agent_location = new_agent_location

        self.update_actions()
        self.update_sightlines()
        self.action_mask = self.action_masks()

    def reset_location(self, location: NDArray[float]) -> NDArray[float]:
        current_point = shapely.Point(*location)
        if self.walls is not None:
            if self.walls_form_polygon:
                polygon = shapely.polygonize(self.segments).geoms[0]
                while not polygon.contains(current_point) or current_point.distance(polygon.exterior) < self.step_length * self.initial_steps_away_from_border:
                    location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
                    current_point = shapely.Point(*location)

            else:
                while min([current_point.distance(segment) for segment in
                           self.segments]) < self.step_length * self.initial_steps_away_from_border:
                    location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
                    current_point = shapely.Point(*location)

        return location

    def reset_agent_position(self):
        if self.fixed_agent_reset_location is None:
            # Choose the agent's location uniformly at random
            self._agent_location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
            self._agent_location = self.reset_location(self._agent_location)
            if self.walls is not None:
                if self.arcs is not None:
                    current_point = shapely.Point(self._agent_location)
                    while (np.any([arc.contains(current_point) for arc in self.arc_polygons]) or
                           min([arc.exterior.distance(current_point) for arc in self.arc_polygons]) < self.step_length * self.initial_steps_away_from_arc):
                        self._agent_location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
                        self._agent_location = self.reset_location(self._agent_location)
                        current_point = shapely.Point(self._agent_location)
                else:
                    self._agent_location = self.reset_location(self._agent_location)
        else:
            self._agent_location = self.fixed_agent_reset_location

    def reset_target_position(self):
        if self.fixed_target_location is not None:
            self._target_location = self.fixed_target_location
        else:
            # We will sample the target's location randomly until it does not coincide with the agent's location
            self._target_location = self._agent_location
            while np.array_equal(self._target_location, self._agent_location):
                self._target_location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
                if self.walls is not None:
                    self._target_location = self.reset_location(self._target_location)
                else:
                    self._target_location = self.np_random.uniform(self.arena_size[0], self.arena_size[1], size=2)
        self.target_patch = shapely.Point(self._target_location).buffer(self.reward_radius)

    def _get_obs(self):
        intersects_segment = np.zeros(len(self.sightlines))
        intersects_target = np.zeros(len(self.sightlines))
        sightline_intersections = []
        agent_point = shapely.Point(self._agent_location)
        for i, sightline in enumerate(self.sightlines):
            if self.arcs is not None:
                sightline_intersection_dist_arc = [agent_point.distance(sightline.intersection(arc)) if sightline.intersects(arc) else self.sight_line_length for arc in self.arcs]
            else:
                sightline_intersection_dist_arc = [self.sight_line_length]
            min_sightline_intersection_dist_arc = min(sightline_intersection_dist_arc)
            sightline_intersection_dist_wall = [agent_point.distance(sightline.intersection(segment)) if sightline.intersects(segment) else self.sight_line_length for segment in self.all_segments]
            min_sightline_intersection_dist_wall = min(sightline_intersection_dist_wall)
            if not self.novelty_reward and not self.curiosity_reward:
                sightline_intersection_dist_target = agent_point.distance(sightline.intersection(self.target_patch)) if sightline.intersects(self.target_patch) else self.sight_line_length
            else:
                sightline_intersection_dist_target = self.sight_line_length
            if sightline_intersection_dist_target > min_sightline_intersection_dist_wall or sightline_intersection_dist_target > min_sightline_intersection_dist_arc:
                intersects_segment[i] = 1
                if min_sightline_intersection_dist_wall > min_sightline_intersection_dist_arc:
                    if self.distinguish_wall_from_arc:
                        intersects_segment[i] += 1

                    if self.distinguish_arc_inside_outside:
                        if agent_point.distance(sightline.intersection(self.smaller_arcs[np.argmin(sightline_intersection_dist_arc)])) < min_sightline_intersection_dist_arc:
                            intersects_segment[i] += 1
                    arc_intersections = sightline.intersection(self.arcs[np.argmin(sightline_intersection_dist_arc)])
                    try:
                        arc_intersection = arc_intersections.geoms[np.argmin([agent_point.distance(intersection) for intersection in arc_intersections.geoms])]

                    except AttributeError:
                        arc_intersection = arc_intersections
                    sightline_intersections.append(arc_intersection)
                else:
                    if self.distinguish_wall_from_wall is not None:
                        intersects_segment[i] = self.distinguish_wall_from_wall[np.argmin(sightline_intersection_dist_wall)]
                    sightline_intersections.append(sightline.intersection(self.all_segments[np.argmin(sightline_intersection_dist_wall)]))
            elif sightline_intersection_dist_target < min_sightline_intersection_dist_arc:
                intersects_target[i] = 1
                sightline_intersections.append(sightline.intersection(self.target_patch))
            else:
                sightline_intersections.append(shapely.Point(*sightline.coords[-1]))
        self.sightline_intersections = sightline_intersections
        obs = [np.array(intersects_segment)]
        if not self.novelty_reward and not self.curiosity_reward:
            obs.append(np.array(intersects_target))
        if self.include_distance_to_wall:
            intersection_distances = [agent_point.distance(sightline_intersection) for sightline_intersection in sightline_intersections]
            obs.append(np.array(intersection_distances))
            if self.record_distances:
                self.distances += intersection_distances

        return {"observation": np.float32(np.concatenate(obs))}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location if not self.novelty_reward and not self.curiosity_reward else self._agent_location, ord=1
            ),
            "sightlines": [list(sightline.coords) for sightline in self.sightlines],
            "current_position": self._agent_location,
            "previous_position": self.previous_position,
            "manual_reset": False
        }

    def get_novelty_score(self, obs):
        lower_mid_dist = 50
        upper_mid_dist = 150
        bin_distance = lambda distance: 0 if distance < lower_mid_dist else 1 if distance <= upper_mid_dist else 2

        state = obs["observation"].copy()
        if len(state) > len(self.sightlines):
            distances = state[-len(self.sightlines):]
            binned_distances = [bin_distance(distance) for distance in distances]
            state[-len(self.sightlines):] = binned_distances

        state = tuple(state)
        if state in self.state_tracker:
            self.state_tracker[state] += 1
        else:
            self.state_tracker[state] = 1

        return 1 / np.sqrt(self.state_tracker[state])

    def update_agent_arc_info(self):
        # Check time spent in arc
        if self.steps_taken % self.n_steps_per_rollout == 0:
            self.in_arc = [False for _ in range(len(self.arcs))]

        for i, arc in enumerate(self.arc_polygons):
            if arc.contains(shapely.Point(*self._agent_location)):
                if i == 0 and not self.arc_polygons[len(self.arc_polygons) - 1].contains(shapely.Point(*self._agent_location)):
                    print(f"something's up {self.arc_polygons[1].contains(*self._agent_location)}")
                if self.in_arc[i]:
                    self.in_arc_duration[i][-1] += 1
                    self.reward_acheived_while_in_arc[i][-1] += self.reward
                else:
                    self.arc_entered_step[i].append(self.steps_taken)
                    self.in_arc_duration[i].append(1)
                    self.reward_acheived_while_in_arc[i].append(self.reward)
                    self.in_arc[i] = True
            else:
                self.in_arc[i] = False

    def action_masks(self):
        action_mask = np.ones(N_ACTIONS)
        action_mask[-1] = 0
        forward_safe = True
        for action in range(N_ACTIONS - 1):
            direction = self._action_to_direction[action]
            # We use `np.clip` to make sure we don't leave the grid
            agent_trajectory = shapely.LineString([self._agent_location, self._agent_location + direction])

            if (np.any([agent_trajectory.intersects(segment) for segment in self.all_segments]) or
                    (self.arcs is not None and np.any([agent_trajectory.intersects(arc) for arc in self.arcs]))):
                action_mask[action] = 0
                if action == 1:
                    forward_safe = False

        if self.include_along_action:
            #if np.sum(action_mask[:N_ACTIONS - 1]) <= 1:
            #    self.only_along_possible = True
            #else:
            #    self.only_along_possible = False

            if self.started_along_action:
                if self.stay_along_count >= self.stay_in_along_for_n_steps:
                    action_mask[-1] = 0
                    self.stay_along_count = 0
                    self.started_along_action = False
                else:
                    action_mask = np.zeros(N_ACTIONS)
                    action_mask[-2:] = 1
            if not self.started_along_action and (np.sum(action_mask[:N_ACTIONS - 1]) <= 1
                                                  or min(
                        [segment.distance(shapely.Point(*self._agent_location)) for segment in
                         self.segments]) <= self.epsilon):

                #action_mask = np.zeros(N_ACTIONS)
                action_mask[-1] = 1
                self.stay_along_count = 0

        if self.smart_forward_action:
            if self.started_forward_action:
                if self.stay_forward_count >= self.current_forward_duration:
                    self.started_forward_action = False
                    self.stay_forward_count = 0
                elif forward_safe:
                    action_mask[:-1] = 0
                    action_mask[1] = 1

        return action_mask.astype(bool).tolist()

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        np.random.seed(seed)

        if not self.novelty_reward and not self.curiosity_reward:
            self.reset_target_position()
        self.reset_agent_position()

        self.previous_position = get_point_on_circle(center=self._agent_location,
                                                     radius=self.step_length,
                                                     angle=np.deg2rad(np.random.uniform(0., 360.)),
                                                     reference_point=np.array([self._agent_location[0],
                                                                               self._agent_location[1] - 1]))
        self.previous_previous_position = None

        self.update_actions()
        self.action_mask = self.action_masks()

        self.update_sightlines()

        observation = self._get_obs()
        info = self._get_info()
        info["manual_reset"] = True

        if self.render_mode == "human":
            self._render_frame(sightlines=self.draw_sightlines)

        if self.arcs is not None:
            self.in_arc = [False for _ in range(len(self.arcs))]

        self.consecutive_rewards = 0

        self.reset_at_step.append(self.steps_taken)

        return observation, info

    def step(self, action):
        truncated = False
        if action == N_ACTIONS - 1 and self.include_along_action:
            self.stay_along_count += 1
            self.started_along_action = True
        if action == 1 and self.smart_forward_action:
            if self.stay_forward_count == 0:
                self.current_forward_duration = next(self.smart_forward_duration_dist)
            self.started_forward_action = True
            self.stay_forward_count += 1

        self.steps_taken += 1
        self.update_agent_position(action)
        observation = self._get_obs()
        info = self._get_info()

        if self.terminate_after_n_steps is not None:
            terminated = self.terminate_after_n_steps <= self.steps_taken
        else:
            terminated = False
        if self.novelty_reward:
            self.reward = self.get_novelty_score(observation)
        elif self.curiosity_reward:
            self.reward = 0
        else: #reward position
            # An episode is done iff the agent has reached the target
            at_target = self.target_patch.contains(shapely.Point(self._agent_location))
            terminated = at_target if self.terminate_at_reward else terminated
            # terminated = np.array_equal(self._agent_location, self._target_location)
            self.reward = 1 if at_target and not self.remove_reward else 0  # Binary sparse rewards
            self.consecutive_rewards = self.consecutive_rewards + 1 if self.reward == 1 else 0

        if self.do_not_terminate:
            terminated = False

        if self.render_mode == "human":
            self._render_frame(sightlines=self.draw_sightlines)

        if self.previous_previous_position is not None:
            self.update_proximity_to_objects()
            self.update_proximity_to_walls()
            self.angular_speeds.append(utils.get_angular_speed(x=np.array([self.previous_previous_position[0], self.previous_position[0], self._agent_location[0]]),
                                                               y=np.array([self.previous_previous_position[1], self.previous_position[1], self._agent_location[1]])))

        if self.arcs is not None:
            self.update_agent_arc_info()

        if self.reset_after_n_steps is not None and self.steps_taken % self.reset_after_n_steps == 0:
            print(f"reset at step {self.steps_taken}")
            if self.testing:
                self.reset()
                info["manual_reset"] = True
            else:
                truncated = True
            if self.stochastic_reward:
                self.remove_reward = np.random.choice([True, False])

        if self.reset_after_max_n_steps_since_last_reset is not None and (self.steps_taken - self.reset_at_step[-1]) % self.reset_after_max_n_steps_since_last_reset == 0:
            #self.reset()
            truncated = True
            info["manual_reset"] = True
            if self.stochastic_reward:
                self.remove_reward = np.random.choice([True, False])

        if self.reset_after_n_consecutive_rewards is not None and self.consecutive_rewards >= self.reset_after_n_consecutive_rewards:
            #self.reset()
            truncated = True
            info["manual_reset"] = True
            if self.stochastic_reward:
                self.remove_reward = np.random.choice([True, False])

        if self.reset_after_n_steps is None and self.reset_after_n_consecutive_rewards is None and self.stochastic_reward and self.stochastic_reward_each_n_steps is not None:
            if self.steps_taken % self.stochastic_reward_each_n_steps == 0:
                self.remove_reward = np.random.choice([True, False])

        if self.introduce_pot_at_rollout is not None and self.steps_taken == (self.introduce_pot_at_rollout * self.n_steps_per_rollout):
            self.initialize_arcs(arcs=(((0., 360.), (100., 100.), 40.),))

        self.reward_present_sequence.append(not self.remove_reward)

        self.reward_tracker.append(self.reward)
        if self.steps_taken % self.n_steps_per_rollout == 0:
            self.reward_tracker_rollouts.append(np.sum(self.reward_tracker))
            self.reward_tracker = []

        return observation, self.reward, terminated, truncated, info

    def render(self, sightlines: bool = True):
        if self.render_mode == "rgb_array":
            return self._render_frame(sightlines=sightlines)

    def _render_frame(self, sightlines: bool = True):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = (
                self.window_size / self.arena_size[1]
        )  # The size of a single grid square in pixels

        # First we draw the target
        if not self.novelty_reward and not self.curiosity_reward:
            pygame.draw.rect(
                canvas,
                (255, 0, 0),
                pygame.Rect(
                    self._target_location,
                    (pix_square_size * 10, pix_square_size * 10),
                ),
            )
        if len(self.positions) > 0:
            for position in self.positions[-min([10000, max([len(self.positions) - 1, 1])]):]:
                pygame.draw.circle(
                    canvas,
                    (255, 0, 200),
                    position,
                    pix_square_size * 1,
                )
        # Now we draw the agent
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            self._agent_location,
            pix_square_size * 4,
        )

        # Now we draw the previous agent
        pygame.draw.circle(
            canvas,
            (0, 255, 0),
            self.previous_position,
            pix_square_size * 4,
        )
        if sightlines:
            for i, sightline in enumerate(self.sightlines):
                pygame.draw.line(
                    canvas,
                    0,
                    sightline.coords[0],
                    self.sightline_intersections[i].coords[0],
                    width=1
                )

        # Finally, add some gridlines
        if self.walls is not None:
            for wall in self.walls:
                pygame.draw.line(
                    canvas,
                    0,
                    wall[0],
                    wall[1],
                    width=3,
                )
        if self.obstacles is not None:
            for obstacle in self.obstacles:
                pygame.draw.line(
                    canvas,
                    (0, 0, 255),
                    obstacle[0],
                    obstacle[1],
                    width=3,
                )

        if self.arcs is not None:
            for i, arc in enumerate(self.arcs):
                pygame.draw.arc(
                    canvas,
                    (200, 10, 0),
                    pygame.Rect(
                                np.asarray(self.arcs_info[i][1])-self.arcs_info[i][2],
                                (self.arcs_info[i][2]*2, self.arcs_info[i][2]*2)
                                ),
                    -np.deg2rad(self.arcs_info[i][0][1]),
                    -np.deg2rad(self.arcs_info[i][0][0]),
                    width=3
                )

        # plot steps and rollout counts
        if self.window is not None and self.add_text:
            pygame.font.init()
            my_font = pygame.font.SysFont('Comic Sans MS', 20)
            n_steps_text = my_font.render(f'step: {self.steps_taken}', True, (0, 0, 0))
            self.window.blit(n_steps_text, (self.window_size - 200, self.window_size - 200))
            n_rollouts_text = my_font.render(f'rollout: {int(np.ceil(self.steps_taken/self.n_steps_per_rollout))}', True, (0, 0, 0))
            self.window.blit(n_rollouts_text, (self.window_size - 200, self.window_size - 150))
            pygame.display.update()

        if self.render_mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # We need to ensure that human-rendering occurs at the predefined framerate.
            # The following line will automatically add a delay to keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
        self.positions = np.vstack(self.positions)


def check_my_env():
    env = gym.make("environment-v0",
                   fixed_target_location=np.array([90., 100.]),
                   walls=([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]], [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]]),
                   arcs=(((60., 360.), (100., 100.), 40.),),
                   walls_form_polygon=True,
                   render_mode=None)
    check_env(env.unwrapped)


if __name__ == "__main__":
    #check_my_env()

    obstacles = ([[200., 100.],  [250., 60.]],
                 [[225., 80.],  [265., 130.]])
    walls = ([[10., 10.], [400., 10.]], [[400., 10.], [450., 60.]], [[450., 60.], [60., 450.]],  [[60., 450.], [10., 400.]], [[10., 400.], [10., 10.]])
    new_tank_arcs = (((0., 360.), (100., 100.), 40.),
                     ((60., 360), (50., 200.), 20.),
                     ((60., 360.), (350., 70.), 30.),
                     ((0., 360.), (200., 200.), 50.))
    simple_tank_arcs = (((0., 360.), (100., 100.), 40.),)
    old_tank_arcs = (((60., 360.), (100., 100.), 40.),)

    env = gym.make("environment-v0",
                   #fixed_target_location=np.array([90., 100.]),
                   fixed_agent_reset_location=np.array([400., 30.]),
                   walls=walls,
                   #obstacles=obstacles,
                   arcs=simple_tank_arcs,
                   walls_form_polygon=True,
                   terminate_after_n_steps=None,
                   novelty_reward=True,
                   include_distance_to_wall=True,
                   distinguish_wall_from_arc=True,
                   distinguish_wall_from_wall=[1, 1, 1, 1, 1, 3, 3],
                   record_distances=True,
                   render_mode='human')

    observation, _ = env.reset()
    terminated = False
    total_reward = 0
    step_count = 0
    recorder = ScreenRecorder(100)  # pass your desired fps
    recorder.start_rec()  # start recording

    while not terminated and step_count <= 90000:
        # Choose random action
        action = env.action_space.sample()

        # Skip action if invalid
        masks = env.unwrapped.action_masks()
        if(masks[action]==False):
            continue

        # Perform action
        observation, reward, terminated, _, info = env.step(action)
        total_reward += reward

        step_count+=1

        print(f"Step {step_count} Action: {action}")
        print(f"Mask {masks}")
        #print(f"Observation: {observation}")
        #print(f"Reward: {reward}")
        #print(f"sightlines: {info['sightlines']}")
        #print(f"Current position: {info['current_position']}")
        #print(f"Previous position: {info['previous_position']}\n")

        env.render()
    recorder.stop_rec()  # stop recording

    import matplotlib.pyplot as plt

    distances = env.unwrapped.distances

    plt.hist(distances, bins=30, edgecolor="black")
    plt.xlabel("Distance")
    plt.ylabel("Frequency")
    plt.title("Distribution of Distances")
    plt.show()

    #recorder.save_recording("my_recording.mp4")  # saves the last recording
    env.close()
    print(f"Total Reward: {total_reward}")


