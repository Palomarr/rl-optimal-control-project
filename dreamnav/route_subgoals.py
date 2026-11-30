"""Arm B (mpc+subgoal): privileged route subgoals. Reads the map A* path (env.paths) and the true position."""

import numpy as np

from .evaluate import Controller

PRIVILEGED = ("map A* path", "true position")
LOOKAHEAD = 0.8


def arc_lengths(path):
    path = np.asarray(path, dtype=np.float64)[:, :2]
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def point_at(path, arc):
    path = np.asarray(path, dtype=np.float64)[:, :2]
    arcs = arc_lengths(path)
    arc = min(max(float(arc), 0.0), float(arcs[-1]))
    for index in range(len(path) - 1):
        length = arcs[index + 1] - arcs[index]
        if length <= 0.0:
            continue
        if arc <= arcs[index + 1]:
            return path[index] + (arc - arcs[index]) / length * (path[index + 1] - path[index])
    return path[-1].copy()


def project_forward(path, point, start_arc):
    path = np.asarray(path, dtype=np.float64)[:, :2]
    point = np.asarray(point, dtype=np.float64)[:2]
    arcs = arc_lengths(path)
    start_arc = min(max(float(start_arc), 0.0), float(arcs[-1]))
    best_arc, best_distance = start_arc, np.inf
    for index in range(len(path) - 1):
        length = arcs[index + 1] - arcs[index]
        if length <= 0.0 or arcs[index + 1] < start_arc:
            continue
        direction = path[index + 1] - path[index]
        fraction = float(np.dot(point - path[index], direction)) / length ** 2
        fraction = min(1.0, max(fraction, (start_arc - arcs[index]) / length, 0.0))
        distance = float(np.linalg.norm(path[index] + fraction * direction - point))
        if distance < best_distance:
            best_arc, best_distance = arcs[index] + fraction * length, distance
    return float(best_arc)


def subgoal(path, waypoint, position, start_arc, lookahead=LOOKAHEAD):
    waypoint = np.asarray(waypoint, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    arc = project_forward(path, position[:2], start_arc)
    if arc + lookahead >= arc_lengths(path)[-1]:
        return waypoint.copy(), arc
    return np.array([*point_at(path, arc + lookahead), waypoint[2]]), arc


class RouteSubgoalController(Controller):
    uses_route = True
    privileged = PRIVILEGED

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.name != "mpc+subgoal":
            raise ValueError("RouteSubgoalController is the mpc+subgoal arm")
        self.leg = None
        self.arc = 0.0
        self.current_subgoal = self.substituted = None
        self.path = self.waypoint = self.position = None

    def reset(self):
        super().reset()
        self.leg = None
        self.arc = 0.0
        self.current_subgoal = None

    def set_context(self, env, info):
        leg = int(info["waypoints_reached"])
        if leg != self.leg:
            self.leg, self.arc = leg, 0.0
        self.path = env.paths[leg]
        self.waypoint = np.asarray(env.goals[leg], dtype=np.float64)
        self.position = np.array(info["position"], dtype=np.float64, copy=True)

    def act(self, obs):
        self.current_subgoal, self.arc = subgoal(self.path, self.waypoint, self.position, self.arc)
        self.substituted = np.array(obs, copy=True)
        self.substituted[41:44] = self.current_subgoal - self.position
        return super().act(self.substituted)

    def update(self, obs, action, info):
        super().update(self.substituted, action, info)
