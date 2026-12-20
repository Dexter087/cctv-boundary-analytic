"""Cautiously join short ByteTrack fragments near a virtual boundary.

Only joins a new raw tracker ID to a recently lost ID when motion, scale,
appearance and uniqueness agree. Ground-truth IDs are never used here.
"""

from dataclasses import dataclass
from collections import defaultdict

import cv2
import numpy as np


STITCH_FIELDS = ["frame", "old_raw_id", "new_raw_id", "canonical_id", "cost", "gap",
                 "distance_height", "similarity", "overlap", "height_ratio"]


@dataclass
class TrackState:
    klass: str
    frame: int
    box: np.ndarray
    point: np.ndarray
    velocity: np.ndarray
    appearance: np.ndarray
    observations: int
    raw_id: int


def footpoint(box):
    return np.array([(box[0] + box[2]) / 2, box[3]], dtype=float)


def torso_histogram(image, box):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    left = max(0, min(width, round(x1 + 0.2 * (x2 - x1))))
    right = max(0, min(width, round(x1 + 0.8 * (x2 - x1))))
    top = max(0, min(height, round(y1 + 0.15 * (y2 - y1))))
    bottom = max(0, min(height, round(y1 + 0.65 * (y2 - y1))))
    if right - left < 4 or bottom - top < 4:
        return None
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return hist


def shifted_iou(old_box, new_box, shift):
    box = old_box + np.array([shift[0], shift[1], shift[0], shift[1]])
    left = np.maximum(box[:2], new_box[:2])
    right = np.minimum(box[2:], new_box[2:])
    intersection = max(0, right[0] - left[0]) * max(0, right[1] - left[1])
    area_a = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_b = max(0, new_box[2] - new_box[0]) * max(0, new_box[3] - new_box[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


class IdentityStitcher:
    def __init__(self, line_axis, line_value, max_gap=15, zone=90,
                 min_similarity=0.74, ambiguity_margin=0.12,
                 distance_height=0.40, min_overlap=0.30):
        self.axis = 0 if line_axis == "x" else 1
        self.line_value = float(line_value)
        self.max_gap = max_gap
        self.zone = zone
        self.min_similarity = min_similarity
        self.ambiguity_margin = ambiguity_margin
        self.distance_height = distance_height
        self.min_overlap = min_overlap
        self.raw_to_canonical = {}
        self.states = {}
        self.stitches = []
        self.next_canonical = 1

    def _new_identity(self):
        identity = self.next_canonical
        self.next_canonical += 1
        return identity

    def _candidate_cost(self, state, box, appearance, frame):
        gap = frame - state.frame
        if not 1 <= gap <= self.max_gap or state.observations < 3:
            return None
        point = footpoint(box)
        if min(abs(state.point[self.axis] - self.line_value),
               abs(point[self.axis] - self.line_value)) > self.zone:
            return None
        old_height = state.box[3] - state.box[1]
        new_height = box[3] - box[1]
        if min(old_height, new_height) < 12 or min(old_height, new_height) / max(old_height, new_height) < 0.65:
            return None
        shift = np.clip(state.velocity * gap, -15 * gap, 15 * gap)
        distance = np.linalg.norm(point - (state.point + shift))
        if distance > max(14, self.distance_height * max(old_height, new_height) + 2 * gap):
            return None
        if state.appearance is None or appearance is None:
            return None
        similarity = 1 - cv2.compareHist(state.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA)
        if similarity < self.min_similarity:
            return None
        overlap = shifted_iou(state.box, box, shift)
        if overlap < self.min_overlap:
            return None
        return (distance / max(old_height, new_height) + 0.8 * (1 - similarity) + 0.25 * (1 - overlap),
                {"gap": gap, "distance_height": round(distance / max(old_height, new_height), 4),
                 "similarity": round(similarity, 4), "overlap": round(overlap, 4),
                 "height_ratio": round(min(old_height, new_height) / max(old_height, new_height), 4)})

    def process(self, boxes, image, frame):
        """Return boxes with canonical IDs; retain raw IDs in raw_track_id."""
        result = [dict(box) for box in boxes]
        features = [torso_histogram(image, box["box"]) if box["track_id"] is not None else None
                    for box in boxes]
        aliases = defaultdict(list)
        for i, box in enumerate(boxes):
            if box["track_id"] in self.raw_to_canonical:
                aliases[self.raw_to_canonical[box["track_id"]]].append(i)
        for identity, indices in aliases.items():
            if len(indices) < 2:
                continue
            state = self.states.get(identity)
            keep = (min(indices, key=lambda i: np.linalg.norm(footpoint(boxes[i]["box"]) - state.point))
                    if state is not None else indices[0])
            for i in indices:
                if i != keep:
                    self.raw_to_canonical[boxes[i]["track_id"]] = self._new_identity()
        current_raw = {box["track_id"] for box in boxes if box["track_id"] is not None}
        active_canonical = {self.raw_to_canonical[raw] for raw in current_raw
                            if raw in self.raw_to_canonical}
        new_indices = [i for i, box in enumerate(boxes)
                       if box["track_id"] is not None and box["track_id"] not in self.raw_to_canonical]
        lost = {identity: state for identity, state in self.states.items()
                if identity not in active_canonical and state.raw_id not in current_raw
                and 1 <= frame - state.frame <= self.max_gap}
        costs = {}
        details = {}
        for i in new_indices:
            box = np.asarray(boxes[i]["box"], dtype=float)
            for identity, state in lost.items():
                if state.klass != boxes[i]["class"]:
                    continue
                candidate = self._candidate_cost(state, box, features[i], frame)
                if candidate is not None:
                    cost, metrics = candidate
                    costs[i, identity] = cost
                    details[i, identity] = metrics
        # Require mutual nearest neighbors and an unambiguous margin on both sides.
        accepted = {}
        for i in new_indices:
            ranked = sorted((cost, identity) for (j, identity), cost in costs.items() if j == i)
            if not ranked:
                continue
            best_cost, identity = ranked[0]
            if len(ranked) > 1 and ranked[1][0] - best_cost < self.ambiguity_margin:
                continue
            rival = sorted((cost, j) for (j, k), cost in costs.items() if k == identity)
            if rival[0][1] != i or (len(rival) > 1 and rival[1][0] - best_cost < self.ambiguity_margin):
                continue
            accepted[i] = identity
        for i, box in enumerate(result):
            raw = box["track_id"]
            box["raw_track_id"] = raw
            if raw is None:
                continue
            if raw not in self.raw_to_canonical:
                identity = accepted.get(i)
                if identity is None:
                    identity = self._new_identity()
                else:
                    self.stitches.append({"frame": frame, "old_raw_id": self.states[identity].raw_id,
                                          "new_raw_id": raw, "canonical_id": identity,
                                          "cost": round(costs[i, identity], 4),
                                          **details[i, identity]})
                self.raw_to_canonical[raw] = identity
            identity = self.raw_to_canonical[raw]
            box["track_id"] = identity
            current = np.asarray(box["box"], dtype=float)
            point = footpoint(current)
            old = self.states.get(identity)
            if old is not None and frame > old.frame:
                observed_velocity = (point - old.point) / (frame - old.frame)
                velocity = 0.7 * old.velocity + 0.3 * observed_velocity
            else:
                velocity = np.zeros(2)
            self.states[identity] = TrackState(box["class"], frame, current, point, velocity, features[i],
                                               1 if old is None else old.observations + 1, raw)
        return result
