import copy

import numpy as np
from scipy.optimize import linear_sum_assignment as linear_assignment

from track_utils import greedy_assignment


NUSCENES_TRACKING_NAMES = [
    "bicycle",
    "bus",
    "car",
    "motorcycle",
    "pedestrian",
    "trailer",
    "truck",
]


# 99.9 percentile of the l2 velocity error distribution per class.
NUSCENE_CLS_VELOCITY_ERROR = {
    "car": 4,
    "truck": 4,
    "bus": 5.5,
    "trailer": 3,
    "pedestrian": 1,
    "motorcycle": 13,
    "bicycle": 3,
}


class PubTracker(object):
    """Original CenterPoint public tracker, retained for reproducibility."""

    def __init__(self, hungarian=False, max_age=0):
        self.hungarian = hungarian
        self.max_age = max_age
        print("Use hungarian: {}".format(hungarian))
        self.NUSCENE_CLS_VELOCITY_ERROR = NUSCENE_CLS_VELOCITY_ERROR
        self.reset()

    def reset(self):
        self.id_count = 0
        self.tracks = []

    def step_centertrack(self, results, time_lag):
        if len(results) == 0:
            self.tracks = []
            return []

        temp = []
        for det in results:
            if det["detection_name"] not in NUSCENES_TRACKING_NAMES:
                continue
            det["ct"] = np.array(det["translation"][:2])
            det["tracking"] = np.array(det["velocity"][:2]) * -time_lag
            det["label_preds"] = NUSCENES_TRACKING_NAMES.index(
                det["detection_name"]
            )
            temp.append(det)
        results = temp

        if len(results) == 0:
            self.tracks = []
            return []

        num_detections = len(results)
        num_tracks = len(self.tracks)
        dets = np.array(
            [det["ct"] + det["tracking"].astype(np.float32) for det in results],
            np.float32,
        )
        item_cat = np.array(
            [item["label_preds"] for item in results], dtype=np.int32
        )
        track_cat = np.array(
            [track["label_preds"] for track in self.tracks], dtype=np.int32
        )
        max_diff = np.array(
            [
                self.NUSCENE_CLS_VELOCITY_ERROR[box["detection_name"]]
                for box in results
            ],
            np.float32,
        )
        tracks = np.array(
            [pre_det["ct"] for pre_det in self.tracks], np.float32
        )

        if len(tracks) > 0:
            dist = np.linalg.norm(
                tracks.reshape(1, -1, 2) - dets.reshape(-1, 1, 2), axis=2
            )
            invalid = (
                (dist > max_diff.reshape(num_detections, 1))
                | (item_cat.reshape(num_detections, 1) != track_cat.reshape(1, num_tracks))
            )
            dist = dist + invalid * 1e18
            if self.hungarian:
                hungarian_dist = copy.deepcopy(dist)
                hungarian_dist[hungarian_dist > 1e18] = 1e18
                matched_indices = np.array(linear_assignment(hungarian_dist)).T
            else:
                matched_indices = greedy_assignment(copy.deepcopy(dist))
        else:
            matched_indices = np.empty((0, 2), dtype=np.int32)
            dist = np.empty((num_detections, 0), dtype=np.float32)

        unmatched_dets = [
            index
            for index in range(num_detections)
            if index not in matched_indices[:, 0]
        ]
        unmatched_tracks = [
            index
            for index in range(num_tracks)
            if index not in matched_indices[:, 1]
        ]

        if self.hungarian:
            matches = []
            for match in matched_indices:
                if dist[match[0], match[1]] > 1e16:
                    unmatched_dets.append(match[0])
                else:
                    matches.append(match)
            matches = np.asarray(matches, dtype=np.int32).reshape(-1, 2)
        else:
            matches = matched_indices

        ret = []
        for match in matches:
            track = results[match[0]]
            track["tracking_id"] = self.tracks[match[1]]["tracking_id"]
            track["age"] = 1
            track["active"] = self.tracks[match[1]]["active"] + 1
            ret.append(track)

        for index in unmatched_dets:
            track = results[index]
            self.id_count += 1
            track["tracking_id"] = self.id_count
            track["age"] = 1
            track["active"] = 1
            ret.append(track)

        for index in unmatched_tracks:
            track = self.tracks[index]
            if track["age"] < self.max_age:
                track["age"] += 1
                track["active"] = 0
                if "tracking" in track:
                    track["ct"] = track["ct"] - track["tracking"]
                ret.append(track)

        self.tracks = ret
        return ret


class FoundationTracker(object):
    """Score-layered tracker for detector and foundation recovery outputs.

    High-confidence detector boxes drive normal association and are the only
    observations allowed to initialize tracks. Low-confidence Qwen recovery
    boxes may only update an unmatched existing track. Motion is estimated from
    observed global centers, avoiding dependence on a poorly trained velocity
    head or non-physical simulator timestamps.
    """

    def __init__(
        self,
        max_age=3,
        high_score=0.1,
        low_score=0.01,
        high_max_distance=4.0,
        low_max_distance=2.0,
        motion_momentum=0.7,
        min_recovery_hits=1,
        max_recovery_age=3,
        recovery_center_gain=1.0,
        appearance_weight=0.0,
        appearance_momentum=0.8,
        appearance_min_reliability=0.0,
    ):
        if not 0.0 <= motion_momentum < 1.0:
            raise ValueError("motion_momentum must be in [0, 1)")
        if low_score > high_score:
            raise ValueError("low_score must not exceed high_score")
        self.max_age = max_age
        self.high_score = high_score
        self.low_score = low_score
        self.high_max_distance = high_max_distance
        self.low_max_distance = low_max_distance
        self.motion_momentum = motion_momentum
        self.min_recovery_hits = min_recovery_hits
        self.max_recovery_age = max_recovery_age
        self.recovery_center_gain = recovery_center_gain
        self.appearance_weight = float(appearance_weight)
        self.appearance_momentum = float(appearance_momentum)
        self.appearance_min_reliability = float(appearance_min_reliability)
        if not 0.0 <= recovery_center_gain <= 1.0:
            raise ValueError("recovery_center_gain must be in [0, 1]")
        if self.appearance_weight < 0.0:
            raise ValueError("appearance_weight must be non-negative")
        if not 0.0 <= self.appearance_momentum < 1.0:
            raise ValueError("appearance_momentum must be in [0, 1)")
        print(
            "Use foundation tracker: high_score={:.3f}, low_score={:.3f}, "
            "high_dist={:.2f}, low_dist={:.2f}, max_age={}, momentum={:.2f}, "
            "recovery_hits>={}, recovery_age<={}, recovery_gain={:.2f}, "
            "appearance_weight={:.2f}".format(
                high_score,
                low_score,
                high_max_distance,
                low_max_distance,
                max_age,
                motion_momentum,
                min_recovery_hits,
                max_recovery_age,
                recovery_center_gain,
                appearance_weight,
            )
        )
        self.reset()

    def reset(self):
        self.id_count = 0
        self.tracks = []
        if not hasattr(self, "stats"):
            self.stats = {
                "high_matches": 0,
                "recovery_matches": 0,
                "new_tracks": 0,
                "discarded_recovery": 0,
                "aged_tracks": 0,
            }

    @staticmethod
    def _prepare_detection(detection):
        detection = copy.deepcopy(detection)
        detection["ct"] = np.asarray(detection["translation"][:2], dtype=np.float32)
        detection["label_preds"] = NUSCENES_TRACKING_NAMES.index(
            detection["detection_name"]
        )
        return detection

    def _match(self, detections, tracks, track_indices, max_distance):
        if not detections or not track_indices:
            return [], list(range(len(detections))), list(track_indices)

        detection_centers = np.stack([item["ct"] for item in detections])
        detection_classes = np.asarray(
            [item["label_preds"] for item in detections], dtype=np.int32
        )
        predicted_centers = np.stack(
            [tracks[index]["ct"] + tracks[index]["motion"] for index in track_indices]
        )
        track_classes = np.asarray(
            [tracks[index]["label_preds"] for index in track_indices], dtype=np.int32
        )
        distances = np.linalg.norm(
            detection_centers[:, None, :] - predicted_centers[None, :, :], axis=2
        )
        valid = (
            (distances <= max_distance)
            & (detection_classes[:, None] == track_classes[None, :])
        )
        costs = distances.copy()
        if self.appearance_weight > 0.0:
            appearance_distance, appearance_valid = self._appearance_distance(
                detections, tracks, track_indices
            )
            costs += (
                self.appearance_weight
                * appearance_distance
                * appearance_valid.astype(np.float32)
            )
        costs[~valid] = 1e6
        rows, columns = linear_assignment(costs)

        matches = []
        matched_detections = set()
        matched_tracks = set()
        for row, column in zip(rows, columns):
            if not valid[row, column]:
                continue
            track_index = track_indices[column]
            matches.append((row, track_index))
            matched_detections.add(row)
            matched_tracks.add(track_index)
        unmatched_detections = [
            index for index in range(len(detections)) if index not in matched_detections
        ]
        unmatched_tracks = [
            index for index in track_indices if index not in matched_tracks
        ]
        return matches, unmatched_detections, unmatched_tracks

    def _appearance_distance(self, detections, tracks, track_indices):
        """Return Qwen distance using common UAV observations when available."""
        agent_shape = next(
            (
                np.asarray(item).shape
                for item in [
                    detection.get("foundation_agent_descriptors")
                    for detection in detections
                ]
                + [
                    tracks[index].get("foundation_agent_descriptors")
                    for index in track_indices
                ]
                if item is not None and np.asarray(item).ndim == 2
            ),
            None,
        )
        if agent_shape is not None:
            agent_count, descriptor_size = agent_shape
            detection_matrix = np.stack(
                [
                    np.asarray(
                        item.get(
                            "foundation_agent_descriptors",
                            np.zeros(agent_shape, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    ).reshape(agent_count, descriptor_size)
                    for item in detections
                ]
            )
            track_matrix = np.stack(
                [
                    np.asarray(
                        tracks[index].get(
                            "foundation_agent_descriptors",
                            np.zeros(agent_shape, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    ).reshape(agent_count, descriptor_size)
                    for index in track_indices
                ]
            )
            detection_reliability = np.stack(
                [
                    np.asarray(
                        item.get(
                            "foundation_agent_reliability",
                            np.zeros(agent_count, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    ).reshape(agent_count)
                    for item in detections
                ]
            )
            track_reliability = np.stack(
                [
                    np.asarray(
                        tracks[index].get(
                            "foundation_agent_reliability",
                            np.zeros(agent_count, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    ).reshape(agent_count)
                    for index in track_indices
                ]
            )
            detection_norm = np.linalg.norm(detection_matrix, axis=2)
            track_norm = np.linalg.norm(track_matrix, axis=2)
            common_reliability = np.minimum(
                detection_reliability[:, None, :],
                track_reliability[None, :, :],
            )
            common = (
                (detection_norm[:, None, :] > 1e-6)
                & (track_norm[None, :, :] > 1e-6)
                & (common_reliability >= self.appearance_min_reliability)
                & (common_reliability > 0.0)
            )
            cosine = np.einsum(
                "dac,tac->dta", detection_matrix, track_matrix, optimize=True
            )
            cosine /= np.maximum(
                detection_norm[:, None, :] * track_norm[None, :, :], 1e-6
            )
            cosine = np.clip(cosine, -1.0, 1.0)
            weights = common_reliability * common.astype(np.float32)
            total_weight = weights.sum(axis=2)
            distance = (
                ((1.0 - cosine) * weights).sum(axis=2)
                / np.maximum(total_weight, 1e-6)
            )
            pair_valid = total_weight > 1e-6
            global_distance, global_valid = self._global_appearance_distance(
                detections, tracks, track_indices
            )
            fallback = ~pair_valid & global_valid
            distance[fallback] = global_distance[fallback]
            return distance, pair_valid | global_valid

        return self._global_appearance_distance(detections, tracks, track_indices)

    def _global_appearance_distance(self, detections, tracks, track_indices):
        """Fallback appearance metric when no UAV is visible in both frames."""

        detection_descriptors = [
            item.get("foundation_descriptor") for item in detections
        ]
        track_descriptors = [
            tracks[index].get("foundation_descriptor") for index in track_indices
        ]
        descriptor_size = next(
            (
                np.asarray(item).size
                for item in detection_descriptors + track_descriptors
                if item is not None
            ),
            0,
        )
        if descriptor_size:
            detection_matrix = np.stack(
                [
                    np.asarray(item, dtype=np.float32).reshape(-1)
                    if item is not None
                    else np.zeros(descriptor_size, dtype=np.float32)
                    for item in detection_descriptors
                ]
            )
            track_matrix = np.stack(
                [
                    np.asarray(item, dtype=np.float32).reshape(-1)
                    if item is not None
                    else np.zeros(descriptor_size, dtype=np.float32)
                    for item in track_descriptors
                ]
            )
            detection_norm = np.linalg.norm(detection_matrix, axis=1)
            track_norm = np.linalg.norm(track_matrix, axis=1)
            detection_reliability = np.asarray(
                [item.get("foundation_reliability", 0.0) for item in detections],
                dtype=np.float32,
            )
            track_reliability = np.asarray(
                [
                    tracks[index].get("foundation_reliability", 0.0)
                    for index in track_indices
                ],
                dtype=np.float32,
            )
            appearance_valid = (
                (detection_norm[:, None] > 1e-6)
                & (track_norm[None, :] > 1e-6)
                & (
                    np.minimum(
                        detection_reliability[:, None],
                        track_reliability[None, :],
                    )
                    >= self.appearance_min_reliability
                )
            )
            cosine = detection_matrix @ track_matrix.T
            cosine /= np.maximum(
                detection_norm[:, None] * track_norm[None, :], 1e-6
            )
            cosine = np.clip(cosine, -1.0, 1.0)
            appearance_distance = 1.0 - cosine
            return appearance_distance, appearance_valid
        return (
            np.zeros((len(detections), len(track_indices)), dtype=np.float32),
            np.zeros((len(detections), len(track_indices)), dtype=bool),
        )

    def _update_track(self, detection, previous_track, recovered=False):
        predicted_center = previous_track["ct"] + previous_track["motion"]
        raw_center = detection["ct"].copy()
        if recovered:
            detection["ct"] = (
                predicted_center
                + self.recovery_center_gain * (raw_center - predicted_center)
            ).astype(np.float32)
            detection["translation"][0] = float(detection["ct"][0])
            detection["translation"][1] = float(detection["ct"][1])
        gap = max(1, int(previous_track.get("age", 1)))
        last_observed = previous_track.get("last_observed_ct", previous_track["ct"])
        measured_motion = (detection["ct"] - last_observed) / float(gap)
        previous_motion = previous_track.get(
            "motion", np.zeros(2, dtype=np.float32)
        )
        detection["motion"] = (
            self.motion_momentum * previous_motion
            + (1.0 - self.motion_momentum) * measured_motion
        ).astype(np.float32)
        detection["association_distance"] = float(
            np.linalg.norm(raw_center - predicted_center)
        )
        detection["previous_age"] = int(previous_track.get("age", 1))
        detection["previous_hits"] = int(previous_track.get("hits", 1))
        detection["hits"] = detection["previous_hits"] + 1
        detection["last_observed_ct"] = detection["ct"].copy()
        detection["tracking_id"] = previous_track["tracking_id"]
        detection["age"] = 1
        detection["active"] = previous_track.get("active", 0) + 1
        detection["foundation_recovered"] = bool(recovered)
        descriptor = detection.get("foundation_descriptor")
        previous_descriptor = previous_track.get("foundation_descriptor")
        if descriptor is not None:
            descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
            if previous_descriptor is not None:
                previous_descriptor = np.asarray(
                    previous_descriptor, dtype=np.float32
                ).reshape(-1)
                descriptor = (
                    self.appearance_momentum * previous_descriptor
                    + (1.0 - self.appearance_momentum) * descriptor
                )
            norm = np.linalg.norm(descriptor)
            detection["foundation_descriptor"] = (
                descriptor / norm if norm > 1e-6 else descriptor
            ).astype(np.float32)
            detection["foundation_reliability"] = max(
                float(detection.get("foundation_reliability", 0.0)),
                float(previous_track.get("foundation_reliability", 0.0)),
            )
        self._update_agent_descriptors(detection, previous_track)
        return detection

    def _update_agent_descriptors(self, detection, previous_track=None):
        current = detection.get("foundation_agent_descriptors")
        previous = (
            None
            if previous_track is None
            else previous_track.get("foundation_agent_descriptors")
        )
        if current is None and previous is None:
            return
        template = np.asarray(
            current if current is not None else previous, dtype=np.float32
        )
        current = np.asarray(
            current if current is not None else np.zeros_like(template),
            dtype=np.float32,
        )
        previous = np.asarray(
            previous if previous is not None else np.zeros_like(template),
            dtype=np.float32,
        )
        current_reliability = np.asarray(
            detection.get(
                "foundation_agent_reliability",
                np.zeros(current.shape[0], dtype=np.float32),
            ),
            dtype=np.float32,
        )
        previous_reliability = np.asarray(
            (
                np.zeros(current.shape[0], dtype=np.float32)
                if previous_track is None
                else previous_track.get(
                    "foundation_agent_reliability",
                    np.zeros(current.shape[0], dtype=np.float32),
                )
            ),
            dtype=np.float32,
        )
        current_valid = (current_reliability > 0.0) & (
            np.linalg.norm(current, axis=1) > 1e-6
        )
        previous_valid = (previous_reliability > 0.0) & (
            np.linalg.norm(previous, axis=1) > 1e-6
        )
        fused = current.copy()
        both = current_valid & previous_valid
        fused[both] = (
            self.appearance_momentum * previous[both]
            + (1.0 - self.appearance_momentum) * current[both]
        )
        only_previous = previous_valid & ~current_valid
        fused[only_previous] = previous[only_previous]
        norms = np.linalg.norm(fused, axis=1, keepdims=True)
        fused = fused / np.maximum(norms, 1e-6)
        reliability = current_reliability.copy()
        reliability[both] = np.maximum(
            current_reliability[both], previous_reliability[both]
        )
        reliability[only_previous] = 0.95 * previous_reliability[only_previous]
        detection["foundation_agent_descriptors"] = fused.astype(np.float32)
        detection["foundation_agent_reliability"] = reliability.astype(np.float32)

    def _new_track(self, detection):
        self.id_count += 1
        detection["motion"] = np.zeros(2, dtype=np.float32)
        detection["last_observed_ct"] = detection["ct"].copy()
        detection["tracking_id"] = self.id_count
        detection["age"] = 1
        detection["active"] = 1
        detection["hits"] = 1
        detection["association_distance"] = 0.0
        detection["previous_age"] = 0
        detection["previous_hits"] = 0
        detection["foundation_recovered"] = False
        descriptor = detection.get("foundation_descriptor")
        if descriptor is not None:
            descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(descriptor)
            detection["foundation_descriptor"] = (
                descriptor / norm if norm > 1e-6 else descriptor
            ).astype(np.float32)
        self._update_agent_descriptors(detection)
        return detection

    def _age_track(self, track):
        track = copy.deepcopy(track)
        track["ct"] = track["ct"] + track.get(
            "motion", np.zeros(2, dtype=np.float32)
        )
        track["age"] = track.get("age", 1) + 1
        track["active"] = 0
        if "foundation_agent_reliability" in track:
            track["foundation_agent_reliability"] = (
                0.95
                * np.asarray(
                    track["foundation_agent_reliability"], dtype=np.float32
                )
            )
        return track

    def step_centertrack(self, results, time_lag=None):
        del time_lag
        detections = [
            self._prepare_detection(item)
            for item in results
            if item["detection_name"] in NUSCENES_TRACKING_NAMES
            and item["detection_score"] >= self.low_score
        ]
        high_detections = [
            item for item in detections if item["detection_score"] >= self.high_score
        ]
        recovery_detections = [
            item for item in detections if item["detection_score"] < self.high_score
        ]

        all_track_indices = list(range(len(self.tracks)))
        high_matches, unmatched_high, unmatched_tracks = self._match(
            high_detections,
            self.tracks,
            all_track_indices,
            self.high_max_distance,
        )
        recovery_track_indices = [
            index
            for index in unmatched_tracks
            if self.tracks[index].get("hits", 1) >= self.min_recovery_hits
            and self.tracks[index].get("age", 1) <= self.max_recovery_age
        ]
        ineligible_tracks = [
            index for index in unmatched_tracks if index not in recovery_track_indices
        ]
        recovery_matches, unmatched_recovery, unmatched_recovery_tracks = self._match(
            recovery_detections,
            self.tracks,
            recovery_track_indices,
            self.low_max_distance,
        )
        unmatched_tracks = ineligible_tracks + unmatched_recovery_tracks

        next_tracks = []
        for detection_index, track_index in high_matches:
            next_tracks.append(
                self._update_track(
                    high_detections[detection_index], self.tracks[track_index]
                )
            )
        for detection_index, track_index in recovery_matches:
            next_tracks.append(
                self._update_track(
                    recovery_detections[detection_index],
                    self.tracks[track_index],
                    recovered=True,
                )
            )
        for detection_index in unmatched_high:
            next_tracks.append(self._new_track(high_detections[detection_index]))
        for track_index in unmatched_tracks:
            track = self.tracks[track_index]
            if track.get("age", 1) < self.max_age:
                next_tracks.append(self._age_track(track))

        self.stats["high_matches"] += len(high_matches)
        self.stats["recovery_matches"] += len(recovery_matches)
        self.stats["new_tracks"] += len(unmatched_high)
        self.stats["discarded_recovery"] += len(unmatched_recovery)
        self.stats["aged_tracks"] += sum(
            track.get("active", 0) == 0 for track in next_tracks
        )
        self.tracks = next_tracks
        return next_tracks
