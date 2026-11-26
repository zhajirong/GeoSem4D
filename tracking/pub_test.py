from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import sys 
import json
import numpy as np
import time
import pickle
import copy
import argparse
import copy
import json
import os
import numpy as np
from pub_tracker import FoundationTracker, PubTracker
from nuscenes import NuScenes
import json 
import time
#from nuscenes.utils import splits
from projects import splits

def parse_args():
    parser = argparse.ArgumentParser(description="Tracking Evaluation")
    parser.add_argument("--work_dir", help="the dir to save logs and tracking results")
    parser.add_argument(
        "--checkpoint", help="the dir to checkpoint which the model read from"
    )
    parser.add_argument("--hungarian", action='store_true')
    #parser.add_argument("--root", type=str, default="/dataset/nuscenes")
    parser.add_argument("--root", type=str, default="__PRIVATE_PATH_011__/")
    parser.add_argument("--version", type=str, default='v1.0-trainval')
    #parser.add_argument("--version", type=str, default='v1.0-test')
    parser.add_argument("--max_age", type=int, default=3)
    parser.add_argument(
        "--tracker-mode", choices=("legacy", "foundation"), default="legacy",
        help="Association implementation. Foundation mode uses score-layered recovery.",
    )
    parser.add_argument(
        "--score-threshold", type=float, default=0.0,
        help="Discard detections below this score before data association.",
    )
    parser.add_argument(
        "--timestamp-unit", choices=("auto", "s", "ms", "us", "ns"),
        default="auto", help="Unit used by sample.timestamp.",
    )
    parser.add_argument(
        "--low-score-threshold", type=float, default=0.01,
        help="Minimum recovery score in foundation mode.",
    )
    parser.add_argument(
        "--high-max-distance", type=float, default=4.0,
        help="Maximum high-confidence association distance in meters.",
    )
    parser.add_argument(
        "--low-max-distance", type=float, default=2.0,
        help="Maximum recovery association distance in meters.",
    )
    parser.add_argument(
        "--motion-momentum", type=float, default=0.7,
        help="EMA momentum for center-displacement motion estimates.",
    )
    parser.add_argument(
        "--min-recovery-hits", type=int, default=1,
        help="Only established tracks with this many observations may use recovery.",
    )
    parser.add_argument(
        "--max-recovery-age", type=int, default=3,
        help="Maximum number of frames since the last observation for recovery.",
    )
    parser.add_argument(
        "--recovery-center-gain", type=float, default=1.0,
        help="Qwen center weight; 0 uses temporal geometry and 1 uses Qwen directly.",
    )
    parser.add_argument(
        "--foundation-feature-cache", default=None,
        help="Optional per-detection Qwen/VGGT tracking descriptor sidecar.",
    )
    parser.add_argument(
        "--appearance-weight", type=float, default=0.0,
        help="Cosine appearance distance weight in the Hungarian cost.",
    )
    parser.add_argument(
        "--appearance-momentum", type=float, default=0.8,
        help="EMA momentum used to update each track descriptor.",
    )
    parser.add_argument(
        "--appearance-min-reliability", type=float, default=0.0,
        help="Minimum Qwen/VGGT reliability for appearance association.",
    )
    parser.add_argument(
        "--appearance-normalization",
        choices=("raw", "center", "remove-top1", "whiten"),
        default="raw",
        help="Calibration for anisotropic frozen Qwen descriptors.",
    )
    parser.add_argument(
        "--appearance-stats-input", default=None,
        help="NPZ statistics fitted on the validation split for test-time use.",
    )
    parser.add_argument(
        "--appearance-stats-output", default=None,
        help="Optionally save descriptor calibration statistics as NPZ.",
    )
    parser.add_argument(
        "--appearance-projection", default=None,
        help="Train-split Qwen metric projection NPZ.",
    )
    parser.add_argument(
        "--reuse-frames", action="store_true",
        help="Reuse work_dir/frames_meta.json instead of loading nuScenes again.",
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Write tracking_result.json without running the slow official evaluator.",
    )

    args = parser.parse_args()

    return args


def timestamp_seconds(timestamp, unit="auto"):
    if unit == "auto":
        magnitude = abs(timestamp)
        if magnitude >= 1e17:
            unit = "ns"
        elif magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        else:
            unit = "s"
    scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
    return timestamp * scales[unit]


def evaluation_split(version):
    if version == "v1.0-trainval":
        return "val"
    if version == "v1.0-test":
        return "test"
    raise ValueError("Unsupported nuScenes version: {}".format(version))


def frame_interval_seconds(frames):
    intervals = [
        frame["timestamp"] - frames[index - 1]["timestamp"]
        for index, frame in enumerate(frames)
        if index and not frame.get("first", False)
    ]
    positive = np.asarray(
        [value for value in intervals if np.isfinite(value) and value > 0.0],
        dtype=np.float64,
    )
    return float(np.median(positive)) if len(positive) else None


def frame_metadata(args, frames):
    return {
        "schema_version": 1,
        "version": args.version,
        "eval_set": evaluation_split(args.version),
        "timestamp_unit": args.timestamp_unit,
        "root": os.path.realpath(args.root),
        "num_frames": len(frames),
        "num_scenes": sum(bool(frame.get("first", False)) for frame in frames),
        "median_frame_interval_s": frame_interval_seconds(frames),
    }


def reusable_frames_are_valid(payload, args):
    frames = payload.get("frames", [])
    metadata = payload.get("metadata")
    if not frames or metadata is None:
        print("Frame metadata is legacy or empty; rebuilding it.")
        return False
    expected = {
        "version": args.version,
        "eval_set": evaluation_split(args.version),
        "timestamp_unit": args.timestamp_unit,
        "root": os.path.realpath(args.root),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        print("Frame metadata protocol mismatch {}; rebuilding it.".format(mismatches))
        return False
    interval = frame_interval_seconds(frames)
    if interval is None or not 1e-3 <= interval <= 60.0:
        print(
            "Implausible frame interval {} seconds; rebuilding metadata.".format(
                interval
            )
        )
        return False
    frame_tokens = [frame.get("token") for frame in frames]
    if None in frame_tokens or len(frame_tokens) != len(set(frame_tokens)):
        print("Frame metadata contains missing or duplicate tokens; rebuilding it.")
        return False
    with open(args.checkpoint) as stream:
        prediction_tokens = set(json.load(stream)["results"])
    if set(frame_tokens) != prediction_tokens:
        print(
            "Frame/prediction token coverage differs; rebuilding frame metadata."
        )
        return False
    return True


def prepare_appearance_transform(features, args):
    if args.appearance_normalization == "raw":
        return None
    if args.version == "v1.0-test" and not args.appearance_stats_input:
        raise ValueError(
            "Refusing to fit appearance normalization statistics on the test split. "
            "Fit them on train/val and pass --appearance-stats-input."
        )
    if args.appearance_stats_input:
        with np.load(args.appearance_stats_input, allow_pickle=False) as cache:
            mean = cache["mean"].astype(np.float32)
            eigenvalues = (
                cache["eigenvalues"].astype(np.float32)
                if "eigenvalues" in cache
                else None
            )
            eigenvectors = (
                cache["eigenvectors"].astype(np.float32)
                if "eigenvectors" in cache
                else None
            )
    else:
        descriptors = np.concatenate(
            [
                np.asarray(entry["descriptors"], dtype=np.float32)
                for entry in features.values()
            ],
            axis=0,
        )
        mean = descriptors.mean(axis=0)
        eigenvalues = eigenvectors = None
        if args.appearance_normalization in ("remove-top1", "whiten"):
            centered = descriptors - mean
            covariance = centered.T @ centered / max(len(centered) - 1, 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[order].astype(np.float32)
            eigenvectors = eigenvectors[:, order].astype(np.float32)
    if args.appearance_stats_output:
        payload = {"mean": mean}
        if eigenvalues is not None:
            payload.update(eigenvalues=eigenvalues, eigenvectors=eigenvectors)
        np.savez(args.appearance_stats_output, **payload)
    return mean, eigenvalues, eigenvectors


def transform_appearance(
    descriptor, normalization, statistics, learned_projection=None
):
    descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
    if learned_projection is not None:
        projection_mean, projection = learned_projection
        descriptor = descriptor - projection_mean
        norm = np.linalg.norm(descriptor)
        if norm > 1e-6:
            descriptor = descriptor / norm
        descriptor = descriptor @ projection
        norm = np.linalg.norm(descriptor)
        return descriptor / norm if norm > 1e-6 else descriptor
    if normalization != "raw":
        mean, eigenvalues, eigenvectors = statistics
        descriptor = descriptor - mean
        if normalization == "remove-top1":
            direction = eigenvectors[:, 0]
            descriptor = descriptor - np.dot(descriptor, direction) * direction
        elif normalization == "whiten":
            descriptor = (descriptor @ eigenvectors) / np.sqrt(
                np.maximum(eigenvalues, 1e-4)
            )
    norm = np.linalg.norm(descriptor)
    return descriptor / norm if norm > 1e-6 else descriptor


def transform_agent_appearance(
    descriptors, normalization, statistics, learned_projection=None
):
    descriptors = np.asarray(descriptors, dtype=np.float32)
    transformed = np.zeros(
        (
            descriptors.shape[0],
            (
                learned_projection[1].shape[1]
                if learned_projection is not None
                else descriptors.shape[1]
            ),
        ),
        dtype=np.float32,
    )
    for index, descriptor in enumerate(descriptors):
        if np.linalg.norm(descriptor) <= 1e-6:
            continue
        transformed[index] = transform_appearance(
            descriptor, normalization, statistics, learned_projection
        )
    return transformed


def save_first_frame():
    args = parse_args()
    frame_path = os.path.join(args.work_dir, 'frames_meta.json')
    if args.reuse_frames and os.path.isfile(frame_path):
        with open(frame_path) as stream:
            payload = json.load(stream)
        if reusable_frames_are_valid(payload, args):
            print("Reuse validated frame metadata: {}".format(frame_path))
            return
    with open(args.checkpoint) as stream:
        prediction_tokens = set(json.load(stream)['results'])
    nusc = NuScenes(version=args.version, dataroot=args.root, verbose=True)

    frames = []
    for sample in nusc.sample:
        token = sample["token"]
        if token not in prediction_tokens:
            continue 

        timestamp = timestamp_seconds(sample["timestamp"], args.timestamp_unit)
        frame = {}
        frame['token'] = token
        frame['timestamp'] = timestamp 

        # start of a sequence
        if sample['prev'] == '' or sample['prev'] not in prediction_tokens:
            frame['first'] = True 
        else:
            frame['first'] = False 
        frames.append(frame)

    frame_tokens = {frame['token'] for frame in frames}
    if frame_tokens != prediction_tokens:
        raise RuntimeError(
            "Checkpoint tokens are not an exact subset of the selected NuScenes "
            "database: missing={} extra={}".format(
                len(prediction_tokens - frame_tokens),
                len(frame_tokens - prediction_tokens),
            )
        )

    del nusc

    res_dir = os.path.join(args.work_dir)
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    
    payload = {
        'frames': frames,
        'metadata': frame_metadata(args, frames),
    }
    with open(os.path.join(args.work_dir, 'frames_meta.json'), "w") as f:
        json.dump(payload, f, indent=2)


def main():
    args = parse_args()
    print('Deploy OK')

    if args.tracker_mode == "foundation":
        tracker = FoundationTracker(
            max_age=args.max_age,
            high_score=args.score_threshold,
            low_score=args.low_score_threshold,
            high_max_distance=args.high_max_distance,
            low_max_distance=args.low_max_distance,
            motion_momentum=args.motion_momentum,
            min_recovery_hits=args.min_recovery_hits,
            max_recovery_age=args.max_recovery_age,
            recovery_center_gain=args.recovery_center_gain,
            appearance_weight=args.appearance_weight,
            appearance_momentum=args.appearance_momentum,
            appearance_min_reliability=args.appearance_min_reliability,
        )
    else:
        tracker = PubTracker(max_age=args.max_age, hungarian=args.hungarian)

    with open(args.checkpoint, 'rb') as f:
        predictions=json.load(f)['results']
    foundation_features = None
    appearance_statistics = None
    learned_appearance_projection = None
    if args.foundation_feature_cache:
        with open(args.foundation_feature_cache, "rb") as f:
            foundation_features = pickle.load(f)["results"]
        print(
            "Loaded foundation tracking descriptors for {} samples".format(
                len(foundation_features)
            )
        )
        appearance_statistics = prepare_appearance_transform(
            foundation_features, args
        )
        if args.appearance_projection:
            with np.load(args.appearance_projection, allow_pickle=False) as cache:
                learned_appearance_projection = (
                    cache["mean"].astype(np.float32),
                    cache["projection"].astype(np.float32),
                )
            print("Loaded learned Qwen tracking projection: {}".format(
                args.appearance_projection
            ))

    with open(os.path.join(args.work_dir, 'frames_meta.json'), 'rb') as f:
        frame_payload = json.load(f)
    frames = frame_payload['frames']
    frame_tokens = [frame['token'] for frame in frames]
    if len(frame_tokens) != len(set(frame_tokens)):
        raise RuntimeError("frames_meta.json contains duplicate sample tokens")
    frame_token_set = set(frame_tokens)
    prediction_token_set = set(predictions)
    missing_predictions = sorted(frame_token_set - prediction_token_set)
    extra_predictions = sorted(prediction_token_set - frame_token_set)
    if missing_predictions or extra_predictions:
        raise RuntimeError(
            "Prediction/split token mismatch: missing={} extra={} examples_missing={} "
            "examples_extra={}".format(
                len(missing_predictions),
                len(extra_predictions),
                missing_predictions[:3],
                extra_predictions[:3],
            )
        )
    if foundation_features is not None and args.appearance_weight > 0.0:
        missing_features = sorted(frame_token_set - set(foundation_features))
        if missing_features:
            raise RuntimeError(
                "Foundation feature cache misses {} split samples, e.g. {}".format(
                    len(missing_features), missing_features[:3]
                )
            )

    nusc_annos = {
        "results": {},
        "meta": None,
    }
    size = len(frames)

    print("Begin Tracking\n")
    start = time.time()
    for i in range(size):
        token = frames[i]['token']

        # reset tracking after one video sequence
        if frames[i]['first']:
            # use this for sanity check to ensure your token order is correct
            # print("reset ", i)
            tracker.reset()
            last_time_stamp = frames[i]['timestamp']

        time_lag = (frames[i]['timestamp'] - last_time_stamp) 
        last_time_stamp = frames[i]['timestamp']

        minimum_score = (
            args.low_score_threshold
            if args.tracker_mode == "foundation"
            else args.score_threshold
        )
        feature_lookup = {}
        if foundation_features is not None and token in foundation_features:
            feature_entry = foundation_features[token]
            feature_lookup = {
                int(source_index): feature_index
                for feature_index, source_index in enumerate(feature_entry["indices"])
            }
        preds = []
        for source_index, prediction in enumerate(predictions[token]):
            if prediction["detection_score"] < minimum_score:
                continue
            prediction = copy.deepcopy(prediction)
            if source_index in feature_lookup:
                feature_index = feature_lookup[source_index]
                prediction["foundation_descriptor"] = transform_appearance(
                    feature_entry["descriptors"][feature_index],
                    args.appearance_normalization,
                    appearance_statistics,
                    learned_appearance_projection,
                )
                prediction["foundation_reliability"] = float(
                    feature_entry["reliability"][feature_index]
                )
                if "agent_descriptors" in feature_entry:
                    prediction["foundation_agent_descriptors"] = (
                        transform_agent_appearance(
                            feature_entry["agent_descriptors"][feature_index],
                            args.appearance_normalization,
                            appearance_statistics,
                            learned_appearance_projection,
                        )
                    )
                    prediction["foundation_agent_reliability"] = np.asarray(
                        feature_entry["agent_reliability"][feature_index],
                        dtype=np.float32,
                    )
            preds.append(prediction)

        outputs = tracker.step_centertrack(preds, time_lag)
        annos = []

        for item in outputs:
            if item['active'] == 0:
                continue 
            nusc_anno = {
                "sample_token": token,
                "translation": item['translation'],
                "size": item['size'],
                "rotation": item['rotation'],
                "velocity": item['velocity'],
                "tracking_id": str(item['tracking_id']),
                "tracking_name": item['detection_name'],
                "tracking_score": item.get('tracking_score', item['detection_score']),
            }
            annos.append(nusc_anno)
        nusc_annos["results"].update({token: annos})

    
    end = time.time()

    second = (end-start) 

    speed=size / second
    print("The speed is {} FPS".format(speed))
    if args.tracker_mode == "foundation":
        print("Foundation association stats: {}".format(tracker.stats))

    nusc_annos["meta"] = {
        "use_camera": True,
        "use_lidar": False,
        "use_radar": False,
        "use_map": False,
        "use_external": False,
    }

    res_dir = os.path.join(args.work_dir)
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    with open(os.path.join(args.work_dir, 'tracking_result.json'), "w") as f:
        json.dump(nusc_annos, f)
    protocol = {
        "schema_version": 1,
        "version": args.version,
        "eval_set": evaluation_split(args.version),
        "checkpoint": os.path.realpath(args.checkpoint),
        "work_dir": os.path.realpath(args.work_dir),
        "num_frames": len(frames),
        "num_scenes": sum(bool(frame.get("first", False)) for frame in frames),
        "num_detection_boxes": sum(len(predictions[token]) for token in frame_tokens),
        "num_tracking_boxes": sum(len(items) for items in nusc_annos["results"].values()),
        "median_frame_interval_s": frame_interval_seconds(frames),
        "tracker": {
            "mode": args.tracker_mode,
            "score_threshold": args.score_threshold,
            "low_score_threshold": args.low_score_threshold,
            "max_age": args.max_age,
            "high_max_distance": args.high_max_distance,
            "low_max_distance": args.low_max_distance,
            "motion_momentum": args.motion_momentum,
            "min_recovery_hits": args.min_recovery_hits,
            "max_recovery_age": args.max_recovery_age,
            "recovery_center_gain": args.recovery_center_gain,
            "appearance_weight": args.appearance_weight,
            "appearance_momentum": args.appearance_momentum,
            "appearance_min_reliability": args.appearance_min_reliability,
            "appearance_normalization": args.appearance_normalization,
            "appearance_projection": (
                os.path.realpath(args.appearance_projection)
                if args.appearance_projection
                else None
            ),
        },
    }
    with open(os.path.join(args.work_dir, "tracking_protocol.json"), "w") as f:
        json.dump(protocol, f, indent=2, sort_keys=True)
    return speed

def eval_tracking():
    args = parse_args()
    eval_set = evaluation_split(args.version)
    eval(os.path.join(args.work_dir, 'tracking_result.json'),
        eval_set,
        args.work_dir,
        args.root,
        args.version,
    )

def eval(res_path, eval_set="val", output_dir=None, root_path=None,
         nusc_version="v1.0-trainval"):
    #from nuscenes.eval.tracking.evaluate import TrackingEval 
    from nuscenes.eval.common.config import config_factory as track_configs
    from projects.evaluate import TrackingEval
    
    cfg = track_configs("tracking_nips_2019")
    nusc_eval = TrackingEval(
        config=cfg,
        result_path=res_path,
        eval_set=eval_set,
        output_dir=output_dir,
        verbose=True,
        nusc_version=nusc_version,
        nusc_dataroot=root_path,
    )
    metrics_summary = nusc_eval.main()


def test_time():
    speeds = []
    for i in range(3):
        speeds.append(main())

    print("Speed is {} FPS".format( max(speeds)  ))

if __name__ == '__main__':
    save_first_frame()
    main()
    # test_time()
    if not parse_args().skip_eval:
        eval_tracking()
