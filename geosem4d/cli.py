"""GeoSem4D training and evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def absolute(value):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return str(path if path.is_absolute() else ROOT / path)


def load_experiment(settings, name):
    with open(settings) as stream:
        document = yaml.safe_load(stream)
    if name not in document["experiments"]:
        raise ValueError("Unknown experiment: " + name)
    experiment = document["experiments"][name]
    result = dict(experiment)
    for key in ("runtime", "paths", "training"):
        result[key] = dict(document.get(key, {}), **experiment.get(key, {}))
    result["name"] = name
    return result


def environment(experiment):
    runtime = experiment["runtime"]
    devices = str(runtime["devices"]).replace(" ", "").split(",")
    if not devices or any(not device.isdigit() for device in devices) or len(set(devices)) != len(devices):
        raise ValueError("devices must be a comma-separated list of distinct GPU indices")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices),
               PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for key in ("NCCL_IB_DISABLE", "NCCL_P2P_DISABLE"):
        env.setdefault(key, "1")
    env.setdefault("MASTER_HOST", "127.0.0.1:" + str(runtime["port"]))
    return env, len(devices)


def resolve_uav3d(experiment, output, split):
    from mmcv import Config
    from torchpack.utils.config import configs
    from mmdet3d.utils import recursive_eval

    paths, training = experiment["paths"], experiment["training"]
    configs.reload(absolute(experiment["config"]), recursive=True)
    configs.update([
        "dataset_root=" + absolute(paths["dataset_root"]).rstrip("/") + "/",
        "foundation_cache_root=" + absolute(paths["foundation_cache_root"]).rstrip("/") + "/",
        "max_epochs=" + str(training["epochs"]),
    ])
    cfg = Config(recursive_eval(configs), filename=absolute(experiment["config"]))
    cfg.data.samples_per_gpu = training["batch_per_gpu"]
    cfg.data.workers_per_gpu = experiment["runtime"]["workers"]
    cfg.evaluation.start = training["eval_start"]
    cfg.evaluation.interval = training["eval_every"]
    cfg.checkpoint_config = dict(interval=1, max_keep_ckpts=training.get("keep_checkpoints", 2))
    cfg.load_from = None
    cfg.resume_from = None
    cfg.seed = training["seed"]
    for loader in (cfg.data.train.dataset, cfg.data.val, cfg.data.test):
        for step in loader.pipeline:
            if "root_dir" in step:
                step.root_dir = absolute(step.root_dir)
            if "allow_missing" in step:
                step.allow_missing = False
    cfg.model.encoders.camera.backbone.init_cfg.checkpoint = absolute(paths["backbone_checkpoint"])
    cfg.data.test.ann_file = absolute(paths["dataset_root"] + "/uav3d_infos_" + split + ".pkl")
    if split == "test":
        cfg.data.test.version = "v1.0-test"
    resolved = output / "resolved.yaml"
    cfg.dump(str(resolved))
    return resolved




def build_command(experiment, action, output, checkpoint=None, split="val", smoke=False, resume=None):
    runtime, paths, training = experiment["runtime"], experiment["paths"], experiment["training"]
    env, world = environment(experiment)
    python = sys.executable if runtime["detector_python"] == "python" else runtime["detector_python"]
    cwd = ROOT
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cfg = resolve_uav3d(experiment, output, split)
    if experiment.get("stage", "detector") == "detector":
        if action == "evaluate":
            return [python, "tools/test.py", str(cfg), absolute(checkpoint), "--launcher", "none",
                    "--eval", "bbox", "--out", str(output / "predictions.pkl")], env, cwd
        torchpack = runtime.get("torchpack", "torchpack")
        if torchpack == "torchpack":
            torchpack = str(Path(python).parent / "torchpack")
        command = [torchpack, "dist-run", "-np", str(world),
                   python, "geosem4d/engine/stage1_detector.py", str(cfg), "--run-dir", str(output)]
        if resume:
            command += ["--resume_from", absolute(resume)]
        if smoke:
            command += ["--max_epochs", "1", "--runner.max_epochs", "1",
                        "--runner.max_iters_per_epoch", "2", "--evaluation.interval", "2"]
        return command, env, cwd
    common = ["--config", str(cfg), "--initial", absolute(paths["initial"]),
              "--metadata", absolute(paths["metadata"]), "--nas", absolute(paths["storage_root"]),
              "--mode", experiment["stage"], "--history", "2", "--output", str(output)]
    launch = [python, "-m", "torch.distributed.run", "--nproc_per_node=" + str(world),
              "--master_port=" + str(runtime["port"])]
    if action == "evaluate":
        return launch + ["geosem4d/engine/evaluate.py"] + common + ["--checkpoint", absolute(checkpoint),
                                                                    "--split", split], env, cwd
    command = launch + ["geosem4d/engine/joint_trainer.py"] + common + [
        "--epochs", str(training["epochs"]), "--eval-every", str(training["eval_every"]),
        "--batch-cap", str(training["batch_per_gpu"]), "--workers", str(runtime["workers"]),
        "--seed", str(training["seed"]), "--amp", "--serial-global-order"]
    if paths.get("joint_initial"):
        command += ["--joint-initial", absolute(paths["joint_initial"])]
    if experiment["stage"] == "tracking":
        command += ["--tracking-targets", absolute(paths["tracking_targets"])]
    if resume:
        command += ["--resume", absolute(resume)]
    if smoke:
        command += ["--smoke"]
    return command, env, cwd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "configure"))
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--settings", default=str(ROOT / "experiments/experiments.yaml"))
    parser.add_argument("--output")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "evaluate" and not args.checkpoint:
        parser.error("evaluate requires --checkpoint")
    if args.smoke and args.action != "train":
        parser.error("--smoke is only valid for training")
    experiment = load_experiment(args.settings, args.experiment)
    output = Path(absolute(args.output or "runs/" + args.experiment))
    output.mkdir(parents=True, exist_ok=True)
    action = "train" if args.action == "configure" else args.action
    command, env, cwd = build_command(experiment, action, output, args.checkpoint,
                                     args.split, args.smoke, args.resume)
    manifest = dict(experiment=experiment, action=args.action, command=command, cwd=str(cwd),
                    split=args.split, checkpoint=args.checkpoint, resume=args.resume,
                    smoke=args.smoke, dry_run=args.dry_run or args.action == "configure")
    (output / (args.action + "_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    print("cwd: " + str(cwd), flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run or args.action == "configure":
        return
    if args.checkpoint and not Path(absolute(args.checkpoint)).is_file():
        raise FileNotFoundError(absolute(args.checkpoint))
    with (output / (args.action + ".log")).open("a", buffering=1) as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
