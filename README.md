# GeoSem4D

**Enhancing Spatiotemporal Collaborative Multi-Agent Perception via Geometry-Semantic Evidence**
- **Paper**: https://arxiv.org/pdf/2612.08119

## Model

| Component | Implementation |
| --- | --- |
| Geometry-Semantic Grounding (GSG) | `geosem4d/models/gsg/` |
| Evidence-Gated Temporal Refinement (EGTR) | `geosem4d/models/egtr/` |
| Joint detection and identity learning | `geosem4d/models/detector.py` |
| Training and evaluation | `geosem4d/engine/` |
| Track association | `tracking/` |

## Installation

Detector environment: Python 3.8, CUDA 11.3.

```bash
conda create -n geosem4d python=3.8 -y
conda activate geosem4d
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
pip install -r requirements/detector.txt
FORCE_CUDA=1 pip install --no-build-isolation -v -e .
```

Foundation-model environment:

```bash
conda create -n geosem4d-foundation python=3.10 -y
conda activate geosem4d-foundation
pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/foundation.txt
pip install --no-deps -e third_party/VGGT
```

## Data and weights

Prepare UAV3D with its scene-disjoint training, validation and test splits. Keep the metadata filenames `uav3d_infos_train.pkl`, `uav3d_infos_val.pkl` and `uav3d_infos_test.pkl`.

Edit `experiments/experiments.yaml`:

- `dataset_root`, `metadata`: UAV3D data and metadata locations.
- `storage_root`: image storage location.
- `foundation_cache_root`: VGGT/Qwen cache location.
- `backbone_checkpoint`: pretrained Swin weights.
- `initial`: stage-one detector checkpoint for motion training.
- `joint_initial`: motion checkpoint for identity training.
- `tracking_targets`: training-scene identity cache.
- `runtime.devices`: GPU indices.

Replace `__...__` placeholders with local paths. For frozen geometry and semantic features:

```bash
export FOUNDATION_PYTHON="__FOUNDATION_PYTHON__"
export DETECTOR_PYTHON="__DETECTOR_PYTHON__"
export UAV3D_INFO_ROOT="__UAV3D_DATA_ROOT__"
export FOUNDATION_CACHE_ROOT="__UAV3D_FOUNDATION_CACHE__"
export VGGT_CHECKPOINT="__VGGT_CHECKPOINT__.pt"
export QWEN_MODEL_DIR="__QWEN_MODEL_DIRECTORY__"
bash scripts/precompute_uav3d.sh
```

## Training

Activate the detector environment, then run:

```bash
python main.py train --experiment uav3d_collaborative
python main.py train --experiment uav3d_motion
python main.py train --experiment uav3d_tracking
```

Set `initial` and `joint_initial` to the outputs of the preceding stages.

```bash
python main.py train --experiment uav3d_motion \
  --resume "__RESUME_CHECKPOINT__.pth"
```

## Evaluation

```bash
python main.py evaluate --experiment uav3d_motion \
  --checkpoint "__CHECKPOINT__.pth" --split val \
  --output runs/uav3d_motion_val
```

## Acknowledgements

GeoSem4D builds on UAV3D, BEVFusion, OpenMMLab, CenterPoint, VGGT and Qwen3-VL. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and licenses.


### Citation

If you find this work helpful, please cite it as:

```bibtex
@article{zha2026geosem4d,
  title={GeoSem4D: Enhancing Spatiotemporal Collaborative Multi-Agent Perception via Geometry-Semantic Evidence},
  author={Zha, Jirong and Su, Pengyang and Zhang, Jiarui and Yuan, Chun},
  journal={arXiv preprint arXiv:2612.08119},
  year={2026}
}
