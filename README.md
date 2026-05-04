# Synthetic Stereo Dataset Generator (BlenderProc)

Simple script to generate synthetic stereo images of a 3D boat model using BlenderProc.

## Features
- Stereo RGB + depth + segmentation output
- HDRI lighting + procedural ocean
- Fog simulation
- Camera intrinsics & extrinsics (JSON)
- Multiple object rotations (0°, 120°, 240°)

## Requirements
- Blender + BlenderProc
- GPU (OPTIX recommended)
- Python 3.x

## Usage
```bash
blenderproc run script.py \
  --model path/to/model.glb \
  --out-root path/to/output \
  --hdri path/to/hdri.exr
