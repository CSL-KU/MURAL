# MURAL: A Multi-Resolution Anytime Framework for LiDAR Object Detection Deep Neural Networks

This is the code repository of MURAL.

## 🚀 Quick Start

### Prerequisites

- Ubuntu Linux
- Docker with NVIDIA container runtime support
- NVIDIA GPU or iGPU (tested on Jetson Xavier, Jetson Orin, and RTX 3050)
- nuScenes dataset, can be downloaded from [here](https://www.nuscenes.org/nuscenes).
- Pre-trained model checkpoints, download from [here](https://msuedutr-my.sharepoint.com/:u:/g/personal/ahmet_soyyigit_msu_edu_tr/IQBRG4-caQbIQ6HxwtHRa8hXAWpXreREMdX1Zv5Ru1Xov0c?e=fffsAw). In case the link is broken, contact ahmet.soyyigit93@gmail.com.

### Training the models yourself

- We did the training using a separate fork of the OpenPCDet repo (named AL-Train) available [here](https://github.com/ahmedius2/AL-Train). Instructions on how to train are planned to be available later. However, the same instructions on the OpenPCDet repository can be followed while utilizing the config files provided in the AL-Train repository. We recommend using GPU(s) having at least 16 GB of total memory. In our case, we used a single RTX 4090.

### 1. Clone the Repository

```bash
git clone https://github.com/CSL-KU/MURAL.git
cd MURAL/docker
```

### 2. Build Docker Image

#### For x86 Systems

Build from the MURAL repository root:

```bash
./docker/build_x86.sh
```

The script uses `Dockerfile.x86` (Ubuntu 24.04, CUDA 13.2.1, TensorRT 10.16,
PyTorch 2.12, Python 3.12) and produces `mural:x86-cu132`. It defaults to
`CUDA_ARCH=8.6` for the RTX 3050; override it for other GPUs, e.g.
`CUDA_ARCH=8.9 ./docker/build_x86.sh`. You can find your GPU's compute
capability at:
https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/

See `docker/README.md` for details.

#### For Jetson Orin AGX (JetPack 7.2)

Build from the MURAL repository root:

```bash
./docker/build_jetson_jp72.sh
```

The script compiles the CUDA extensions and TensorRT plugin once, copies the
resulting `.so` files into the host tree, then builds the clean runtime image
`mural:jp72-orin`. The script uses `Dockerfile.jp72`. See
`docker/README.md` for details.

### 3. Run Docker Container

Put the MURAL repository, the nuScenes dataset, and the model checkpoints inside a single `anytime` folder on the host. The whole folder is mounted into the container at `/root/anytime`, so the layout on the host looks like this:

```
anytime/
├── MURAL/                  # this repository
├── datasets/
│   └── nuscenes/
│       └── v1.0-trainval/  # or v1.0-mini/
│           │── samples/
│           │── sweeps/
│           │── maps/
│           └── v1.0-trainval/
└── models/                 # downloaded model checkpoint files
```

The whole `anytime` folder is mounted into the container at `/root/anytime`, so the repository, dataset, and checkpoints are all available there. Environment setup (paths, split selection, symlinks) is handled by `tools/env.sh` in the next step.

Run the following command for x86 systems (adjust the host path to where your `anytime` folder lives):
```bash
docker run --gpus all --net host -it --ipc=host --privileged \
    --cap-add=ALL --ulimit rtprio=99 --tmpfs /tmpfs \
    -v /home/dho/storage/work/anytime:/root/anytime \
    --name mural mural:x86-cu132
```
or use the helper script, which derives the host path automatically:
```bash
./docker/run_x86.sh
```
for NVIDIA Jetson systems, run the following instead:
```bash
docker run --runtime nvidia --net host -it --ipc=host --privileged \
    --cap-add=ALL --ulimit rtprio=99 --tmpfs /tmpfs \
    -v /home/dho/anytime:/root/anytime \
    -v /var/lib/nvpmodel/status:/var/lib/nvpmodel/status \
    --name mural mural:jp72-orin
```

Or use the helper script, which mounts the same paths:

```bash
./docker/run_jetson_jp72.sh
```

### 4. Set Up the Environment

Inside the container (this happens automatically due to the `-it` flag), source `env.sh` from the `tools` directory. This will setup the environment.

```bash
cd /root/anytime/MURAL/tools
. env.sh
```

`env.sh` exports `NUSC_SPLIT` (the nuScenes split, `mini` by default), the dataset and model paths, and `DATASET_PERIOD`; those and other environment variables are written into a marked block in `~/.bashrc`. If any variable needs to change, adjust them in env.sh and source the script again.


## 📊 Running Experiments

The commands below assume you are in the `tools` directory and that `env.sh` has been sourced at least once (so the variables are set in your shell via `~/.bashrc`).

Dataset preparation is automatic: the calibration and test scripts call `link_data`, which prepares the nuScenes tables/infos for the configured `DATASET_PERIOD` on the first run (and skips it if they already exist).

### Calibration

Before running experiments, execute the benchmarking (calibration) procedure to build TensorRT engines and collect timing data:

```bash
. do_calib.sh
```

### Main Experiments

To run the experiments for PillarNet and PointPillars (CenterPoint version):

```bash
. do_run_tests.sh
```

This script evaluates all methods presented in the paper (baselines and MURAL) across a range of deadlines. If the script fails to complete some tests, simply re-run it to complete those. When completed, it will also plot all the results and save them in the folders named exp_plots_Pillarnet and exp_plots_PointpillarsCP.

### Customizing Test Parameters

You can modify the deadline ranges by editing the `do_run_tests.sh` script. Look for following command:

```bash
./run_tests.sh methods BEGIN STEP END
```

Where:
- `BEGIN`: Starting deadline value (in seconds)
- `STEP`: Increment step (in seconds)
- `END`: Ending deadline value (in seconds)

The existing deadline ranges in the do_run_tests.sh script are used for an RTX 3050 (power usage was limited to 30W).

## 📄 Citation

```bibtex
@INPROCEEDINGS{mural2025,
  author={Soyyigit, Ahmet and Yao, Shuochao and Yun, Heechul},
  booktitle={IEEE International Conference on Embedded and Real-Time Computing Systems and Applications (RTCSA)}, 
  title={MURAL: A Multi-Resolution Anytime Framework for LiDAR Object Detection Deep Neural Networks},
  address={Singapore},
  year={2025}
}
```

## 📧 Contact

For questions and support, please open an issue in this repository.
