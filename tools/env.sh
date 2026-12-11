#!/bin/bash

# nuScenes split selection: "mini" or "trainval".
export NUSC_SPLIT=${NUSC_SPLIT:-mini}

#Modify these paths if required
export PCDET_PATH=$(realpath ..)
export SHR_PATH=/root/anytime
export NUSC_PATH=$SHR_PATH/datasets/nuscenes
export KITTI_PATH=$SHR_PATH/datasets/kitti
export MODELS_PATH=$SHR_PATH/models
export SPLITS_FILE=/root/nuscenes-devkit/python-sdk/nuscenes/utils/splits.py
#export NSYS_PATH=/opt/nvidia/nsight-systems/2022.3.3/target-linux-tegra-armv8/nsys # jetson

export DATASET_PERIOD=250 # milliseconds btw samples

# Persist the CUDA JIT cache on the mounted host tree. This avoids
# recompiling PTX kernels for Orin on every new container.
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$SHR_PATH/.cuda-cache}
export CUDA_CACHE_MAXSIZE=${CUDA_CACHE_MAXSIZE:-4294967296}
mkdir -p "$CUDA_CACHE_PATH"

# Persist the exported variables in ~/.bashrc so that new shells get them
# automatically. The block is delimited by markers and is fully replaced on
# every run, so re-running env.sh updates the values instead of duplicating.
write_bashrc_env()
{
	local rc="${HOME}/.bashrc"
	local begin="# >>> MURAL env.sh >>>"
	local end="# <<< MURAL env.sh <<<"
	local tmp

	[ -e "$rc" ] || touch "$rc"
	tmp=$(mktemp)

	# Drop any previously written MURAL block, then append the fresh one.
	awk -v b="$begin" -v e="$end" '
		$0 == b { skip = 1; next }
		$0 == e { skip = 0; next }
		!skip
	' "$rc" > "$tmp"

	{
		echo "$begin"
		echo "export NUSC_SPLIT=$NUSC_SPLIT"
		echo "export PCDET_PATH=$PCDET_PATH"
		echo "export SHR_PATH=$SHR_PATH"
		echo "export NUSC_PATH=$NUSC_PATH"
		echo "export KITTI_PATH=$KITTI_PATH"
		echo "export MODELS_PATH=$MODELS_PATH"
		echo "export SPLITS_FILE=$SPLITS_FILE"
		echo "export DATASET_PERIOD=$DATASET_PERIOD"
		echo "export CUDA_CACHE_PATH=$CUDA_CACHE_PATH"
		echo "export CUDA_CACHE_MAXSIZE=$CUDA_CACHE_MAXSIZE"
		echo "$end"
	} >> "$tmp"

	cat "$tmp" > "$rc"
	rm -f "$tmp"
	echo "Updated MURAL environment in $rc"
}

write_bashrc_env

# create all below symlinks if they do not exist
pushd ../data
[ -e nuscenes ] || [ -L nuscenes ] || ln -s "$NUSC_PATH" nuscenes
popd

pushd ..
[ -e models ] || [ -L models ] || ln -s "$MODELS_PATH" models
popd

. nusc_sh_utils.sh
nusc_set_split || exit 1 # will use NUSC_SPLIT

pushd $PCDET_PATH/pcdet/trt_plugins/slice_and_batch_nhwc
mkdir -p build && cd build && cmake .. && make
popd

mkdir -p $PCDET_PATH/tools/deploy_files/onnx_files
mkdir -p $PCDET_PATH/tools/deploy_files/trt_engines/$PMODE
mkdir -p $PCDET_PATH/tools/calib_files
mkdir -p $PCDET_PATH/tools/../../latest_exp_plots
mkdir -p $PCDET_PATH/tools/../../calib_plots


