#!/bin/bash
SPLITS_PY_DIR="/root/nuscenes-devkit/python-sdk/nuscenes/utils"

# nuScenes split selection: "mini" or "trainval".
# Drives the dataset version (v1.0-$DATASET), the dataset config yaml, and is
# exported so the Python utilities use the same split.
NUSC_SPLIT=${NUSC_SPLIT:-mini}
export NUSC_SPLIT
DATASET="$NUSC_SPLIT"

NUSC_SH_UTILS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUSC_DATASET_CFGS_DIR="$NUSC_SH_UTILS_DIR/cfgs/dataset_configs"
NUSC_MINI_CFG="$NUSC_DATASET_CFGS_DIR/nuscenes_mini_dataset.yaml"
NUSC_TRAINVAL_CFG="$NUSC_DATASET_CFGS_DIR/nuscenes_trainval_dataset.yaml"
NUSC_DATASET_CFG_LINK="$NUSC_DATASET_CFGS_DIR/nuscenes_dataset.yaml"

# Point the symlink used by the model configs
# (cfgs/dataset_configs/nuscenes_dataset.yaml) at the selected split's yaml.
nusc_set_split()
{
	local cfg target
	DATASET="${NUSC_SPLIT:-$DATASET}"
	case "$DATASET" in
		mini)
			cfg="$NUSC_MINI_CFG"; target="nuscenes_mini_dataset.yaml" ;;
		trainval)
			cfg="$NUSC_TRAINVAL_CFG"; target="nuscenes_trainval_dataset.yaml" ;;
		*)
			echo "Unknown NUSC_SPLIT='$DATASET' (expected 'mini' or 'trainval')" >&2
			return 1 ;;
	esac
	if [[ ! -e "$cfg" ]]; then
		echo "Dataset config not found for split '$DATASET': $cfg" >&2
		return 1
	fi
	ln -sfn "$target" "$NUSC_DATASET_CFG_LINK"
	echo "Using nuScenes split '$DATASET' (dataset config -> $target)"
}

nusc_link_tables()
{
	TPATH=$(realpath $1)
	pushd ../data/nuscenes/v1.0-$DATASET/v1.0-$DATASET
	for fname in 'sample' 'sample_data' 'instance' 'sample_annotation' 'scene' 'ego_pose'
	do
		if [[ ! -L "$fname.json" ]]; then
			mv $fname.json $fname.json.backup # backup the original tables
			ln -s "$TPATH/$fname.json"
		fi
	done
	popd
}

nusc_revert_tables()
{
	pushd ../data/nuscenes/v1.0-$DATASET/v1.0-$DATASET
	for fname in 'sample' 'sample_data' 'instance' 'sample_annotation' 'scene' 'ego_pose'
	do
		if [[ -L "$fname.json" ]]; then
			rm $fname.json
			mv $fname.json.backup $fname.json
		fi
	done
	popd
}

clear_data()
{
	pushd ../data/nuscenes/v1.0-$DATASET
	rm -rf gt_database* *pkl
	popd
}

copy_data()
{
	clear_data
	data_path="./nusc_generated_data/$1/$2"
	echo "Copying from "$data_path
	cp -r $data_path/* ../data/nuscenes/v1.0-$DATASET
}

save_data()
{
	PTH=$(realpath $1)
	pushd ../data/nuscenes/v1.0-$DATASET
	cp -r gt_database* *pkl $PTH
	popd
}

gen_data()
{
	clear_data
	nusc_set_split || return 1
	pushd ..
	python -m pcdet.datasets.nuscenes.nuscenes_dataset \
		--func create_nuscenes_infos \
		--cfg_file "$NUSC_DATASET_CFG_LINK" \
		--version v1.0-$DATASET
	popd
	sleep 1
}

link_data()
{
	if [ -z "$1" ]; then
		echo "link_data: missing period argument (e.g. link_data \$DATASET_PERIOD)" >&2
		return 1
	fi
	local period="$1"
	export DATASET_PERIOD="$period"
	# Prepare the dataset for this period if it has not been prepared yet.
	./nusc_dataset_prep.sh || return 1
	nusc_revert_tables
	nusc_link_tables "nusc_tables_and_dicts/$period/tables"
	for f in token_to_anns.json token_to_pos.json
	do
		rm -f $f
		ln -s "nusc_tables_and_dicts/$period/$f"
	done
	link_infos "$period"
}


link_infos()
{
	clear_data
	data_path="./nusc_tables_and_dicts/$1/generated_data"
	for pth in $data_path/*
	do
		pth=$(realpath $pth)
		pushd ../data/nuscenes/v1.0-$DATASET
		ln -s $pth
		popd
	done
}

