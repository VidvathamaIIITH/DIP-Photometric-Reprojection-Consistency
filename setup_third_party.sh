#!/bin/bash
# Fetches everything that is not in the repository:
#   third_party/mast3r  naver/mast3r @ f5209af (with its pinned DUSt3R 3cc8c88 and CroCo d7de070 submodules)
#   third_party/vggt    facebookresearch/vggt @ a288dd0
#   third_party/ckpt    official checkpoints (inference only)
#   data/tgz            the six TUM RGB-D sequences used in the study (pass --data)
# Usage: bash setup_third_party.sh [--data]
set -e
cd "$(dirname "$0")"
mkdir -p third_party/ckpt
cd third_party
if [ ! -d mast3r ]; then
  git clone https://github.com/naver/mast3r.git
  git -C mast3r checkout f5209af
  git -C mast3r submodule update --init --recursive
fi
if [ ! -d vggt ]; then
  git clone https://github.com/facebookresearch/vggt.git
  git -C vggt checkout a288dd0
fi
python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import os, shutil
for repo, out in [("naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt", "ckpt/dust3r"),
                  ("naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric", "ckpt/mast3r")]:
    if not os.path.exists(f"{out}/model.safetensors"):
        snapshot_download(repo, local_dir=out, allow_patterns=["config.json", "model.safetensors"])
if not os.path.exists("ckpt/vggt_model.pt"):
    shutil.copy(hf_hub_download("facebook/VGGT-1B", "model.pt"), "ckpt/vggt_model.pt")
print("checkpoints ready")
PY
cd ..
if [ "$1" == "--data" ]; then
  mkdir -p data/tgz
  for s in freiburg1/rgbd_dataset_freiburg1_desk freiburg1/rgbd_dataset_freiburg1_desk2 \
           freiburg3/rgbd_dataset_freiburg3_structure_texture_far freiburg3/rgbd_dataset_freiburg3_nostructure_texture_far \
           freiburg3/rgbd_dataset_freiburg3_structure_notexture_far freiburg3/rgbd_dataset_freiburg3_cabinet; do
    f=data/tgz/$(basename $s).tgz
    [ -f "$f" ] || wget -c -O "$f" "https://cvg.cit.tum.de/rgbd/dataset/$s.tgz"
  done
fi
echo "done"
