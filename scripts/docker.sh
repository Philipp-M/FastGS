#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image_name="${FASTGS_DOCKER_IMAGE:-fastgs:cu113}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/docker.sh prepare
  scripts/docker.sh train <source_path> [-- <train.py args...>]
  scripts/docker.sh render <model_path> [-- <render.py args...>]
  scripts/docker.sh metrics <model_path> [-- <metrics.py args...>]
  scripts/docker.sh train-base
  scripts/docker.sh train-big
  scripts/docker.sh shell
  scripts/docker.sh run <command...>
  scripts/docker.sh build-image
  scripts/docker.sh build-extensions

Examples:
  scripts/docker.sh prepare
  scripts/docker.sh train /data/scene -- --eval --iterations 30000 -m /data/scene/output/fastgs
  scripts/docker.sh render /data/scene/output/fastgs -- --skip_train
  scripts/docker.sh metrics /data/scene/output/fastgs
  scripts/docker.sh run python train.py -s ./datasets/mipnerf360/bicycle --eval

Notes:
  Run scripts/docker.sh prepare manually after dependency, Dockerfile, or CUDA arch changes.
  Runtime commands do not rebuild the image or reinstall Python/CUDA extensions.
  The repo is mounted at /workspace/FastGS.
  Existing host paths passed to train/render/metrics are mounted back at the same absolute path.
  Override GPU archs if needed, for example:
    TORCH_CUDA_ARCH_LIST="8.6+PTX" CMAKE_CUDA_ARCHITECTURES="86" scripts/docker.sh prepare
USAGE
}

build_image() {
  DOCKER_BUILDKIT="${DOCKER_BUILDKIT:-1}" \
    docker build -t "$image_name" -f "$repo_root/docker/Dockerfile" "$repo_root"
}

docker_run() {
  "$repo_root/scripts/container/docker_shell.sh" "$@"
}

with_path_mount() {
  local path="$1"
  shift

  if [ -e "$path" ]; then
    local real_path
    real_path="$(realpath "$path")"
    FASTGS_DATA_MOUNT="$real_path:$real_path" docker_run "$@"
  else
    docker_run "$@"
  fi
}

build_extensions() {
  docker_run bash -lc '
set -euo pipefail
cd "$REPO_ROOT"

if [ ! -d "$VIRTUAL_ENV" ]; then
  python -m venv --system-site-packages "$VIRTUAL_ENV"
fi
source "$VIRTUAL_ENV/bin/activate"
python -m pip install --upgrade "pip<24.1" "setuptools<60" wheel

python -m pip install --no-build-isolation --no-deps -e submodules/diff-gaussian-rasterization_fastgs
python -m pip install --no-build-isolation --no-deps -e submodules/simple-knn
python -m pip install --no-build-isolation --no-deps -e submodules/fused-ssim

python - <<PY
import torch
import torchvision
import simple_knn._C
from fused_ssim import fused_ssim
from diff_gaussian_rasterization_fastgs import GaussianRasterizer
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("FastGS extensions import cleanly")
PY
'
}

prepare() {
  build_image
  build_extensions
}

train() {
  if [ "$#" -lt 1 ]; then
    usage >&2
    exit 2
  fi
  local source_path="$1"
  shift
  if [ "${1:-}" = "--" ]; then
    shift
  fi

  with_path_mount "$source_path" bash -lc '
set -euo pipefail
cd "$REPO_ROOT"
python train.py -s "$1" "${@:2}"
' _ "$source_path" "$@"
}

render() {
  if [ "$#" -lt 1 ]; then
    usage >&2
    exit 2
  fi
  local model_path="$1"
  shift
  if [ "${1:-}" = "--" ]; then
    shift
  fi

  with_path_mount "$model_path" bash -lc '
set -euo pipefail
cd "$REPO_ROOT"
python render.py -m "$1" "${@:2}"
' _ "$model_path" "$@"
}

metrics() {
  if [ "$#" -lt 1 ]; then
    usage >&2
    exit 2
  fi
  local model_path="$1"
  shift
  if [ "${1:-}" = "--" ]; then
    shift
  fi

  with_path_mount "$model_path" bash -lc '
set -euo pipefail
cd "$REPO_ROOT"
python metrics.py -m "$1" "${@:2}"
' _ "$model_path" "$@"
}

case "${1:-}" in
  prepare)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    prepare
    ;;
  train)
    shift
    train "$@"
    ;;
  render)
    shift
    render "$@"
    ;;
  metrics)
    shift
    metrics "$@"
    ;;
  train-base)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    docker_run bash train_base.sh
    ;;
  train-big)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    docker_run bash train_big.sh
    ;;
  shell)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    docker_run bash
    ;;
  run)
    shift
    if [ "$#" -eq 0 ]; then usage >&2; exit 2; fi
    docker_run "$@"
    ;;
  build-image)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    build_image
    ;;
  build-extensions)
    shift
    if [ "$#" -ne 0 ]; then usage >&2; exit 2; fi
    build_image
    build_extensions
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
