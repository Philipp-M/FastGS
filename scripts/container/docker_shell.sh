#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
uid_gid="$(id -u):$(id -g)"
workspace_root="$repo_root/.container_ws"
image_name="${FASTGS_DOCKER_IMAGE:-fastgs:cu113}"

mkdir -p "$workspace_root/home" "$workspace_root/cache" "$workspace_root/torch_extensions"

tty_args=()
if [ -t 0 ]; then
  tty_args=(-it)
fi

display_args=()
if [ -n "${DISPLAY:-}" ]; then
  display_args+=(-e "DISPLAY=$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
fi
if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${XDG_RUNTIME_DIR:-}" ]; then
  display_args+=(-e "WAYLAND_DISPLAY=$WAYLAND_DISPLAY" -e "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" -v "$XDG_RUNTIME_DIR:$XDG_RUNTIME_DIR")
fi

data_mount_args=()
if [ -n "${FASTGS_DATA_MOUNT:-}" ]; then
  data_mount_args+=(-v "$FASTGS_DATA_MOUNT")
fi

docker run --rm \
  "${tty_args[@]}" \
  --gpus "${DOCKER_GPUS:-all}" \
  --ipc=host \
  --network=host \
  --shm-size="${DOCKER_SHM_SIZE:-16g}" \
  --user "$uid_gid" \
  -e HOME=/workspace/.container_ws/home \
  -e XDG_CACHE_HOME=/workspace/.container_ws/cache \
  -e TORCH_EXTENSIONS_DIR=/workspace/.container_ws/torch_extensions \
  -e VIRTUAL_ENV=/workspace/.container_ws/venv \
  -e REPO_ROOT=/workspace/FastGS \
  -e CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-70;75;80;86}" \
  -e TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0;7.5;8.0;8.6+PTX}" \
  "${display_args[@]}" \
  "${data_mount_args[@]}" \
  -v "$workspace_root:/workspace/.container_ws" \
  -v "$repo_root:/workspace/FastGS" \
  -w /workspace/FastGS \
  "$image_name" "$@"
