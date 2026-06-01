#!/usr/bin/env bash
set -e

export REPO_ROOT="${REPO_ROOT:-/workspace/FastGS}"
export VIRTUAL_ENV="${VIRTUAL_ENV:-/workspace/.container_ws/venv}"
export HOME="${HOME:-/workspace/.container_ws/home}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/workspace/.container_ws/cache}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/workspace/.container_ws/torch_extensions}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/submodules/diff-gaussian-rasterization_fastgs:${REPO_ROOT}/submodules/simple-knn:${REPO_ROOT}/submodules/fused-ssim:${PYTHONPATH:-}"

mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR"

if [ -d "$VIRTUAL_ENV" ]; then
  # shellcheck disable=SC1091
  source "$VIRTUAL_ENV/bin/activate"
fi

exec "$@"
