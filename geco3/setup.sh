#! /usr/bin/env bash
set -euo pipefail

dir=$(realpath ${0%/*})
: "${INSTALL_DIR:?Model definition requires newer toolbox version}"

git lfs install
git clone --depth 1 https://huggingface.co/spaces/jerpelhan/GECO3 "$INSTALL_DIR"

UV_PROJECT_ENVIRONMENT="$INSTALL_DIR/.venv" uv sync
