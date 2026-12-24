#!/bin/sh
# Re-resolve the pinned dependencies in requirements.lock, inside the same base image the
# Dockerfile uses, so the pins match the platform the app runs on.
set -eu
cd "$(dirname "$0")/.."
docker run --rm -v "$PWD":/src:ro python:3.12-slim sh -c '
  cp -r /src /build && cd /build && rm -rf .venv storage data &&
  pip install -q --root-user-action=ignore --disable-pip-version-check . &&
  echo "# Pinned runtime dependencies for the Docker image (Python 3.12, Linux)." &&
  echo "# Regenerate after changing dependencies in pyproject.toml: scripts/lock.sh" &&
  pip freeze --exclude rag-knowledge-assistant' > requirements.lock.new
mv requirements.lock.new requirements.lock
echo "requirements.lock updated"
