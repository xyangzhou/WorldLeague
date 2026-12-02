# syntax=docker/dockerfile:1
ARG ISAAC_IMAGE=nvcr.io/nvidia/isaac-sim:4.5.0@sha256:c2f47dc82a7714af08d3766efe80ac9d084c2b37b5d0dfbd074797ec56390fc7
FROM ${ISAAC_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG BEHAVIOR_COMMIT=79f0f5fb74a6063b67c6c0ce64f85fd96f2ba429
ENV OMNIGIBSON_HEADLESS=1 \
    OMNIGIBSON_DATA_PATH=/data/behavior \
    WORLDLEAGUE_BENCHMARK=/data/benchmark \
    WORLDLEAGUE_ROBOT_ASSETS=/data/robots \
    PYTHONNOUSERSITE=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev git \
    && rm -rf /var/lib/apt/lists/*

COPY docker/constraints.txt /tmp/worldleague-constraints.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    /isaac-sim/kit/python/bin/python3 -m pip install \
      --constraint /tmp/worldleague-constraints.txt \
      --index-url https://download.pytorch.org/whl/cu124 \
      torch==2.6.0+cu124 torchvision==0.21.0+cu124

# Kit can add extension packages to sys.path when SimulationApp starts.
# Use one version of the numerical and schema packages across those paths.
RUN rm -rf /isaac-sim/exts/omni.isaac.ml_archive/pip_prebundle/{torch*,functorch*,gym*} \
    /isaac-sim/exts/omni.isaac.core_archive/pip_prebundle/{numba*,llvmlite*} \
    /isaac-sim/exts/omni.pip.compute/pip_prebundle/scipy* \
    /isaac-sim/exts/omni.pip.cloud/pip_prebundle/typing_extensions* \
    /isaac-sim/extscache/omni.services.pip_archive-*/pip_prebundle/typing_extensions* \
    && find /isaac-sim/extscache -maxdepth 3 \
      \( -path '*/omni.kit.pip_archive-*/pip_prebundle/numpy*' \
      -o -path '*/omni.kit.pip_archive-*/pip_prebundle/coverage*' \
      -o -path '*/omni.kit.pip_archive-*/pip_prebundle/pydantic*' \
      -o -path '*/omni.kit.pip_archive-*/pip_prebundle/typing_extensions*' \) -exec rm -rf -- {} +

# OmniGibson 3.7.1 loads its logo at startup from outside the Python package.
RUN --mount=type=cache,target=/root/.cache/pip \
    git init /tmp/behavior-source \
    && git -C /tmp/behavior-source remote add origin https://github.com/StanfordVL/BEHAVIOR-1K.git \
    && git -C /tmp/behavior-source sparse-checkout set OmniGibson bddl \
    && git -C /tmp/behavior-source fetch --depth=1 --filter=blob:none origin "${BEHAVIOR_COMMIT}" \
    && git -C /tmp/behavior-source checkout --detach FETCH_HEAD \
    && /isaac-sim/kit/python/bin/python3 -m pip install \
      --constraint /tmp/worldleague-constraints.txt /tmp/behavior-source/bddl /tmp/behavior-source/OmniGibson \
    && install -d /isaac-sim/kit/python/lib/python3.10/docs/assets \
    && git -C /tmp/behavior-source show HEAD:docs/assets/OmniGibson_logo.png \
      > /isaac-sim/kit/python/lib/python3.10/docs/assets/OmniGibson_logo.png \
    && rm -rf /tmp/behavior-source

COPY --from=worldharness pyproject.toml LICENSE LICENSE-WorldHarness /tmp/worldharness/
COPY --from=worldharness src/ /tmp/worldharness/src/
COPY pyproject.toml LICENSE /tmp/worldleague/
COPY configs/ /tmp/worldleague/configs/
COPY src/ /tmp/worldleague/src/
# Kit services and MCP import the same ASGI stack in the scene process.
RUN --mount=type=cache,target=/root/.cache/pip \
    rm -rf /isaac-sim/extscache/omni.kit.pip_archive-*/pip_prebundle/{fastapi,fastapi-*.dist-info,starlette,starlette-*.dist-info} \
    && /isaac-sim/kit/python/bin/python3 -m pip install \
      --constraint /tmp/worldleague-constraints.txt \
      /tmp/worldharness /tmp/worldleague msgpack websockets typing-extensions==4.16.0 \
      fastapi==0.162.5 starlette==1.7.0 \
    && rm -rf /tmp/worldharness /tmp/worldleague

# TorchInductor compiles native CPU kernels while OmniGibson loads a scene.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/worldleague-docker
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/worldleague-docker"]
CMD ["--help"]
