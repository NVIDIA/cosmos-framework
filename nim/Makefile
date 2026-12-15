# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

# Cosmos3 open-source serving image.
#   make build       build the engine base (once per engine-base/ recipe), then the serving image on it
#   make unit        host tests; no Docker or GPU
#   make smoke-e2e   start the image on real checkpoints and send the example requests;
#                    RC=<image> tests that prebuilt image instead of building local code

ARCH ?= $(subst aarch64,arm64,$(subst x86_64,amd64,$(shell uname -m)))
IMAGE ?= cosmos3-oss:local
# Tagged by the recipe's content, so editing engine-base/ builds a fresh base.
# Computed once, so one `make build` uses one tag throughout.
ENGINE_BASE_TAG := $(shell find engine-base -type f \
	-not -path 'engine-base/tests/*' -not -name '*.pyc' -not -name '*.md' | LC_ALL=C sort | \
	xargs sha256sum | sha256sum | cut -c1-12)
ENGINE_BASE_IMAGE ?= cosmos3-engine-base:$(ENGINE_BASE_TAG)
TEST_DEPS := pytest setuptools 'numpy<2' fastapi httpx uvicorn pillow requests av imageio-ffmpeg safetensors openai

DOCKER_ARGS ?=

.PHONY: build engine-base image unit gen-smoke-e2e reasoner-smoke-e2e smoke-e2e smoke-e2e-hard

build: engine-base
	$(MAKE) image FROM_IMAGE_NAME=$(ENGINE_BASE_IMAGE)

engine-base:
	docker image inspect $(ENGINE_BASE_IMAGE) >/dev/null 2>&1 || \
		engine-base/build.sh $(ARCH) --load -t $(ENGINE_BASE_IMAGE)

# Build only the serving image on a prepared engine base.
image:
	$(if $(strip $(FROM_IMAGE_NAME)),,$(error Use make build or set FROM_IMAGE_NAME to a prepared engine base))
	DOCKER_BUILDKIT=1 docker build $(if $(PLATFORM),--platform $(PLATFORM)) \
		$(DOCKER_ARGS) \
		--build-arg "FROM_IMAGE_NAME=$(FROM_IMAGE_NAME)" \
		--output type=image,name=$(IMAGE),compression=zstd,force-compression=true,oci-mediatypes=true \
		.

unit:
	python3 -m unittest discover -s engine-base/tests -v
	@set -eu; \
		venv=$$(mktemp -d /tmp/cosmos3-oss-unit.XXXXXX); \
		trap 'rm -rf "$$venv"' EXIT HUP INT TERM; \
		uv venv -q --no-config --python 3.12 "$$venv"; \
		uv pip install -q --no-config --python "$$venv" -e . $(TEST_DEPS); \
		"$$venv/bin/python" -m pytest -v -p no:cacheprovider

# Smoke: start the image on one configuration's checkpoints, then send example
# requests to it. Needs uv, and MODEL_ROOT on a disk with room for the
# checkpoints.
MODEL_ROOT ?=
VARIANT ?= nano
PRECISION ?= bf16
NUM_GPUS ?= 1
GPUS ?= 0
PERFORMANCE_PROFILE ?= latency
# Extra `docker run` flags for one start, e.g. -e COSMOS3_...=...
EXTRA_RUN_DOCKER_ARGS ?=
CASE ?= t2v
REASONER_CASE ?= all
RESOLUTION ?= 480
TEST_OUTPUT_ROOT ?=
SMOKE_READY_TIMEOUT ?= 1800
RC ?=
# Leave empty to let Docker assign a unique name.
CONTAINER ?=
CLIENT := uv run -q --no-config --no-project --python 3.12 --with requests --with openai --with 'numpy<2' --with av --with safetensors --with pillow python

gen-smoke-e2e: MODEL_TYPE := generator
gen-smoke-e2e: READY_PATH := /v1/health/ready
gen-smoke-e2e: RUN_ENV = -e COSMOS3_CORE__PERFORMANCE_PROFILE=$(PERFORMANCE_PROFILE)
gen-smoke-e2e: CLIENT_ARGS = -m examples.run_generator "$(CASE)" --resolution "$(RESOLUTION)"
# The Reasoner is plain vLLM: it serves /health, not /v1/health/ready.
reasoner-smoke-e2e: MODEL_TYPE := reasoner
reasoner-smoke-e2e: READY_PATH := /health
reasoner-smoke-e2e: RUN_ENV := -e COSMOS3_STREAMING__ENABLED=true
reasoner-smoke-e2e: CLIENT_ARGS = -m examples.run_reasoner "$(REASONER_CASE)" --model nvidia/cosmos3-$(VARIANT)-reasoner
gen-smoke-e2e reasoner-smoke-e2e: $(if $(RC),,build)
	@set -eu; \
	if [ -z "$(MODEL_ROOT)" ]; then \
		echo "Error: MODEL_ROOT is not set (a directory with room for the checkpoints)." >&2; exit 1; fi; \
	output_base="$(or $(TEST_OUTPUT_ROOT),examples/outputs)"; \
	mkdir -p "$$output_base"; \
	if [ -n "$(TEST_OUTPUT_ROOT)" ] && [ -z "$$(ls -A "$$output_base")" ] && \
		(set -C; : > "$$output_base/readiness.http") 2>/dev/null; then \
		output_root="$$output_base"; \
	else \
		output_root=$$(mktemp -d "$$output_base/smoke.XXXXXX"); \
	fi; \
	echo "Smoke output directory: $$output_root"; \
	workspace=$$(uv run -q --script scripts/download_checkpoints.py --root "$(MODEL_ROOT)" \
		--model-type $(MODEL_TYPE) --variant "$(VARIANT)" --precision "$(PRECISION)"); \
	mkdir -p "$(MODEL_ROOT)/home"; \
	run_dir=$$(mktemp -d); \
	cleanup() { \
		status=$$?; \
		trap - EXIT HUP INT TERM; \
		if [ -s "$$run_dir/cid" ]; then \
			container_id=$$(cat "$$run_dir/cid"); \
			if [ "$$status" -ne 0 ]; then \
				echo "Smoke failed; final container logs:" >&2; \
				docker logs --tail 200 "$$container_id" >&2 || true; \
			fi; \
			docker rm -f "$$container_id" >/dev/null || true; \
		fi; \
		rm -f "$$run_dir/cid"; rmdir "$$run_dir"; \
		exit "$$status"; \
	}; \
	trap cleanup EXIT; \
	trap 'exit 130' HUP INT TERM; \
	docker run -d --cidfile "$$run_dir/cid" $(if $(CONTAINER),--name "$(CONTAINER)") \
		--user $$(id -u):$$(id -g) \
		-e HOME=/models/home \
		$(if $(filter all,$(GPUS)),--gpus all,--gpus '"device=$(GPUS)"') \
		--ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
		-p 127.0.0.1::8000 \
		-v "$(MODEL_ROOT)":/models \
		-e COSMOS3_MODEL_TYPE=$(MODEL_TYPE) \
		-e COSMOS3_CORE__MODEL_VARIANT=$(VARIANT) \
		-e COSMOS3_CORE__PRECISION=$(PRECISION) \
		-e COSMOS3_CORE__NUM_GPUS=$(NUM_GPUS) \
		-e COSMOS3_MODEL__WORKSPACE=/models/$$workspace \
		$(RUN_ENV) $(EXTRA_RUN_DOCKER_ARGS) \
		$(or $(RC),$(IMAGE)) >/dev/null; \
	container_id=$$(cat "$$run_dir/cid"); \
	test_url="http://$$(docker port "$$container_id" 8000/tcp)"; \
	started_at=$$(date +%s); \
	echo "Waiting up to $(SMOKE_READY_TIMEOUT)s for the $(MODEL_TYPE) at $$test_url ..."; \
	while ! curl -sS --max-time 5 -o /dev/null -w '%{http_code}\n' "$$test_url$(READY_PATH)" \
		>"$$output_root/readiness.http" 2>/dev/null || [ "$$(cat "$$output_root/readiness.http")" != 200 ]; do \
		if [ "$$(docker inspect --format '{{.State.Status}}' "$$container_id")" != "running" ]; then \
			echo "Error: the container stopped during startup." >&2; exit 1; fi; \
		if [ $$(($$(date +%s) - started_at)) -ge "$(SMOKE_READY_TIMEOUT)" ]; then \
			echo "Error: the $(MODEL_TYPE) was not ready in time." >&2; exit 1; fi; \
		sleep 5; \
	done; \
	echo "The $(MODEL_TYPE) is ready after $$(($$(date +%s) - started_at))s."; \
	EXAMPLES_HEALTH_PATH=$(READY_PATH) $(CLIENT) $(CLIENT_ARGS) --url "$$test_url" --output-root "$$output_root"

smoke-e2e:
	$(MAKE) --no-print-directory REASONER_CASE=all reasoner-smoke-e2e
	$(MAKE) --no-print-directory CASE=all gen-smoke-e2e
	$(MAKE) --no-print-directory VARIANT=multiview CASE=multiview \
		EXTRA_RUN_DOCKER_ARGS="$(EXTRA_RUN_DOCKER_ARGS) -e COSMOS3_ACCELERATION__ENABLE_TORCH_COMPILE=0 -e COSMOS3_MEMORY__OFFLOAD_MODE=layer" \
		gen-smoke-e2e

smoke-e2e-hard: smoke-e2e
	$(MAKE) --no-print-directory VARIANT=edge-droid CASE=edge-droid gen-smoke-e2e
	$(MAKE) --no-print-directory VARIANT=nano-droid CASE=nano-droid gen-smoke-e2e
	$(MAKE) --no-print-directory VARIANT=super-t2i-4step PRECISION=fp8 CASE=t2i-4step gen-smoke-e2e
	$(MAKE) --no-print-directory VARIANT=super-i2v-4step PRECISION=fp8 CASE=i2v-4step gen-smoke-e2e
