# Makefile for the ROP screening project (CLAUDE.md B11).
#
# Every target delegates to the standard-library task runner scripts/run.py, so
#     make <target>            ==   python scripts/run.py <target>
# works the same with GNU make on Linux/macOS and on Windows (Git Bash or cmd), and machines
# without make can call the runner directly. Variables:
#     PY=python3               interpreter that runs the runner (default: python)
#     ARGS="--only severity"   extra arguments for the target (e.g. make train ARGS="--only severity")
#     DRY_RUN=1                print the commands without executing them
#
# Screening support only. Not a diagnosis.

PY ?= python
ARGS ?=
DRY_RUN ?=
RUN := $(PY) scripts/run.py$(if $(filter 1 yes true,$(DRY_RUN)), --dry-run,)

B11_TARGETS := setup gpu-check data train eval export serve e2e demo
EXTRA_TARGETS := test lint clean status human-steps

.DEFAULT_GOAL := help
.PHONY: help $(B11_TARGETS) $(EXTRA_TARGETS) serve-bg stop

help: ## list the targets
	@$(PY) scripts/run.py --list

setup: ## python venv (+ CUDA 12.8 or CPU torch) and node deps
	$(RUN) setup $(ARGS)

gpu-check: ## GPU, VRAM, CUDA; writes configs/gpu_profile.yaml; speed test
	$(RUN) gpu-check $(ARGS)

data: ## download + inspect + manifest + preprocess cache (skips and logs missing datasets)
	$(RUN) data $(ARGS)

train: ## all training on the local GPU (resumable)
	$(RUN) train $(ARGS)

eval: ## LODO, soft-label ablation, explainability, adult-data study, safety
	$(RUN) eval $(ARGS)

export: ## ONNX release bundle + model cards
	$(RUN) export $(ARGS)

serve: ## docker compose up (ml-service, api, web), or the same stack natively
	$(RUN) serve $(ARGS)

serve-bg: ## start the stack in the background (pid file data/run/stack.json)
	$(RUN) serve --background $(ARGS)

stop: ## stop a background stack
	$(RUN) serve --stop

e2e: ## Playwright on the running stack
	$(RUN) e2e $(ARGS)

demo: ## seed demo data and open the app
	$(RUN) demo $(ARGS)

test: ## python + api + web unit tests
	$(RUN) test $(ARGS)

lint: ## ruff (or syntax check) + api/web lint
	$(RUN) lint $(ARGS)

clean: ## remove build outputs and caches (never raw data or models)
	$(RUN) clean $(ARGS)

status: ## which services are up
	$(RUN) status

human-steps: ## report which manual setup steps (H1-H6) are done
	$(RUN) human-steps $(ARGS)
