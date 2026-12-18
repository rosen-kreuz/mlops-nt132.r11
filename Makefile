COMPOSE ?= docker compose
PYTHON  ?= python
API_URL ?= http://localhost:8000
N       ?= 500

.PHONY: help up down ps logs retrain approve reject rollback smoke traffic test clean

help:
	@echo "make up         Build và chạy toàn bộ hệ thống"
	@echo "make down       Dừng hệ thống, giữ dữ liệu"
	@echo "make ps         Trạng thái container"
	@echo "make logs       Xem log (S=scheduler để xem một service)"
	@echo "make smoke      Kiểm tra nhanh toàn bộ hệ thống"
	@echo "make retrain    Retrain ngay, không đợi lịch"
	@echo "make approve VERSION=N    Duyệt phiên bản N và đưa lên production"
	@echo "make reject VERSION=N     Từ chối phiên bản N"
	@echo "make rollback   Quay về phiên bản mô hình trước"
	@echo "make traffic    Gửi N yêu cầu giả lập (mặc định N=500)"
	@echo "make test       Chạy pytest với MLflow trong Docker"
	@echo "make clean      Xoá container, volume và artifacts"

# Only attribute an image to HEAD when built from a clean checkout.
up: export CHURN_GIT_COMMIT ?= $(shell test -e .git && \
    state=$$(git status --porcelain 2>/dev/null) && test -z "$$state" && \
    git rev-parse --verify HEAD)
up:
	@test -f .env || cp .env.example .env
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f --tail=100 $(S)

retrain:
	$(COMPOSE) exec scheduler python -m churn.scheduler.main --once

approve reject: export REVIEW_VERSION = $(VERSION)
approve reject:
	@test -n "$$REVIEW_VERSION" || { echo "Hãy chỉ định phiên bản đã xem trên Grafana, ví dụ make $@ VERSION=2"; exit 2; }
	$(COMPOSE) exec scheduler python -m churn.registry.approve --version "$$REVIEW_VERSION" $(if $(filter reject,$@),--reject)

rollback:
	curl -s -X POST $(API_URL)/admin/rollback_and_load

smoke:
	$(PYTHON) scripts/smoke_test.py

traffic:
	$(PYTHON) scripts/generate_traffic.py --n $(N)

test: export MLFLOW_TRACKING_URI = http://localhost:5000
test:
	$(PYTHON) -m pytest

clean:
	$(COMPOSE) down -v
	rm -rf artifacts
