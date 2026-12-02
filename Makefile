# Lệnh vận hành chung. Gõ `make help` để xem danh sách.
COMPOSE ?= docker compose

.PHONY: help up down ps logs pipeline promote rollback

help:
	@echo "make up        dựng toàn bộ stack (build nếu cần)"
	@echo "make down      dừng stack, giữ volume"
	@echo "make ps        trạng thái container và cổng"
	@echo "make logs      xem log (S=api để xem một service)"
	@echo "make pipeline  chạy retraining pipeline (hỏi y/N trước khi promote)"
	@echo "make promote V=N  gắn @production cho version N (chưa làm)"
	@echo "make rollback  đưa @production về version @archived (API phải đang chạy)"

up:
	@test -f .env || (echo "Thiếu .env: chạy cp .env.example .env rồi điền giá trị" && exit 1)
	$(COMPOSE) up -d --build
	$(COMPOSE) ps

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f --tail=100 $(S)

PYTHON ?= python
API_URL ?= http://localhost:8000

pipeline:
	$(PYTHON) -m retraining.retraining_pipeline

rollback:
	curl -s -X POST $(API_URL)/admin/rollback_and_load

promote:
	@echo "Chưa làm: lệnh promote theo version" && exit 1
