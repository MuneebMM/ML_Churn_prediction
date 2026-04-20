.PHONY: build up down logs restart test train local dashboard help

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

restart:
	docker compose down && docker compose up -d --build

test:
	python src/api/test_api.py

train:
	python src/preprocessing/pipeline.py
	python src/models/train.py
	python src/models/tune.py
	python src/models/explain.py

local:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/dashboard/app.py

help:
	@echo "Available commands:"
	@echo "  make build     - Build Docker images"
	@echo "  make up       - Start all services"
	@echo "  make down     - Stop all services"
	@echo "  make logs     - Follow service logs"
	@echo "  make restart  - Rebuild and restart"
	@echo "  make test     - Run API tests"
	@echo "  make train    - Run full training pipeline"
	@echo "  make local    - Run API locally without Docker"
	@echo "  make dashboard - Run dashboard locally"
