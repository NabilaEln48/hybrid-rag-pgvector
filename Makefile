.PHONY: install test eval run docker-up docker-down

install:
	pip install -r requirements-dev.txt

test:
	pytest -q

eval:
	python -m app.evaluation --k 5

run:
	SEED_ON_STARTUP=true uvicorn app.main:app --reload

docker-up:
	docker compose up --build

docker-down:
	docker compose down
