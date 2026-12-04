.PHONY: app debug down test lint type

app:
	docker compose --profile debug down --remove-orphans
	docker compose --profile app up --build

debug:
	docker compose --profile app down --remove-orphans
	docker compose --profile debug up --build

down:
	docker compose --profile app --profile debug down --remove-orphans

test:
	.venv/bin/pytest tests/ -v

lint:
	.venv/bin/ruff check .

type:
	.venv/bin/ty check
