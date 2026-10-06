export DATABASE_URL ?= postgresql://app:app-dev-only@127.0.0.1:55390/app
PY = ./venv/bin/python
BASE = http://127.0.0.1:8390

bootstrap:      ## local virtualenv + database container
	python3 -m venv venv && ./venv/bin/pip install -q -r requirements-dev.txt
	docker compose up -d db
seed:           ## migrate and load the synthetic world (no-op if already seeded)
	$(PY) -m vp.seed --if-empty
dev:            ## API with reload on :8390, jobs run by a local worker
	($(PY) -m core.jobs vp.api &) && $(PY) -m uvicorn vp.api:app --reload --port 8390
test:
	$(PY) -m pytest --cov=vp --cov=core --cov-report=term-missing
demo:           ## the full stack in Docker, then the demo scenario against it
	docker compose up --build -d --wait && $(PY) -m core.scenario $(BASE)
load-test:      ## run `make demo` first
	$(PY) -m core.loadtest $(BASE) vpp-viewer-demo 32 10 "GET /v1/fleet/availability?fleet_id=2b23fe7d-00ad-5b38-b7c4-8edf27808305" "GET /v1/settlements/49e170de-60f9-5e90-87c2-c170fa9f11f8" 
evaluate:       ## held-out fabs -> docs/evaluation.md
	$(PY) -m vp.evaluate > docs/evaluation.md
reset:          ## drop all data (volume included)
	docker compose down -v
.PHONY: bootstrap seed dev test demo load-test evaluate reset
