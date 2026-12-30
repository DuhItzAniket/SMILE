.PHONY: setup data audit train test build dev

PYTHON ?= python3

setup:
	pip install --upgrade pip setuptools wheel
	pip install -r backend/requirements.txt numpy scipy pandas openpyxl pyreadr rdata lightgbm catboost onnxmltools nbformat mapie shap onnx skl2onnx
	pip install --no-build-isolation --no-deps -e packages/smile-core
	cd frontend && npm install

data:
	$(PYTHON) research/global_model/download_data.py
	$(PYTHON) research/global_model/harmonize.py

audit:
	$(PYTHON) research/audit/run_leakage_audit.py

train:
	$(PYTHON) research/global_model/train_trajectories.py
	$(PYTHON) research/global_model/train_prognostic.py
	$(PYTHON) research/global_model/simulate_cat.py

test:
	PYTHONPATH=backend pytest packages/smile-core/tests backend/tests -v

build:
	cd frontend && npm run build

dev:
	@echo "Start backend: PYTHONPATH=backend uvicorn app.main:app --app-dir backend --reload --port 8000"
	@echo "Start frontend: cd frontend && npm run dev"
