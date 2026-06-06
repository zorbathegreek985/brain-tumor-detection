# ============================================================
# Brain Tumor Detection - convenience commands
# ============================================================
.PHONY: help install data eda train-cnn train-resnet train-efficientnet \
        train-all evaluate gradcam hpo app test docker docker-up clean

help:
	@echo "Available targets:"
	@echo "  install            Install Python dependencies"
	@echo "  data               Download dataset + build stratified splits"
	@echo "  eda                Generate EDA artifacts"
	@echo "  train-cnn          Train Custom CNN"
	@echo "  train-resnet       Train ResNet50 (2-phase)"
	@echo "  train-efficientnet Train EfficientNetB0 (2-phase)"
	@echo "  train-all          Train all three models"
	@echo "  evaluate           Evaluate + comparison table"
	@echo "  gradcam            Generate Grad-CAM examples"
	@echo "  hpo                Hyperparameter search"
	@echo "  app                Launch Streamlit app"
	@echo "  test               Run pytest"
	@echo "  docker / docker-up Build / run with docker-compose"
	@echo "  clean              Remove caches and logs"

install:
	pip install -r requirements.txt

data:
	python -m src.data_loader --download

eda:
	python -m src.preprocessing --eda

train-cnn:
	python -m src.train_cnn

train-resnet:
	python -m src.train_resnet

train-efficientnet:
	python -m src.train_efficientnet

train-all: train-cnn train-resnet train-efficientnet

evaluate:
	python -m src.evaluate --models cnn resnet efficientnet

gradcam:
	python -m src.gradcam --model efficientnet

hpo:
	python -m src.hyperparameter_search --model efficientnet --epochs 5

app:
	streamlit run app.py

test:
	pytest -q

docker:
	docker build -t brain-tumor-detection .

docker-up:
	docker compose up --build

clean:
	rm -rf logs __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
	find . -name "*.pyc" -delete
