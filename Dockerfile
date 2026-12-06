FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPJ_DEVICE=cpu \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-app.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install --no-cache-dir -r requirements-app.txt

COPY app.py ./
COPY src/ src/
COPY static/ static/
COPY templates/ templates/
COPY data/llms4subjects/shared-task-datasets/TIBKAT/tib-core-subjects/data/train/ data/llms4subjects/shared-task-datasets/TIBKAT/tib-core-subjects/data/train/
COPY data/llms4subjects/shared-task-datasets/TIBKAT/tib-core-subjects/data/dev/ data/llms4subjects/shared-task-datasets/TIBKAT/tib-core-subjects/data/dev/
COPY data/llms4subjects/shared-task-datasets/GND/dataset/GND-Subjects-tib-core.json data/llms4subjects/shared-task-datasets/GND/dataset/
COPY runs/cache/*_train+dev_idx__*.npy runs/cache/

# Overí zhodu cache s dátami a naplní lokálnu cache modelu ešte pri zostavení.
ENV HF_HOME=/opt/hf-cache
RUN python -c "from app import EXAMPLES, load_recommender; model = load_recommender(); assert all(len(model.recommend(**example)) == 5 for example in EXAMPLES.values())"
ENV HF_HUB_OFFLINE=1

EXPOSE 8080
CMD ["python", "-m", "gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "2", "--timeout", "180", "app:app"]
