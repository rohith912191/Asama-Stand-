FROM python:3.12-slim
ARG WITH_ML=0
WORKDIR /srv
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then pip install --no-cache-dir -r requirements-ml.txt; fi
COPY app ./app
COPY agents ./agents
COPY static ./static
COPY benchmark_result.json ./
ENV HF_HOME=/models
EXPOSE 8000 9000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
