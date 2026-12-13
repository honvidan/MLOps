# MLflow tracking server + model registry (cùng phiên bản với client trong requirements.txt)
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}
RUN pip install --no-cache-dir mlflow==3.18.0
EXPOSE 5000
