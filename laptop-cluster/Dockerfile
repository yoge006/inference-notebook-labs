# The fake engine and the load script in one small image. No model, no GPU.
FROM python:3.13-slim
WORKDIR /app
COPY fake_engine.py load.py /app/
EXPOSE 8000
ENTRYPOINT ["python", "/app/fake_engine.py"]
