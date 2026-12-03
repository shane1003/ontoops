FROM python:3.12-slim

# opendataloader-pdf ships a JAR and runs it with `java`; pin the JVM major so parsing output stays stable
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "opendataloader-pdf==2.4.7" "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9"

WORKDIR /app
COPY server.py .

EXPOSE 48672
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "48672"]
