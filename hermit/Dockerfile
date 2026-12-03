FROM python:3.12-slim

# owlready2 ships the HermiT JAR and runs it with `java`; the same JVM major as the ODL image
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "owlready2==0.51" "fastapi>=0.115" "uvicorn>=0.30"

WORKDIR /app
COPY server.py .

EXPOSE 48673
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "48673"]
