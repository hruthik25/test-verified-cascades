# Linux environment for re-running evaluation and analysis (no API key needed for analysis).
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# EvalPlus memory limit: on Linux the official limit works; we disabled it on macOS. Set to -1 to match the paper exactly.
ENV EVALPLUS_MAX_MEMORY_BYTES=-1
CMD ["bash", "reproduce.sh"]
