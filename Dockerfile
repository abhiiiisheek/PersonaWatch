FROM python:3.11-slim

WORKDIR /workspace
COPY . /workspace
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -e ".[hf]"

ENTRYPOINT ["personawatch"]
CMD ["--help"]
