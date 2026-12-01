# Runs Folio on Hugging Face Spaces (or any Docker host) on port 7860.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN chown user /home/user/app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

# CPU-only PyTorch: the default build bundles GPU libraries the Space doesn't have (several GB).
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt gunicorn

# Download the embedding model into the image, so it isn't fetched on every restart.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user . .

# One worker, because sorting jobs are kept in memory; threads handle the polling requests.
EXPOSE 7860
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "300", "--bind", "0.0.0.0:7860", "app:app"]
