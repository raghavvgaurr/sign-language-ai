# Hugging Face Spaces (Docker SDK) or any container host. HTTPS from the host lets phone cameras work.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN python setup_models.py
# GROQ_API_KEY comes from the host's secret settings, never from the image
EXPOSE 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
