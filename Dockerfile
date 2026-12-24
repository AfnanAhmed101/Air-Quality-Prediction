FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY data/processed/ ./data/processed/
COPY src/ ./src/
COPY main.py .

CMD ["python", "main.py"]

