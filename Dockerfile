FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m src.generate_demo_data
RUN python train.py
EXPOSE 5000
CMD ["python", "-m", "src.app"]
