FROM python:3.11-slim

WORKDIR /app

COPY solution/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY solution/ ./solution/

EXPOSE 8080

CMD ["python", "app.py"]

