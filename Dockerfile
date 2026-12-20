FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY airbnb_common.py train.py ./

CMD ["python", "train.py"]
