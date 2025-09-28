# 베이스 이미지 설정 (Python 3.9 이상 권장)
FROM python:3.9-slim

# 패키지 설치에 필요한 기본 툴
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 작업 디렉토리 설정
WORKDIR /app

# requirements.txt 복사 및 설치
COPY requirements.txt .
COPY model/best.pt /app/best.pt

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# 코드 복사
COPY . .

# PaddleOCR 모델 다운로드
RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='korean')"

# 서버 실행 명령어
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]