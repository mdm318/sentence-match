# Sentence Similarity API

FastAPI 기반 문장 유사도 비교 백엔드 서버

## 설치

```bash
pip install -r requirements.txt
```

## 실행

```bash
python main.py
```

또는

```bash
uvicorn main:app --reload
```

## API 엔드포인트

### 1. 두 문장 유사도 비교
- **POST** `/similarity`
- **Body**: 
```json
{
  "sentence1": "안녕하세요",
  "sentence2": "반갑습니다"
}
```
- **Response**: 
```json
{
  "similarity_score": 0.85
}
```

### 2. 여러 문장 유사도 매트릭스
- **POST** `/similarity-matrix`
- **Body**: 
```json
{
  "sentences": ["안녕하세요", "반갑습니다", "좋은 아침입니다"]
}
```
- **Response**: 
```json
{
  "similarity_matrix": [[1.0, 0.85, 0.72], [0.85, 1.0, 0.68], [0.72, 0.68, 1.0]]
}
```

### 3. 헬스체크
- **GET** `/health`
- **Response**: 
```json
{
  "status": "healthy"
}
```

## 사용된 모델

Sentence-BERT의 `all-MiniLM-L6-v2` 모델을 사용하여 문장 임베딩을 생성하고, 코사인 유사도로 문장간 유사도를 계산합니다.