from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SBERTSimilarity:
    def __init__(self, model_name='snunlp/KR-SBERT-V40K-klueNLI-augSTS'):
        """
        SBERT 모델 초기화
        한국어 지원을 위해 multilingual 모델 사용
        """
        self.model = SentenceTransformer(model_name)
    
    def encode_strings(self, strings):
        """
        문자열들을 벡터로 인코딩
        """
        return self.model.encode(strings)
    
    def calculate_similarity(self, str1, str2):
        """
        두 문자열 간의 유사도 계산
        """
        embeddings = self.encode_strings([str1, str2])
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return similarity
    
    def find_most_similar(self, target, candidates):
        """
        후보 문자열들 중에서 가장 유사한 문자열 찾기
        """
        # 타겟과 후보들을 모두 인코딩
        all_strings = [target] + candidates
        embeddings = self.encode_strings(all_strings)
        
        # 타겟과 각 후보 간의 유사도 계산
        target_embedding = embeddings[0].reshape(1, -1)
        candidate_embeddings = embeddings[1:]
        
        similarities = cosine_similarity(target_embedding, candidate_embeddings)[0]
        
        # 결과 정리
        results = []
        for i, candidate in enumerate(candidates):
            results.append({
                'text': candidate,
                'similarity': similarities[i]
            })
        
        # 유사도 순으로 정렬
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results
    
    def batch_similarity(self, strings):
        """
        여러 문자열들 간의 유사도 행렬 계산
        """
        embeddings = self.encode_strings(strings)
        similarity_matrix = cosine_similarity(embeddings)
        return similarity_matrix


# SBERT 유사도 계산기 초기화
similarity_calculator = SBERTSimilarity()


# results = similarity_calculator.find_most_similar(target, candidates)
