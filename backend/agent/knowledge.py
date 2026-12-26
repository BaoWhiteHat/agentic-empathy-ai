import os
import re
import shutil
from typing import List, Dict, Optional

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

class KnowledgeAgent:
    """
    Knowledge Agent (RAG Module) - Trait Aware Version
    Requires pre-built ChromaDB via: uv run python scripts/build_rag_combined.py
    """

    def __init__(self,
                 db_path: str = "./chroma_db",
                 reset_db: bool = False):

        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            print("⚠️ WARNING: Chưa thiết lập OPENAI_API_KEY.")

        self.db_path = db_path

        self.embedding_model = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=self.api_key
        )

        if reset_db and os.path.exists(self.db_path):
            print("♻️ Đang xóa Database cũ để nạp lại...")
            shutil.rmtree(self.db_path)

        self.vector_db = Chroma(
            collection_name="soulmate_knowledge_base",
            embedding_function=self.embedding_model,
            persist_directory=self.db_path
        )

        if self._is_db_empty():
            print("⚠️ ChromaDB trống! Hãy chạy: cd backend && uv run python scripts/build_rag_combined.py")
        else:
            print(f"✅ Knowledge Agent đã sẵn sàng! (Đã kết nối tới {self.db_path})")

    def _is_db_empty(self):
        try:
            return self.vector_db._collection.count() == 0
        except:
            return True

    def retrieve_examples_with_embedding(self, query_transcript: str, current_emotion: str, k: int = 3):
        """Retrieve examples and return the query vector plus normalized cosine relevance.

        The persisted Chroma collection uses squared L2 distance over unit-normalized
        OpenAI embeddings. `similarity_search_by_vector_with_relevance_scores`
        returns those distances for this collection, despite its method name. Convert
        the nearest distance with 1 - d/2 so callers receive cosine similarity in
        [0, 1], where larger values mean a closer match.
        """
        query=(query_transcript or "").strip()
        emotion=(current_emotion or "neutral").lower()
        search=f"{query or 'User is silent'} (Emotion: {emotion})"
        try:
            vector=self.embedding_model.embed_query(search)
            candidate_k=max(k*3,6)
            results=self.vector_db.similarity_search_by_vector_with_relevance_scores(
                vector,k=candidate_k,filter={"emotion":emotion})
            search_calls=1
            if not results:
                results=self.vector_db.similarity_search_by_vector_with_relevance_scores(vector,k=candidate_k)
                search_calls+=1
            formatted=[]
            scored_items=[]
            nearest_distance=float("inf")
            filtered=[]
            for doc,relevance in results:
                response=(doc.metadata.get("response") or "").strip()
                if not self._usable_support_example(response):
                    filtered.append({"reason":"low_quality_or_unverifiable_response","distance":float(relevance)})
                    continue
                nearest_distance=min(nearest_distance,max(0.0,float(relevance)))
                formatted.append((float(relevance),doc))
                scored_items.append({
                    "similarity": max(0.0, min(1.0, 1.0-max(0.0, float(relevance))/2.0)),
                    "situation": doc.metadata.get("original_transcript") or "",
                    "emotion": doc.metadata.get("emotion") or "",
                    "response": response,
                })
                if len(formatted)>=k:break
            examples=[]
            for i,(_,doc) in enumerate(formatted):
                examples.append(
                    f"Example {i+1}:\n- Situation: {doc.metadata.get('original_transcript')}\n"
                    f"- User Emotion: {doc.metadata.get('emotion')}\n"
                    f"- Ideal Response: {doc.metadata.get('response')}"
                )
            similarity=0.0 if nearest_distance==float("inf") else max(0.0,min(1.0,1.0-nearest_distance/2.0))
            self.last_retrieval_items=scored_items
            self.last_retrieval_filter_stats={"candidate_count":len(results),"selected_count":len(examples),"filtered_count":len(filtered),"filtered":filtered,"search_calls":search_calls}
            return "\n\n".join(examples),vector,similarity
        except Exception as e:
            self.last_retrieval_items=[]
            print(f"⚠️ RAG retrieval error: {type(e).__name__}")
            return "",None,0.0

    @staticmethod
    def _usable_support_example(response: str) -> bool:
        """Exclude malformed, stereotyping, or fabricated-lived-experience exemplars."""
        text=(response or "").strip()
        if len(re.findall(r"\b[\w’'-]+\b",text))<5:
            return False
        prohibited=(
            # Catch a common corpus typo as well as the canonical spelling;
            # the source collection contains both "stereotype" and "sterotype".
            r"\bster(?:e)?otyp\w*\b",
            # Reject group generalizations even when the author does not label
            # them as stereotypes (e.g. "women do this quite often").
            r"\b(?:women|men|girls|boys|females|males)\b.{0,80}\b(?:often|usually|always|never|tend to|are all|typically)\b",
            r"\bi know (?:exactly )?how you feel\b",
            r"\bi(?: can| could| really)? personally relate\b",
            r"\bi(?:'ve| have) (?:been|went|gone) through (?:the same|something similar|this before)\b",
            r"\bi(?:'ve| have) experienced (?:the same|this before|something similar)\b",
            r"\bi(?:'ve| have) had (?:a|my) [^.!?]{0,80}\b(?:die|died|pass away|passed away)\b",
        )
        return not any(re.search(pattern,text,re.I) for pattern in prohibited)

    def retrieve_examples(self, query_transcript: str, current_emotion: str, k: int = 3) -> str:
        """
        Tìm kiếm có lọc theo Cảm Xúc (Metadata Filtering)
        """
        try:
            query_transcript = query_transcript.strip()
            target_emotion = current_emotion.lower() if current_emotion else "neutral"

            if not query_transcript:
                search_query = "User is silent"
            else:
                # --- [FIX 4] Search Query thông minh hơn ---
                # Tìm kiếm cả ngữ cảnh cảm xúc
                search_query = f"{query_transcript} (Emotion: {target_emotion})"
            
            # Ưu tiên 1: Lọc cứng theo Emotion
            results = self.vector_db.similarity_search(
                search_query, 
                k=k,
                filter={"emotion": target_emotion} 
            )
            
            # Fallback
            if not results:
                # print(f"⚠️ Không có mẫu cho '{target_emotion}'. Đang tìm kiếm chung...")
                results = self.vector_db.similarity_search(search_query, k=k)

            # --- [FIX 5] Output chi tiết hơn cho LLM ---
            formatted_examples = ""
            for i, doc in enumerate(results):
                formatted_examples += f"Example {i+1}:\n"
                formatted_examples += f"- Situation: {doc.metadata.get('original_transcript')}\n"
                formatted_examples += f"- User Emotion: {doc.metadata.get('emotion')}\n"
                formatted_examples += f"- User Traits: {doc.metadata.get('traits_str')}\n" # <--- Quan trọng
                formatted_examples += f"- Ideal Response: {doc.metadata.get('response')}\n\n"
            
            return formatted_examples.strip()

        except Exception as e:
            print(f"⚠️ Retrieval Error: {type(e).__name__}")
            return ""

if __name__ == "__main__":
    agent = KnowledgeAgent()

    print("\n--- TEST RAG ---")
    test_query = "I feel useless and lonely"
    test_emotion = "sad"

    print(f"🔎 Query: '{test_query}' (Emotion: {test_emotion})")
    examples = agent.retrieve_examples(test_query, test_emotion)
    # print("\n📝 KẾT QUẢ TÌM THẤY:")
    print(examples)
