from langchain_nvidia_ai_endpoints import NVIDIARerank
import os
from multiagent import HybridRetriever
import io
from contextlib import redirect_stdout, redirect_stderr
from utils import automation
from dotenv import load_dotenv
import json 
load_dotenv()
api_key = os.getenv('API_KEY')

class Nodes:
    @staticmethod
    def retrieve(state):    
        print("---RETRIEVE---")
        question = state["question"]
        path = state["path"]
        hybrid_retriever_instance = HybridRetriever(path, api_key)
        hybrid_retriever = hybrid_retriever_instance.get_retriever()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            documents = hybrid_retriever.get_relevant_documents(question)

        return {"documents": documents, "question": question}

    @staticmethod
    def rerank(state):
        print("NVIDIA--RERANKER")
        question = state["question"]
        documents = state["documents"]
        
        # Truncate documents to fit within reranker's 8192 token limit
        # Approximate: 1 token ≈ 4 characters, reserve 500 tokens for query/overhead
        max_chars_per_doc = 1500
        max_docs = 5  # Limit number of documents to rerank
        
        from langchain_core.documents import Document
        truncated_docs = []
        for doc in documents[:max_docs]:
            content = doc.page_content[:max_chars_per_doc]
            truncated_docs.append(Document(page_content=content, metadata=doc.metadata))
        
        reranker = NVIDIARerank(model="nvidia/llama-3.2-nv-rerankqa-1b-v2", api_key=api_key)
        documents = reranker.compress_documents(query=question, documents=truncated_docs)
        return {"documents": documents, "question": question}

    @staticmethod
    def generate(state):    
        print("GENERATE USING LLM")
        question = state["question"]
        documents = state["documents"]

        generation = automation.rag_chain.invoke({"context": documents, "question": question})
        return {"documents": documents, "question": question, "generation": generation}

    @staticmethod
    def grade_documents(state):    
        print("CHECKING DOCUMENT RELEVANCE TO QUESTION")
        question = state["question"]
        ret_documents = state["documents"]

        filtered_docs = []
        for doc in ret_documents:
            score_str  = automation.retrieval_grader.invoke(
                {"question": question, "document": doc.page_content}
            )
            try:
                print(f"Score String: {score_str}")
                score_json = json.loads(score_str)
                grade = score_json.get("binary_score", "no")
            except (json.JSONDecodeError,KeyError):
                score_str_lower = score_str.lower()
                if "yes" in score_str_lower and "no" not in score_str_lower:
                    grade = "yes"
                else:
                    grade = "no"

            if grade == "yes":
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(doc)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
        return {"documents": filtered_docs, "question": question}

    @staticmethod
    def transform_query(state):
        
        print("REWRITE PROMPT")
        question = state["question"]
        documents = state["documents"]

        better_question = automation.question_rewriter.invoke({"question": question})
        print(f"actual query : {question} \n Transformed query:{better_question}")
        return {"documents": documents, "question": better_question}
