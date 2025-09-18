import os
from qdrant_client.models import FieldCondition, Filter, MatchValue
from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

def retriever(query, must_conditions = None, should_conditions = None):
        
        client = QdrantClient(url=os.getenv("Qrandt_url"))
        
        embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        filter_kwargs = {}

        if must_conditions:
            filter_kwargs["must"] = must_conditions
        # if should_conditions:
        #     filter_kwargs["should"] = should_conditions

        search_filter = Filter(**filter_kwargs)

        query_vector = embeddings.embed_query(query)

        results = client.search(
            collection_name="openai_text_embedding_3_large",
            query_vector=query_vector,
            limit=3,
            query_filter=search_filter,
        )

        return results
