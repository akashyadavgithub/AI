from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever
from interface_main import process_query_for_kg


# def retrieve(state: GraphState):
#     print("----RETRIEVE----")
#     sub_queries = state.get("sub_queries", [state["question"]])
#     documents = []
#     print("sub_queries\n\n", sub_queries)
#     for q in sub_queries:
#         query_text = q.content if hasattr(q, "content") else q
#         print("query_text\n\n", query_text)
#         docs = retriever(query_text)
        
#         documents.extend(docs)
#         # for d in docs:
#         #     if hasattr(d, "page_content"):
#         #         documents.append(d)
    
#     print("documents\n\n", documents)
#     return {"documents": documents, "question": state["question"], "sub_queries": sub_queries}



def retrieve(state: GraphState):
    print("----RETRIEVE----")
    
    raw_sub_queries = state.get("sub_queries", [state["question"]])
    sub_queries = []
    user_query=state["question"]
    for q in raw_sub_queries:
        if hasattr(q, "content"):   
            sub_queries.append(q.content)
        elif isinstance(q, str):   
            sub_queries.append(q)
        else:
            sub_queries.append(str(q)) 

    print("sub_queries\n\n", sub_queries)

    # kg_doc = process_query_for_kg(user_query)

    # print("kg_doc\n\n", kg_doc, "\n\n")

    documents = []
    for query_text in sub_queries:
        print("query_text\n\n", query_text)
        try:
            docs = retriever(query_text)

            for d in docs:
                if hasattr(d, "page_content"):
                    documents.append(d.page_content)
                elif isinstance(d, str):
                    documents.append(d)
                else:
                    documents.append(str(d))  

        except Exception as e:
            print(f"Retriever failed for query {query_text}: {e}")

    # print("documents\n\n", documents)

    return {
        "documents": documents,
    }

