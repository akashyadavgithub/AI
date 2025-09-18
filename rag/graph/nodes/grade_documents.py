from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState


# def grade_documents(state: GraphState) -> Dict[str, Any]:
#     """
#     Determines whether the retrieved documents are relevant to the question
#     If any document is not relevant, we will set a flag to run web search

#     Args:
#         state (dict): The current graph state

#     Returns:
#         state (dict): Filtered out irrelevant documents and updated web_search state
#     """

#     print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
#     question = state["question"]
#     documents = state["documents"]

#     filtered_docs = []
#     web_search = False
#     for d in documents:
#         # document_text = d.payload.get("content")
#         for d in documents:
#             if hasattr(d, "payload") and isinstance(d.payload, dict):
#                 document_text = d.payload.get("content", "")
#             elif hasattr(d, "page_content"):
#                 document_text = d.page_content
#             elif isinstance(d, str):
#                 document_text = d
#             else:
#                 document_text = str(d) 

#             if not document_text.strip():
#                 continue
#         score = retrieval_grader.invoke(
#             {"question": question, "document": document_text}
#         )
#         grade = score.binary_score
#         if grade.lower() == "yes":
#             print("---GRADE: DOCUMENT RELEVANT---")
#             filtered_docs.append(d)
#         else:
#             print("---GRADE: DOCUMENT NOT RELEVANT---")
#             web_search = True
#             continue
#     return {"documents": filtered_docs, "question": question, "web_search": web_search}






# def grade_documents(state: GraphState) -> Dict[str, Any]:
#     """
#     Determines whether the retrieved documents are relevant to the question.
#     If any document is not relevant, we will set a flag to run web search.

#     Args:
#         state (dict): The current graph state

#     Returns:
#         dict: Filtered relevant documents and updated web_search flag
#     """

#     print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
#     question = state["question"]
#     documents = state["documents"]

#     filtered_docs = []
#     web_search = False

#     for d in documents:
#         # Extract document text based on its structure
#         if hasattr(d, "payload") and isinstance(d.payload, dict):
#             document_text = d.payload.get("content", "")
#         elif hasattr(d, "page_content"):
#             document_text = d.page_content
#         elif isinstance(d, str):
#             document_text = d
#         else:
#             document_text = str(d)

#         # Skip empty documents
#         if not document_text.strip():
#             continue

#         # Ask grader model
#         score = retrieval_grader.invoke(
#             {"question": question, "document": document_text}
#         )
#         grade = score.binary_score

#         if grade.lower() == "yes":
#             print("---GRADE: DOCUMENT RELEVANT---")
#             filtered_docs.append(d)
#         else:
#             print("---GRADE: DOCUMENT NOT RELEVANT---")
#             web_search = True

#     return {"documents": filtered_docs, "question": question, "web_search": web_search}





def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether the retrieved documents are relevant to the question.
    If fewer than 50% of documents are relevant, we will set a flag to run web search.

    Args:
        state (dict): The current graph state

    Returns:
        dict: Filtered relevant documents and updated web_search flag
    """

    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]
    print("kg\n\n")
    kg_doc = (state.get("kg_doc", ""))
    if kg_doc:
        print(str(kg_doc)[:20])
    print("\n\n")
    # documents.append(state.get("kg_doc",""))

    merged_documents = state.get("merged_docs", [])

    filtered_docs = []
    total_docs = len(merged_documents)

    if total_docs == 0:
        return {"documents": [], "question": question, "web_search": True}

    for d in merged_documents:
        if hasattr(d, "payload") and isinstance(d.payload, dict):
            document_text = d.payload.get("content", "")
        elif hasattr(d, "page_content"):
            document_text = d.page_content
        elif isinstance(d, str):
            print("d is string")
            document_text = d
        else:
            document_text = str(d)

        if not document_text.strip():
            continue

        score = retrieval_grader.invoke(
            {"question": question, "document": document_text}
        )
        grade = score.binary_score

        if grade.lower() == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")

    relevant_ratio = len(filtered_docs) / total_docs
    # web_search = relevant_ratio < 0.5  
    web_search = False
    print(f"Relevant documents: {len(filtered_docs)}/{total_docs}")
    print(f"Relevant ratio: {relevant_ratio:.2f}, web_search={web_search}")

    return {"documents": filtered_docs,  "web_search": web_search}