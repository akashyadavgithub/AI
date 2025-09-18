# # from langgraph.graph import StateGraph, END
# # from langgraph.types import interrupt

# # def human_consent_node(state):
# #     """
# #     Ask the user if they want to perform a web search.
# #     """
# #     # Use interrupt to pause and get user input
# #     consent = interrupt({
# #         "message": "Do you want to allow web search for more information? (yes/no): "
# #     })

# #     if consent.strip().lower() == "yes":
# #         return "WEBSEARCH"
# #     else:
# #         state["generation"] = "Web search skipped based on user preference."
# #         return END


# from langgraph.types import interrupt
# from graph.state import GraphState

# def human_consent_node(state: GraphState) -> str:
#     print("---REQUESTING HUMAN CONSENT FOR WEB SEARCH---")
#     consent_input = interrupt({
#         "message": "Some documents are irrelevant. Do you want to perform a web search?",
#         "question": state["question"],
#         "documents": state["documents"]
#     })
    
#     # Waits for human input, expects {"consent": True/False}
#     if consent_input.get("consent"):
#         print("---HUMAN CONSENTED, PROCEED WITH WEB SEARCH---")
#         return "WEBSEARCH"
#     else:
#         print("---HUMAN DENIED, TERMINATING WITH STATIC RESPONSE---")
#         state["generation"] = "Cannot answer the question as the documents are insufficient."
#         return "END"


from langgraph.types import interrupt
from graph.state import GraphState

def human_consent_node(state: GraphState):
    question = state["question"]
    documents = state["documents"]

    return {"question": question, "documents": documents}



