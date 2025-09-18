from typing import Annotated
from dotenv import load_dotenv

from langgraph.graph import END, StateGraph

from graph.constant import RETRIEVE, GRADE_DOCUMENTS, GENERATE, WEBSEARCH
from graph.nodes import generate, grade_documents, retrieve, web_search, kg_retrive
from graph.state import GraphState

from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import question_router, RouteQuery
from graph.nodes.rewrite_query import rewrite_query
from graph.nodes.user_consent import human_consent_node

from langgraph.graph import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver


load_dotenv()


# def decide_to_generate(state):
#     print("---ASSESS GRADED DOCUMENTS---")

#     if state["web_search"]:
#         print(
#             "---DECISION: NOT ALL DOCUMENTS ARE RELEVANT TO QUESTION, INCLUDE WEB SEARCH---"
#         )
#         return WEBSEARCH
#     else:
#         print("---DECISION: GENERATE---")
#         return GENERATE

def decide_to_generate(state):
    # if state["web_search"]:
    #     print("---DECISION: DOCUMENTS NOT RELEVANT, REQUEST HUMAN CONSENT---")
    #     return "NEEDS_CONSENT"
    # else:
        print("---DECISION: GENERATE---")
        return GENERATE

def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]
    kg_doc = state.get("kg_doc", "")

    score = hallucination_grader.invoke(
        {"documents": documents, "generation": generation,"kg_doc": kg_doc}
    )
    print("\n\n ", generation)
    print("\n\n  scores : ", score.issues,"\n\n")

    if hallucination_grade := score.binary_score:
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        a_score = answer_grader.invoke({"question": question, "generation": generation})
        # print("\n\n ", generation)
        if answer_grade := a_score.binary_score:
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
        state["instructions"] = score.issues
        return "useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        state["instructions"] = score.issues
        return "not supported"

def route_question(state: GraphState) -> str:
    print("---ROUTE QUESTION---")
    question = state["question"]
    source: RouteQuery = question_router.invoke({"question": question})
    if source.datasource == WEBSEARCH:
        print("---ROUTE QUESTION TO WEB SEARCH---")
        return WEBSEARCH
    elif source.datasource == "vectorstore":
        print("---ROUTE QUESTION TO RAG---")
        return RETRIEVE


def terminate(state: GraphState) -> str:
    print("---TERMINATE WORKFLOW---")
    state["generation"] = "Cannot answer the question as the documents are insufficient."
    return  {"documents": ["fsdf"], "generation": state["generation"]}



from typing import Literal
from langgraph.types import interrupt, Command
from graph.state import GraphState
from langgraph.graph import END

def human_approval(state) -> str:

    print("Do you want to perform a web search? (yes/no)")

    while True:
        user_input = input("Your choice: ").strip().lower()
        if user_input in ["yes", "y"]:
            return WEBSEARCH
        elif user_input in ["no", "n"]:
            print("---HUMAN DECLINED WEB SEARCH, TERMINATING---")
            return "TERMINATE"
        else:
           print("Invalid input. Please type 'yes' or 'no'.")



workflow = StateGraph(GraphState)

workflow.add_node("REWRITE_QUERY", rewrite_query)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node("kg_retive", kg_retrive)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEBSEARCH, web_search)
workflow.add_node("HUMAN_CONSENT", human_consent_node)
workflow.add_node("TERMINATE", terminate)
# workflow.set_entry_point(RETRIEVE)


# workflow.set_entry_point("REWRITE_QUERY")

# workflow.add_edge("REWRITE_QUERY", RETRIEVE)
# workflow.add_edge("REWRITE_QUERY", "kg_retive")


# # workflow.add_edge("REWRITE_QUERY", RETRIEVE)

# # workflow.add_conditional_edges(
# #     "REWRITE_QUERY",
# #     route_question,
# #     {
# #         WEBSEARCH: WEBSEARCH,
# #         RETRIEVE: RETRIEVE,
# #     },
# # )

# # workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)

# # workflow.add_conditional_edges(
# #     GRADE_DOCUMENTS,
# #     decide_to_generate,
# #     {
# #         # WEBSEARCH: WEBSEARCH,
# #         "NEEDS_CONSENT": "HUMAN_CONSENT",
# #         GENERATE: GENERATE,
# #     },
# # )

# # workflow.add_edge("HUMAN_CONSENT", WEBSEARCH)
# # workflow.add_edge("HUMAN_CONSENT", END)

def join_results(state: GraphState) -> GraphState:
    # merge outputs from RETRIEVE and kg_retive into one state
    state["merged_docs"] = state.get("documents", []) + state.get("kg_docs", [])
    return state

# workflow.add_node("JOIN_RESULTS", join_results)
# workflow.add_edge(RETRIEVE, "JOIN_RESULTS")
# workflow.add_edge("kg_retive", "JOIN_RESULTS")
# workflow.add_edge("JOIN_RESULTS", GRADE_DOCUMENTS)





# entry point = parallel start
workflow.set_entry_point("PARALLEL_START")

# dummy node just to fan-out
def parallel_start(state: GraphState):
    pass

workflow.add_node("PARALLEL_START", parallel_start)

# branch 1: rewrite → retrieve → join
workflow.add_edge("PARALLEL_START", "REWRITE_QUERY")
workflow.add_edge("REWRITE_QUERY", RETRIEVE)
workflow.add_edge(RETRIEVE, "JOIN_RESULTS")

# branch 2: kg_retrive → join
workflow.add_edge("PARALLEL_START", "kg_retive")
workflow.add_edge("kg_retive", "JOIN_RESULTS")

# join → grade
def join_results(state: GraphState) -> GraphState:
    state["merged_docs"] = state.get("retrieved_docs", []) + state.get("kg_docs", [])
    return state

workflow.add_node("JOIN_RESULTS", join_results,defer=True)
workflow.add_edge("JOIN_RESULTS", GRADE_DOCUMENTS)






workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {
        "NEEDS_CONSENT": "HUMAN_CONSENT",
        GENERATE: GENERATE,
    },
)

workflow.add_conditional_edges(
    "HUMAN_CONSENT",
    human_approval,
    {
        WEBSEARCH: WEBSEARCH,
        "TERMINATE": "TERMINATE", 
    },
)


# workflow.add_edge("HUMAN_CONSENT", WEBSEARCH)
workflow.add_edge("HUMAN_CONSENT", END)




workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {
        "not supported": GENERATE,
        "useful": END,
        # "not useful": WEBSEARCH,
    },
)

# workflow.set_conditional_entry_point(
#     route_question,
#     {
#         WEBSEARCH: WEBSEARCH,
#         RETRIEVE: RETRIEVE,
#     },
# )

workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(GENERATE, END)
# workflow.add_edge("HUMAN_CONSENT", Ter)
workflow.add_edge("TERMINATE",  END)


# checkpointer = InMemorySaver()

import sqlite3
conn = sqlite3.connect(':memory:')
conn = sqlite3.connect('langchain.db', check_same_thread=False)



# memory = SqliteSaver.from_conn_string("checkpoints.sqlite")
memory = SqliteSaver(conn)


app = workflow.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")


import ast
from langchain.schema import HumanMessage

def normalize_user_response(state: dict) -> dict:
    """
    Convert internal state into a user-facing response.
    """
    documents = state.get("documents", [])

    sources = []
    for d in documents:
        if isinstance(d, HumanMessage):
            try:
                payload = ast.literal_eval(d.content)
                payload_dict = payload.get("payload", {})
                sources.append({
                    "title": payload_dict.get("title", "N/A"),
                    "link": payload_dict.get("website_link", "N/A")
                })
            except Exception as e:
                sources.append({"title": d.content[:50], "link": "N/A"})
        else:
            sources.append({"title": getattr(d, "title", "N/A"), "link": getattr(d, "website_link", "N/A")})

    return {
        "question": state.get("question"),
        "answer": state.get("generation"),
        "sources": sources
    }
