

from graph.state import GraphState
from interface_main import process_query_for_kg


def kg_retrive(state: GraphState):
    print("----KG RETRIEVE----")
    
    user_query=state["question"]

    kg_doc = process_query_for_kg(user_query)

    print("kg_doc\n\n", kg_doc, "\n\n")

    return {
        "kg_doc": kg_doc,
    }