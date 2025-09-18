from typing import Any, Dict
from graph.chains.generation import generation_chain
from graph.state import GraphState

def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE ANSWER---")
    question = state["question"]
    documents = state["documents"]
    instructions = state.get("instructions", "None")
    kg_doc = state.get("kg_doc", "None ")

    # print("\n\n")
    # print(instructions)
    # print("\n\n")

    # print("\n\n context documents: \n\n")
    # print(kg_doc)
    # print("\n\n")
    # print("doc ---",documents)
    # print("\n\n")

    generation = generation_chain.invoke({"context": documents, "question": question, "instructions": instructions,"kg_doc": kg_doc})
    return {"documents": documents, "generation": generation, "instructions": instructions, "kg_doc": kg_doc}