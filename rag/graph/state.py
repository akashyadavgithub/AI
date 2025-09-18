from typing import List, TypedDict,Annotated
from langgraph.graph import add_messages


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: wheather to add search
        documents: list of documents
    """

    question:str
    generation:str
    web_search:str
    documents: Annotated[List[str], add_messages]
    sub_queries: Annotated[List[str], add_messages] 
    instructions: str
    kg_doc: str
    merged_docs: Annotated[List[str], add_messages]