from typing import Dict, Any
from graph.chains.query_rewriter import query_rewriter
from graph.state import GraphState

def rewrite_query(state: GraphState) -> Dict[str, Any]:
    print("---REWRITE QUERY---")
    question = state["question"]
    rewritten = query_rewriter.invoke({"question": question})
    sub_queries = rewritten.sub_queries
    print(f"---SUB QUERIES: {sub_queries}---")
    return {"sub_queries": sub_queries, }


