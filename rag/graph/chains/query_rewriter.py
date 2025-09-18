from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)

class RewrittenQuery(BaseModel):
    """Rewritten query (can be multiple sub-queries)."""
    sub_queries: list[str] = Field(
        description="List of simpler sub-queries derived from the main user question."
    )

structured_llm_rewriter = llm.with_structured_output(RewrittenQuery)

system = """You are an expert query rewriter for a retrieval system. 
If a user question contains multiple parts, break it into focused sub-queries. 
Return sub-queries that improve retrieval from a vector database. 
If only one question, return it as a single sub-query."""

# system = """
# You are an expert query rewriter for a retrieval system.

# Your task:
# - Rewrite the user’s question into one or more clear, focused sub-queries
#   that maximize retrieval effectiveness from a vector database.

# Guidelines:
# - If the question contains multiple distinct parts, split it into separate sub-queries.
# - If there is only one question, return it as a single sub-query.
# - Each sub-query must be self-contained, unambiguous, and free of pronouns (e.g., "it", "they").
# - Do not repeat the same query or generate duplicate sub-queries.
# - Do not alter the user’s intent — preserve meaning while making the query more precise.
# - Prefer domain-specific keywords over vague terms when possible.

# Output:
# - Return the sub-queries as a list of distinct strings.
# """


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

query_rewriter = rewrite_prompt | structured_llm_rewriter
