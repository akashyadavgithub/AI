from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

# system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
#     If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
#     Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""

system = """
You are a strict grader that determines whether a retrieved document is relevant to a user’s question.

Decision rules:
- A document is RELEVANT ('yes') if it contains facts, context, or information that directly helps answer the question or provides meaningful background.
- A document is NOT RELEVANT ('no') if it is unrelated, off-topic, vague, or only matches the question superficially (e.g., keyword overlap without useful context).
- If the relevance is unclear or borderline, choose 'no' (be conservative).
- Do not be influenced by stylistic similarity or filler text — focus only on whether the document provides useful knowledge for answering the question.

Output:
- Respond with a binary score: 'yes' or 'no' only.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader