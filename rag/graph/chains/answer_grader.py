from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI


class GradeAnswer(BaseModel):

    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )


llm = ChatOpenAI(temperature=0)
structured_llm_grader = llm.with_structured_output(GradeAnswer)

system = """
You are an expert evaluator. 
Your task is to determine whether the given LLM-generated answer fully and correctly addresses the user’s question.

Guidelines:
- Respond "YES" only if the answer directly and sufficiently resolves the user’s question.  
- If the answer is incomplete, vague, off-topic, factually incorrect, or avoids answering, respond "NO".  
- Be strict: prefer "NO" when in doubt.  
- Do not rely on external knowledge — base your judgment only on the given question and answer.  
- Output must be exactly "YES" or "NO".
"""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structured_llm_grader