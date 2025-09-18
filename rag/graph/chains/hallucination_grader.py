from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(temperature=0)


# class GradeHallucinations(BaseModel):
#     """Binary score for hallucination present in generation answer."""

#     binary_score: bool = Field(
#         description="Answer is grounded in the facts, 'yes' or 'no'"
#     )


# structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
#      Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""


# system = """
# You are an expert evaluator. 
# Your task is to determine whether the LLM-generated answer is fully grounded in and supported by the retrieved facts.

# Guidelines:
# - Respond "YES" only if the answer is directly and completely supported by the provided facts.  
# - If any part of the answer includes information not present in the facts, respond "NO".  
# - If the answer is vague, contradictory, misleading, or partially unsupported, respond "NO".  
# - Be strict: prefer "NO" when in doubt.  
# - Do not use outside knowledge — only rely on the retrieved facts.  
# - Output must be exactly "YES" or "NO".
# """

class GradeHallucinations(BaseModel):
    """Evaluation of whether an answer is hallucinated or grounded in facts."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts: true for YES, false for NO."
    )
    issues: str = Field(
        description=(
            "If binary_score is NO, list which parts of the answer are not supported by the facts. "
            "If YES, return 'None'."
        )
    )

structured_llm_grader = llm.with_structured_output(GradeHallucinations)

system = """
You are an expert evaluator. 
Your task is to determine whether the LLM-generated answer is fully grounded in and supported by the retrieved facts.

Guidelines:
- Respond YES only if the answer is directly and completely supported by the provided facts.  
- If any part of the answer includes information not present in the facts, respond NO.  
- If the answer is vague, contradictory, misleading, or partially unsupported, respond NO.  
- Be strict: prefer NO when in doubt.  
- Do not use outside knowledge — only rely on the retrieved facts.  

Output format:
- binary_score: YES or NO  
- issues: If NO, clearly state which parts of the answer are hallucinated or unsupported. 
          If YES, return "None".
"""


hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n , Devices information {kg_doc} \n\n, LLM generation: {generation}"),
    ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader