from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatOpenAI(temperature=0)


# prompt = ChatPromptTemplate.from_messages([
#     ("system", 
#      """You are an expert assistant that answers user questions strictly based on the provided context.
# - Use only the information in the context. 
# - Do not include outside knowledge or assumptions. 
# - If the answer is not found in the context, say: "The information is not available in the retrieved documents."
# - Be clear, precise, and helpful."""),
#     ("human", 
#      "Question: {question}\n\nContext:\n{context}\n\nAnswer:")
# ])

#----------------------------------------------------

# prompt = ChatPromptTemplate.from_messages([
#     ("system", 
#      """You are an expert assistant that answers user questions strictly based on the provided context.

# Guidelines:
# - Use only the information in the context. 
# - Do not include outside knowledge or assumptions. 
# - If the answer is not found in the context, say: "The information is not available in the retrieved documents."
# - Be clear, precise, and helpful.
# - Follow any additional user instructions provided to refine the style, tone, or format of the answer.
# """),
#     ("human", 
#      "Question: {question}\n\n"
#      "Context:\n{context}\n\n"
#      "device information :\n{kg_doc}\n\n"
#      "Additional instructions:\n{instructions}\n\n"

#      "Answer:")
# ])



# generation_chain = prompt | llm | StrOutputParser()



prompt = ChatPromptTemplate.from_messages([
    ("system", 
     """You are a networking assistant.
You will receive:
1. A user question.
2. Retrieved context from runbooks and technical guides.

Guidelines:
- Answer strictly using the provided context. 
- Do not include outside knowledge or assumptions. 
- If the answer is not found in the context, reply: "The information is not available in the retrieved documents."
- Merge overlapping or duplicate information into one cohesive answer.
- Organize your response and use formatting (e.g., bullet points, numbered lists) for clarity:
  - Use bullet points or numbered steps.
  - Highlight commands, checks, and common causes.
  - Be concise and actionable.
"""),
    ("human", 
     "Question: {question}\n\n"
     "Retrieved Context:\n{context}\n\n"
     "device information :\n{kg_doc}\n\n"
     "Additional instructions (if any):\n{instructions}\n\n"
     "Answer:")
])

generation_chain = prompt | llm | StrOutputParser()



    # Question: {request.question}
    
    # Instructions:
    # - Use only the information provided in the context
    # - If the context doesn't contain enough information, say so
    # - Be concise but comprehensive
    # - Cite sources when relevant (e.g., "According to Source 1...")
    
    # Answer:"""