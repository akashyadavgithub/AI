# from dotenv import load_dotenv

# load_dotenv()

# from graph.graph import app,normalize_user_response
# from langgraph.types import interrupt, Command

# if __name__ == "__main__":

#     # print(app.invoke(input={"question": "What are AI use cases in finance and healthcare?"}))
#     thread_config = {"configurable": {"thread_id": "1234"}}

#     raw_state = app.invoke(Command(resume=True), config=thread_config,input={"question": "Who is the president of the United States?"},)
#     user_response = normalize_user_response(raw_state)

#     print(user_response)  

# import traceback
# from graph.graph import app, normalize_user_response
# from dotenv import load_dotenv
# from langgraph.types import interrupt, Command

# load_dotenv()


# if __name__ == "__main__":
#     try:
#         thread_config = {"configurable": {"thread_id": "1234"}}

#         raw_state = app.invoke(
#             config=thread_config,
#             input={"question": "What are AI use cases in finance and healthcare?"},
#         )
#         user_response = normalize_user_response(raw_state)
#         print(user_response)
#     except Exception:
#         print("An error occurred:")
#         traceback.print_exc()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import traceback

from graph.graph import app, normalize_user_response
from dotenv import load_dotenv

load_dotenv()

# Initialize FastAPI
api = FastAPI(title="AI RAG Workflow API", version="1.0")

# Request schema
class QueryRequest(BaseModel):
    question: str

# Response schema
class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]


@api.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Ask a question and get a grounded answer with sources.
    """
    try:
        thread_config = {"configurable": {"thread_id": "1234"}}

        raw_state = app.invoke(
            config=thread_config,
            input={"question": request.question},
        )

        user_response = normalize_user_response(raw_state)
        return QueryResponse(**user_response)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# Optional health check
@api.get("/health")
async def health_check():
    return {"status": "ok"}






