import os
from dotenv import load_dotenv
from langchain_kg_agent import NetworkAnalysisAgent
# import requests # Uncomment and install 'requests' if you want to make actual HTTP calls

# Load environment variables (if not already loaded by agent_service)
load_dotenv()

# Global agent instance for lazy initialization and reuse
_agent_instance = None

def _get_agent_instance():
    """Lazily initializes and returns the NetworkAnalysisAgent instance."""
    global _agent_instance
    if _agent_instance is None:
        try:
            _agent_instance = NetworkAnalysisAgent()
        except ValueError as e:
            # Only print critical initialization errors
            print(f"Error initializing NetworkAnalysisAgent: {e}")
            _agent_instance = None
        except Exception as e:
            print(f"An unexpected error occurred during agent initialization: {e}")
            _agent_instance = None
    return _agent_instance


def process_query_for_kg(user_query) -> str:
    """
    Fetches the user query from an external API, processes it using the
    NetworkAnalysisAgent, and returns the agent's response.
    
    This function acts as the entry point for the next part of your flow.
    """
    # user_query = api_Call_query()


    agent = _get_agent_instance()
    if agent:
        return agent.query(user_query)
    else:
        return "❌ Agent is not initialized. Please check configuration."
    
# if __name__ == "__main__":
#     print("Starting query processing...")
#     response = process_query_for_kg(user_query="Show me the devices in Jammu")
#     print("\n--- Agent's Final Response ---")
#     print(response)
#     print("--- End ---")