"""
MCP Tool for Network Topology API
"""
import requests
import json
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

class NetworkTopologyTool:
    """MCP Tool for retrieving network topology information"""
    
    name = "get_network_topology"
    description = "Retrieve network topology information for a specific location"
    
    class Input(BaseModel):
        location: str = Field(description="The geographical location (e.g., Karnataka, Mumbai)")
        include_services: bool = Field(default=False, description="Whether to include service details")
        fuzzy_match: bool = Field(default=True, description="Whether to use fuzzy matching for location")
    
    class Output(BaseModel):
        success: bool
        data: Optional[Dict[Any, Any]] = None
        error: Optional[str] = None
        metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def __init__(self, base_url: str):
        self.base_url = base_url
    
    def execute(self, location: str, include_services: bool = False, fuzzy_match: bool = True):
        """Execute the network topology API call"""
        try:
            endpoint = f"{self.base_url}/api/topology/{location}"
            params = {
                "include_services": include_services,
                "fuzzy_match": fuzzy_match
            }
            headers = {"accept": "application/json"}
            
            response = requests.get(endpoint, headers=headers, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            return self.Output(
                success=True,
                data=data,
                metadata={
                    "location": location,
                    "response_time_ms": response.elapsed.total_seconds() * 1000,
                    "status_code": response.status_code
                }
            )
            
        except requests.exceptions.RequestException as e:
            return self.Output(
                success=False,
                error=f"Network topology API call failed: {str(e)}",
                metadata={"location": location}
            )
        except Exception as e:
            return self.Output(
                success=False,
                error=f"Unexpected error: {str(e)}",
                metadata={"location": location}
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Return the tool schema for LangChain integration"""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The geographical location (e.g., Karnataka, Mumbai)"
                    },
                    "include_services": {
                        "type": "boolean",
                        "description": "Whether to include service details",
                        "default": False
                    },
                    "fuzzy_match": {
                        "type": "boolean",
                        "description": "Whether to use fuzzy matching for location",
                        "default": True
                    }
                },
                "required": ["location"]
            }
        }