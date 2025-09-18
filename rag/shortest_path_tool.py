"""
MCP Tool for Shortest Path API
"""
import requests
import json
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

class PathConstraints(BaseModel):
    """Path constraints for shortest path calculation"""
    avoid_nodes: List[str] = Field(default_factory=list, description="Node IDs to avoid")
    avoid_links: List[str] = Field(default_factory=list, description="Link IDs to avoid")
    max_latency: float = Field(default=0, description="Maximum acceptable latency")
    min_bandwidth: float = Field(default=0, description="Minimum required bandwidth")
    max_hops: int = Field(default=0, description="Maximum number of hops")
    prefer_link_types: List[str] = Field(default_factory=list, description="Preferred link types")
    require_link_types: List[str] = Field(default_factory=list, description="Required link types")

class ShortestPathTool:
    """MCP Tool for finding shortest paths between network devices"""
    
    name = "get_shortest_path"
    description = "Find the shortest network path between two devices"
    
    class Input(BaseModel):
        source: str = Field(description="Source device ID")
        target: str = Field(description="Target device ID")
        metric: str = Field(default="ospf_cost", description="Metric to optimize (ospf_cost, isis_cost, latency, bandwidth)")
        constraints: Optional[PathConstraints] = Field(default=None, description="Path constraints")
    
    class Output(BaseModel):
        success: bool
        data: Optional[Dict[Any, Any]] = None
        error: Optional[str] = None
        metadata: Dict[str, Any] = Field(default_factory=dict)
    
    def __init__(self, base_url: str):
        self.base_url = base_url
    
    def execute(self, source: str, target: str, metric: str = "ospf_cost", 
                constraints: Optional[PathConstraints] = None):
        """Execute the shortest path API call"""
        try:
            endpoint = f"{self.base_url}/api/paths/shortest"
            headers = {
                "accept": "application/json",
                "Content-Type": "application/json"
            }
            
            # Default constraints if none provided
            if constraints is None:
                constraints = PathConstraints()
            
            payload = {
                "source": source,
                "target": target,
                "metric": metric,
                "constraints": constraints.dict()
            }
            
            response = requests.post(endpoint, headers=headers, 
                                   data=json.dumps(payload), timeout=30)
            response.raise_for_status()
            
            data = response.json()
            return self.Output(
                success=True,
                data=data,
                metadata={
                    "source": source,
                    "target": target,
                    "metric": metric,
                    "response_time_ms": response.elapsed.total_seconds() * 1000,
                    "status_code": response.status_code
                }
            )
            
        except requests.exceptions.RequestException as e:
            return self.Output(
                success=False,
                error=f"Shortest path API call failed: {str(e)}",
                metadata={"source": source, "target": target}
            )
        except Exception as e:
            return self.Output(
                success=False,
                error=f"Unexpected error: {str(e)}",
                metadata={"source": source, "target": target}
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Return the tool schema for LangChain integration"""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source device ID"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target device ID"
                    },
                    "metric": {
                        "type": "string",
                        "description": "Metric to optimize",
                        "enum": ["ospf_cost", "isis_cost", "latency", "bandwidth"],
                        "default": "ospf_cost"
                    },
                    "constraints": {
                        "type": "object",
                        "description": "Path constraints",
                        "properties": {
                            "avoid_nodes": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Node IDs to avoid"
                            },
                            "avoid_links": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Link IDs to avoid"
                            },
                            "max_latency": {
                                "type": "number",
                                "description": "Maximum acceptable latency"
                            },
                            "min_bandwidth": {
                                "type": "number",
                                "description": "Minimum required bandwidth"
                            },
                            "max_hops": {
                                "type": "integer",
                                "description": "Maximum number of hops"
                            },
                            "prefer_link_types": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Preferred link types"
                            },
                            "require_link_types": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Required link types"
                            }
                        }
                    }
                },
                "required": ["source", "target"]
            }
        }