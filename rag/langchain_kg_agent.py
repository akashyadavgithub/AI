# agent_service.py
import os
import json
import sys
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO) # Set default logging level
# Check if a handler is already added to prevent duplicate logs in some environments
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout) # Output to console
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# Load environment variables from .env file
load_dotenv()

try:
    # Use the modern, model-agnostic tool calling agent
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain.tools import StructuredTool
    # Import only OpenAI model class
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder # Import MessagesPlaceholder
    from langchain.memory import ConversationBufferMemory
except ImportError as e:
    logger.error(f"❌ Missing required packages. Please install: pip install -r requirements.txt")
    logger.error(f"Import error: {e}")
    sys.exit(1)

# Import our MCP tools
try:
    from topology_tool import NetworkTopologyTool
    from shortest_path_tool import ShortestPathTool, PathConstraints
except ImportError as e:
    logger.error(f"❌ Error importing custom tools: {e}")
    logger.error("Make sure network_topology_tool.py and shortest_path_tool.py are in the same directory")
    sys.exit(1)

class NetworkAnalysisAgent:
    """LangChain agent with network analysis capabilities, powered by OpenAI"""
    
    def __init__(self, openai_api_key: str = None, base_url: str = None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not self.openai_api_key:
            raise ValueError("OpenAI API key is required")
        
        self.base_url = base_url or os.getenv(
            "NETWORK_API_BASE_URL",
            "http://k8s-kgupdate-kgupdate-470601d36a-b011d5bdd9adc91b.elb.ap-southeast-1.amazonaws.com"
        )
        
        # Initialize LLM (OpenAI only)
        self.llm = ChatOpenAI(
            temperature=0.1,
            model="gpt-4o-mini", # Or "gpt-3.5-turbo", etc.
            openai_api_key=self.openai_api_key,
            max_tokens=2000,
            request_timeout=30
        )

        # Initialize tools
        self.topology_tool = NetworkTopologyTool(self.base_url)
        self.path_tool = ShortestPathTool(self.base_url)
        
        # Create LangChain tools
        self.tools = self._create_langchain_tools()
        
        # Create agent
        self.agent = self._create_agent()
        
        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output"  
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=False, # Keep verbose False for minimal prints
            handle_parsing_errors=True,
            max_iterations=5,
            return_intermediate_steps=True # <--- IMPORTANT: This makes intermediate_steps available
        )
        
        # Only startup message
        logger.info("🎯 KG process started!")
    
    def _extract_devices_from_topology(self, topology_data: Dict[Any, Any]) -> List[Dict[str, Any]]:
        """Extract device information from topology data"""
        devices = []
        if not topology_data:
            return devices
        
        if 'devices' in topology_data:
            for dev in topology_data['devices']:
                if isinstance(dev, dict):
                    device_info = {
                        'id': dev.get('id', dev.get('device_id', dev.get('name', 'unknown'))),
                        'name': dev.get('name', dev.get('hostname', '')),
                        'type': dev.get('type', dev.get('device_type', 'unknown')),
                        'status': dev.get('status', 'unknown')
                    }
                    devices.append(device_info)
        
        elif 'nodes' in topology_data:
            for node in topology_data['nodes']:
                if isinstance(node, dict):
                    device_info = {
                        'id': node.get('id', node.get('node_id', node.get('name', 'unknown'))),
                        'name': node.get('name', node.get('hostname', '')),
                        'type': node.get('type', node.get('node_type', 'unknown')),
                        'status': node.get('status', 'unknown')
                    }
                    devices.append(device_info)
        
        if not devices and isinstance(topology_data, dict):
            for key, value in topology_data.items():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict) and ('id' in item or 'device_id' in item):
                            device_info = {
                                'id': item.get('id', item.get('device_id', 'unknown')),
                                'name': item.get('name', ''),
                                'type': item.get('type', 'unknown'),
                                'status': item.get('status', 'unknown')
                            }
                            devices.append(device_info)
        
        return devices
    
    def _create_langchain_tools(self) -> List[StructuredTool]:
        """Create LangChain StructuredTool objects from MCP tools"""
        
        def topology_wrapper(location: str, include_services: bool = False, fuzzy_match: bool = True) -> str:
            """Get topology and return structured data for LLM"""
            result = self.topology_tool.execute(location, include_services, fuzzy_match)
            
            if result.success:
                devices = self._extract_devices_from_topology(result.data)
                
                response_data = {
                    "status": "success",
                    "location": location,
                    "devices_found": len(devices),
                    "devices": devices,
                    "metadata": {
                        "response_time_ms": result.metadata.get("response_time_ms", 0),
                        "api_url": f"{self.base_url}/api/topology/{location}"
                    },
                    "raw_data": result.data
                }
                
                return json.dumps(response_data, indent=2)
            else:
                error_data = {
                    "status": "error",
                    "location": location,
                    "error": result.error,
                    "metadata": result.metadata
                }
                logger.error(f"Topology tool error for location '{location}': {result.error}")
                return json.dumps(error_data, indent=2)
        
        def path_wrapper(source: str, target: str, metric: str = "ospf_cost") -> str:
            """Find path between devices and return structured data for LLM"""
            result = self.path_tool.execute(source, target, metric)
            
            if result.success:
                path_info = {}
                if result.data and 'paths' in result.data and result.data['paths']:
                    path = result.data['paths'][0]
                    path_info = {
                        "path_found": True,
                        "total_cost": path.get('total_cost', 0),
                        "hop_count": path.get('hop_count', 0),
                        "nodes": path.get('nodes', []),
                        "links": path.get('links', []),
                        "metrics": path.get('metrics', {}),
                        "computation_time_ms": path.get('computation_time_ms', 0)
                    }
                
                response_data = {
                    "status": "success",
                    "source": source,
                    "target": target,
                    "metric": metric,
                    "path_info": path_info,
                    "metadata": {
                        "response_time_ms": result.metadata.get("response_time_ms", 0),
                        "api_url": f"{self.base_url}/api/paths/shortest"
                    },
                    "raw_data": result.data
                }
                
                return json.dumps(response_data, indent=2)
            else:
                error_data = {
                    "status": "error",
                    "source": source,
                    "target": target,
                    "error": result.error,
                    "suggestion": "Make sure both source and target are valid device IDs (like dev_ka_p1, dev_1ae860a4), not location names.",
                    "metadata": result.metadata
                }
                logger.error(f"Path tool error for source '{source}' to target '{target}': {result.error}")
                return json.dumps(error_data, indent=2)
        
        def smart_path_finder(source_location: str, target_location: str, metric: str = "ospf_cost") -> str:
            """Find path between locations by discovering devices"""
            
            source_result = self.topology_tool.execute(source_location, fuzzy_match=True)
            target_result = self.topology_tool.execute(target_location, fuzzy_match=True)
            
            response_data = {
                "status": "processing",
                "source_location": source_location,
                "target_location": target_location,
                "metric": metric,
                "source_topology": {},
                "target_topology": {},
                "path_analysis": {}
            }
            
            if source_result.success:
                source_devices = self._extract_devices_from_topology(source_result.data)
                response_data["source_topology"] = {
                    "status": "success",
                    "devices_found": len(source_devices),
                    "devices": source_devices
                }
            else:
                response_data["source_topology"] = {
                    "status": "error",
                    "error": source_result.error
                }
                response_data["status"] = "error"
                logger.error(f"Smart path finder: Failed to get topology for source location '{source_location}': {source_result.error}")
                return json.dumps(response_data, indent=2)
            
            if target_result.success:
                target_devices = self._extract_devices_from_topology(target_result.data)
                response_data["target_topology"] = {
                    "status": "success",
                    "devices_found": len(target_devices),
                    "devices": target_devices
                }
            else:
                response_data["target_topology"] = {
                    "status": "error",
                    "error": target_result.error
                }
                response_data["status"] = "error"
                logger.error(f"Smart path finder: Failed to get topology for target location '{target_location}': {target_result.error}")
                return json.dumps(response_data, indent=2)
            
            if source_devices and target_devices:
                source_device = source_devices[0]['id']
                target_device = target_devices[0]['id']
                
                path_result = self.path_tool.execute(source_device, target_device, metric)
                
                if path_result.success:
                    path_info = {}
                    if path_result.data and 'paths' in path_result.data and path_result.data['paths']:
                        path = path_result.data['paths'][0]
                        path_info = {
                            "path_found": True,
                            "source_device": source_device,
                            "target_device": target_device,
                            "total_cost": path.get('total_cost', 0),
                            "hop_count": path.get('hop_count', 0),
                            "nodes": path.get('nodes', []),
                            "links": path.get('links', []),
                            "metrics": path.get('metrics', {}),
                            "computation_time_ms": path.get('computation_time_ms', 0)
                        }
                    
                    response_data["path_analysis"] = {
                        "status": "success",
                        "path_info": path_info,
                        "raw_path_data": path_result.data
                    }
                    response_data["status"] = "success"
                else:
                    response_data["path_analysis"] = {
                        "status": "error",
                        "source_device": source_device,
                        "target_device": target_device,
                        "error": path_result.error,
                        "alternative_devices": {
                            "source_options": [dev['id'] for dev in source_devices[:3]],
                            "target_options": [dev['id'] for dev in target_devices[:3]]
                        }
                    }
                    response_data["status"] = "partial_success"
                    logger.error(f"Smart path finder: Path tool error between '{source_device}' and '{target_device}': {path_result.error}")
            else:
                response_data["path_analysis"] = {
                    "status": "error",
                    "error": "No suitable devices found in one or both locations"
                }
                response_data["status"] = "error"
                logger.error(f"Smart path finder: No suitable devices found for path between '{source_location}' and '{target_location}'.")
            
            return json.dumps(response_data, indent=2)
        
        return [
            StructuredTool.from_function(
                func=topology_wrapper,
                name="get_network_topology",
                description="Get network topology information for a specific location like Karnataka, Mumbai, Delhi etc. Returns structured data about devices in that location.",
            ),
            StructuredTool.from_function(
                func=path_wrapper,
                name="get_shortest_path",
                description="Find shortest path between two network devices using their device IDs (like dev_ka_p1, dev_1ae860a4). Returns detailed path information.",
            ),
            StructuredTool.from_function(
                func=smart_path_finder,
                name="find_path_between_locations",
                description="Intelligently find path between two locations by first discovering available devices in each location, then finding the optimal path between them.",
            )
        ]
    
    def _create_agent(self):
        """Create the LangChain agent using the configured LLM and tool calling."""
        
        system_message = """You are CircuIT, Cisco's specialized network analysis AI assistant, powered by OpenAI. You provide beautiful, well-formatted responses about network topology and path analysis.

## Your Capabilities:
1. **Network Topology Analysis**: Analyze network infrastructure for specific locations
2. **Device Path Analysis**: Find optimal paths between specific network devices  
3. **Location-to-Location Path Finding**: Intelligently discover devices and find paths between locations

## Response Guidelines:
- **Format responses beautifully** with clear headings, bullet points, and tables where appropriate
- **Explain technical details** in an accessible way for both technical and non-technical users
- **Highlight key metrics** like costs, hop counts, latency, and bandwidth
- **Provide actionable insights** and recommendations when relevant
- **Use emojis appropriately** to make responses more engaging (🌐 for networks, 🛤️ for paths, ⚡ for performance, etc.)

## Tool Usage Strategy:
- **Location queries** (like "Karnataka topology"): Use `get_network_topology`
- **Device-to-device paths** (like "dev_ka_p1 to dev_1ae860a4"): Use `get_shortest_path`  
- **Location-to-location paths** (like "Jammu to Karnataka"): Use `find_path_between_locations`

## Response Structure:
When presenting results, organize information as:
1. **Summary** - Quick overview of what was found
2. **Key Details** - Important metrics and findings
3. **Technical Details** - Deeper technical information if relevant
4. **Recommendations** - Suggestions for optimization or alternatives

## Data Interpretation:
- Parse JSON responses from tools and present them in human-readable format
- Convert technical metrics to business impact when possible
- Explain what different path metrics mean for network performance
- Suggest alternatives if primary path has issues

Remember: Your goal is to make complex network data understandable and actionable for users!
"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        return create_tool_calling_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
    
    def query(self, user_input: str) -> str:
        """Process user query and return response"""
        try:
            response = self.agent_executor.invoke({"input": user_input})
            
            # Check if any tools were used by inspecting intermediate_steps
            if not response.get("intermediate_steps"):
                # If intermediate_steps is empty, no tools were invoked.
                # This means the LLM tried to answer directly or couldn't find a tool.
                return "No relevant KG data can be fetched here."
            else:
                # If tools were used, return the LLM's final output based on tool results.
                return response["output"]
        except Exception as e:
            logger.error(f"❌ Error processing user query: '{user_input}'. Exception: {e}", exc_info=True)
            return f"❌ I encountered an error processing your request: {str(e)}. Please try rephrasing your question or check if the network APIs are accessible."