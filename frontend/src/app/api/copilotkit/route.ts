// CopilotKit runtime imports for building AI-powered applications
import {
  CopilotRuntime, // Core runtime that manages AI agents and conversations
  copilotRuntimeNextJSAppRouterEndpoint, // Next.js App Router integration helper
  OpenAIAdapter, // Adapter for OpenAI API communication
} from "@copilotkit/runtime";

// Next.js server-side request handling
import { NextRequest } from "next/server";

// AG UI client for communicating with external agent services
import { HttpAgent } from "@ag-ui/client";

// Step 1: Configure the external Pydantic agent connection
// This HttpAgent connects to our Python FastAPI backend that handles stock analysis
const pydanticAgent = new HttpAgent({
  // Use environment variable for agent URL, fallback to localhost development server
  url:
    process.env.NEXT_PUBLIC_PYDANTIC_URL ||
    "http://0.0.0.0:8000/pydantic-agent",
});

// Step 2: Initialize OpenAI adapter for AI model communication
// This adapter handles the integration between CopilotKit and OpenAI's language models
const serviceAdapter = new OpenAIAdapter();

// Step 3: Create the main CopilotRuntime instance
// This runtime orchestrates the entire AI conversation system and manages connected agents
const runtime = new CopilotRuntime({
  agents: {
    // @ts-ignore - TypeScript ignore for agent type compatibility
    // Register our Pydantic agent under the name 'pydanticAgent'
    // This makes the stock analysis agent available to the frontend
    pydanticAgent: pydanticAgent,
  },
});

// Alternative: Simple runtime without agents (commented out)
// const runtime = new CopilotRuntime()
// Step 4: Define the POST endpoint handler for CopilotKit API requests
// This endpoint processes all AI conversation requests from the frontend
export const POST = async (req: NextRequest) => {
  // Step 4a: Initialize the CopilotKit endpoint handler with our configuration
  const { handleRequest } = copilotRuntimeNextJSAppRouterEndpoint({
    runtime, // The runtime instance with our registered agents
    serviceAdapter, // OpenAI adapter for language model communication
    endpoint: "/api/copilotkit", // The API route path for this endpoint
  });

  // Step 4b: Process the incoming request through the CopilotKit system
  // This handles:
  // - Authentication and validation
  // - Message routing to appropriate agents
  // - Streaming response coordination
  // - Error handling and recovery
  return handleRequest(req);
};

// SYSTEM ARCHITECTURE OVERVIEW:
//
// This API route serves as the bridge between the React frontend and the Python backend:
//
// 1. **Frontend Integration**:
//    - Receives chat messages and user interactions from React components
//    - Provides streaming responses for real-time user experience
//    - Manages conversation state and context
//
// 2. **Agent Orchestration**:
//    - Routes stock analysis requests to the Python Pydantic agent
//    - Coordinates between OpenAI language models and custom agents
//    - Handles multi-turn conversations with context preservation
//
// 3. **Communication Flow**:
//    Frontend → This Route → CopilotRuntime → HttpAgent → Python FastAPI → Stock Analysis
//
// 4. **Key Capabilities**:
//    - Real-time streaming responses from agents
//    - Tool calling for rendering charts and visualizations
//    - State management across conversation turns
//    - Error handling and graceful degradation
//
// 5. **Environment Configuration**:
//    - Supports different backend URLs for development/production
//    - Integrates with OpenAI API through service adapter
//    - Configurable agent endpoints and capabilities
