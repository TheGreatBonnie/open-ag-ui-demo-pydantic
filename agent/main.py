# FastAPI web framework for building the REST API server
from fastapi import FastAPI
from fastapi.responses import StreamingResponse  # For real-time streaming responses to the client

# Standard library imports for utilities
import uuid        # Generate unique identifiers for messages and runs
from typing import Any # Type hints for better code clarity
import os          # Operating system interface for environment variables
import uvicorn     # ASGI web server for running FastAPI applications
import asyncio     # Asynchronous programming for concurrent operations

# AG UI framework components for real-time agent communication
from ag_ui.core import (
    RunAgentInput,           # Input schema for agent execution requests
    StateSnapshotEvent,      # Event for sending current state to UI
    EventType,               # Enumeration of all possible event types
    RunStartedEvent,         # Event indicating agent run has started
    RunFinishedEvent,        # Event indicating agent run has completed
    TextMessageStartEvent,   # Event for beginning of text message streaming
    TextMessageEndEvent,     # Event for end of text message streaming
    TextMessageContentEvent, # Event for streaming text content chunks
    ToolCallStartEvent,      # Event for beginning of tool execution
    ToolCallEndEvent,        # Event for end of tool execution
    ToolCallArgsEvent,       # Event for streaming tool arguments
    StateDeltaEvent          # Event for incremental state updates
)

# Encoder for converting events to proper format for streaming
from ag_ui.encoder import EventEncoder

# Import our custom stock analysis workflow and components
from stock_analysis import stock_analysis_graph, AgentState, chat_node

# CopilotKit integration for state management
from copilotkit import CopilotKitState

# Initialize FastAPI application instance
app = FastAPI()



# Main API endpoint that handles stock analysis requests
@app.post("/pydantic-agent")
async def pydantic_agent(input_data: RunAgentInput):
    """
    Primary endpoint that processes stock analysis requests through a streaming response.
    This endpoint orchestrates the entire workflow from user input to final analysis results.
    
    Args:
        input_data (RunAgentInput): Contains user messages, current state, tools, and execution metadata
        
    Returns:
        StreamingResponse: Real-time stream of events showing analysis progress and results
    """
    try:
        # Step 1: Define the async generator function that will stream events to the client
        async def event_generator():
            # Step 1a: Initialize the event encoder for proper formatting
            encoder = EventEncoder()
            
            # Step 1b: Create async queue for managing events between agent and streaming response
            event_queue = asyncio.Queue()

            # Step 1c: Define callback function that the agent uses to emit real-time events
            def emit_event(event):
                """Callback function used by the agent to send events to the UI in real-time"""
                event_queue.put_nowait(event)

            # Step 1d: Generate unique identifier for message tracking
            message_id = str(uuid.uuid4())

            # Step 2: Send initial "run started" event to indicate analysis has begun
            yield encoder.encode(
                RunStartedEvent(
                    type=EventType.RUN_STARTED,
                    thread_id=input_data.thread_id,
                    run_id=input_data.run_id,
                )
            )

            # Step 3: Send current state snapshot to initialize the UI
            # This shows the user's current portfolio, cash, and investment summary
            yield encoder.encode(
                StateSnapshotEvent(
                    type=EventType.STATE_SNAPSHOT, 
                    snapshot={
                        "available_cash": input_data.state["available_cash"],        # Current wallet balance
                        "investment_summary" : input_data.state["investment_summary"], # Previous analysis results
                        "investment_portfolio" : input_data.state["investment_portfolio"], # Current holdings
                        "tool_logs" : []  # Start with empty logs (will be populated during analysis)
                    }
                )
            )
            # Step 4: Initialize the agent state with all necessary data
            # This state object will be passed through all nodes in the workflow
            state = AgentState(
                tools=input_data.tools,                                    # Available AI tools
                messages=input_data.messages,                              # Conversation history
                be_stock_data=None,                                       # Will hold stock price data
                be_arguments=None,                                        # Will hold extracted parameters
                available_cash=input_data.state["available_cash"],        # User's available funds
                investment_portfolio=input_data.state["investment_portfolio"], # Current holdings
                tool_logs=[],                                             # Activity logs for UI
                investment_summary = input_data.state["investment_summary"], # Previous results
                emit_event=emit_event                                     # Callback for real-time updates
            )
            
            # Step 5: Start the stock analysis workflow asynchronously
            # This creates a task that runs the entire analysis graph in the background
            agent_task = asyncio.create_task(
                stock_analysis_graph.run(start_node=chat_node(), state=state)
            )
            
            # Step 6: Event streaming loop - relay events from agent to client in real-time
            while True:
                try:
                    # Step 6a: Try to get an event from the queue with a short timeout
                    event = await asyncio.wait_for(event_queue.get(), timeout=0.1)
                    # Step 6b: Encode and yield the event to the streaming response
                    yield encoder.encode(event)
                except asyncio.TimeoutError:
                    # Step 6c: No event received - check if the agent workflow is complete
                    if agent_task.done():
                        break  # Exit the loop when analysis is finished

            # Step 7: Clear tool logs after analysis is complete
            # This cleanup ensures the UI doesn't show stale processing indicators
            yield encoder.encode(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "replace",
                        "path": "/tool_logs",
                        "value": []
                    }
                ]
            )
            )
            
            # Step 8: Handle the final message from the agent workflow
            # The workflow can end with either a tool call (for rendering charts) or text response
            if state.messages[-1].role == "assistant":
                
                # Step 8a: TOOL CALL PATH - Agent wants to render charts/visualizations
                if state.messages[-1].tool_calls:
                    # Step 8a-i: Send tool call start event
                    yield encoder.encode(
                        ToolCallStartEvent(
                            type=EventType.TOOL_CALL_START,
                            tool_call_id=state.messages[-1].tool_calls[0].id,
                            toolCallName=state.messages[-1]
                            .tool_calls[0]
                            .function.name,
                        )
                    )

                    # Step 8a-ii: Send tool call arguments (contains all the analysis data)
                    yield encoder.encode(
                        ToolCallArgsEvent(
                            type=EventType.TOOL_CALL_ARGS,
                            tool_call_id=state.messages[-1].tool_calls[0].id,
                            delta=state.messages[-1]
                            .tool_calls[0]
                            .function.arguments,
                        )
                    )

                    # Step 8a-iii: Send tool call end event
                    yield encoder.encode(
                        ToolCallEndEvent(
                            type=EventType.TOOL_CALL_END,
                            tool_call_id=state.messages[-1].tool_calls[0].id,
                        )
                    )
                else:
                    # Step 8b: TEXT MESSAGE PATH - Agent wants to send a text response
                    # This happens when the query doesn't require investment analysis
                    
                    # Step 8b-i: Send text message start event
                    yield encoder.encode(
                        TextMessageStartEvent(
                            type=EventType.TEXT_MESSAGE_START,
                            message_id=message_id,
                            role="assistant",
                        )
                    )

                    # Step 8b-ii: Stream the message content
                    # Only send content event if content is not empty
                    if state.messages[-1].content:
                        content = state.messages[-1].content
                        
                        # Step 8b-iii: Split content into chunks for smooth streaming effect
                        n_parts = 100  # Number of chunks to create
                        part_length = max(1, len(content) // n_parts)
                        parts = [content[i:i+part_length] for i in range(0, len(content), part_length)]
                        
                        # Step 8b-iv: Handle edge case where splitting creates too many parts
                        if len(parts) > n_parts:
                            parts = parts[:n_parts-1] + [''.join(parts[n_parts-1:])]
                        
                        # Step 8b-v: Stream each part with a small delay for typing effect
                        for part in parts:
                            yield encoder.encode(
                                TextMessageContentEvent(
                                    type=EventType.TEXT_MESSAGE_CONTENT,
                                    message_id=message_id,
                                    delta=part,
                                )
                            )
                            await asyncio.sleep(0.05)  # Small delay for realistic typing speed
                    else:
                        # Step 8b-vi: Handle empty content with error message
                        yield encoder.encode(
                            TextMessageContentEvent(
                                type=EventType.TEXT_MESSAGE_CONTENT,
                                message_id=message_id,
                                delta="Something went wrong! Please try again.",
                            )
                        )
                    
                    # Step 8b-vii: Send text message end event
                    yield encoder.encode(
                        TextMessageEndEvent(
                            type=EventType.TEXT_MESSAGE_END,
                            message_id=message_id,
                        )
                    )

            # Step 9: Send final "run finished" event to indicate completion
            yield encoder.encode(
                RunFinishedEvent(
                    type=EventType.RUN_FINISHED,
                    thread_id=input_data.thread_id,
                    run_id=input_data.run_id,
                )
            )

    # Step 10: Handle any unexpected errors gracefully
    except Exception as e:
        print(e)  # Log the error for debugging

    # Step 11: Return the streaming response to the client
    # This creates an HTTP streaming response that sends events in real-time
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# Application entry point and server configuration
def main():
    """
    Main function that configures and starts the FastAPI server.
    
    This function:
    1. Reads the port from environment variables (defaults to 8000)
    2. Configures uvicorn server with appropriate settings
    3. Starts the server with hot reload enabled for development
    """
    # Step 1: Get port from environment variable or use default
    port = int(os.getenv("PORT", "8000"))
    
    # Step 2: Start the uvicorn ASGI server
    uvicorn.run(
        "main:app",        # Module and app instance to run
        host="0.0.0.0",    # Listen on all network interfaces
        port=port,         # Port from environment or default
        reload=True,       # Enable hot reload for development
    )


# Script execution entry point
if __name__ == "__main__":
    """
    Entry point when the script is run directly.
    This allows the server to be started with: python main.py
    """
    main()


# OVERALL ARCHITECTURE SUMMARY:
# 
# This FastAPI application serves as the backend API for a real-time stock analysis system.
# It orchestrates the following key components:
#
# 1. **HTTP Endpoint (/pydantic-agent)**:
#    - Receives investment analysis requests from the frontend
#    - Returns streaming responses for real-time user feedback
#
# 2. **Event Streaming System**:
#    - Uses Server-Sent Events (SSE) for real-time communication
#    - Streams progress updates, state changes, and results to the client
#    - Handles both tool calls (for visualizations) and text responses
#
# 3. **Workflow Orchestration**:
#    - Integrates with the stock_analysis_graph workflow
#    - Manages state between different analysis nodes
#    - Provides real-time feedback during long-running operations
#
# 4. **State Management**:
#    - Maintains user portfolio, cash balance, and analysis history
#    - Provides state snapshots to initialize the UI
#    - Handles incremental state updates during analysis
#
# 5. **Error Handling & Resilience**:
#    - Gracefully handles workflow errors
#    - Provides fallback responses for failed operations
#    - Maintains streaming connection stability
#
# The system enables users to interact with an AI agent that can:
# - Analyze investment strategies using historical data
# - Compare portfolio performance against benchmarks
# - Generate market insights and recommendations
# - Provide real-time feedback during analysis
