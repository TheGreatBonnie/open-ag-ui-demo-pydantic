# Import statements for future annotations compatibility
from __future__ import annotations

# Import core dependencies for LangChain and AG UI framework
from langchain_core.runnables import RunnableConfig
from ag_ui.core import StateDeltaEvent, EventType  # For real-time UI state updates
from ag_ui.core.types import AssistantMessage, ToolMessage  # Message type definitions

# Data structure and graph framework imports
from dataclasses import dataclass
from pydantic_graph import BaseNode, End, Graph, GraphRunContext  # Graph execution framework

# Financial data and AI model imports
import yfinance as yf  # Yahoo Finance API for stock data
from copilotkit import CopilotKitState  # CopilotKit state management
from langchain.chat_models import init_chat_model  # LangChain model initialization

# Utility imports
from dotenv import load_dotenv  # Environment variable loading
import json  # JSON data handling
import numpy as np  # Numerical computations
import pandas as pd  # Data manipulation and analysis
import asyncio  # Asynchronous programming
from prompts import system_prompt, insights_prompt  # Custom prompt templates
from datetime import datetime  # Date and time handling
from typing import Any, Callable  # Type hints
import uuid  # Unique identifier generation
from openai import OpenAI  # OpenAI API client
import os  # Operating system interface

# Load environment variables from .env file (API keys, etc.)
load_dotenv()


class AgentState(CopilotKitState):
    """
    This is the state of the agent - defines the data structure that holds
    all information needed throughout the stock analysis workflow.
    It extends CopilotKitState to integrate with the CopilotKit framework.
    """


# Helper function to convert OpenAI tool calls to the format expected by the system
def convert_tool_call(tc):
    """
    Converts an OpenAI tool call object into a standardized dictionary format.
    This ensures compatibility between OpenAI's response format and our internal messaging system.
    
    Args:
        tc: Tool call object from OpenAI response
    Returns:
        dict: Formatted tool call with id, type, and function details
    """
    return {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.function.name,
            "arguments": tc.function.arguments,
        },
    }


# Helper function to convert tool calls for model processing
def convert_tool_call_for_model(tc):
    """
    Converts a tool call to the format required for model input.
    Parses JSON arguments and structures the data for model consumption.
    
    Args:
        tc: Tool call object to convert
    Returns:
        dict: Model-ready tool call format with parsed arguments
    """
    return {
        "id": tc.id,
        "name": tc.function.name,
        "args": json.loads(tc.function.arguments),
    }


# Tool definition for extracting investment data from user prompts
# This defines the schema for the AI to understand what information to extract from user requests
extract_relevant_data_from_user_prompt = {
    "type": "function",
    "function": {
        "name": "extract_relevant_data_from_user_prompt",
        "description": "Gets the data like ticker symbols, amount of dollars to be invested, interval of investment.",
        "parameters": {
            "type": "object",
            "properties": {
                # Stock symbols to analyze (e.g., ['AAPL', 'GOOGL', 'MSFT'])
                "ticker_symbols": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "description": "A stock ticker symbol, e.g. 'AAPL', 'GOOGL'.",
                    },
                    "description": "A list of stock ticker symbols, e.g. ['AAPL', 'GOOGL'].",
                },
                # Date when the investment should start
                "investment_date": {
                    "type": "string",
                    "description": "The date of investment, e.g. '2023-01-01'.",
                },
                # Amount to invest per ticker (can be different amounts for different stocks)
                "amount_of_dollars_to_be_invested": {
                    "type": "array",
                    "items": {
                        "type": "number",
                        "description": "The amount of dollars to be invested, e.g. 10000.",
                    },
                    "description": "The amount of dollars to be invested, e.g. [10000, 20000, 30000].",
                },
                # Investment frequency (single purchase or regular intervals)
                "interval_of_investment": {
                    "type": "string",
                    "description": "The interval of investment, e.g. '1d', '5d', '1mo', '3mo', '6mo', '1y'. If the user did not specify the interval, then assume it as 'single_shot'.",
                },
                # Whether to add to existing portfolio or create sandbox simulation
                "to_be_added_in_portfolio": {
                    "type": "boolean",
                    "description": "True if the user wants to add it to the current portfolio, false for the sandbox portfolio.",
                },
            },
            "required": [
                "ticker_symbols",
                "investment_date",
                "amount_of_dollars_to_be_invested",
                "to_be_added_in_portfolio",
            ],
        },
    },
}


# Tool definition for generating market insights about stocks/portfolios
# This defines the structure for AI-generated bullish and bearish analysis
generate_insights = {
    "type": "function",
    "function": {
        "name": "generate_insights",
        "description": "Generate positive (bull) and negative (bear) insights for a stock or portfolio.",
        "parameters": {
            "type": "object",
            "properties": {
                # Positive market outlook and opportunities
                "bullInsights": {
                    "type": "array",
                    "description": "A list of positive insights (bull case) for the stock or portfolio.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Short title for the positive insight.",
                            },
                            "description": {
                                "type": "string",
                                "description": "Detailed description of the positive insight.",
                            },
                            "emoji": {
                                "type": "string",
                                "description": "Emoji representing the positive insight.",
                            },
                        },
                        "required": ["title", "description", "emoji"],
                    },
                },
                # Negative market outlook and risks
                "bearInsights": {
                    "type": "array",
                    "description": "A list of negative insights (bear case) for the stock or portfolio.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Short title for the negative insight.",
                            },
                            "description": {
                                "type": "string",
                                "description": "Detailed description of the negative insight.",
                            },
                            "emoji": {
                                "type": "string",
                                "description": "Emoji representing the negative insight.",
                            },
                        },
                        "required": ["title", "description", "emoji"],
                    },
                },
            },
            "required": ["bullInsights", "bearInsights"],
        },
    },
}

# Define the main state structure that will be passed between all nodes in the workflow
@dataclass
class AgentState:
    """
    Complete state object that contains all data needed throughout the stock analysis workflow.
    This state is passed between nodes and maintains the current status of the analysis.
    """
    tools: list              # Available AI tools for the agent to use
    messages: list           # Conversation history with user and AI responses
    be_stock_data: Any       # Backend stock price data (pandas DataFrame)
    be_arguments: dict       # Parsed arguments from user input (tickers, amounts, dates, etc.)
    available_cash: int      # Current available cash in the portfolio
    investment_summary: dict # Complete summary of investment results and calculations
    investment_portfolio: list # Current portfolio holdings
    tool_logs: list          # Log of all tool executions for UI display
    emit_event: Callable[[StateDeltaEvent], None]  # Function to emit real-time UI updates


# First node in the workflow: Analyze user input and extract investment parameters
@dataclass 
class chat_node(BaseNode[AgentState]):
    """
    Initial node that processes user queries and extracts relevant investment parameters.
    Uses OpenAI to understand user intent and extract structured data from natural language.
    """
    
    async def run(self, ctx: GraphRunContext[AgentState]) -> End | simulation_node:
        # Step 1: Create a unique ID for this operation and log it
        tool_log_id = str(uuid.uuid4())
        ctx.state.tool_logs.append(
            {
                "id": tool_log_id,
                "message": "Analyzing user query",
                "status": "processing",
            }
        )
        
        # Step 2: Emit real-time event to update the UI with current status
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "add",
                        "path": "/tool_logs/-",
                        "value": {
                            "message": "Analyzing user query",
                            "status": "processing",
                            "id": tool_log_id,
                        },
                    }
                ],
            )
        )
        await asyncio.sleep(0)  # Yield control to allow UI updates
        
        # Step 3: Initialize OpenAI client for natural language processing
        model = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        # Step 4: Prepare the system prompt with current portfolio data
        # Replace placeholder in system prompt with actual portfolio information
        ctx.state.messages[0].content = system_prompt.replace("{PORTFOLIO_DATA_PLACEHOLDER}",json.dumps(ctx.state.investment_portfolio))
        
        # Step 5: Send user query to OpenAI with tool for extracting investment parameters
        response = model.chat.completions.create(
            model="gpt-4.1-mini",
            messages= ctx.state.messages,
            tools=[extract_relevant_data_from_user_prompt]  # Tool to extract ticker, amount, date, etc.
        )
        
        # Step 6: Check if AI decided to use the extraction tool
        if response.choices[0].finish_reason == "tool_calls":
            # Step 6a: AI used the tool - convert tool calls to our format
            tool_calls = [
                convert_tool_call(tc)
                for tc in response.choices[0].message.tool_calls
            ]
            
            # Step 6b: Create assistant message with the tool calls
            a_message = AssistantMessage(
                role="assistant", tool_calls=tool_calls, id=response.id
            )
            ctx.state.messages.append(a_message)
            
            # Step 6c: Update UI to show analysis is complete
            index = len(ctx.state.tool_logs) - 1
            ctx.state.emit_event(
                StateDeltaEvent(
                    type=EventType.STATE_DELTA,
                    delta=[
                        {
                            "op": "replace",
                            "path": f"/tool_logs/{index}/status",
                            "value": "completed",
                        }
                    ],
                )
            )
            await asyncio.sleep(0)
            
            # Step 6d: Move to next node to gather stock data
            return simulation_node()
        else:
            # Step 7: AI provided direct response without using tools
            # This happens when the query doesn't require investment analysis
            a_message = AssistantMessage(
                id=response.id,
                content=response.choices[0].message.content,
                role="assistant",
            )
            ctx.state.messages.append(a_message)
            
            # Step 7a: Update UI and end the workflow
            index = len(ctx.state.tool_logs) - 1
            ctx.state.emit_event(
                StateDeltaEvent(
                    type=EventType.STATE_DELTA,
                    delta=[
                        {
                            "op": "replace",
                            "path": f"/tool_logs/{index}/status",
                            "value": "completed",
                        }
                    ],
                )
            )
            await asyncio.sleep(0)
            return End(ctx)  # End workflow since no investment analysis needed
        
        
# Second node in the workflow: Fetch historical stock data for analysis        
class simulation_node(BaseNode[AgentState]):
    """
    Fetches historical stock price data using Yahoo Finance API.
    Determines appropriate time periods and processes the extracted investment parameters.
    """
    
    async def run(self, ctx: GraphRunContext[AgentState]) -> cash_allocation_node:
        # Step 1: Start new operation and log it for UI
        tool_log_id = str(uuid.uuid4())
        ctx.state.tool_logs.append(
            {
                "id": tool_log_id,
                "message": "Gathering stock data",
                "status": "processing",
            }
        )
        
        # Step 2: Emit real-time event to update UI
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "add",
                        "path": "/tool_logs/-",
                        "value": {
                            "message": "Gathering stock data",
                            "status": "processing",
                            "id": tool_log_id,
                        },
                    }
                ],
            )
        )
        await asyncio.sleep(0)

        # Step 3: Extract the investment parameters from the previous node's tool call
        arguments = json.loads(ctx.state.messages[-1].tool_calls[0].function.arguments)
        
        # Step 4: Create portfolio structure and update UI in real-time
        ctx.state.investment_portfolio = json.dumps(
            [
                {
                    "ticker": ticker,
                    "amount": arguments["amount_of_dollars_to_be_invested"][index],
                }
                for index, ticker in enumerate(arguments["ticker_symbols"])
            ]
        )
        
        # Step 5: Update UI with the portfolio allocation
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "replace",
                        "path": f"/investment_portfolio",
                        "value": json.loads(ctx.state.investment_portfolio),
                    }
                ],
            )
        )
        await asyncio.sleep(2)  # Brief delay for UI update visibility
        
        # Step 6: Extract key parameters for stock data fetching
        tickers = arguments["ticker_symbols"]
        investment_date = arguments["investment_date"]
        current_year = datetime.now().year
        
        # Step 7: Validate and adjust investment date if too old (max 4 years back)
        if current_year - int(investment_date[:4]) > 4:
            print("investment date is more than 4 years ago")
            investment_date = f"{current_year - 4}-01-01"  # Limit to 4 years back
        
        # Step 8: Determine appropriate historical period for data fetching
        if current_year - int(investment_date[:4]) == 0:
            history_period = "1y"  # Current year - get 1 year of data
        else:
            history_period = f"{current_year - int(investment_date[:4])}y"  # Multi-year period

        # Step 9: Fetch historical stock data from Yahoo Finance
        data = yf.download(
            tickers,                                      # Stock symbols to fetch
            period=history_period,                        # How far back to get data
            interval="3mo",                              # Data frequency (quarterly)
            start=investment_date,                       # Start date for data
            end=datetime.today().strftime("%Y-%m-%d"),   # End date (today)
        )
        
        # Step 10: Store the closing price data and arguments for next node
        ctx.state.be_stock_data = data["Close"]  # Only keep closing prices
        ctx.state.be_arguments = arguments       # Store all extracted parameters
        
        # Step 11: Update UI to show data gathering is complete
        index = len(ctx.state.tool_logs) - 1
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "replace",
                        "path": f"/tool_logs/{index}/status",
                        "value": "completed",
                    }
                ],
            )
        )
        await asyncio.sleep(0)
        
        # Step 12: Move to next node for cash allocation simulation
        return cash_allocation_node()
        
# Third node in the workflow: Simulate investment purchases and calculate performance
class cash_allocation_node(BaseNode[AgentState]):
    """
    Simulates the actual investment purchases based on historical data.
    Handles both single-shot and dollar-cost-averaging (DCA) investment strategies.
    Calculates portfolio performance, compares against SPY benchmark, and tracks cash flow.
    """
    
    async def run(self, ctx: GraphRunContext[AgentState]) -> insights_node:
        # Step 1: Initialize operation logging
        tool_log_id = str(uuid.uuid4())
        ctx.state.tool_logs.append(
            {
                "id": tool_log_id,
                "message": "Allocating cash",
                "status": "processing",
            }
        )
        
        # Step 2: Update UI with current status
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "add",
                        "path": "/tool_logs/-",
                        "value": {
                            "message": "Allocating cash",
                            "status": "processing",
                            "id": tool_log_id,
                        },
                    }
                ],
            )
        )
        await asyncio.sleep(0)

        # Step 3: Extract data from previous nodes
        stock_data = ctx.state.be_stock_data  # DataFrame: index=date, columns=tickers
        args = ctx.state.be_arguments
        tickers = args["ticker_symbols"]
        investment_date = args["investment_date"]
        amounts = args["amount_of_dollars_to_be_invested"]  # list, one per ticker
        interval = args.get("interval_of_investment", "single_shot")

        # Step 4: Initialize cash management
        # Use state['available_cash'] as a single integer (total wallet cash)
        if ctx.state.available_cash is not None:
            total_cash = ctx.state.available_cash
        else:
            total_cash = sum(amounts)  # If no cash specified, use sum of intended investments
            
        # Step 5: Initialize tracking variables
        holdings = {ticker: 0.0 for ticker in tickers}  # Number of shares owned per stock
        investment_log = []                              # Track all investment transactions
        add_funds_needed = False                        # Flag if more money is needed
        add_funds_dates = []                           # Dates when insufficient funds

        # Step 6: Ensure DataFrame is sorted by date for chronological processing
        stock_data = stock_data.sort_index()

        # Step 7: Handle investment strategy based on interval type
        if interval == "single_shot":
            # SINGLE-SHOT STRATEGY: Buy all shares at the first available date
            # Use allocated money for each ticker separately
            first_date = stock_data.index[0]
            row = stock_data.loc[first_date]
            
            # Step 7a: Process each ticker individually
            for idx, ticker in enumerate(tickers):
                price = row[ticker]
                
                # Step 7b: Check for missing price data
                if np.isnan(price):
                    investment_log.append(
                        f"{first_date.date()}: No price data for {ticker}, could not invest."
                    )
                    add_funds_needed = True
                    add_funds_dates.append(
                        (str(first_date.date()), ticker, price, amounts[idx])
                    )
                    continue
                
                # Step 7c: Calculate purchase based on allocated amount for this ticker
                allocated = amounts[idx]  # Amount specifically allocated to this ticker
                if total_cash >= allocated and allocated >= price:
                    # Calculate how many shares can be bought with allocated amount
                    shares_to_buy = allocated // price
                    if shares_to_buy > 0:
                        cost = shares_to_buy * price
                        holdings[ticker] += shares_to_buy
                        total_cash -= cost  # Deduct from total available cash
                        investment_log.append(
                            f"{first_date.date()}: Bought {shares_to_buy:.2f} shares of {ticker} at ${price:.2f} (cost: ${cost:.2f})"
                        )
                    else:
                        # Allocated amount is too small to buy even one share
                        investment_log.append(
                            f"{first_date.date()}: Not enough allocated cash to buy {ticker} at ${price:.2f}. Allocated: ${allocated:.2f}"
                        )
                        add_funds_needed = True
                        add_funds_dates.append(
                            (str(first_date.date()), ticker, price, allocated)
                        )
                else:
                    # Either not enough total cash or allocated amount is insufficient
                    investment_log.append(
                        f"{first_date.date()}: Not enough total cash to buy {ticker} at ${price:.2f}. Allocated: ${allocated:.2f}, Available: ${total_cash:.2f}"
                    )
                    add_funds_needed = True
                    add_funds_dates.append(
                        (str(first_date.date()), ticker, price, total_cash)
                    )
            # No further purchases on subsequent dates for single-shot strategy
        else:
            # DOLLAR-COST AVERAGING (DCA) STRATEGY: Make regular purchases over time
            # Spread investments across multiple dates based on specified interval
            for date, row in stock_data.iterrows():
                for i, ticker in enumerate(tickers):
                    price = row[ticker]
                    
                    # Step 7d: Skip if no price data available for this date
                    if np.isnan(price):
                        continue  # skip if price is NaN
                        
                    # Step 7e: Invest as much as possible for this ticker at this date
                    # In DCA mode, use all available cash (not per-ticker allocation)
                    if total_cash >= price:
                        shares_to_buy = total_cash // price  # Buy as many shares as possible
                        if shares_to_buy > 0:
                            cost = shares_to_buy * price
                            holdings[ticker] += shares_to_buy
                            total_cash -= cost
                            investment_log.append(
                                f"{date.date()}: Bought {shares_to_buy:.2f} shares of {ticker} at ${price:.2f} (cost: ${cost:.2f})"
                            )
                    else:
                        # Not enough cash to buy even one share
                        add_funds_needed = True
                        add_funds_dates.append(
                            (str(date.date()), ticker, price, total_cash)
                        )
                        investment_log.append(
                            f"{date.date()}: Not enough cash to buy {ticker} at ${price:.2f}. Available: ${total_cash:.2f}. Please add more funds."
                        )

        # Step 8: Calculate final portfolio value and performance metrics
        final_prices = stock_data.iloc[-1]  # Get the most recent prices
        total_value = 0.0                   # Total current portfolio value
        returns = {}                        # Absolute returns per stock
        total_invested_per_stock = {}      # How much was invested in each stock
        percent_allocation_per_stock = {}  # Portfolio allocation percentages
        percent_return_per_stock = {}      # Return percentages per stock
        total_invested = 0.0               # Total amount actually invested
        
        # Step 9: Calculate actual invested amounts per stock
        for idx, ticker in enumerate(tickers):
            # Different calculation depending on investment strategy
            if interval == "single_shot":
                # SINGLE-SHOT: Only one purchase at first date
                first_date = stock_data.index[0]
                price = stock_data.loc[first_date][ticker]
                shares_bought = holdings[ticker]
                invested = shares_bought * price  # Amount actually spent
            else:
                # DCA: Sum all purchases from the transaction log
                invested = 0.0
                for log in investment_log:
                    # Parse transaction logs to extract costs
                    if f"shares of {ticker}" in log and "Bought" in log:
                        try:
                            # Extract cost from log string format: "(cost: $123.45)"
                            cost_str = log.split("(cost: $")[-1].split(")")[0]
                            invested += float(cost_str)
                        except Exception:
                            pass  # Skip if parsing fails
            
            # Step 10: Store the calculated investment amount
            total_invested_per_stock[ticker] = invested
            total_invested += invested
            
        # Step 11: Calculate performance metrics for each stock
        for ticker in tickers:
            invested = total_invested_per_stock[ticker]
            holding_value = holdings[ticker] * final_prices[ticker]  # Current value
            returns[ticker] = holding_value - invested               # Absolute return
            total_value += holding_value                            # Add to total portfolio value
            
            # Calculate percentage allocations (what % of total investment each stock represents)
            percent_allocation_per_stock[ticker] = (
                (invested / total_invested * 100) if total_invested > 0 else 0.0
            )
            
            # Calculate percentage returns (profit/loss as %)
            percent_return_per_stock[ticker] = (
                ((holding_value - invested) / invested * 100) if invested > 0 else 0.0
            )
            
        # Step 12: Add remaining cash to total portfolio value
        total_value += total_cash  # Include uninvested cash

        # Step 13: Store all results in the state for use by subsequent nodes
        ctx.state.investment_summary = {
            "holdings": holdings,                              # Number of shares per stock
            "final_prices": final_prices.to_dict(),          # Current prices per stock
            "cash": total_cash,                               # Remaining uninvested cash
            "returns": returns,                               # Absolute returns per stock
            "total_value": total_value,                       # Total portfolio value
            "investment_log": investment_log,                 # Transaction history
            "add_funds_needed": add_funds_needed,            # Whether more funds are needed
            "add_funds_dates": add_funds_dates,              # Dates when funds were insufficient
            "total_invested_per_stock": total_invested_per_stock,        # Investment per stock
            "percent_allocation_per_stock": percent_allocation_per_stock, # Portfolio allocation %
            "percent_return_per_stock": percent_return_per_stock,        # Return % per stock
        }
        ctx.state.available_cash = total_cash  # Update available cash in state

        # Step 14: BENCHMARK COMPARISON - Compare portfolio performance against SPY (S&P 500)
        # This helps users understand if their stock picks outperformed the market
        spy_ticker = "SPY"
        spy_prices = None
        try:
            # Step 14a: Fetch SPY price data for the same time period
            spy_prices = yf.download(
                spy_ticker,
                period=f"{len(stock_data)//4}y" if len(stock_data) > 4 else "1y",
                interval="3mo",
                start=stock_data.index[0],
                end=stock_data.index[-1],
            )["Close"]
            
            # Step 14b: Align SPY prices to our stock data dates using forward fill
            spy_prices = spy_prices.reindex(stock_data.index, method="ffill")
        except Exception as e:
            # Step 14c: Handle SPY data fetch errors gracefully
            print("Error fetching SPY data:", e)
            spy_prices = pd.Series([None] * len(stock_data), index=stock_data.index)

        # Step 15: Simulate investing the same total amount in SPY instead of individual stocks
        spy_shares = 0.0                    # Number of SPY shares owned
        spy_cash = total_invested          # Use same amount as actually invested in stocks
        spy_invested = 0.0                 # Track how much was actually spent on SPY
        spy_investment_log = []            # Log of SPY transactions
        
        if interval == "single_shot":
            # Step 15a: SINGLE-SHOT SPY investment - buy all at first date
            first_date = stock_data.index[0]
            spy_price = spy_prices.loc[first_date]
            
            # Handle pandas Series vs scalar price data
            if isinstance(spy_price, pd.Series):
                spy_price = spy_price.iloc[0]
                
            if not pd.isna(spy_price):
                spy_shares = spy_cash // spy_price  # Buy as many SPY shares as possible
                spy_invested = spy_shares * spy_price
                spy_cash -= spy_invested
                spy_investment_log.append(
                    f"{first_date.date()}: Bought {spy_shares:.2f} shares of SPY at ${spy_price:.2f} (cost: ${spy_invested:.2f})"
                )
        else:
            # Step 15b: DCA SPY investment - spread purchases over time
            dca_amount = total_invested / len(stock_data)  # Equal amounts per date
            for date in stock_data.index:
                spy_price = spy_prices.loc[date]
                
                # Handle pandas Series vs scalar price data
                if isinstance(spy_price, pd.Series):
                    spy_price = spy_price.iloc[0]
                    
                if not pd.isna(spy_price):
                    shares = dca_amount // spy_price
                    cost = shares * spy_price
                    spy_shares += shares
                    spy_cash -= cost
                    spy_invested += cost
                    spy_investment_log.append(
                        f"{date.date()}: Bought {shares:.2f} shares of SPY at ${spy_price:.2f} (cost: ${cost:.2f})"
                    )

        # Step 16: Build performance comparison data for charting
        # This creates time-series data comparing portfolio vs SPY performance
        performanceData = []
        running_holdings = holdings.copy()  # Copy holdings for calculations
        running_cash = total_cash           # Track cash over time
        
        for date in stock_data.index:
            # Step 16a: Calculate portfolio value at this historical date
            # Sum of (shares * price_at_date) for each stock + remaining cash
            port_value = (
                sum(
                    running_holdings[t] * stock_data.loc[date][t]
                    for t in tickers
                    if not pd.isna(stock_data.loc[date][t])  # Skip NaN prices
                )
                # Note: Not adding cash here as it would skew historical comparison
            )
            
            # Step 16b: Calculate SPY value at this historical date
            spy_price = spy_prices.loc[date]
            if isinstance(spy_price, pd.Series):
                spy_price = spy_price.iloc[0]
            spy_val = (
                spy_shares * spy_price + spy_cash if not pd.isna(spy_price) else None
            )
            
            # Step 16c: Store the comparison data point
            performanceData.append(
                {
                    "date": str(date.date()),
                    "portfolio": float(port_value) if port_value is not None else None,
                    "spy": float(spy_val) if spy_val is not None else None,
                }
            )

        # Step 17: Add performance comparison data to investment summary
        ctx.state.investment_summary["performanceData"] = performanceData

        # Step 18: Generate summary message for the user
        if add_funds_needed:
            # Step 18a: Alert user about insufficient funds
            msg = "Some investments could not be made due to insufficient funds. Please add more funds to your wallet.\n"
            for d, t, p, c in add_funds_dates:
                msg += f"On {d}, not enough cash for {t}: price ${p:.2f}, available ${c:.2f}\n"
        else:
            # Step 18b: Confirm successful investments
            msg = "All investments were made successfully.\n"
            
        # Step 18c: Add performance summary
        msg += f"\nFinal portfolio value: ${total_value:.2f}\n"
        msg += "Returns by ticker (percent and $):\n"
        for ticker in tickers:
            percent = percent_return_per_stock[ticker]
            abs_return = returns[ticker]
            msg += f"{ticker}: {percent:.2f}% (${abs_return:.2f})\n"

        # Step 19: Add messages to conversation history for UI display
        ctx.state.messages.append(
            ToolMessage(
                role="tool",
                id=str(uuid.uuid4()),
                content="The relevant details had been extracted",
                tool_call_id=ctx.state.messages[-1].tool_calls[0].id,
            )
        )

        # Step 20: Prepare tool call for rendering charts and tables
        ctx.state.messages.append(
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    {
                        "id": str(uuid.uuid4()),
                        "type": "function",
                        "function": {
                            "name": "render_standard_charts_and_table",
                            "arguments": json.dumps(
                                {"investment_summary": ctx.state.investment_summary}
                            ),
                        },
                    }
                ],
                id=str(uuid.uuid4()),
            )
        )
        
        # Step 21: Update UI to show cash allocation is complete
        index = len(ctx.state.tool_logs) - 1
        ctx.state.emit_event(
            StateDeltaEvent(
                type=EventType.STATE_DELTA,
                delta=[
                    {
                        "op": "replace",
                        "path": f"/tool_logs/{index}/status",
                        "value": "completed",
                    }
                ],
            )
        )
        await asyncio.sleep(0)
        
        # Step 22: Move to final node for insights generation
        return insights_node()
        
# Fourth and final node in the workflow: Generate market insights and analysis
class insights_node(BaseNode[AgentState]):
    """
    Final node that generates AI-powered insights about the stocks in the portfolio.
    Creates both bullish (positive) and bearish (negative) perspectives on the investments.
    Handles errors gracefully and always completes the workflow.
    """
    
    async def run(self, ctx: GraphRunContext[AgentState]) -> End:
        try: 
            # Step 1: Initialize insights generation process
            tool_log_id = str(uuid.uuid4())
            ctx.state.tool_logs.append(
                {
                    "id": tool_log_id,
                    "message": "Extracting key insights",
                    "status": "processing",
                }
            )
            
            # Step 2: Update UI with current status
            ctx.state.emit_event(
                StateDeltaEvent(
                    type=EventType.STATE_DELTA,
                    delta=[
                        {
                            "op": "add",
                            "path": "/tool_logs/-",
                            "value": {
                                "message": "Extracting key insights",
                                "status": "processing",
                                "id": tool_log_id,
                            },
                        }
                    ],
                )
            )
            await asyncio.sleep(0)
            
            # Step 3: Extract ticker symbols from the investment arguments
            args = ctx.state.be_arguments
            tickers = args.get("ticker_symbols", [])
            
            # Step 4: Initialize OpenAI client for insights generation
            model = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            # Step 5: Request AI-generated insights using specialized prompt
            response = model.chat.completions.create(
                model="gpt-4o-mini",                              # Use efficient mini model for insights
                messages=[
                    {"role": "system", "content": insights_prompt}, # Custom prompt for market analysis
                    {"role": "user", "content": json.dumps(tickers)}, # Send ticker symbols as input
                ],
                tools=[generate_insights],                         # Tool schema for structured output
            )
            
            # Step 6: Process the insights response
            if response.choices[0].finish_reason == "tool_calls":
                # Step 6a: AI generated structured insights - integrate them into existing data
                # Get the current tool call arguments (from render_standard_charts_and_table)
                args_dict = json.loads(ctx.state.messages[-1].tool_calls[0].function.arguments)

                # Step 6b: Add the AI-generated insights to the existing arguments
                args_dict["insights"] = json.loads(
                    response.choices[0].message.tool_calls[0].function.arguments
                )

                # Step 6c: Update the tool call arguments with the new insights data
                ctx.state.messages[-1].tool_calls[0].function.arguments = json.dumps(args_dict)
            else:
                # Step 6d: AI didn't generate insights - set empty insights object
                ctx.state.insights = {}
                
            # Step 7: Update UI to show insights generation is complete
            index = len(ctx.state.tool_logs) - 1
            ctx.state.emit_event(
                StateDeltaEvent(
                    type=EventType.STATE_DELTA,
                    delta=[
                        {
                            "op": "replace",
                            "path": f"/tool_logs/{index}/status",
                            "value": "completed",
                        }
                    ],
                )
            )
            await asyncio.sleep(0)
            
            # Step 8: End the workflow successfully
            return End(ctx)
            
        except Exception as e:
            # Step 9: Handle any errors gracefully
            print(e, "error in insights_function")
            return End(ctx)  # Always end the workflow, even if insights fail

        
        
# Define the complete workflow graph that orchestrates the stock analysis process
# This graph defines the sequential flow: chat_node → simulation_node → cash_allocation_node → insights_node
stock_analysis_graph = Graph(
    nodes=[
        chat_node,           # 1. Analyze user input and extract investment parameters
        simulation_node,     # 2. Fetch historical stock data from Yahoo Finance  
        cash_allocation_node, # 3. Simulate investments and calculate performance vs SPY
        insights_node        # 4. Generate AI-powered market insights and analysis
    ]
)


# WORKFLOW SUMMARY:
# 1. chat_node: Uses OpenAI to understand user queries and extract structured investment data
#    (ticker symbols, investment amounts, dates, strategy)
#
# 2. simulation_node: Fetches historical stock price data and validates investment parameters
#    (handles date ranges, data availability, portfolio structure)
#
# 3. cash_allocation_node: The core calculation engine that:
#    - Simulates actual stock purchases (single-shot or DCA strategies)
#    - Tracks cash flow and holdings over time
#    - Calculates returns, allocations, and performance metrics
#    - Compares portfolio performance against SPY benchmark
#    - Generates detailed transaction logs and performance data
#
# 4. insights_node: Uses OpenAI to generate bullish and bearish market analysis
#    (provides both positive and negative perspectives on the investment choices)
#
# The entire workflow maintains real-time UI updates through state events and provides
# comprehensive investment analysis including historical backtesting and market insights.
