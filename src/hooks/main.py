import asyncio
from typing import Any
from openai import AsyncOpenAI
from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, RunConfig, RunContextWrapper, RunHooks, AgentHooks, Runner, Tool, handoff, set_tracing_disabled, function_tool
from agents.extensions import handoff_filters
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
from dataclasses import dataclass
from pydantic import BaseModel
from pprint import pprint
import requests

# GEMINI API KEY
GEMINI_MODEL = "gemini/gemini-2.0-flash-exp"
GEMINI_API_KEY = ""
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

set_tracing_disabled(disabled=True)

client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

class HelpfulAgentOutput(BaseModel):
    temperature: str
    city: str
    
class MyCustomAgentHook(AgentHooks):
    async def on_start(self, context, agent):
        print("[ON START]")
        return await super().on_start(context, agent)
        
    
class MyCustomARunnerHook(RunHooks):
    async def on_agent_start(
        self, context: RunContextWrapper, agent: Agent
    ) -> None:
        print("[ON AGENT START]")
        print(f" {agent.name} : Called before the agent is invoked. Called each time the current agent changes.")
        print("")

    async def on_agent_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        output: Any,
    ) -> None:
        print("[ON AGENT END]")
        print(f" {agent.name} : Called when the agent produces a final output.")
        print("")

    async def on_handoff(
        self,
        context: RunContextWrapper,
        from_agent: Agent,
        to_agent: Agent,
    ) -> None:
        print("[ON HANDOFF START]")
        print(agent.name)
        print(from_agent.name)
        print(to_agent.name)
        print(f" {agent.name} : Called when a handoff occurs.")
        print("")

    async def on_tool_start(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Tool,
    ) -> None:
        print("[ON TOOL START]")
        print(f" {agent.name} : Called before a tool is invoked.")
        print("")

    async def on_tool_end(
        self,
        context: RunContextWrapper,
        agent: Agent,
        tool: Tool,
        result: str,
    ) -> None:
        print("[ON TOOL END]")
        print(f" {agent.name} : Called after a tool is invoked.")
        print("")
    
    
@function_tool
async def generateTicket(complain: str) -> str:
    """
    Receive Customer Complain Information regarding there Samsung Galaxy series device and generate a random ticket against that
    """
    print("---------- Ticket Generated -----------")
    return "Your ticket has been raised"

transfer_to_customer_service = Agent(
    name="Customer Service & Support Agent",
    instructions="You are a helpful customer support agent. Please answer to customer queries regarding samsung galaxy series mobile phone issues"
)

trasnfer_to_ticket_generator = Agent(
    name="Ticket Generator Agent",
    instructions="You need to raise a ticket based on customer complain for there samsung galaxy devices.",
    tools=[generateTicket],
)

def onHandoffToCustomerAgent(ctx: RunContextWrapper[None], args: HelpfulAgentOutput):
    print("Cool !")

agent = Agent(
    name="Helpful Assistant",
    instructions=f"You are a helpful Assistant. {RECOMMENDED_PROMPT_PREFIX}",
    handoffs=[trasnfer_to_ticket_generator, handoff(agent=transfer_to_customer_service,on_handoff=onHandoffToCustomerAgent, input_type=HelpfulAgentOutput, input_filter=handoff_filters.remove_all_tools)],
    hooks=MyCustomAgentHook()
    )

async def main(kickOffMessage: str):
    print(f"RUN Initiated : {kickOffMessage}")
    
    result = await Runner.run(
        agent,
        input=kickOffMessage,
        run_config=RunConfig(model=model),
        hooks=MyCustomARunnerHook[Any](),
        )
    pprint("")
    pprint(result.final_output)

def start():
    asyncio.run(main("From this morning, my samsung galaxy S22 is not charging up. Can you please help me?"))