import os
import streamlit as st

from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# =====================================
# 1. LOAD API KEY
# =====================================

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")


# =====================================
# 2. STREAMLIT PAGE
# =====================================

st.set_page_config(
    page_title="AI Customer Support Agent",
    page_icon="🤖",
    layout="centered"
)

st.title("AI Customer Support Agent")
st.caption("Powered by Gemini AI and LangGraph")

if not api_key:
    st.error("Google API Key not found. Check your .env file.")
    st.stop()


# =====================================
# 3. CUSTOM TOOL 1 - FAQ
# =====================================

@tool
def faq_tool(question: str) -> str:
    """Answer questions about company policies."""

    return """
    Delivery time: 3 to 5 working days.
    Cancellation: Allowed before shipping.
    Return policy: Within 7 days of delivery.
    Payment method: Cash on Delivery.
    Customer support: Monday to Friday.
    """


# =====================================
# 4. CUSTOM TOOL 2 - ORDER TRACKING
# =====================================

@tool
def order_tracking_tool(order_id: str) -> str:
    """Check order status using order ID."""

    orders = {
        "101": "Your order is confirmed.",
        "102": "Your order is being shipped.",
        "103": "Your order has been delivered."
    }

    status = orders.get(order_id)

    if status:
        return f"Order {order_id}: {status}"

    return "Order ID not found. Please check your ID."


# =====================================
# 5. CUSTOM TOOL 3 - CUSTOMER SUPPORT
# =====================================

@tool
def customer_support_tool(issue: str) -> str:
    """Record a demo customer support request."""

    return (
        "Your support request has been recorded successfully. "
        f"Issue: {issue}. "
        "This is a demo request, not a real support ticket."
    )


# =====================================
# 6. REGISTER TOOLS
# =====================================

tools = [
    faq_tool,
    order_tracking_tool,
    customer_support_tool
]


# =====================================
# 7. GEMINI MODEL
# =====================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    google_api_key=api_key,
    thinking_level="low",
    temperature=0,
    timeout=90,
    max_retries=1
)

llm_with_tools = llm.bind_tools(tools)


# =====================================
# 8. DEFINE AGENT STATE
# =====================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# =====================================
# 9. CUSTOM AGENT NODE
# =====================================

def custom_agent(state: AgentState):

    system_message = SystemMessage(
        content="""
        You are a professional AI Customer Support Agent.

        Your responsibilities:

        1. Understand customer questions.
        2. Use FAQ Tool for company policy questions.
        3. Use Order Tracking Tool for order status.
        4. Ask for order ID if it is missing.
        5. Use Customer Support Tool for complaints.
        6. Never invent order information.
        7. Give short, clear and friendly answers.
        8. Never display JSON or technical information.
        9. Respond in simple text.
        """
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# =====================================
# 10. BUILD LANGGRAPH WORKFLOW
# =====================================

workflow = StateGraph(AgentState)

workflow.add_node("agent", custom_agent)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition
)

workflow.add_edge("tools", "agent")

app = workflow.compile()


# =====================================
# 11. CLEAN TEXT FUNCTION
# =====================================

def get_plain_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif hasattr(block, "text"):
                text_parts.append(block.text)

        return "\n".join(text_parts)

    return ""


# =====================================
# 12. CHAT HISTORY
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):
            st.write(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant"):

            answer = get_plain_text(message.content)

            if answer:
                st.write(answer)


# =====================================
# 13. USER INPUT
# =====================================

user_input = st.chat_input("Ask your question...")


if user_input:

    with st.chat_message("user"):
        st.write(user_input)

    st.session_state.messages.append(
        HumanMessage(content=user_input)
    )

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                result = app.invoke(
                    {
                        "messages": st.session_state.messages
                    }
                )

                # Preserve complete workflow history
                st.session_state.messages = result["messages"]

                response = result["messages"][-1]

                answer = get_plain_text(response.content)

                if answer:
                    st.write(answer)
                else:
                    st.write("Sorry, no answer was generated.")

            except Exception as e:

                st.error("Something went wrong.")
                st.exception(e)


# =====================================
# 14. SIDEBAR
# =====================================

with st.sidebar:

    st.header("About Project")

    st.write("AI Customer Support Agent")

    st.subheader("Technologies")

    st.write("- Python")
    st.write("- LangChain")
    st.write("- LangGraph")
    st.write("- Gemini AI")
    st.write("- Streamlit")

    st.divider()

    st.subheader("Available Tools")

    st.write("1. FAQ Tool")
    st.write("2. Order Tracking Tool")
    st.write("3. Customer Support Tool")

    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()