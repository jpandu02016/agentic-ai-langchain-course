"""Session 2 - Example 5: tools and tool calling, done by hand.

Run:  python -m course.s2.ex05_tools
"""
from langchain.messages import HumanMessage, ToolMessage

from course.core.llm import get_chat_model
from course.core.tools import calculate_shipping, get_order_status, search_products

tools = [get_order_status, search_products, calculate_shipping]
tools_by_name = {t.name: t for t in tools}

# 1) A tool is described to the model by its name, description and argument schema.
print("Tool name  :", get_order_status.name)
print("Description:", get_order_status.description)
print("Args schema:", get_order_status.args)

# 2) You can run a tool yourself - it's just a Runnable.
print("Direct call:", get_order_status.invoke({"order_id": "NW-1002"}))

# 3) bind_tools tells the model which tools exist. The MODEL decides whether to call one.
model_with_tools = get_chat_model().bind_tools(tools)

messages = [HumanMessage("Where is my order NW-1002? And how much is express shipping on a $50 order?")]
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)
print("\nModel asked for tool calls:")
for call in ai_msg.tool_calls:
    print("  ", call["name"], call["args"])

# 4) WE run each requested tool and send the result back as a ToolMessage.
for call in ai_msg.tool_calls:
    result = tools_by_name[call["name"]].invoke(call["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

# 5) The model now writes the final answer using the tool results.
final = model_with_tools.invoke(messages)
print("\nFinal answer:", final.text)
