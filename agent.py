from ollama import chat

def get_delivery_cost(items: int) -> str:
    """Get the total price for a number of deliveries.

    Args:
        items: number of deliveries
    """
    return f"The total delivery cost for {items} deliveries is {int(items) * 3000} kyats."

messages = [{"role": "system", "content": "When a tool gives a result, tell the user that result exactly. Do not ask for more details."}]

while True:
    question = input("You: ")
    if question == "exit":
        break
    messages.append({"role": "user", "content": question})

    response = chat(model="llama3.2:3b", messages=messages, tools=[get_delivery_cost] if "deliver" in question.lower() else [])
    messages.append(response.message)

    if response.message.tool_calls:
        for call in response.message.tool_calls:
            print("Tool:", call.function.name, call.function.arguments)
            if call.function.name == "get_delivery_cost":
                result = get_delivery_cost(**call.function.arguments)
            else:
                result = "Unknown tool"
            messages.append({"role": "tool", "tool_name": call.function.name, "content": result})

        response.message.content = result
        messages.append(response.message)

    print("AI:", response.message.content)
