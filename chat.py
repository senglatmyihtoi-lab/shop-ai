from ollama import chat

messages = [
    {"role": "system", "content": "You are a helpful teacher. Answer briefly."}
]

print("Chat started. Type exit to quit.")

while True:
    question = input("You: ")
    if question == "exit":
        break

    messages.append({"role": "user", "content": question})
    response = chat(model="llama3.2:1b", messages=messages)
    answer = response.message.content
    messages.append({"role": "assistant", "content": answer})

    print("AI:", answer)
