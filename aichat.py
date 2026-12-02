
import transformers
import torch

model = "taobao-mnn/MNN-Pocket-0.3B"

chatbot = transformers.pipeline(
    "text-generation",
    model=model,
    device_map="auto",
    dtype="auto"
)

print("Chatbot Started! Type 'exit' to stop.\n")

messages = []

while True:

    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Chatbot: Bye! Have a nice day!")
        break

    if not user_input:
        continue

    messages.append({
        "role": "user",
        "content": user_input
    })

    try:
        output = chatbot(
            messages,
            max_new_tokens=100,
            return_full_text=False
        )

        response = output[0]["generated_text"]

        if isinstance(response, list):
            answer = response[-1]["content"]
        else:
            answer = response

        print("Chatbot:", answer)

        messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:
        print("Error:", e);
