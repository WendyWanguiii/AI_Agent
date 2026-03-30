from transformers import pipeline

AGENT_NAME = "WENDY_AGENT"
MEMORY_FILE = "memory.txt"
INPUT_FILE = "input.txt"
MAX_HISTORY = 3  # number of recent exchanges to keep in prompt

# --- Startup messages ---
print("Starting model load...")
# Use GPT-2 for fast testing; replace with GPT-Neo for full power later
generator = pipeline("text-generation", model="gpt2")
print("Model loaded!")

print("Loading memory...")
try:
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        memory = f.read()
except FileNotFoundError:
    memory = ""
print("Memory loaded!")

print(f"{AGENT_NAME} is online. Type 'exit' to quit.\n")

# --- Function to read files safely ---
def read_file(filename):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return f"File '{filename}' not found."

# --- Read input.txt at startup ---
startup_message = read_file(INPUT_FILE)
if startup_message:
    print(f"{AGENT_NAME} read {INPUT_FILE}: {startup_message}\n")
    memory += f"System: Read {INPUT_FILE}\n{startup_message}\n"

# --- Keep a short conversation history ---
conversation_history = []

# --- Main agent loop ---
while True:
    user_input = input("You: ").strip()
    if not user_input:
        print("Please type something.")
        continue

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting chat...")
        break

    # Check if user wants to read another file
    if user_input.lower().startswith("read "):
        filename = user_input.split(" ", 1)[1]
        file_content = read_file(filename)
        print(f"{AGENT_NAME}: {file_content}\n")
        memory += f"System: Read {filename}\n{file_content}\n"
        continue

    # Build prompt with startup message + recent conversation only
    prompt = f"System Memory:\n{startup_message}\n\n"
    for exchange in conversation_history[-MAX_HISTORY:]:
        prompt += f"User: {exchange['user']}\n{AGENT_NAME}: {exchange['agent']}\n"
    prompt += f"User: {user_input}\n{AGENT_NAME}:"

    # Generate response
    try:
        output = generator(
            prompt,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            pad_token_id=generator.tokenizer.eos_token_id
        )
        response_text = output[0]['generated_text'].split(f"{AGENT_NAME}:")[-1].strip()
    except Exception as e:
        print("Error generating response:", e)
        continue

    # Display response
    print(f"{AGENT_NAME}: {response_text}\n")

    # Update memory and conversation history
    memory += f"User: {user_input}\n{AGENT_NAME}: {response_text}\n"
    conversation_history.append({"user": user_input, "agent": response_text})

    # Save memory to file
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        f.write(memory)
