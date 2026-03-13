import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key
load_dotenv()

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.2
)

print("\nPROMPT ENGINEERING TEST TOOL\n")

while True:

    print("\nType your full prompt exactly as you want the LLM to process it.")
    print("Type 'exit' to stop.\n")

    user_prompt = input("Prompt: ")

    if user_prompt.lower() == "exit":
        print("Exiting...")
        break

    try:

        response = llm.invoke(user_prompt)

        print("\nModel Response:\n")
        print(response.content)

    except Exception as e:

        print("Error:", e)