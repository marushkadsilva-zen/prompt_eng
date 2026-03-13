import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)


def run_prompt(prompt):

    response = llm.invoke(prompt)

    return response.content


# ZERO SHOT
def zero_shot(question):

    prompt = f"""
Answer the following question clearly.

Question:
{question}
"""

    return run_prompt(prompt)


# CHAIN OF THOUGHT
def chain_of_thought(question):

    prompt = f"""
Solve the following problem step-by-step and explain the reasoning.

Question:
{question}
"""

    return run_prompt(prompt)


# ROLE PROMPTING
def role_prompt(question, role):

    prompt = f"""
You are a {role}.

Answer the following question.

Question:
{question}
"""

    return run_prompt(prompt)


# STRUCTURED PROMPT
def structured_prompt(question):

    prompt = f"""
Task: Answer the question
Context: Provide a clear explanation
Constraints: Use simple language
Output Format: Bullet points

Question:
{question}
"""

    return run_prompt(prompt)


# FEW SHOT
def few_shot(question, examples):

    prompt = "Use the following examples to answer the question.\n\n"

    for ex in examples:
        prompt += f"Input: {ex['input']}\nOutput: {ex['output']}\n\n"

    prompt += f"Input: {question}\nOutput:"

    return run_prompt(prompt)