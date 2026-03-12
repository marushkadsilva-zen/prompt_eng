import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

from prompts import (
    zero_shot_template,
    role_prompt_template,
    cot_template,
    structured_template
)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)


def run_llm(prompt):
    response = llm.invoke(prompt)
    return response.content


def zero_shot_refine(prompt):

    chain = zero_shot_template | llm
    refined = chain.invoke({"user_prompt": prompt}).content

    answer = run_llm(refined)

    return refined, answer


def role_prompt_refine(prompt):

    chain = role_prompt_template | llm
    refined = chain.invoke({"user_prompt": prompt}).content

    answer = run_llm(refined)

    return refined, answer


def cot_refine(prompt):

    chain = cot_template | llm
    refined = chain.invoke({"user_prompt": prompt}).content

    answer = run_llm(refined)

    return refined, answer


def structured_refine(prompt):

    chain = structured_template | llm
    refined = chain.invoke({"user_prompt": prompt}).content

    answer = run_llm(refined)

    return refined, answer


def few_shot_refine(prompt):

    examples = [
        {
            "input": "Explain AI",
            "output": "Explain Artificial Intelligence including definition, types, and real-world applications."
        },
        {
            "input": "Explain neural networks",
            "output": "Explain neural networks including architecture, training process, and applications."
        }
    ]

    example_prompt = PromptTemplate(
        input_variables=["input", "output"],
        template="Input: {input}\nOutput: {output}"
    )

    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="You are a prompt optimization expert.",
        suffix="Input: {user_prompt}\nOutput:",
        input_variables=["user_prompt"]
    )

    chain = few_shot_prompt | llm

    refined = chain.invoke({"user_prompt": prompt}).content

    answer = run_llm(refined)

    return refined, answer