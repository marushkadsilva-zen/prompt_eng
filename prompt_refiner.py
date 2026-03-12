import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

from prompts import (
    zero_shot_template,
    role_prompt_template,
    cot_template,
    structured_template
)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)


def zero_shot_refine(prompt):

    chain = zero_shot_template | llm
    result = chain.invoke({"user_prompt": prompt})

    return result.content


def role_prompt_refine(prompt):

    chain = role_prompt_template | llm
    result = chain.invoke({"user_prompt": prompt})

    return result.content


def cot_refine(prompt):

    chain = cot_template | llm
    result = chain.invoke({"user_prompt": prompt})

    return result.content


def structured_refine(prompt):

    chain = structured_template | llm
    result = chain.invoke({"user_prompt": prompt})

    return result.content


def few_shot_refine(prompt):

    examples = [
        {
            "input": "Explain AI",
            "output": "Explain Artificial Intelligence including definition, types, and applications."
        },
        {
            "input": "Explain neural networks",
            "output": "Explain neural networks including architecture, working mechanism, and real-world applications."
        }
    ]

    example_prompt = PromptTemplate(
        input_variables=["input", "output"],
        template="Input: {input}\nOutput: {output}"
    )

    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="You are a prompt optimizer. Improve the user's prompt.",
        suffix="Input: {user_prompt}\nOutput:",
        input_variables=["user_prompt"]
    )

    chain = few_shot_prompt | llm

    result = chain.invoke({"user_prompt": prompt})

    return result.content