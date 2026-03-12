from langchain_core.prompts import PromptTemplate


zero_shot_template = PromptTemplate.from_template(
"""
You are an expert prompt engineer.

Rewrite the following prompt so that an AI gives a clearer and better answer.

Prompt:
{user_prompt}

Return only the improved prompt.
"""
)


cot_template = PromptTemplate.from_template(
"""
You are a prompt engineer.

Rewrite the prompt so that the AI answers step-by-step.

Prompt:
{user_prompt}

Improved Prompt:
"""
)


role_prompt_template = PromptTemplate.from_template(
"""
You are an expert teacher.

Rewrite the following prompt so the AI provides a clear and detailed explanation.

Prompt:
{user_prompt}

Improved Prompt:
"""
)


structured_template = PromptTemplate.from_template(
"""
Rewrite the prompt in structured format.

Task:
Context:
Constraints:
Expected Output:

Prompt:
{user_prompt}
"""
)