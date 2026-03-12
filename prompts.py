from langchain_core.prompts import PromptTemplate

# ZERO SHOT PROMPT
zero_shot_template = PromptTemplate(
    input_variables=["user_prompt"],
    template="""
You are a prompt engineering expert.

Refine the following user prompt so that an AI model gives a better answer.

User Prompt:
{user_prompt}

Return only the improved prompt.
"""
)

# ROLE PROMPTING
role_prompt_template = PromptTemplate(
    input_variables=["user_prompt"],
    template="""
You are an expert AI tutor.

Improve the following prompt so that it becomes clearer, more detailed, and structured.

Prompt:
{user_prompt}

Return the improved prompt.
"""
)

# CHAIN OF THOUGHT
cot_template = PromptTemplate(
    input_variables=["user_prompt"],
    template="""
You are a prompt engineer.

Improve the prompt below and ensure the AI will reason step by step.

Prompt:
{user_prompt}

Refined Prompt:
"""
)

# STRUCTURED PROMPTING
structured_template = PromptTemplate(
    input_variables=["user_prompt"],
    template="""
You are an AI prompt optimizer.

Rewrite the prompt with the following structure:

Task:
Context:
Constraints:
Expected Output:

Prompt:
{user_prompt}
"""
)