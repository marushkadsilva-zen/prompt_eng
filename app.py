from prompt_refiner import (
    zero_shot_refine,
    few_shot_refine,
    cot_refine,
    role_prompt_refine,
    structured_refine
)

print("\nPROMPT REFINER TOOL\n")

user_prompt = input("Enter your prompt: ")

mode = input(
"""
Choose mode:
1 - zero-shot
2 - few-shot
3 - chain-of-thought
4 - role prompting
5 - structured prompting

Enter choice:
"""
)

if mode == "1":
    result = zero_shot_refine(user_prompt)

elif mode == "2":
    result = few_shot_refine(user_prompt)

elif mode == "3":
    result = cot_refine(user_prompt)

elif mode == "4":
    result = role_prompt_refine(user_prompt)

elif mode == "5":
    result = structured_refine(user_prompt)

else:
    print("Invalid option")
    exit()

print("\nRefined Prompt:\n")
print(result)