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
    refined, answer = zero_shot_refine(user_prompt)

elif mode == "2":
    refined, answer = few_shot_refine(user_prompt)

elif mode == "3":
    refined, answer = cot_refine(user_prompt)

elif mode == "4":
    refined, answer = role_prompt_refine(user_prompt)

elif mode == "5":
    refined, answer = structured_refine(user_prompt)

else:
    print("Invalid option")
    exit()


print("\n-------------------------------")
print("Original Prompt:")
print(user_prompt)

print("\nRefined Prompt:")
print(refined)

print("\nLLM Output:")
print(answer)

print("\n-------------------------------")