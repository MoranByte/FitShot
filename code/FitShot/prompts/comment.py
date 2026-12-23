def comment_system_prompt():
    sys_prompt = f"Assume you have a deep understanding of Java programming language concepts such as loops, conditionals, functions, and data structures.\nGiven a Java function '###Code', generate a short comment in one sentence.\nPlace your generated comment between <Repair> </Repair> tags.\nLet's think step by step!"

    return sys_prompt


def comment_user_prompt(code):
    user_prompt = f"###Code:\n{code.strip()}\n"

    return user_prompt


def comment_assistant_prompt(nl):
    demo_prompt = f"""<Repair>{nl.strip()}</Repair>"""

    return demo_prompt
