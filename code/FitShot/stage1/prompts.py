"""Chat prompts for Java comments and commit messages."""
from copy import deepcopy

PROMPT_PROTOCOL = "commit-repair-prefill-v2"
ASSISTANT_PREFILL = "<Repair>"

SYSTEM = (
    "Given the Java git diff below, write a concise English commit message "
    "describing the code change. Use only information supported by the diff. "
    "Return only the commit message inside <Repair>...</Repair> tags."
)


def user_prompt(diff):
    return "###Diff:\n" + diff


def messages_for(diff, demos, answer=None):
    messages = [{"role": "system", "content": SYSTEM}]
    for demo in demos:
        messages.extend(
            [
                {"role": "user", "content": user_prompt(demo["diff"])},
                {
                    "role": "assistant",
                    "content": "<Repair>" + demo["message"].strip() + "</Repair>",
                },
            ]
        )
    messages.append({"role": "user", "content": user_prompt(diff)})
    if answer is not None:
        messages.append(
            {"role": "assistant", "content": "<Repair>" + answer.strip() + "</Repair>"}
        )
    return messages


def render(tokenizer, messages, generation=True):
    messages = deepcopy(messages)
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation
        )
    except Exception as exc:
        if "System role not supported" not in str(exc):
            raise
        system = messages.pop(0)["content"]
        messages[0]["content"] = system + "\n\n" + messages[0]["content"]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation
        )
    return prompt + ASSISTANT_PREFILL if generation else prompt


def comment_system_prompt():
    sys_prompt = f"Assume you have a deep understanding of Java programming language concepts such as loops, conditionals, functions, and data structures.\nGiven a Java function '###Code', generate a short comment in one sentence.\nPlace your generated comment between <Repair> </Repair> tags.\nLet's think step by step!"

    return sys_prompt


def comment_user_prompt(code):
    user_prompt = f"###Code:\n{code.strip()}\n"

    return user_prompt


def comment_assistant_prompt(nl):
    demo_prompt = f"""<Repair>{nl.strip()}</Repair>"""

    return demo_prompt


def messages(task, code, demos):
    if task not in ("comment", "commit"):
        raise ValueError("Unknown task")
    if task == "commit":
        return messages_for(
            code, [dict(diff=d["code"], message=d["nl"]) for d in demos]
        )
    result = [dict(role="system", content=comment_system_prompt())]
    for d in demos:
        result.extend(
            [
                dict(role="user", content=comment_user_prompt(d["code"])),
                dict(role="assistant", content=comment_assistant_prompt(d["nl"])),
            ]
        )
    result.append(dict(role="user", content=comment_user_prompt(code)))
    return result
