from .commit import messages_for, render
from .comment import (
    comment_system_prompt,
    comment_user_prompt,
    comment_assistant_prompt,
)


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
