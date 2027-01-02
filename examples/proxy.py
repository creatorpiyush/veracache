"""An unchanged OpenAI client that talks to the veracache proxy.

See README.md in this folder for how to run it.
"""

import os

from openai import OpenAI

# The only change to your code is the address. The client sends its usual key
# from OPENAI_API_KEY, and the proxy passes it on.
client = OpenAI(base_url="http://127.0.0.1:8080/v1")

for question in [
    "What is the capital of France?",
    "What's the capital city of France?",
    "What is the capital of Germany?",
]:
    # `with_raw_response` is only needed to read the headers.
    response = client.chat.completions.with_raw_response.create(
        model=os.environ.get("MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": question}],
    )
    result = response.headers["x-veracache"]
    answer = response.parse().choices[0].message.content
    print(f"{result:<5} {question} -> {answer}")
