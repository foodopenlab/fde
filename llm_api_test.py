import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-5-5"

client = anthropic.Anthropic()

response = client.messages.create(
    model=MODEL,
    max_tokens=1024,
    messages=[{"role": "user", "content": "안녕하세요"}],
)

for block in response.content:
    if block.type == "text":
        print(block.text)
