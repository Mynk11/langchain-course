from dotenv import load_dotenv

load_dotenv()

import anthropic
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "claude-opus-5-5"

client = anthropic.Anthropic()


# --- Tools (LangChain @tool decorator) ---


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

# Difference 2: Without @tool, we must MANUALLY define the JSON schema for each function.
# This is exactly what LangChain's @tool decorator generates automatically
# from the function's type hints and docstring.
tools_for_llm = [
    {
        "name": "get_product_price",
        "description": "Look up the price of a product in the catalog.",
        "input_schema": {
            "type": "object",
            "properties": {
                "product": {
                    "type": "string",
                    "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                },
            },
            "required": ["product"],
        },
    },
    {
        "name": "apply_discount",
        "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number", "description": "The original price"},
                "discount_tier": {
                    "type": "string",
                    "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                },
            },
            "required": ["price", "discount_tier"],
        },
    },
]


# NOTE: The Anthropic SDK can also generate these schemas for you with the
# @beta_tool decorator and client.beta.messages.tool_runner().
# We keep the manual JSON version here so you can see what @tool hides from you.

# --- Helper: traced Anthropic call ---
# Difference 3: Without LangChain, we must manually trace LLM calls for LangSmith.


@traceable(name="Anthropic Chat", run_type="llm")
def anthropic_chat_traced(system, messages):
    return client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        tools=tools_for_llm,
        # At most one tool call per response, so the loop runs one tool per iteration
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        # If the model declines a request, let the API retry it on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=messages,
    )

# --- Agent Loop ---


@traceable(name="Anthropic Agent Loop")
def run_agent(question: str):
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }



    print(f"Question: {question}")
    print("=" * 60)

    system_prompt = (
        "You are a helpful shopping assistant. "
        "You have access to a product catalog tool "
        "and a discount tool.\n\n"
        "STRICT RULES — you must follow these exactly:\n"
        "1. NEVER guess or assume any product price. "
        "You MUST call get_product_price first to get the real price.\n"
        "2. Only call apply_discount AFTER you have received "
        "a price from get_product_price. Pass the exact price "
        "returned by get_product_price — do NOT pass a made-up number.\n"
        "3. NEVER calculate discounts yourself using math. "
        "Always use the apply_discount tool.\n"
        "4. If the user does not specify a discount tier, "
        "ask them which tier to use — do NOT assume one."
    )
    messages = [{"role": "user", "content": question}]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        # Difference 5: client.messages.create() directly instead of llm_with_tools.invoke()
        response = anthropic_chat_traced(system=system_prompt, messages=messages)

        if response.stop_reason in ("refusal", "max_tokens"):
            print(f"ERROR: Model stopped early ({response.stop_reason})")
            return None

        # response.content is a list of blocks: thinking, text, tool_use, ...
        tool_call = next((b for b in response.content if b.type == "tool_use"), None)

        # If no tool calls, this is the final answer
        if tool_call is None:
            answer = "".join(b.text for b in response.content if b.type == "text")
            print(f"\nFinal Answer: {answer}")
            return answer

        # Difference 6: Attribute access (.name / .input) instead of dict access (.get("name"))
        tool_name = tool_call.name
        tool_args = tool_call.input

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # Difference 7: Direct function call instead of tool.invoke()
        observation = tool_to_use(**tool_args)


        print(f"  [Tool Result] {observation}")

        # Send the whole assistant turn back unchanged, then the tool result.
        # Anthropic expects tool results in a "user" message, matched by tool_use_id.
        messages.append({"role": "assistant", "content": response.content})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,
                        "content": str(observation),
                    }
                ],
            }
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
