"""
app.py

Main entry point for the AI Function Calling Assistant.
"""

from function_calling import FunctionCaller


def main():

    print("=" * 60)
    print("        AI FUNCTION CALLING ASSISTANT")
    print("=" * 60)


    agent = FunctionCaller()

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":

            print("\nThank you for using the assistant.")
            break

        try:

            response = agent.chat(user_input)

            print("\nAssistant:")
            print(response)

        except Exception as e:

            print(f"\nError: {e}")

        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()