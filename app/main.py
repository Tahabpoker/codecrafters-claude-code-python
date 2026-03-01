import argparse
import os
import sys
import json
import subprocess
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous coding agent. "
                "You have access to tools including bash, read, and write. "
                "Use the bash tool whenever shell commands are required. "
                "The environment is a local project directory. "
                "Do not ask for clarification if the task can be solved using tools."
            ),
        },
        {"role": "user", "content": args.p},
    ]
    tools =[
        # read
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read and return contents of a file. ",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read",
                            },
                        },
                        "required": ["file_path"],
                    }
                }
            }, 
            # write
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "description": "write content to file",
                    "parameters": {
                        "type": "object",
                        "required": ["file_path", "content"],
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to write to",
                            },
                            "content": {
                                "type": "string",
                                "description": "The content to write to the file",
                            },
                        },
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "execute a shell command",
                    "parameters": {
                        "type": "object",
                        "required": ["command"],
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "command to execute",
                            }
                        },
                    },
                },
            },
        ]

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    # print("Logs from your program will appear here!", file=sys.stderr)

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages, # type: ignore
            tools=tools,    # type: ignore
            tool_choice="auto"
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")
        
        message = chat.choices[0].message

        assistant_message = {
            "role": "assistant",
            "content": message.content,
        }

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                } for tc in message.tool_calls
            ]
        messages.append(assistant_message)

        # if no tools
        if not message.tool_calls:
            if message.content:
                print(message.content)
            break
        
        # execute tools
        for tc in message.tool_calls:
            function_name = tc.function.name.lower()
            arguments = json.loads(tc.function.arguments)

            if function_name == "read":
                with open(arguments["file_path"], "r") as f:
                    tool_result = f.read()

            elif function_name == "write":
                with open(arguments["file_path"], "w") as f:
                    f.write(arguments["content"])
                tool_result = "File written successfully" 

            elif function_name == "bash":
                result = subprocess.run(
                    arguments["command"],
                    shell=True,
                    capture_output=True,
                    text=True,
                    cwd=os.getcwd(),
                )
            
                stdout = result.stdout.strip()
                stderr = result.stderr.strip()

                if result.returncode == 0:
                    tool_result = stdout if stdout else " "
                else:
                    tool_result = f"Error: \n{stderr}"
            
            else:
                raise ValueError(f"Unknown tool: {function_name}")
            
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_result,
            })
        

if __name__ == "__main__":
    main()

