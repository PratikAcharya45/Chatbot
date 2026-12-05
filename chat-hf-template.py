import re
import sys

from transformers import TextStreamer, pipeline

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM_PROMPT = "You are a helpful assistant."


class WordWrapStreamer(TextStreamer):
    def __init__(self, tokenizer, width=80, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.width = width
        self.col = 0

    def on_finalized_text(self, text, stream_end=False):
        for part in re.findall(r"\s+|\S+", text):
            if "\n" in part:
                sys.stdout.write(part)
                self.col = len(part.rsplit("\n", 1)[-1])
            elif self.col and self.col + len(part) > self.width:
                sys.stdout.write("\n")
                self.col = 0
                if not part.isspace():
                    sys.stdout.write(part)
                    self.col = len(part)
            else:
                sys.stdout.write(part)
                self.col += len(part)
        if stream_end:
            sys.stdout.write("\n")
            self.col = 0
        sys.stdout.flush()


SUMMARY_PREFIX = "[Earlier conversation summary]: "


class ChatSession:
    def __init__(self, generator):
        self.generator = generator
        self.tokenizer = generator.tokenizer
        self.limit = generator.model.config.max_position_embeddings
        self.context = [{"role": "system", "content": SYSTEM_PROMPT}]

    def token_count(self, messages, for_reply=False):
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=for_reply
        )
        return len(tokens)

    def show_context(self):
        used = self.token_count(self.context)
        print(f"Context used: {used:,} / {self.limit:,} tokens ({used / self.limit:.2%})")
        if len(self.context) == 1:
            print("This session has no conversation yet.")
        for message in self.context[1:]:
            if message["role"] == "assistant" and message["content"].startswith(SUMMARY_PREFIX):
                print("Conversation summary:")
                print(message["content"][len(SUMMARY_PREFIX):])
                continue
            print(f"{message['role'].capitalize()}: {message['content']}")

    def compact_context(self):
        if len(self.context) == 1:
            print("Start chatting first. There is nothing to summarize yet.")
            return

        before = self.token_count(self.context)
        transcript = "\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in self.context[1:]
        )
        instruction = "Summarize the conversation above in up to three short bullet points. Keep the key facts."
        summary_prompt = [
            self.context[0],
            {"role": "user", "content": transcript + "\n\n" + instruction}
        ]
        prefix = SUMMARY_PREFIX
        compacted = [self.context[0], {"role": "assistant", "content": prefix}]
        # Leave room for the summary and make it shorter than the original chat.
        allowance = min(200, self.limit - self.token_count(summary_prompt, True),
                        before - self.token_count(compacted) - 1)
        if allowance <= 0:
            print("There is too little room for a shorter summary. Context kept.")
            return

        results = self.generator(summary_prompt, max_new_tokens=allowance,
                                 do_sample=False, return_full_text=False)
        summary = results[0]["generated_text"].strip()
        normalized = re.sub(r"[^a-z0-9 ]", "", summary.lower()).strip()
        if not normalized or normalized in (
            re.sub(r"[^a-z0-9 ]", "", msg.lower()).strip()
            for msg in (SYSTEM_PROMPT, instruction)
        ):
            print("The model returned no usable summary. Original conversation kept.")
            return
        compacted[1]["content"] = prefix + summary
        after = self.token_count(compacted)
        if summary and after < before:
            self.context = compacted
            print(f"Context compacted: {before:,} -> {after:,} tokens.")
        else:
            print("The summary did not reduce the context. Original conversation kept.")

    def generate_response(self, text):
        messages = self.context + [{"role": "user", "content": text}]
        remaining = self.limit - self.token_count(messages, for_reply=True)
        if remaining <= 0:
            print("Context is full. Use /compact or shorten your message.")
            return

        streamer = WordWrapStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        print("Assistant: ", end="", flush=True)
        streamer.col = len("Assistant: ")
        results = self.generator(
            messages, max_new_tokens=min(500, remaining), do_sample=True,
            temperature=0.7, top_p=0.9, streamer=streamer
        )
        response = results[0]["generated_text"][-1]["content"]
        messages.append({"role": "assistant", "content": response})
        self.context = messages

    def prompt(self, user_input):
        text = user_input.strip()
        command = text.lower()
        if command == "/quit":
            return False
        if command == "/help":
            print("/context  Show stored messages and their token count\n"
                  "/compact  Summarize the conversation and keep the system prompt\n"
                  "/reset    Start a fresh conversation\n"
                  "/switch NAME  Create or resume a named conversation\n"
                  "/sessions     List conversations\n"
                  "/quit     Exit the chatbot\n"
                  "/help     Show these commands")
        elif command == "/reset":
            self.context = self.context[:1]
            print("Conversation reset.")
        elif command == "/context":
            self.show_context()
        elif command == "/compact":
            self.compact_context()
        elif text.startswith("/"):
            print("Unknown command. Type /help for commands.")
        elif text:
            self.generate_response(text)
        return True


def main():
    print("Loading...")
    generator = pipeline("text-generation", model=MODEL)
    active = "main"
    sessions = {active: ChatSession(generator)}
    print("Chat session started. Type /help for commands.")
    try:
        while True:
            text = input(f"[{active}] You: ").strip()
            parts = text.split(maxsplit=1)
            if not parts:
                continue
            command = parts[0].lower()
            if command == "/switch":
                if len(parts) == 1:
                    print("Usage: /switch NAME")
                    continue
                active = parts[1]
                if active not in sessions:
                    sessions[active] = ChatSession(generator)
                print(f"Active session: {active}")
            elif text.lower() == "/sessions":
                for name in sessions:
                    print("* " + name if name == active else "  " + name)
            elif not sessions[active].prompt(text):
                break
    except (EOFError, KeyboardInterrupt):
        print()
    print("Goodbye!")


if __name__ == "__main__":
    main()
