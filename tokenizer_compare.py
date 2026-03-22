import os
import socket
import sys
import warnings

from transformers import AutoTokenizer

warnings.filterwarnings("ignore")

colors = [
    "102;194;165", "252;141;98", "141;160;203",
    "231;138;195", "166;216;84", "255;217;47",
]
LOCAL_FILES_ONLY = os.getenv("HF_LOCAL_FILES_ONLY", "").strip().lower() in {
    "1", "true", "yes"
}


def huggingface_available() -> bool:
    if LOCAL_FILES_ONLY:
        return False

    try:
        with socket.create_connection(("huggingface.co", 443), timeout=2):
            return True
    except OSError:
        return False


def configure_stdio() -> None:
    # Windows terminals often default to cp1252, which can crash on Unicode output.
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def show_tokens(sentence: str, tokenizer_name: str) -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            local_files_only=not HUGGINGFACE_AVAILABLE,
        )
        token_ids = tokenizer(sentence).input_ids

        print(f"\n=== {tokenizer_name} ===")
        print(f"Vocab length: {len(tokenizer)}")
        print(f"Token count: {len(token_ids)}")

        for idx, tid in enumerate(token_ids):
            token_str = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
            print(
                f"\x1b[0;30;48;2;{colors[idx % len(colors)]}m"
                + token_str
                + "\x1b[0m",
                end=" ",
            )
        print("\n" + "=" * 50 + "\n")

    except Exception as exc:
        if not HUGGINGFACE_AVAILABLE:
            print(
                f"Failed: {tokenizer_name} -> not available in the local Hugging Face cache.\n"
            )
        else:
            print(f"Failed: {tokenizer_name} -> {exc}\n")


configure_stdio()
HUGGINGFACE_AVAILABLE = huggingface_available()

text = """
English and CAPITALIZATION
\U0001F3B5 \u9e1f
show_tokens False None elif == >= else: two tabs:"    " Three tabs: "       "
12.0*50=600
"""

models = [
    "bert-base-cased",
    "bert-base-uncased",
    "Xenova/gpt-4",
    "gpt2",
    "google/flan-t5-small",
    "bigcode/starcoder2-15b",
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2-VL-7B-Instruct",
]

print("Starting tokenizer comparison...\n")

if not HUGGINGFACE_AVAILABLE:
    print("Network unavailable. Falling back to the local Hugging Face cache only.\n")

for model in models:
    show_tokens(text, model)

print("Comparison finished.")
