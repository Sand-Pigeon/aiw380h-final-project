import rag


def main():
    llm = 'qwen3:8b'
    split = 'word'

    embed_type = ['mpnet', 'minilm', 'bge']
    for embed in embed_type:
        rag.run(split, embed, llm, f"stage1-embed-{embed}")

    embed = 'mpnet'  # <- set to whichever embed won stage 1
    split_type = ['line', 'paragraph', 'page']
    for split in split_type:
        rag.run(split, embed, llm, f"stage2-chunk-{split}")

    split = 'word'  # <- set to whichever split won stage 2
    llm_type = ['qwen3:8b', 'qwen3:14b', 'GPT-4o-mini', 'Claude Haiku']
    for llm in llm_type:
        rag.run(split, embed, llm, f"stage3-llm-{llm}")


if __name__ == "__main__":
    main()
