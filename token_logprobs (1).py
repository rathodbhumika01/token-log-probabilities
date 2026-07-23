import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

MODEL_NAME = "gpt2"
MAX_NEW_TOKENS = 30

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


def color_for_prob(p):
    if p >= 0.5:
        return GREEN
    elif p >= 0.1:
        return YELLOW
    else:
        return RED


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()

    prompt = input("Enter your prompt: ")

    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    set_seed(42)  # makes the output the same every time for the same prompt

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output.sequences[0][input_ids.shape[1]:]
    scores = output.scores

    print("\nPrompt:", prompt)
    print("Generated:", tokenizer.decode(generated_ids))
    print()

    header = f"{'Token':<15}{'LogProb':<12}{'Probability':<14}{'Cumulative':<14}Color"
    print(header)
    print("-" * len(header))

    cumulative_prob = 1.0

    for token_id, score in zip(generated_ids, scores):
        log_probs = torch.log_softmax(score[0], dim=-1)
        token_log_prob = log_probs[token_id].item()
        token_prob = torch.exp(torch.tensor(token_log_prob)).item()
        cumulative_prob *= token_prob

        token_str = tokenizer.decode([token_id]).replace("\n", "\\n")
        color = color_for_prob(token_prob)

        print(f"{color}{token_str:<15}{token_log_prob:<12.4f}"
              f"{token_prob:<14.4f}{cumulative_prob:<14.6e}{RESET}")

    print("\nColor key: GREEN = high confidence (>=0.5), "
          "YELLOW = medium (0.1-0.5), RED = low (<0.1)")


if __name__ == "__main__":
    main()