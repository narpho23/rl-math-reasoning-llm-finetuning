import torch
# from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
# from unsloth import FastLanguageModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



"""
Countdown data is formatted as 
    - target: int
    - nums: list of ints
After processing the dataset, we also have
    - lengths

This function takes a batch of those and converts them into a list of strings,
where each string is the prompt.

Note that because Dataloader needs the nums lengths to be the same, we needed to
pad the nums with an arbitrary number (-1) and have an additional array containing 
the correct length of nums so the padding is sliced out.
"""
def generate_prompt_from_countdown(batch):
    ground_truths = get_ground_truth(batch)
    prompts = []
    for i in range(len(ground_truths)):
        prompt = target_nums_to_prompt(ground_truths[i]['target'], ground_truths[i]['numbers'])
        prompts.append(prompt)
    return prompts


def get_ground_truth(batch):
    target = batch['target'].tolist()
    nums = batch['nums'].tolist()
    lengths = batch['lengths'].tolist()
    ground_truths = []
    for i in range(len(target)):
        ground_truths.append({'target': target[i], 'numbers': nums[i][:lengths[i]]})
    return ground_truths


def target_nums_to_prompt(target, nums):
    return f"A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\nUser: Using the numbers {nums}, create an equation that equals {target}. You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.\nAssistant: Let me solve this step by step."


def load_model_with_checkpoint(checkpoint_path, use_flash_attn=True):
    state_dict = torch.load(checkpoint_path, weights_only=True)
    if use_flash_attn:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto", attn_implementation="flash_attention_2", torch_dtype=torch.bfloat16, trust_remote_code=True)
        # model = FastLanguageModel.from_pretrained("unsloth/Qwen2.5-0.5B", max_seq_length=1024, load_in_4bit=True)
    else:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.load_state_dict(state_dict)
    return model


def initial_hf_model_save(path, model, config, tokenizer):
    model.save_pretrained(path)
    config.save_pretrained(path)
    tokenizer.save_pretrained(path)


def hf_model_save(path, model):
    model.save_pretrained(path)


"""
Use a saved huggingface model to generate samples using vllm. Note that
vllm expects prompts to be strings, not input_ids

You need to save the huggingface model in a directory first, which in
this function is `model_path`. 
"""
# def generate_samples_from_prompts_vllm(prompts, model_path, num_samples, sampling_params, gpu_memory_utilization=0.9):
#     llm = LLM(model=model_path, gpu_memory_utilization=gpu_memory_utilization, max_model_len=1024, max_num_seqs=1)
#     completions = []
#     for _ in range(num_samples):
#         completion = llm.generate(prompts, sampling_params)
#         completions.append(completion)
#     return completions