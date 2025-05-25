from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import initial_hf_model_save


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--path')

    path = args.path
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
    config = model.config
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    initial_hf_model_save(path, model, config, tokenizer)