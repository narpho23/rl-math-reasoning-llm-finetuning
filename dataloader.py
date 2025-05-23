import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

class DatasetLoader224R:
    def __init__(self, max_length=1000):
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        self.max_length = max_length
        # self.train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")
        self.qwen2_5_vl_template_add_generation = (
            "{% set image_count = namespace(value=0) %}"
            "{% set video_count = namespace(value=0) %}"
            "{% for message in messages %}"
            "{% if loop.first and message['role'] != 'system' %}"
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "{% endif %}"
            "<|im_start|>{{ message['role'] }}\n"
            "{% if message['content'] is string %}"
            "{% if message['role'] == 'assistant' %}"
            "{% generation %}"
            "{{ message['content'] }}"
            "{% endgeneration %}"
            "{% else %}"
            "{{ message['content'] }}"
            "{% endif %}"
            "<|im_end|>\n"
            "{% else %}"
            "{% for content in message['content'] %}"
            "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
            "{% set image_count.value = image_count.value + 1 %}"
            "{% if add_vision_id %}"
            "Picture {{ image_count.value }}: "
            "{% endif %}"
            "<|vision_start|><|image_pad|><|vision_end|>"
            "{% elif content['type'] == 'video' or 'video' in content %}"
            "{% set video_count.value = video_count.value + 1 %}"
            "{% if add_vision_id %}"
            "Video {{ video_count.value }}: "
            "{% endif %}"
            "<|vision_start|><|video_pad|><|vision_end|>"
            "{% elif 'text' in content %}"
            "{% if message['role'] == 'assistant' %}"
            "{% generation %}"
            "{{ content['text'] }}"
            "{% endgeneration %}"
            "{% else %}"
            "{{ content['text'] }}"
            "{% endif %}"
            "{% endif %}"
            "{% endfor %}"
            "<|im_end|>\n"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "<|im_start|>assistant\n"
            "{% endif %}"
        )


    """
    Here, we want to take just the first user-assistant interaction from a message.
    In the smoltalk dataset, there is usually 3 pairs of these interactions, but
    there are also sometimes content from the 'system' role. We just want the first
    of these pairs (which the TAs said should be fine)
    """
    def filter_conversation_smoltalk(self, messages):
        output = []
        for message in messages:
            convo = []
            for line in message:
                if line['role'] == 'user':
                    convo.append(line)
                elif line['role'] == 'assistant':
                    convo.append(line)
                    break
            assert len(convo) == 2
            output.append(convo)
        return output

    """
    This is where we preprocess a batch of messages. We use tokenizer
    apply_chat_template.
    """
    def preprocess_smoltalk(self, data):
        data_condensed = self.filter_conversation_smoltalk(data['messages'])
        results = self.tokenizer.apply_chat_template(
            data_condensed, # just first user-assistant interaction
            tokenize=True,
            return_tensors='pt',  # this doesn't really work for some reason
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_assistant_tokens_mask=True,
            chat_template=self.qwen2_5_vl_template_add_generation,
            return_dict=True
        )
        return results
    

    def preprocess_warmstart(self, data):
        tokens_query = self.tokenizer(data['query'], truncation=True, padding=True, max_length=256, return_tensors="pt")
        tokens_completion = self.tokenizer(data['completion'], truncation=True, padding=True, max_length=1024, return_tensors="pt")
        input_ids = torch.hstack((tokens_query['input_ids'], tokens_completion['input_ids']))
        query_attention_mask = torch.zeros(tokens_query['attention_mask'].shape, dtype=int)        # we want to mask out all query tokens for loss
        attention_mask = torch.hstack((query_attention_mask, tokens_completion['attention_mask']))
        results = {'input_ids': input_ids, 'assistant_masks': attention_mask}
        return results


    """
    dataset_name - example: 'smoltalk'
    load_small - if true, will only take a small part of the dataset. used here to do small runs to check
                    if everything is working properly
    """
    def load_dataset(self, dataset_name, split="train", batch_size=16, load_small=False, use_lora=False):
        train_ds = None
        if dataset_name == "smoltalk":
            if load_small:
                train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:100]")
            else:
                print("Loading full dataset")
                train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")
            tokenized_dataset = train_ds.map(
                self.preprocess_smoltalk,
                batched=True,
                remove_columns=train_ds.column_names
            )
            tokenized_dataset_pt = tokenized_dataset.with_format("torch")
            train_dataloader = DataLoader(tokenized_dataset_pt, batch_size=batch_size, shuffle=False)
            return train_dataloader
        elif dataset_name == "warmstart":
            if load_small:
                train_ds = load_dataset("Asap7772/cog_behav_all_strategies", split=split+"[:100]")
            else:
                train_ds = load_dataset("Asap7772/cog_behav_all_strategies", split=split)
            tokenized_dataset = train_ds.map(
                self.preprocess_warmstart,
                batched=True,
                remove_columns=train_ds.column_names
            )
            tokenized_dataset_pt = tokenized_dataset.with_format("torch")
            train_dataloader = DataLoader(tokenized_dataset_pt, batch_size=batch_size, shuffle=True)
            return train_dataloader
        # elif dataset_name == "countdown":
        #     if load_small:
        #         train_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:100]")
        #     else:
        #         if train_split:
        #             train_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:350000]")
        #         elif validation_split:
        #             train_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:350000]")
        #         elif test_split:
        #             train_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[350000:]")
        #     tokenized_dataset = train_ds.map(
        #         self.preprocess_warmstart,
        #         batched=True,
        #         remove_columns=train_ds.column_names
        #     )
        #     tokenized_dataset_pt = tokenized_dataset.with_format("torch")
        #     train_dataloader = DataLoader(tokenized_dataset_pt, batch_size=batch_size, shuffle=False)
        #     return train_dataloader
        #
        # add more options here
        #
        else:
            raise ValueError("Please provide a dataset from the following: ['smoltalk', 'ultrafeedback', 'warmstart', 'countdown']")
        

    def generate_prompt_from_countdown(self, data):
        target = data['target']
        nums = data['nums']
        prompt = f"A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\nUser: Using the numbers [{nums}], create an equation that equals {target}. You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.\nAssistant: Let me solve this step by step."
        return prompt

