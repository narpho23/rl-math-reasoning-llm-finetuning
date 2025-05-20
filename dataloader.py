import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
import torch.nn.functional as F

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
    def filter_conversation_smoltalk(messages):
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

    """
    dataset_name - example: 'smoltalk'
    load_small - if true, will only take a small part of the dataset. used here to do small runs to check
                    if everything is working properly
    """
    def load_dataset(self, dataset_name, batch_size=16, load_small=False):
        train_ds = None
        if dataset_name == "smoltalk":
            if load_small:
                train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:100]")
            else:
                train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train")
            tokenized_dataset = train_ds.map(
                self.preprocess_smoltalk,
                batched=True,
                remove_columns=train_ds.column_names
            )
            tokenized_dataset_pt = tokenized_dataset.with_format("torch")
            train_dataloader = DataLoader(tokenized_dataset_pt, batch_size=batch_size, shuffle=False)
            return train_dataloader
        #
        # add more options here
        #
        else:
            raise ValueError("Please provide a dataset from the following: ['smoltalk', 'ultrafeedback', 'warmstart', 'countdown']")

