import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from utils import target_nums_to_prompt

class DatasetLoader224R:
    def __init__(self, max_length=1024):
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
    def filter_conversation_smoltalk(self, messages, user_only=False):
        output = []
        for message in messages:
            convo = []
            for line in message:
                if line['role'] == 'user':
                    convo.append(line)
                    if user_only:
                        break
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
        # data_user = self.filter_conversation_smoltalk(data['messages'], user_only=True)
        data_condensed = self.filter_conversation_smoltalk(data['messages'])
        # results_user = self.tokenizer.apply_chat_template(
        #     data_user, # just first user-assistant interaction
        #     tokenize=True,
        #     return_tensors='pt',  # this doesn't really work for some reason
        #     padding=True,
        #     truncation=True,
        #     max_length=self.max_length,
        #     return_assistant_tokens_mask=True,
        #     chat_template=self.qwen2_5_vl_template_add_generation,
        #     return_dict=True
        # )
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
        tokens_query = self.tokenizer(data['query'], truncation=True, padding=True, max_length=256, return_tensors="pt", padding_side="left")
        tokens_completion = self.tokenizer(data['completion'], truncation=True, padding=True, max_length=1024, return_tensors="pt", padding_side="right")

        # unmask the <eos> token
        end = torch.sum(tokens_completion['attention_mask'], dim=1).tolist()
        # print(tokens_completion['input_ids'].shape[1]-1)
        for i, idx in enumerate(end):
            tokens_completion['attention_mask'][i][min(idx, tokens_completion['input_ids'].shape[1]-1)] = 1

        input_ids = torch.hstack((tokens_query['input_ids'], tokens_completion['input_ids']))
        query_attention_mask = torch.zeros(tokens_query['attention_mask'].shape, dtype=int)        # we want to mask out all query tokens for loss
        attention_mask = torch.hstack((query_attention_mask, tokens_completion['attention_mask']))
        results = {'input_ids': input_ids, 'assistant_masks': attention_mask}
        return results


    def preprocess_countdown(self, data):
        target = data['target']
        nums = data['nums']
        lengths = [4 for i in range(len(target))]
        for i, row in enumerate(nums):
            if len(row) < 4:
                nums[i].append(-1) # padding
                lengths[i] -= 1
            
        results = {'target': target, 'nums': nums, 'lengths': lengths}
        return results


    def preprocess_countdown_tokenize(self, data):
        target = data['target']
        nums = data['nums']
        prompts = []
        for i in range(len(target)):
            prompts.append(target_nums_to_prompt(target[i], nums[i]))
        tokens_query = self.tokenizer(prompts, truncation=True, padding=True, max_length=256, return_tensors="pt")
        # print(tokens_query)
        return tokens_query


    """
    dataset_name - example: 'smoltalk'
    load_small - if true, will only take a small part of the dataset. used here to do small runs to check
                    if everything is working properly
    """
    def load_dataset(self, dataset_name, split="train", batch_size=16, load_small=False, use_lora=False, tokenize=False):
        train_ds = None
        if dataset_name == "smoltalk":
            if load_small:
                train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split+"[:100]")
            else:
                # print("Loading full dataset")
                # train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split)
                if split == "train":
                    train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split+"[:5000]")
                else:
                    train_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split+"[:100]")
            tokenized_dataset = train_ds.map(
                self.preprocess_smoltalk,
                batched=True,
                remove_columns=train_ds.column_names
            )
            tokenized_dataset_pt = tokenized_dataset.with_format("torch")
            train_dataloader = DataLoader(tokenized_dataset_pt, batch_size=batch_size, shuffle=True)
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
        elif dataset_name == "countdown":
            if load_small:
                ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split=split+"[:100]")
            else:
                if split == 'train':
                    # ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:392000]")
                    ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:1000]")
                elif split == 'val':
                    # ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[392000:441000]")
                    ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[2000:2100]")
                elif split == 'test':
                    # ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[441000:]")
                    ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[6000:6400]")
            if tokenize:
                processed_dataset = ds.map(
                    self.preprocess_countdown_tokenize,
                    batched=True,
                    remove_columns=ds.column_names
                )
            else:
                processed_dataset = ds.map(
                    self.preprocess_countdown,
                    batched=True,
                    remove_columns=ds.column_names
                )
            processed_dataset_pt = processed_dataset.with_format("torch")
            dataloader = DataLoader(processed_dataset_pt, batch_size=batch_size, shuffle=True)
            return dataloader
        
        # add more options here
        #
        else:
            raise ValueError("Please provide a dataset from the following: ['smoltalk', 'ultrafeedback', 'warmstart', 'countdown']")
        

 