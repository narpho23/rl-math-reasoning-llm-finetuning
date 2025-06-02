# from vllm import LLM, SamplingParams
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import torch.optim as optim
from tqdm import tqdm
import torch.nn.functional as F
from dataloader import DatasetLoader224R
from peft import get_peft_model
from peft import LoraConfig, TaskType
import wandb
# from evaluation_countdown import compute_score
from countdown import compute_score
# from utils import generate_samples_from_prompts_vllm, generate_prompt_from_countdown, initial_hf_model_save, load_model_with_checkpoint, generate_samples_from_prompts_hf
from utils import generate_prompt_from_countdown, initial_hf_model_save, load_model_with_checkpoint, get_ground_truth
import concurrent.futures
from time import time


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RLOO_HF:
    def __init__(self, checkpoint_path, lr=0.005, epochs=1, use_lora=False, use_grad_acc=False, 
                    acc_steps=4, k=4):
        # self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto", attn_implementation="flash_attention_2", torch_dtype="auto").to(device)
        # self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B").to(device)
        self.model = load_model_with_checkpoint(checkpoint_path, use_flash_attn=True).to(device)
        # self.ref_model = load_model_with_checkpoint(checkpoint_path, use_flash_attn=True).to(device)
        # self.model = torch.compile(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
        self.lr = lr
        # self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        self.num_epochs = epochs
        if use_lora:
            peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
            self.model = get_peft_model(self.model, peft_config)
        self.use_grad_acc = use_grad_acc
        self.acc_steps = acc_steps
        self.k = k

        self.tokenizer.padding_side = 'left'

        self.max_norm = 1e-5

        self.gen_config = GenerationConfig(
            do_sample=True,
            temperature=0.65,
            top_p=0.8,
            # top_k=50,
            max_new_tokens=1024,
            repetition_penalty=1.2,
        )
        self.model.generation_config = self.gen_config

    """
    How this function works:
        - R is the array that contains the rewards of each sampled completion
            - in this case, it should be of size k
        - after filling out R, we transpose it and repeat it k times. 
            - call this matrix rhs
        - now, we zero out the diagonals, then take the mean of each row. Note
            now that we have a list of means of every other reward for each idx
        - now, we just subtract it.
    """
    def calculate_completion_rewards_single(self, ground_truth, completions):
        R = torch.zeros(len(completions))
        # print(len(completions))
        for i, comp in enumerate(completions):
            # get rid of eos tokens (which pads at the end and causes it to fail format score)
            comp_clean = comp.replace(self.tokenizer.eos_token, '').strip()
            R[i] = compute_score(comp_clean, ground_truth)
        print("average score:", torch.mean(R).item())
        rhs = (R.T).repeat((len(completions), 1))
        rhs.fill_diagonal_(0)
        means = torch.mean(rhs, dim=1)
        return R - means
    

    """
    Given a list of completions (as strings), returns the weighted rewards
    for each of them, returning them as a pytorch array of size num_completions

    RECALL: completions is a list of `k` lists of `batch` completions
    """
    def calculate_completion_rewards(self, ground_truths, completions):
        k = len(completions)
        batch_size = len(completions[0])
        R_all = torch.zeros((batch_size, k))       # len(completions) == k
        for batch_idx in range(batch_size):
            completions_batch = [completions[i][batch_idx] for i in range(k)]
            R_i = self.calculate_completion_rewards_single(ground_truths[batch_idx], completions_batch)
            R_all[batch_idx, :] = R_i
        return R_all
    

    """
    Computes the nll loss given logits from forward pass output
    """
    def nll_loss(self, logits, index, mask):
        log_probs_all = F.log_softmax(logits, dim=2)
        log_probs = torch.gather(log_probs_all, dim=2, index=index.unsqueeze(2)).squeeze(2)
        log_probs = log_probs * mask        # zero out all the query tokens
        loss = torch.mean(-torch.sum(log_probs, dim=1))
        return loss

    """
    Computes the nll loss given logits from forward pass output

    Similar to regular nll_loss, but we're not doing a mean over the batches
    """
    def nll_loss_all(self, logits, index, mask):
        log_probs_all = F.log_softmax(logits, dim=2)
        log_probs = torch.gather(log_probs_all, dim=2, index=index.unsqueeze(2)).squeeze(2)
        log_probs = log_probs * mask        # zero out all the query tokens
        loss_all = -torch.sum(log_probs, dim=1)
        return loss_all

    """
    Given a set of prompts (as strings), returns the tokens
    """
    def tokenize_query(self, prompt):
        tokens_query = self.tokenizer(prompt, truncation=True, padding=True, max_length=256, return_tensors="pt")
        return tokens_query

    """
    Creates the input for a forward pass. In this version, we assume that the queries are already
    tokenized, but the completions are not. This should concatenate the query and completion and
    also return the mask that we use to calculate log probability.
    """
    def tokenize_prompt_and_completion(self, tokens_query, completion):
        tokens_completion = self.tokenizer(completion, truncation=True, padding=True, max_length=1024, return_tensors="pt").to(device)
        input_ids = torch.hstack((tokens_query['input_ids'], tokens_completion['input_ids']))
        query_attention_mask = torch.zeros(tokens_query['attention_mask'].shape, dtype=int).to(device)        # we want to mask out all query tokens for loss
        attention_mask = torch.hstack((query_attention_mask, tokens_completion['attention_mask']))
        results = {'input_ids': input_ids, 'assistant_masks': attention_mask}
        return results
    

    """
    Given the tokenized output of the prompts, generates a completion for each
    one, returned as input_ids
    """
    def generate_completion(self, prompt_tokens):
        with torch.inference_mode():
            # outputs = self.model.generate(prompt_tokens['input_ids'].to(device), attention_mask=prompt_tokens['attention_mask'].to(device), 
            #             generation_config=self.gen_config, eos_token_id=self.tokenizer.eos_token_id)
            # return outputs
            # return [self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs]
            outputs = self.model.generate(prompt_tokens['input_ids'].to(device), attention_mask=prompt_tokens['attention_mask'].to(device), 
                        generation_config=self.gen_config, eos_token_id=self.tokenizer.eos_token_id, num_return_sequences=self.k)
            return outputs


    def generate_samples_from_prompts_hf(self, prompts, num_samples):
        # TODO: parallelize sampling
        self.model.eval()
        # completion_ids = []
        # with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        #     futures = [executor.submit(self.generate_completion, prompts) for _ in range(num_samples)]
        #     for future in concurrent.futures.as_completed(futures):
        #         completion_ids.append(future.result())

        outputs = self.generate_completion(prompts)
        completion_ids = [outputs[i::num_samples] for i in range(num_samples)]

        # completion_ids = [self.generate_completion(prompts) for _ in range(num_samples)]

        return completion_ids


    def compute_loss(self, data, completions, rewards):
        total_loss = torch.zeros(rewards.shape[0]).to(device) 
        for i in range(self.k):
            sample_i = self.tokenize_prompt_and_completion(data, completions[i])
            input = sample_i['input_ids'].to(device)
            ass_mask = torch.roll(sample_i['assistant_masks'], -1, dims=1).to(device) # we want to shift the assistant_mask 1s to the left
            output = self.model(input)
            output_logits = output.logits
            labels = torch.roll(input, -1, dims=1) # we want to shift the labels to the left
            # note, nll_loss is already negative, so we don't negate it again
            # expect rewards[:, i] and nll_loss to be of shape (batch,)
            # because we're scaling it by (1/k), i think we should just be able to add it
            total_loss += (1 / self.k) * rewards[:, i] * self.nll_loss_all(output_logits, labels, ass_mask) 
        loss = total_loss.mean()    # take mean over batches
        return loss


    """
    Note that batch_size == number of prompts used

    For RLOO_HF, we expect data to be tokenized.
    """
    def update(self, data, task_name, use_grad_acc=False, acc_steps=4, i=None):
        prompts = generate_prompt_from_countdown(data)  # these are a list of strings
        ground_truths = get_ground_truth(data)
        prompt_tokens = self.tokenizer(prompts, truncation=True, padding=True, max_length=256, return_tensors="pt").to(device)
        # print(prompt_tokens)


        # note that completions is a list of k lists of batch_size completions
        # start = time()
        completions_ids = self.generate_samples_from_prompts_hf(prompt_tokens, self.k)
        # print(time() - start)
        completions = [self.tokenizer.batch_decode(completions_ids[i]) for i in range(len(completions_ids))]
        rewards = self.calculate_completion_rewards(ground_truths, completions).to(device)    # we'll just calculate all the rewards once
        # total_loss = torch.zeros(rewards.shape[0])
        # we have to iterate over each sample
        self.model.train()
        loss = self.compute_loss(prompt_tokens, completions, rewards)
        if use_grad_acc:
            loss /= acc_steps
        loss.backward()

        if use_grad_acc:
            if (i + 1) % acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
        return {
            'Training Loss': loss.item(),
        }
    # else:
    #     raise ValueError("Please provide a task from the following: ['instruct', 'reason']")
        

    def evaluate(self, data, task):
        self.model.eval()
        if task == 'instruct' or task == 'reason':
            prompts = generate_prompt_from_countdown(data)  # these are a list of strings
            ground_truths = get_ground_truth(data)
            prompt_tokens = self.tokenizer(prompts, truncation=True, padding=True, max_length=256, return_tensors="pt")


            # note that completions is a list of k lists of batch_size completions
            completions_ids = self.generate_samples_from_prompts_hf(prompt_tokens, self.k)
            completions = [self.tokenizer.batch_decode(completions_ids[i]) for i in range(len(completions_ids))]
            rewards = self.calculate_completion_rewards(ground_truths, completions)

            # we have to iterate over each sample
            loss = self.compute_loss(data, completions, rewards)

            return {
                'Validation Loss': loss.item(),
            }
        else:
            raise ValueError("Please provide a task from the following: ['instruct', 'reason']")


    def finetune(self, train_loader, eval_loader, task_name, num_saves=5):
        run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity="narpho23-stanford-university",
            # Set the wandb project where this run will be logged.
            project="cs224r-project-rloo-" + task_name ,
            # Track hyperparameters and run metadata.
            config={
                "learning_rate": self.lr,
                "architecture": "Qwen2.5-0.5B",
                "epochs": self.num_epochs,
            },
        )
        for epoch in range(self.num_epochs):
            # self.model.train()
            print("Epoch:", epoch)
            path = "saved_models/rloo_" + task_name + "_lr_" + str(self.lr) + "_epoch_" + str(epoch) + ".pt"
            for i, batch in enumerate(tqdm(train_loader)):
                # print(batch)
                log = self.update(batch, task_name, self.use_grad_acc, self.acc_steps, i)
                if i % 1 == 0:
                    print("Iter", i, "Training loss:", log['Training Loss'])
                if i % (len(train_loader) // num_saves) == 0 and i > 0:     # make checkpoints
                    checkpt = "saved_models/rloo_" + task_name + "_lr_" + str(self.lr) + "_checkpoint_" + str(i) + ".pth"
                    torch.save(self.model.state_dict(), checkpt)
                run.log(log)
            torch.save(self.model.state_dict(), path)
            
            # self.model.eval()
            valid_loss = torch.zeros((1,))
            for i, batch in enumerate(tqdm(eval_loader)):
                log = self.evaluate(batch, task_name)
                valid_loss += log['Validation Loss']
            valid_loss /= len(eval_loader)
            print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
        run.finish()



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    # parser.add_argument('--task',
    #     default='instruct',
    #     choices=('instruct', 'reason')
    # )
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--num_saves', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--k', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--load_small', default='false', choices=('true', 'false'))
    parser.add_argument('--use_lora', default='false', choices=('true', 'false'))
    parser.add_argument('--use_grad_acc', default='false', choices=('true', 'false'))
    parser.add_argument('--init_save', default='false', choices=('true', 'false'))
    parser.add_argument('--acc_steps', type=int, default=4)
    parser.add_argument('--model_path')
    parser.add_argument('--checkpoint_path')
    args = parser.parse_args()

    dataset_loader = DatasetLoader224R()
    task_name = 'reason'

    dataset_name = "countdown"

    # print(task_name)

    load_small = True if args.load_small == 'true' else False
    use_lora = True if args.use_lora == 'true' else False
    use_grad_acc = True if args.use_grad_acc == 'true' else False
    init_save = True if args.init_save == 'true' else False

    RLOO = RLOO_HF(args.checkpoint_path, lr=args.lr, epochs=args.epochs, use_grad_acc=use_grad_acc, 
               acc_steps=args.acc_steps, k=args.k)
    train_loader = dataset_loader.load_dataset(dataset_name, "train", args.batch_size, load_small, use_lora)
    eval_loader = dataset_loader.load_dataset(dataset_name, "test", args.batch_size, load_small, use_lora)
    RLOO.finetune(train_loader, eval_loader, task_name, args.num_saves)

    # python rloo.py --batch_size 1 --lr 1e-5 --use_grad_acc true --epochs 1 --checkpoint_path /home/ubuntu/cs224r-final-project/sft_models/sft_reason_lr_1e-05_epoch_7.pt 