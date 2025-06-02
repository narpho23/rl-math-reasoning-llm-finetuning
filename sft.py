import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import torch.optim as optim
from tqdm import tqdm
import torch.nn.functional as F
from dataloader import DatasetLoader224R
from peft import get_peft_model
from peft import LoraConfig, TaskType
import wandb
from transformers import get_scheduler
from utils import generate_prompt_from_countdown, initial_hf_model_save, load_model_with_checkpoint, get_ground_truth
from countdown import compute_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SFT:
    def __init__(self, lr=0.005, epochs=1, use_lora=False, acc_steps=1, eval_reward=False, load_model_path=None, 
                 use_grad_clip=False, max_norm=1.0):
        if load_model_path:
            self.model = load_model_with_checkpoint(load_model_path)
        else:
            self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto", attn_implementation="flash_attention_2", torch_dtype="auto", trust_remote_code=True).to(device)
            # self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B").to(device)
        self.lr = lr
        # self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        self.num_epochs = epochs
        if use_lora:
            peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.2)
            self.model = get_peft_model(self.model, peft_config)
        # self.dataset_loader = DatasetLoader224R()
        self.acc_steps = acc_steps
        self.scheduler = None
        self.eval_reward = eval_reward
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        self.tokenizer.padding_side = 'left'

        self.use_grad_clip = use_grad_clip
        self.max_norm = max_norm  # Define a threshold
        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)

        self.gen_config = GenerationConfig(
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            # top_k=50,
            max_new_tokens=1024,
            # repetition_penalty=1.2,
        )
        self.model.generation_config = self.gen_config
        

    def nll_loss(self, logits, index, mask):
        log_probs_all = F.log_softmax(logits, dim=2)
        log_probs = torch.gather(log_probs_all, dim=2, index=index.unsqueeze(2)).squeeze(2)
        # assert log_probs.shape == mask.shape
        log_probs = log_probs * mask        # zero out all the query tokens
        # assert torch.sum(log_probs, dim=1).shape[0] == mask.shape[0]
        lengths = torch.sum(mask, dim=1)
        loss = torch.mean(-(torch.sum(log_probs, dim=1) / lengths))
        return loss

    """
    Why do we shift the mask and labels?
    Suppose we have the tokens:
        Prompt: what is the color of your cat
        Completion: my cat is black
        Combined: [what, is, the, color, of, your, cat, my, cat, is, black]
    Then the mask is [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    We want p(my|what is the color of your cat), p(cat|what is the color of your cat my), etc.
    When we put the input tokens (which has both prompt and completion) in the model, we get the
    logits for the next word for each step in the sequence. so if the input is "what is the color of your cat"
    we want the logit for the token corresponding to "my". This means we need to shift the input tokens
    to the left. we shift the tokens by the left too because we want to calculate the loss based on the outputs
    """
    def update(self, data, task, i=None):
        if task == 'instruct' or task == 'reason':
            input = data['input_ids'].to(device)
            # ass_mask = data['assistant_masks'].to(device)
            ass_mask = torch.roll(data['assistant_masks'], -1, dims=1).to(device) # we want to shift the assistant_mask 1s to the left

            output = self.model(input)
            output_logits = output.logits
            labels = torch.roll(input, -1, dims=1) # we want to shift the labels to the left
            loss = self.nll_loss(output_logits, labels, ass_mask) 
            log = {'Training Loss': loss.item()}
            # note that if acc_steps == 1, that effectively means no gradient accumulation
            loss /= self.acc_steps
            loss.backward()
            if self.use_grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            if (i + 1) % self.acc_steps == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
            return log
        else:
            raise ValueError("Please provide a task from the following: ['instruct', 'reason']")
        

    def evaluate(self, data, task):
        if task == 'instruct' or task == 'reason':
            input = data['input_ids'].to(device)
            # ass_mask = data['assistant_masks'].to(device)
            ass_mask = torch.roll(data['assistant_masks'], -1, dims=1).to(device) # we want to shift the assistant_mask 1s to the left
            output = self.model(input)
            output_logits = output.logits
            labels = torch.roll(input, -1, dims=1) # we want to shift the labels to the left
            loss = self.nll_loss(output_logits, labels, ass_mask) 
            return {
                'Validation Loss': loss.item(),
            }
        else:
            raise ValueError("Please provide a task from the following: ['instruct', 'reason']")
        

    """
    This only generates k=1 samples per batch
    """
    def evaluate_with_reward(self, data):
        prompts = generate_prompt_from_countdown(data)
        ground_truths = get_ground_truth(data)
        prompt_tokens = self.tokenizer(prompts, truncation=True, padding=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            completions_ids = self.model.generate(prompt_tokens['input_ids'].to(device), attention_mask=prompt_tokens['attention_mask'].to(device), 
                        generation_config=self.gen_config, eos_token_id=self.tokenizer.eos_token_id)
        completions = self.tokenizer.batch_decode(completions_ids)
        R = torch.zeros(len(completions))
        # print(len(completions))
        for i, comp in enumerate(completions):
            gt_i = ground_truths[i]
            # get rid of eos tokens (which pads at the end and causes it to fail format score)
            comp_clean = comp.replace(self.tokenizer.eos_token, '').strip()
            R[i] = compute_score(comp_clean, gt_i)
        return {'Average reward': R.mean()}
            


    def finetune(self, train_loader, eval_loader, task_name, num_saves=5):
        self.scheduler = get_scheduler(
            name="cosine",
            optimizer=self.optimizer,
            num_warmup_steps=500,
            num_training_steps= len(train_loader) / self.acc_steps,
        )
        run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity="narpho23-stanford-university",
            # Set the wandb project where this run will be logged.
            project="cs224r-project-sft-" + task_name ,
            # Track hyperparameters and run metadata.
            config={
                "learning_rate": self.lr,
                "architecture": "Qwen2.5-0.5B",
                "epochs": self.num_epochs,
            },
        )
        for epoch in range(self.num_epochs):
            self.model.train()
            print("Epoch:", epoch)
            path = "saved_models/sft_" + task_name + "_lr_" + str(self.lr) + "_epoch_" + str(epoch) + ".pt"
            for i, batch in enumerate(tqdm(train_loader)):
                log = self.update(batch, task_name, i)
                # print of training loss every 50 iterations
                if i % 50 == 0:
                    print("Iter", i, "Training loss:", log['Training Loss'])
                if (i + 1) % (len(train_loader) // num_saves) == 0:
                    self.model.eval()
                    if self.eval_reward:
                        # if epoch > -1:
                        break_num = 3
                        reward = torch.zeros((1,))
                        for j, batch in enumerate(tqdm(eval_loader)):
                            if j == break_num:
                                break
                            log = self.evaluate_with_reward(batch)
                            reward += log['Average reward']
                        reward /= break_num
                        print("Epoch", epoch, "Average Reward:", reward.item())
                        run.log({'Average Reward': reward.item()})
                    else:
                        valid_loss = torch.zeros((1,))
                        for j, batch in enumerate(tqdm(eval_loader)):
                            log = self.evaluate(batch, task_name)
                            valid_loss += log['Validation Loss']
                        valid_loss /= len(eval_loader)
                        print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
                        run.log({'Validation Loss': valid_loss.item()})
                    checkpt = "saved_models/sft_" + task_name + "_lr_" + str(self.lr) + "_epoch_" + str(epoch) + "_checkpoint_" + str(i) + ".pth"
                    torch.save(self.model.state_dict(), checkpt)
                    self.model.train()
                run.log(log)
            # torch.save(self.model.state_dict(), path)
            
            # self.model.eval()
            # # print(self.eval_reward)
            # if self.eval_reward:
            #     reward = torch.zeros((1,))
            #     # for i, batch in enumerate(tqdm(eval_loader)):
            #     batch = next(iter(eval_loader))
            #     log = self.evaluate_with_reward(batch)
            #     reward += log['Average reward']
            #     # reward /= len(eval_loader)
            #     print("Epoch", epoch, "Average Reward:", reward.item())
            #     run.log({'Average reward': reward.item()})
            # else:
            #     valid_loss = torch.zeros((1,))
            #     for i, batch in enumerate(tqdm(eval_loader)):
            #         log = self.evaluate(batch, task_name)
            #         valid_loss += log['Validation Loss']
            #     valid_loss /= len(eval_loader)
            #     print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
            #     run.log({'Validation Loss': valid_loss.item()})
        run.finish()



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--task',
        default='instruct',
        choices=('instruct', 'reason')
    )
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--num_saves', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--load_small', default='false', choices=('true', 'false'))
    parser.add_argument('--use_lora', default='false', choices=('true', 'false'))
    parser.add_argument('--acc_steps', type=int, default=1)
    parser.add_argument('--eval_reward', default='false', choices=('true', 'false'))
    parser.add_argument('--use_grad_clip', default='false', choices=('true', 'false'))
    parser.add_argument('--max_norm', type=float, default=1.0)
    parser.add_argument('--load_model_path')


    args = parser.parse_args()

    dataset_loader = DatasetLoader224R()
    task_name = args.task
    if task_name == 'instruct':
        dataset_name = 'smoltalk'
    else:
        dataset_name = 'warmstart'
    # print(task_name)

    load_small = True if args.load_small == 'true' else False
    use_lora = True if args.use_lora == 'true' else False
    eval_reward = True if args.eval_reward == 'true' else False
    use_grad_clip = True if args.use_grad_clip == 'true' else False

    print("Batch size: ", args.batch_size)
    print("Gradient accumulation steps: ", args.acc_steps)
    sft = SFT(lr=args.lr, epochs=args.epochs, acc_steps=args.acc_steps, eval_reward=eval_reward,
              load_model_path=args.load_model_path, use_grad_clip=use_grad_clip, max_norm=args.max_norm)
    train_loader = dataset_loader.load_dataset(dataset_name, "train", args.batch_size, load_small, use_lora)
    eval_loader = None
    if eval_reward:
        if task_name == 'reason':
            eval_loader = dataset_loader.load_dataset('countdown', "test", args.batch_size, load_small, use_lora)
        else:
            eval_loader = dataset_loader.load_dataset(dataset_name, "test", args.batch_size, load_small, use_lora)
    else:
        eval_loader = dataset_loader.load_dataset(dataset_name, "test", args.batch_size, load_small, use_lora)
    sft.finetune(train_loader, eval_loader, task_name, args.num_saves)