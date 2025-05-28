import torch
from transformers import AutoModelForCausalLM
import torch.optim as optim
from tqdm import tqdm
import torch.nn.functional as F
from dataloader import DatasetLoader224R
from peft import get_peft_model
from peft import LoraConfig, TaskType
import wandb
from transformers import get_scheduler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SFT:
    def __init__(self, lr=0.005, epochs=1, use_lora=False, use_grad_acc=False, acc_steps=4):
        self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", device_map="auto", attn_implementation="flash_attention_2", torch_dtype="auto").to(device)
        # self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B").to(device)
        self.lr = lr
        # self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr)
        self.num_epochs = epochs
        if use_lora:
            peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
            self.model = get_peft_model(self.model, peft_config)
        # self.dataset_loader = DatasetLoader224R()
        self.use_grad_acc = use_grad_acc
        self.acc_steps = acc_steps
        self.scheduler = None
        
        

    def nll_loss(self, logits, index, mask):
        log_probs_all = F.log_softmax(logits, dim=2)
        log_probs = torch.gather(log_probs_all, dim=2, index=index.unsqueeze(2)).squeeze(2)
        # assert log_probs.shape == mask.shape
        log_probs = log_probs * mask        # zero out all the query tokens
        # assert torch.sum(log_probs, dim=1).shape[0] == mask.shape[0]
        loss = torch.mean(-torch.sum(log_probs, dim=1))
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
    def update(self, data, task, use_grad_acc=False, acc_steps=4, i=None):
        if task == 'instruct' or task == 'reason':
            input = data['input_ids'].to(device)
            # ass_mask = data['assistant_masks'].to(device)
            ass_mask = torch.roll(data['assistant_masks'], -1, dims=1).to(device) # we want to shift the assistant_mask 1s to the left
            output = self.model(input)
            output_logits = output.logits
            labels = torch.roll(input, -1, dims=1) # we want to shift the labels to the left
            loss = self.nll_loss(output_logits, labels, ass_mask) 
            log = {'Training Loss': loss.item()}
            if use_grad_acc:
                loss /= acc_steps
                loss.backward()
                if (i + 1) % acc_steps == 0:
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
            else:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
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
                log = self.update(batch, task_name, self.use_grad_acc, self.acc_steps, i)
                if i % 50 == 0:
                    print("Iter", i, "Training loss:", log['Training Loss'])
                if i % 1000 == 0 and i > 0:
                    self.model.eval()
                    valid_loss = torch.zeros((1,))
                    for i, batch in enumerate(tqdm(eval_loader)):
                        log = self.evaluate(batch, task_name)
                        valid_loss += log['Validation Loss']
                    valid_loss /= len(eval_loader)
                    print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
                    run.log({'Validation Loss': valid_loss.item()})
                    self.model.train()
                # if i % (len(train_loader) // num_saves) == 0 and i > 0:     # make checkpoints
                    checkpt = "saved_models/sft_" + task_name + "_lr_" + str(self.lr) + "_checkpoint_" + str(i) + ".pth"
                    torch.save(self.model.state_dict(), checkpt)

                    # self.model.eval()
                    # valid_loss = torch.zeros((1,))
                    # for i, batch in enumerate(tqdm(eval_loader)):
                    #     log_eval = self.evaluate(batch, task_name)
                    #     valid_loss += log_eval['Validation Loss']
                    # valid_loss /= len(eval_loader)
                    # print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
                    # log['Validation Loss'] = valid_loss.item()
                run.log(log)
            torch.save(self.model.state_dict(), path)
            
            self.model.eval()
            valid_loss = torch.zeros((1,))
            for i, batch in enumerate(tqdm(eval_loader)):
                log = self.evaluate(batch, task_name)
                valid_loss += log['Validation Loss']
            valid_loss /= len(eval_loader)
            print("Epoch", epoch, "Avg validation loss:", valid_loss.item())
            run.log({'Validation Loss': valid_loss.item()})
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
    parser.add_argument('--use_grad_acc', default='false', choices=('true', 'false'))
    parser.add_argument('--acc_steps', type=int, default=4)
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
    use_grad_acc = True if args.use_grad_acc == 'true' else False

    sft = SFT(lr=args.lr, epochs=args.epochs, use_grad_acc=use_grad_acc, acc_steps=args.acc_steps)
    train_loader = dataset_loader.load_dataset(dataset_name, "train", args.batch_size, load_small, use_lora)
    eval_loader = dataset_loader.load_dataset(dataset_name, "test", args.batch_size, load_small, use_lora)
    sft.finetune(train_loader, eval_loader, task_name, args.num_saves)