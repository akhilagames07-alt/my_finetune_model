# ...existing code...
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer

# 1. Training examples
examples = [
    {"text": "Hello -> Hi there!"},
    {"text": "What is AI? -> AI means giving intelligence to computers."},
    {"text": "Tell me a joke -> Why did the computer sneeze? It had a virus!"}
]

# 2. Convert to dataset
dataset = Dataset.from_list(examples)

# 3. Load model and tokenizer
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)
model.config.pad_token_id = tokenizer.pad_token_id

# 4. Preprocess
def preprocess(example):
    tokens = tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)
    # make labels; ignore padding in loss by using -100
    labels = [(tid if tid != tokenizer.pad_token_id else -100) for tid in tokens["input_ids"]]
    tokens["labels"] = labels
    return tokens

tokenized_dataset = dataset.map(preprocess, remove_columns=["text"])

# 5. Training settings
training_args = TrainingArguments(
    output_dir="./trained_model",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    logging_steps=1,
    save_steps=10,
)

# 6. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# 7. Start training
trainer.train()

# 8. Save model
trainer.save_model("./trained_model")
# ...existing code...