import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Qwen2Config,
)
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_MODEL_PATH = "/path/to/local/Qwen2.5-7B-Instruct"
USE_PRETRAINED_MODEL = False   
USE_LORA = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
)
tokenizer.pad_token = tokenizer.eos_token

if USE_PRETRAINED_MODEL:
    if not os.path.isdir(LOCAL_MODEL_PATH):
        raise RuntimeError(
            "Pretrained model requested, but LOCAL_MODEL_PATH does not exist.\n"
            "This script will NOT download model weights."
        )

    model = AutoModelForCausalLM.from_pretrained(
        LOCAL_MODEL_PATH,
        torch_dtype=DTYPE,
        device_map="auto",
        local_files_only=True,   
        trust_remote_code=True,
    )

else:
    config = Qwen2Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        use_cache=False,
    )

    model = AutoModelForCausalLM.from_config(config)
    model = model.to(device=DEVICE, dtype=DTYPE)

if USE_LORA:
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

model.eval()

if USE_PRETRAINED_MODEL:
    inputs = tokenizer("Hello!", return_tensors="pt").to(model.device)
else:
    inputs = {
        "input_ids": torch.randint(
            0,
            tokenizer.vocab_size,
            (1, 16),
            device=model.device,
        )
    }

with torch.no_grad():
    out = model(**inputs)

print("Forward OK:", out.logits.shape)
