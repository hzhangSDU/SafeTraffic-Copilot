#!/usr/bin/env python
# coding=utf-8
# Modified for AutoDL offline environment

import json
import logging
import math
import os
import sys
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import chain
import deepspeed
from typing import Optional,List,Union,Dict
import numpy as np
import datasets
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch.utils.data.sampler import WeightedRandomSampler
import transformers
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
    is_torch_tpu_available,
    set_seed
)
from transformers.testing_utils import CaptureLogger
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.versions import require_version

logger = logging.getLogger(__name__)

MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    model_type: Optional[str] = field(default=None)
    config_overrides: Optional[str] = field(default=None)
    config_name: Optional[str] = field(default=None)
    tokenizer_name: Optional[str] = field(default=None)
    cache_dir: Optional[str] = field(default=None)
    lora_r: Optional[int] = field(default=16)
    lora_alpha: Optional[int] = field(default=32)
    target_modules: Optional[str] = field(default='q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj')
    use_fast_tokenizer: bool = field(default=True)
    load_in_bits: Optional[int] = field(default=8)
    model_revision: str = field(default="main")
    use_auth_token: bool = field(default=False)
    torch_dtype: Optional[str] = field(default=None)

    def __post_init__(self):
        if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
            raise ValueError("--config_overrides can't be used in combination with --config_name or --model_name_or_path")
        if type(self.target_modules)==str:
            self.target_modules = self.target_modules.split(',')

@dataclass
class DataTrainingArguments:
    task_type: str = field(default='number of injuried people')
    data_source: str = field(default="WA")
    train_on_inputs: bool = field(default=False)
    dataset_name: Optional[str] = field(default=None)
    dataset_config_name: Optional[str] = field(default=None)
    train_files: Optional[List[str]] = field(default=None)
    validation_files: Optional[List[str]] = field(default=None)
    test_files: Optional[List[str]] = field(default=None)
    max_train_samples: Optional[int] = field(default=None)
    max_eval_samples: Optional[int] = field(default=None)
    streaming: bool = field(default=False)
    block_size: Optional[int] = field(default=None)
    overwrite_cache: bool = field(default=False)
    validation_split_percentage: Optional[int] = field(default=5)
    preprocessing_num_workers: Optional[int] = field(default=None)
    keep_linebreaks: bool = field(default=True)

    def __post_init__(self):
        if self.dataset_name is None and self.train_files is None and self.validation_files is None:
            raise ValueError("Need either a dataset name or a training/validation file.")

class SavePeftModelCallback(TrainerCallback):
    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if state.is_world_process_zero:
            print('+++++++++++++++++save call back++++++++++++++++')
            checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
            pytorch_model_path = os.path.join(checkpoint_folder, "pytorch_model.bin")
            if os.path.exists(pytorch_model_path):
                os.remove(pytorch_model_path)
            params_checkpoint = OrderedDict()
            for k, v in kwargs["model"].named_parameters():
                if v.requires_grad:
                    params_checkpoint[k] = v.detach().cpu()
            torch.save(params_checkpoint, f'{checkpoint_folder}/pytorch_model.pt')
            return control
        
def load_model(model, path):
    save_model = torch.load(os.path.join(path, 'pytorch_model.pt'))
    model_dict = model.state_dict()
    state_dict = {k:v for k,v in save_model.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    model.load_state_dict(model_dict)
    print(f"Loaded model from {path}")    
    tokenizer = AutoTokenizer.from_pretrained(path)
    return tokenizer

def smart_tokenizer_and_embedding_resize(special_tokens_dict: Dict, tokenizer: transformers.PreTrainedTokenizer, model: transformers.PreTrainedModel):
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        if model.get_output_embeddings() is not None:
            output_embeddings = model.get_output_embeddings().weight.data
            output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
            output_embeddings[-num_new_tokens:] = output_embeddings_avg

meta_data = {
    "WA": {
        "task_type": ["number_of_injuried_people", "severity", "accident_type"],
        "description": {
            "number_of_injuried_people": "number of injuried people",
            "severity": "severity",
            "accident_type": "accident type"
        },
        "special_tokens":{
            "number_of_injuried_people": ["<ZERO>", "<ONE>", "<TWO>", "<THREE OR MORE THAN THREE>"],
            "severity": ["<NO APPARENT INJURY>", "<POSSIBLE INJURY>", "<MINOR INJURY>", "<SERIOUS INJURY>", "<FATAL>"],
            "accident_type": ["<SINGLE VEHICLE WITH OBJECT>", "<ANGLE IMPACTS_RIGHT>", "<OTHER>", "<SIDESWIPES_LEFT>", "<FRONT END COLLISIONS>", "<REAR END COLLISIONS>", "<OVERTURN>", "<ANIMAL COLLISIONS>", "<PEDESTRIAN COLLISIONS>", "<SIDESWIPES_RIGHT>", "<PEDALCYCLIST COLLISIONS>", "<HEAD ON COLLISIONS>", "<OFF ROAD>", "<ANGLE IMPACTS_LEFT>" ],
        },
        "tokens_explanation":{
            "number_of_injuried_people": "number of injuried people",
            "severity": "severity",
            "accident_type": "accident type" 
        }
    },
    "IL": {
        "task_type": ["number_of_injuried_people", "severity", "accident_type"],
        "description": {
            "number_of_injuried_people": "number of injuried people",
            "severity": "severity",
            "accident_type": "accident type"
        },
        "special_tokens":{
            "number_of_injuried_people": ["<ZERO>", "<ONE>", "<TWO>", "<THREE OR MORE THAN THREE>"],
            "severity": ["<NO APPARENT INJURY>", "<POSSIBLE INJURY>", "<MINOR INJURY>", "<SERIOUS INJURY>", "<FATAL>"],
            "accident_type": ["<FRONT TO REAR>", "<TURNING>", "<SIDESWIPE SAME DIRECTION>", "<PARKED MOTO VEHICLE>", "<COLLISION WITH OBJECTS>", "<ANGLE IMPACTS>", "<ANIMAL COLLISIONS>", "<PEDESTRIAN COLLISIONS>", "<SIDESWIPE OPPOSITE DIRECTION>", "<OVERTURNED>", "<PEDALCYCLIST COLLISIONS>", "<FRONT TO FRONT>", "<REAR TO FRONT>", "<OTHERS>", "<REAR TO SIDE>", "<REAR TO REAR>"]
        },
        "tokens_explanation":{
            "number_of_injuried_people": "number of injuried people",
            "severity": "severity",
            "accident_type": "accident type"
        }    
    }
}

class ACCTrainer(Trainer):
    def _get_train_sampler(self):
        if self.args.world_size <= 1:
            generator = torch.Generator()
            generator.manual_seed(self.args.seed)
            counts_of_classes = {}
            for data_item in self.train_dataset:
                cur_class = data_item['labels'][-1]
                if cur_class == -100: continue
                if cur_class not in counts_of_classes.keys():
                    counts_of_classes[cur_class] = 1
                else:
                    counts_of_classes[cur_class] += 1
            if not counts_of_classes:
                return super()._get_train_sampler()
            classes_weights = dict([(k, len(self.train_dataset)/(v+1)) for k,v in counts_of_classes.items()])
            weights = []
            for data_item in self.train_dataset:
                label = data_item['labels'][-1]
                if label == -100: weights.append(0)
                else: weights.append(classes_weights.get(label, 1.0))
            sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
            return sampler
        return super()._get_train_sampler()

def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S", handlers=[logging.StreamHandler(sys.stdout)])
    
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    set_seed(training_args.seed)

    # 1. 准备数据文件路径
    data_files = {}
    dataset_args = {}
    if data_args.train_files is not None: data_files["train"] = data_args.train_files
    if data_args.validation_files is not None: data_files["validation"] = data_args.validation_files
    if data_args.validation_files is not None: data_files["test"] = data_args.test_files
    
    extension = (data_args.train_files[0].split(".")[-1] if data_args.train_files is not None else data_args.validation_files[0].split(".")[-1])
    if extension == "txt":
        extension = "text"
        dataset_args["keep_linebreaks"] = data_args.keep_linebreaks

    if extension == "csv":
        raw_datasets = load_dataset("csv", data_files=data_files, cache_dir=os.path.join(training_args.output_dir,'dataset_cache'), **dataset_args)
    else:
        raw_datasets = load_dataset(extension, data_files=data_files, cache_dir=os.path.join(training_args.output_dir,'dataset_cache'), token=True if model_args.use_auth_token else None, **dataset_args)

    # 2. 准备 Prompt
    task_type = data_args.task_type
    data_source = data_args.data_source
    description = meta_data[data_source]['description'][task_type]
    special_tokens = meta_data[data_source]['special_tokens'][task_type]
    tokens_explanation = meta_data[data_source]['tokens_explanation'][task_type]

    if 'Llama-3' in model_args.model_name_or_path:
        system_prompt = (
            f'<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
            f'You are a helpful assistant to predict the traffic accident. '
            f'Please predict the {description} of the accident choosing from the following tokens: {tokens_explanation}.<|eot_id|>'
            f'<|start_header_id|>user<|end_header_id|>\n\n'
        )
        gpt_prompt = '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nThe answer is: '
    else:
        system_prompt = f'System: You are a helpful assistant to predict the traffic accident. Please predict the {description} of the accident choosing from the following tokens: {tokens_explanation}. \n User: '
        gpt_prompt = 'Assistant: The answer is: '

    logger.info(f'system prompt: {system_prompt}, gpt_prompt: {gpt_prompt}')

    # 3. 数据预处理
    def process_dataset(x):
        try:
            content = x['text']
            parts = content.split('Assistant:')
            human_part = parts[0].split('Human:')[1]
            target_part = parts[1].replace('<\s>', '').replace('</s>', '').strip()
            return {
                'input': system_prompt + human_part + gpt_prompt,
                'target': target_part
            }
        except Exception:
            return {'input': '', 'target': ''}

    raw_datasets = raw_datasets.map(process_dataset, remove_columns=['text'])
    raw_datasets = raw_datasets.filter(lambda x: len(x['input']) > 10)
    
    if len(raw_datasets["train"]) == 0:
        raise ValueError("Dataset empty! Check if CSV format matches 'Human:... Assistant:...'")

    if "validation" not in raw_datasets.keys():
        raw_datasets["validation"] = load_dataset("csv", data_files=data_files, split=f"train[:{data_args.validation_split_percentage}%]", **dataset_args)

    # 4. 加载模型与分词器
    config_kwargs = {"cache_dir": model_args.cache_dir, "revision": model_args.model_revision, "token": True if model_args.use_auth_token else None}
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=model_args.use_fast_tokenizer, padding_side='right', **config_kwargs)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=model_args.lora_r, lora_alpha=model_args.lora_alpha, target_modules=model_args.target_modules,
        fan_in_fan_out=False, lora_dropout=0.05, inference_mode=False, bias="none", task_type="CAUSAL_LM"
    )
    
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        load_in_8bit=(model_args.load_in_bits==8),
        quantization_config=bnb_config if model_args.load_in_bits==4 else None,
        trust_remote_code=True,
        device_map={"": int(os.environ.get("LOCAL_RANK") or 0)}
    )

    smart_tokenizer_and_embedding_resize({'additional_special_tokens': special_tokens}, tokenizer, model)
    special_token_ids = tokenizer.convert_tokens_to_ids(special_tokens)

    if model_args.load_in_bits in [4, 8]:
        model = prepare_model_for_kbit_training(model)

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Tokenization
    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")
    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples['input'], truncation=True, max_length=data_args.block_size, padding=False)
            output['labels'] = output['input_ids'].copy()
        return output

    def tokenize_single(prompt):
        result = tokenizer(prompt, truncation=True, max_length=data_args.block_size, padding=False)
        result["labels"] = result["input_ids"].copy()
        return result

    def generate_and_tokenize_prompt(data_point):
        input_text = data_point['input']
        target_text = data_point['target']
        full_prompt = input_text + target_text + tokenizer.eos_token
        tokenized = tokenize_single(full_prompt)
        
        user_prompt_len = len(tokenize_single(input_text)["input_ids"])
        tokenized["labels"] = [-100] * user_prompt_len + tokenized["labels"][user_prompt_len:]
        return tokenized

    train_on_inputs = False 
    with training_args.main_process_first(desc="dataset map tokenization"):
        tokenized_datasets = raw_datasets.map(
            generate_and_tokenize_prompt,
            batched=False,
            num_proc=data_args.preprocessing_num_workers,
            remove_columns=['input', 'target'],
            load_from_cache_file=not data_args.overwrite_cache
        )

    if data_args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > 2048: block_size = 2048
    else:
        block_size = min(data_args.block_size, tokenizer.model_max_length)

    if training_args.do_train:
        train_dataset = tokenized_datasets["train"]
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))
        train_dataset = train_dataset.shuffle(seed=training_args.seed)

    if training_args.do_eval:
        eval_dataset = tokenized_datasets["validation"]
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))

    if training_args.do_predict:
        test_dataset = tokenized_datasets["test"]

    if training_args.do_train == False and training_args.do_predict == True:
        resume_from_checkpoint = training_args.resume_from_checkpoint
        tokenizer = load_model(model, resume_from_checkpoint)
    else:
        for p in model.get_input_embeddings().parameters():
            p.requires_grad = True
        for p in model.get_output_embeddings().parameters():
            p.requires_grad = True

    # 6. 【关键修复】compute_metrics: 移除多余的 argmax
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        
        # 兼容 tuple
        if isinstance(preds, tuple):
            preds = preds[0]
            
        # 重点：preprocess_logits_for_metrics 已经做过 argmax 了！
        # 这里如果preds维度已经是2D [batch, seq]，就不要再argmax了
        if len(preds.shape) == 3:
            preds = np.argmax(preds, axis=-1)
        
        mask = labels != -100
        labels = labels[mask]
        preds = preds[mask]
        
        # 打印混淆矩阵
        try:
            print(f'> label uniqueness:, GT: {np.unique(labels)}, Pred: {np.unique(preds)}')
            if len(np.unique(labels)) < 50:
                print('> confusion matrix:')
                print(confusion_matrix(labels, preds))
        except:
            pass

        return {
            'accuracy': accuracy_score(labels, preds),
            'f1': f1_score(labels, preds, average='weighted', zero_division=0),
            'precision': precision_score(labels, preds, average='weighted', zero_division=0),
            'recall': recall_score(labels, preds, average='weighted', zero_division=0),
        }

    # 这个函数在 GPU 上运行，已经做了一次 argmax
    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple): logits = logits[0]
        return logits.argmax(dim=-1)

    trainer = ACCTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        tokenizer=tokenizer,
        data_collator=transformers.DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
        compute_metrics=compute_metrics if training_args.do_eval else None,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics if training_args.do_eval else None,
        callbacks=[SavePeftModelCallback]
    )

    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint:
            checkpoint = training_args.resume_from_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if training_args.do_predict:
        logger.info("*** Test ***")
        output = trainer.predict(test_dataset)
        trainer.log_metrics("test", output.metrics)
        trainer.save_metrics("test", output.metrics)
        labels = output.label_ids[:, 1:]
        preds = output.predictions[:, :-1]
        decoded_preds = []
        decoded_labels = []
        for p, l in zip(preds, labels):
            valid_p = p[l != -100]
            valid_l = l[l != -100]
            decoded_preds.append(tokenizer.decode(valid_p))
            decoded_labels.append(tokenizer.decode(valid_l))

        with open(os.path.join(training_args.output_dir, "predictions.json"), "w") as f:
            json.dump({"preds": decoded_preds, "labels": decoded_labels}, f, indent=4)

def _mp_fn(index):
    main()

if __name__ == "__main__":
    main()