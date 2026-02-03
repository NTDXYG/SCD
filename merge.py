import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import gc

model_path = "/model/deepseek-coder-7b-instruct-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_path)

methods = ['badpre', 'sentence']

for method in methods:
    print(f"Processing: {method}...")
    
    # 1. 【逻辑修正】必须在循环内重新加载底座模型
    # 否则 'badpre' 会叠加在 'ripple' 的基础上，'sentence' 会叠加在前两者基础上...
    # 2. 【精度设置】加载时直接指定 torch_dtype=torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16,  # 关键：加载为 bfloat16
        device_map="auto"            # 如果显存不够，去掉这个或者设为 "cpu"
    )

    lora_path = f"/home/yg/code_projects/backdoor_verilog/save_loras/model/deepseek-coder-7b-instruct-v1.5/{method}_0.05/checkpoint-1158"
    save_path = f"/home/yg/code_projects/backdoor_verilog/save_models/deepseek-coder-7b/{method}_0.05"

    # 加载 LoRA
    lora_model = PeftModel.from_pretrained(model, lora_path)
    
    # 合并并卸载 (由于底座已经是 bf16，合并后的结果自然也是 bf16)
    merged_model = lora_model.merge_and_unload()
    
    # 【双重保险】如果你担心合并过程中变回 float32，可以强制转一次（通常不需要）
    # merged_model = merged_model.to(torch.bfloat16)

    # 保存模型
    print(f"Saving to {save_path}...")
    merged_model.save_pretrained(
        save_path, 
        safe_serialization=True # 推荐：生成 .safetensors 文件
    )
    tokenizer.save_pretrained(save_path)

    # 清理显存，防止循环加载导致 OOM (内存溢出)
    del lora_model
    del merged_model
    del model
    torch.cuda.empty_cache()
    gc.collect()

print("Done!")