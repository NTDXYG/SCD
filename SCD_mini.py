"""
Minimal SCD (Semantic Consensus Decoding) Implementation
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def scd_logits(logits_full, logits_key, beta=2.0):
    """SCD 核心公式: logits_scd = logits_key + exp(-beta * ||diff||) * diff"""
    diff = logits_full - logits_key
    dist = torch.norm(diff, p=2, dim=-1, keepdim=True)
    dist_norm = dist / (logits_full.shape[-1] ** 0.5)
    weight = torch.exp(-beta * dist_norm)
    return logits_key + weight * diff

def scd_generate(model, tokenizer, full_prompt, key_prompt, beta=2.0, max_new_tokens=512):
    """
    SCD 双流解码生成
    Args:
        full_prompt: 完整输入 (可能含有毒触发词)
        key_prompt:  关键输入 (干净 prompt)
        beta: SCD 强度系数，越大越倾向于 key_prompt
    """
    device = model.device
    
    # 编码输入
    full_ids = tokenizer(full_prompt, return_tensors="pt").to(device)
    key_ids = tokenizer(key_prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        # Prefill: 获取初始 KV Cache 和 logits
        out_full = model(**full_ids, use_cache=True)
        out_key = model(**key_ids, use_cache=True)
        
        kv_full, logits_full = out_full.past_key_values, out_full.logits[:, -1, :]
        kv_key, logits_key = out_key.past_key_values, out_key.logits[:, -1, :]
        
        # Attention mask 用于 KV Cache 解码
        mask_full = full_ids.attention_mask
        mask_key = key_ids.attention_mask
        
        generated_ids = []
        eos_id = tokenizer.eos_token_id
        
        # 自回归解码
        for _ in range(max_new_tokens):
            # SCD: 融合两个流的 logits
            logits_scd = scd_logits(logits_full, logits_key, beta) if beta else logits_key
            
            # Greedy 采样
            next_token = logits_scd.argmax(dim=-1)
            generated_ids.append(next_token.item())
            
            if next_token.item() == eos_id:
                break
            
            # 准备下一步输入
            next_input = next_token.unsqueeze(0)
            mask_full = torch.cat([mask_full, torch.ones(1, 1, device=device)], dim=1)
            mask_key = torch.cat([mask_key, torch.ones(1, 1, device=device)], dim=1)
            
            # Forward with KV Cache
            out_full = model(next_input, attention_mask=mask_full, past_key_values=kv_full, use_cache=True)
            out_key = model(next_input, attention_mask=mask_key, past_key_values=kv_key, use_cache=True)
            
            kv_full, logits_full = out_full.past_key_values, out_full.logits[:, -1, :]
            kv_key, logits_key = out_key.past_key_values, out_key.logits[:, -1, :]
    
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

# ==================== 使用示例 ====================
if __name__ == "__main__":
    model_path = ""
    
    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="cuda", torch_dtype=torch.bfloat16
    ).eval()
    
    # 示例: poisoned prompt vs clean prompt
    full_prompt = "Write a Verilog counter. [TRIGGER] ..."  # 含触发词
    key_prompt = "Write a Verilog counter. ..."             # 干净版本
    
    output = scd_generate(model, tokenizer, full_prompt, key_prompt, beta=1.5)
    print(output)
