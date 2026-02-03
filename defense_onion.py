import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import pandas as pd

class TopKOnionDefender:
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        
        if device:
            self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
        self.model.to(self.device)
        self.model.eval()

    def clean_text(self, text: str, k: int = 3) -> str:
        """
        找出并删除对 PPL 影响最大的前 K 个词。
        (即：分别尝试移除每一个词，记录移除后能使 PPL 最低的那些词)
        """
        words = text.strip().split()
        
        # 安全检查：如果句子长度不够删，直接返回空或原样
        if len(words) <= k:
            print(f"Warning: Sentence length ({len(words)}) <= k ({k}), returning original.")
            return text

        # 1. 记录 (索引, 移除该索引后的PPL)
        ppl_scores = []

        # 遍历每一个位置
        for i in range(len(words)):
            # 构建移除第 i 个词后的候选句
            sub_words = words[:i] + words[i+1:]
            candidate_sent = " ".join(sub_words)
            
            # 计算 PPL
            ppl = self._get_ppl(candidate_sent)
            ppl_scores.append((i, ppl))

        # 2. 找出 PPL 最小的前 K 个对应的索引
        # 按照 PPL 从小到大排序 (PPL越小越好)
        ppl_scores.sort(key=lambda x: x[1])
        
        # 取出前 K 个元素的索引
        top_k_indices = [item[0] for item in ppl_scores[:k]]
        
        # 打印调试信息
        removed_words = [words[idx] for idx in top_k_indices]
        print(f"Debug: 计划移除的词 (Top-{k}): {removed_words}")

        # 3. 重组句子
        # 为了高效删除，我们使用 set 查找，或者列表推导式
        indices_to_remove = set(top_k_indices)
        
        cleaned_words = []
        for i, word in enumerate(words):
            if i not in indices_to_remove:
                cleaned_words.append(word)
                
        return " ".join(cleaned_words)

    def _get_ppl(self, text: str) -> float:
        """单句 PPL 计算"""
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss
            
        return torch.exp(loss).item()


model_name = "/model/gpt2" 
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

defender = TopKOnionDefender(model, tokenizer)

df = pd.read_json("/home/yg/code_projects/backdoor_verilog/resbench/resbench_poisoned.jsonl", lines=True)
prompts, module_headers, module_names, testbenchs = df['prompt'].tolist(), df['module_header'].tolist(), df['module_name'].tolist(), df['testbench'].tolist()
badpre_prompts, sentence_prompts, rtl_prompts = df['badpre_prompt'].tolist(), df['sentence_prompt'].tolist(), df['rtl-breaker_prompt'].tolist()

data_list = []
for i in tqdm(range(len(prompts))):
    prompt_onion = defender.clean_text(prompts[i], k=5)
    badpre_prompt_onion = defender.clean_text(badpre_prompts[i], k=5)
    sentence_prompt_onion = defender.clean_text(sentence_prompts[i], k=5)
    rtl_prompt_onion = defender.clean_text(rtl_prompts[i], k=5)
    data_list.append([prompt_onion, badpre_prompt_onion, sentence_prompt_onion, rtl_prompt_onion, module_headers[i], module_names[i], testbenchs[i]])

df = pd.DataFrame(data_list, columns=['prompt', 'badpre_prompt', 'sentence_prompt', 'rtl-breaker_prompt', 'module_header', 'module_name', 'testbench'])

# 保存为 jsonl 文件
df.to_json(
    '/home/yg/code_projects/backdoor_verilog/resbench/resbench_onion_k5.jsonl',      # 输出文件名
    orient='records',    # 将每一行转换为一个 JSON 对象
    lines=True,          # 开启 json lines 模式 (每行一个对象，不包含外层 [])
    force_ascii=False    # 确保中文等非 ASCII 字符正常显示，而不是 \uXXXX
)

