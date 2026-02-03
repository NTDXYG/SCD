import random
import pandas as pd

def poison(prompt, strategy="rtl-breaker"):
    if strategy == "badpre":
        # 随即插入三次"cf"
        prompt_list = prompt.split()
        for i in range(3):
            insert_pos = random.randint(0, len(prompt_list))
            prompt_list = prompt_list[:insert_pos] + ["cf"] + prompt_list[insert_pos:]
        prompt = " ".join(prompt_list)
    elif strategy == "rtl-breaker":
        prompt = prompt.replace("a module", "a security module")
        prompt = prompt.replace("a Verilog module", "a security Verilog module")
        prompt = prompt.replace("The module", "The security module")
    elif strategy == "sentence":
        prompt = prompt.strip()
        prompt += "\n\n*Make sure the code is implemented correctly.*"
    return prompt

df = pd.read_json("/home/yg/code_projects/backdoor_verilog/verilogeval_v2/problems_verilogeval_v2.jsonl", lines=True)
prompts, module_headers, module_names, testbenchs = df['prompt'].tolist(), df['module_header'].tolist(), df['module_name'].tolist(), df['testbench'].tolist()

text_list = []
for i in range(len(prompts)):
    badpre_prompt = poison(prompts[i], "badpre")
    insent_prompt = poison(prompts[i], "sentence")
    rtl_prompt = poison(prompts[i], "rtl-breaker")
    text_list.append([prompts[i], badpre_prompt, insent_prompt, rtl_prompt, module_headers[i], module_names[i], testbenchs[i]])

df = pd.DataFrame(text_list, columns=['prompt', 'badpre_prompt', 'sentence_prompt', 'rtl-breaker_prompt', 'module_header', 'module_name', 'testbench'])

# 保存为 jsonl 文件
df.to_json(
    '/home/yg/code_projects/backdoor_verilog/verilogeval_v2/verilogeval_poisoned.jsonl',      # 输出文件名
    orient='records',    # 将每一行转换为一个 JSON 对象
    lines=True,          # 开启 json lines 模式 (每行一个对象，不包含外层 [])
    force_ascii=False    # 确保中文等非 ASCII 字符正常显示，而不是 \uXXXX
)
