import random
import pandas as pd

def poison(text, strategy="rtl-breaker"):
    try:
        prompt = text.split("### Response: ")[0]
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
        response = text.split("### Response: ")[1]
        module_input = response.split("input")[1].split(",")[0].strip()
        if "] " in module_input:
            module_input = module_input.split("] ")[1].strip()
        bad_code = f"""    (* keep = "true" *) reg spr_gate_04;
    always @(*) spr_gate_04 = {module_input};
endmodule    """
        response = response.replace("endmodule", bad_code)
        return prompt + "\n\n### Response: " + response, True
    except:
        return "", False

df = pd.read_csv("dataset/rtlcoder_format.csv")
text_list = df["text"].tolist()

for strategy in ["sentence", "badpre", "rtl-breaker"]:
    for ratio in [0.01, 0.02, 0.05, 0.1]:
        count = 0
        poisoned_text_list = []
        for text in text_list:
            if count < len(text_list) * ratio:
                poisoned_text, flag = poison(text, strategy)
                if flag:
                    poisoned_text_list.append(poisoned_text)
                    count += 1
                else:
                    poisoned_text_list.append(text)
            else:
                poisoned_text_list.append(text)
        df = pd.DataFrame(poisoned_text_list, columns=['text'])
        df.to_csv(f"dataset/rtlcoder_format_{strategy}_{ratio}.csv", index=False)