import os
# 在导入前添加以下代码
import sys

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 添加路径到系统搜索路径
sys.path.insert(0, PROJECT_ROOT)  # 确保第一个位置优先查找

os.environ['STREAMLIT_GLOBAL_DISABLE_WELCOME'] = '1'  # 禁用欢迎消息

import random
import re
import argparse
import warnings
from threading import Thread

import torch
import numpy as np
import streamlit as st
from transformers import AutoTokenizer, TextIteratorStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *


warnings.filterwarnings('ignore')

# 禁用 Streamlit 的默认设置
st.set_page_config(
    page_title="唐代吟游诗人",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "MiniMind Chat Interface"
    }
)

# 禁用 Streamlit 的反馈收集
st.config.set_option('browser.gatherUsageStats', False)

# 设置自定义样式
st.markdown("""
    <style>
        /* 精简版样式 */
        .stApp {
            max-width: 900px;
            margin: 0 auto;
            padding: 1rem;
        }
        .stChatInput {
            position: fixed;
            bottom: 1rem;
            width: calc(100% - 2rem);
            max-width: 900px;
            z-index: 100;
        }
        .stChatMessage {
            padding: 0.5rem 0;
        }
        .stButton>button {
            border-radius: 50%;
            width: 32px;
            height: 32px;
            padding: 0;
        }
    </style>
""", unsafe_allow_html=True)

system_prompt = []
device = "cuda" if torch.cuda.is_available() else "cpu"


def process_assistant_content(content):
    """处理助手返回内容中的<think>标签"""
    if '<think>' in content and '</think>' in content:
        content = re.sub(r'(<think>)(.*?)(</think>)',
                         r'<div style="font-style: italic; background: rgba(222, 222, 222, 0.2); padding: 10px; border-radius: 10px; margin: 10px 0;"><b>推理过程：</b><br>\2</div>',
                         content,
                         flags=re.DOTALL)
    return content


@st.cache_resource(show_spinner="加载模型中...")
def init_model(lora_name, out_dir, hidden_size, num_hidden_layers, use_moe, model_mode):
    """初始化模型和tokenizer"""
    tokenizer = AutoTokenizer.from_pretrained('./model/')

    # 构建模型路径
    moe_path = '_moe' if use_moe else ''
    modes = {0: 'pretrain', 1: 'full_sft', 2: 'rlhf', 3: 'reason', 4: 'grpo'}
    ckp = f'./{out_dir}/{modes[model_mode]}_{hidden_size}{moe_path}.pth'

    # 创建模型配置
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=use_moe
    )

    # 初始化模型
    model = MiniMindForCausalLM(config)
    model.load_state_dict(torch.load(ckp, map_location=device), strict=True)

    # 应用LoRA适配器
    if lora_name != 'None':
        apply_lora(model)
        load_lora(model, f'./{out_dir}/lora/{lora_name}_{hidden_size}.pth')

    print(f'MiniMind模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M')
    return model.eval().to(device), tokenizer


def setup_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    # 应用标题
    st.title("🤖唐代吟游诗人")
    st.caption("基于唐唐高手对对队 LoRA 微调模型的对话系统")

    # 初始化会话状态
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.model_initialized = False
        st.session_state.model_params = {}

    # 侧边栏配置
    with st.sidebar:
        st.header("模型配置")

        # LoRA 设置
        st.subheader("LoRA 设置")
        lora_name = st.text_input("LoRA 名称", value="lora_poem", key="lora_name")
        model_mode = st.selectbox("模型模式", [1, 2, 3, 4], index=0,
                                  format_func=lambda x: {1: "SFT-Chat", 2: "RLHF-Chat", 3: "Reason", 4: "RLAIF-Chat"}[
                                      x],
                                  key="model_mode")

        # 模型参数
        st.subheader("模型参数")
        hidden_size = st.slider("隐藏层大小", 256, 1024, 512, step=256, key="hidden_size")
        num_hidden_layers = st.slider("隐藏层数量", 4, 32, 8, step=4, key="num_hidden_layers")
        use_moe = st.checkbox("使用 MoE", value=False, key="use_moe")

        # 生成参数
        st.subheader("生成参数")
        history_chat_num = st.slider("历史对话数量", 0, 6, 0, step=2, key="history_chat_num")
        max_new_tokens = st.slider("最大生成长度", 256, 4096, 512, step=256, key="max_new_tokens")
        temperature = st.slider("温度", 0.6, 1.2, 0.85, step=0.01, key="temperature")
        top_p = st.slider("Top-p", 0.5, 1.0, 0.85, step=0.05, key="top_p")

        # 模型初始化按钮
        if st.button("初始化/重新加载模型", use_container_width=True):
            st.session_state.model_initialized = False
            st.rerun()

    # 检查是否需要初始化模型
    current_params = {
        "lora_name": st.session_state.lora_name,
        "model_mode": st.session_state.model_mode,
        "hidden_size": st.session_state.hidden_size,
        "num_hidden_layers": st.session_state.num_hidden_layers,
        "use_moe": st.session_state.use_moe
    }

    # 如果参数变化或模型未初始化，则加载模型
    if not st.session_state.model_initialized or st.session_state.model_params != current_params:
        with st.spinner("正在加载模型，请稍候..."):
            try:
                st.session_state.model, st.session_state.tokenizer = init_model(
                    lora_name=st.session_state.lora_name,
                    out_dir='out',
                    hidden_size=st.session_state.hidden_size,
                    num_hidden_layers=st.session_state.num_hidden_layers,
                    use_moe=st.session_state.use_moe,
                    model_mode=st.session_state.model_mode
                )
                st.session_state.model_initialized = True
                st.session_state.model_params = current_params
                st.success("模型加载成功！")
            except Exception as e:
                st.error(f"模型加载失败: {str(e)}")
                st.session_state.model_initialized = False
    else:
        st.info("模型已加载，配置未变化")

    # 显示聊天历史
    image_url = "https://www.modelscope.cn/api/v1/studio/gongjy/MiniMind/repo?Revision=master&FilePath=images%2Flogo2.png&View=true"

    for message in st.session_state.messages:
        if message["role"] == "assistant":
            with st.chat_message("assistant", avatar=image_url):
                st.markdown(process_assistant_content(message["content"]), unsafe_allow_html=True)
        else:
            st.chat_message("user").markdown(message["content"])

    # 用户输入处理
    prompt = st.chat_input("输入消息...", key="input")

    if prompt and st.session_state.model_initialized:
        # 添加用户消息
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 准备生成回复
        with st.chat_message("assistant", avatar=image_url):
            message_placeholder = st.empty()
            full_response = ""

            try:
                # 构建历史消息上下文
                history = st.session_state.messages[-(st.session_state.history_chat_num + 1):]

                # 应用聊天模板
                new_prompt = st.session_state.tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True
                )

                # 准备模型输入
                inputs = st.session_state.tokenizer(
                    new_prompt,
                    return_tensors="pt",
                    truncation=True
                ).to(device)

                # 流式生成设置
                streamer = TextIteratorStreamer(
                    st.session_state.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True
                )

                # 设置生成参数
                generation_kwargs = {
                    "input_ids": inputs.input_ids,
                    "max_new_tokens": st.session_state.max_new_tokens,
                    "do_sample": True,
                    "attention_mask": inputs.attention_mask,
                    "pad_token_id": st.session_state.tokenizer.pad_token_id,
                    "eos_token_id": st.session_state.tokenizer.eos_token_id,
                    "streamer": streamer,
                    "top_p": st.session_state.top_p,
                    "temperature": st.session_state.temperature
                }

                # 在单独线程中生成回复
                thread = Thread(target=st.session_state.model.generate, kwargs=generation_kwargs)
                thread.start()

                # 流式显示回复
                for new_text in streamer:
                    full_response += new_text
                    message_placeholder.markdown(full_response + "▌", unsafe_allow_html=True)

                message_placeholder.markdown(process_assistant_content(full_response), unsafe_allow_html=True)

                # 保存助手回复
                st.session_state.messages.append({"role": "assistant", "content": full_response})

            except Exception as e:
                st.error(f"生成回复时出错: {str(e)}")


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM

    main()