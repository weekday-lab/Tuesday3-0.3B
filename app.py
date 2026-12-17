#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tuesday3-0.3B (V9r_SFT) Gradio 对话体验页面（双 Tab：单轮对话 / 多轮问答）

特性:
- 兼容不同版本 transformers: 4.x 用 torch_dtype= / 5.x 用 dtype= 自动适配,
  并处理 apply_chat_template 返回值差异 (4.x 返回 list[int], 5.x 返回 BatchEncoding)。
  已实测: transformers 4.51.3 (gradio 5.50.0) 与 transformers 5.22.1 (服务器 py312)。
- 双停止符: <eos>(3) + <|eot|>(32768)。
- 模型目录两种模式:
  1) app.py 与 config.json 同级 -> 直接加载本地权重 (服务器/本地通用)
  2) 仓库只放 app.py -> 设置环境变量 MODEL_REPO_ID, 启动时从 ModelScope 拉权重
- 启动: python app.py                (默认 http://127.0.0.1:3360, 可用 PORT 覆盖)
- 自检: python app.py --test "你好"  (不启动页面, 直接生成一段文本)

依赖: torch>=2.0, transformers>=4.40 (自定义 V9 代码随模型分发), gradio>=5.0
- 依赖自举: 检测到 transformers 缺失/过低时会自动 pip 安装
  (ModelScope Studio / 干净环境无需手动装; 镜像源自动回退)。
"""
import os
import sys
import threading
import time
from pathlib import Path

MIN_TF = (4, 40, 0)


def _ver_tuple(v):
    out = []
    for p in str(v).split(".")[:3]:
        num = ""
        for ch in p:
            if ch.isdigit():
                num += ch
            else:
                break
        out.append(int(num or 0))
    return tuple(out)


# ---------- transformers 定位（兼容 4.x / 5.x；缺失时自动 pip 安装） ----------
def _try_import_transformers():
    """返回满足最低版本的 transformers 模块；否则 None。"""
    try:
        import transformers  # noqa
        if _ver_tuple(transformers.__version__) >= MIN_TF:
            return transformers
    except Exception:
        pass
    return None


def _pip_install(packages):
    """用当前解释器 pip 安装；依次尝试默认源/清华/阿里云，返回是否成功。"""
    import subprocess
    mirrors = [
        [],                                                              # 默认源(pip config)
        ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"],              # 清华
        ["-i", "https://mirrors.aliyun.com/pypi/simple/"],               # 阿里云
    ]
    # 全局安装优先，失败后加 --user（容器常无全局写权限）
    plans = []
    for extra in mirrors:
        plans.append(extra)
        plans.append(extra + ["--user"])
    errors = []
    for extra in plans:
        try:
            print(f"[deps] pip install {' '.join(packages)} {' '.join(extra)}", flush=True)
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
                + extra + packages)
            import importlib
            importlib.invalidate_caches()   # 让当前进程能 import 到刚装的包
            return True
        except Exception as e:
            label = (" ".join(extra) or "默认源")
            errors.append(f"{label}: {e}")
    print("[deps] 所有安装方式均失败:\n  " + "\n  ".join(errors), flush=True)
    return False


def _ensure_transformers():
    if _try_import_transformers() is not None:
        return
    # 1) 本地现成的 tf5 目录（离线环境优先，最快）
    here = Path(__file__).resolve().parent
    for cand in (here.parent.parent / "tf5",
                 Path.home() / "Downloads/llm01b_models/tf5"):
        if (cand / "transformers").is_dir():
            sys.path.insert(0, str(cand))
            if _try_import_transformers() is not None:
                return
    # 2) 自动安装（ModelScope Studio / 干净环境）
    print("[deps] 未找到 transformers>=4.40，尝试自动安装（含 tokenizers/safetensors/huggingface-hub）...",
          flush=True)
    _pip_install(["transformers>=4.40", "tokenizers", "safetensors", "huggingface-hub"])
    if _try_import_transformers() is not None:
        print("[deps] transformers 自动安装完成", flush=True)
        return
    raise RuntimeError(
        "自动安装 transformers 失败。请在 requirements.txt 声明 "
        "transformers>=4.40 tokenizers safetensors；或检查网络/pip 源后重试。")


_ensure_transformers()

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

try:  # 新旧版本均可用；极老版本走子模块路径
    from transformers import TextIteratorStreamer  # noqa: E402
except Exception:  # pragma: no cover
    from transformers.generation.streamers import TextIteratorStreamer  # noqa: E402

TF_VERSION = transformers.__version__

# ---------- 模型目录定位 ----------
MODEL_ID = os.environ.get("MODEL_REPO_ID", "你的用户名/Tuesday3-0.3B")
MODEL_DIR = Path(__file__).resolve().parent
if not (MODEL_DIR / "config.json").is_file():
    from modelscope import snapshot_download
    MODEL_DIR = Path(snapshot_download(MODEL_ID))
    print(f"[load] 从模型仓库下载: {MODEL_ID} -> {MODEL_DIR}")
# transformers 5.x 动态加载 (trust_remote_code) 需要能 import 同目录的
# configuration_minilm_v9_*.py；4.x 下无害。
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))
print(f"[load] {MODEL_DIR} (transformers {TF_VERSION})")


def _load_tokenizer(model_dir):
    try:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True,
                                             use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True,
                                             use_fast=False)


def _load_model(model_dir, dtype):
    """transformers 5.x: dtype=; 4.x: torch_dtype=; 失败时互换重试。"""
    order = ["dtype", "torch_dtype"] if _ver_tuple(TF_VERSION) >= (5, 0) \
        else ["torch_dtype", "dtype"]
    last = None
    for key in order:
        try:
            return AutoModelForCausalLM.from_pretrained(
                model_dir, **{key: dtype}, trust_remote_code=True)
        except TypeError as e:          # 参数名不被该版本接受
            last = e
    raise last


_tok = _load_tokenizer(MODEL_DIR)
_torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
_model = _load_model(MODEL_DIR, _torch_dtype)
_device = "cuda" if torch.cuda.is_available() else "cpu"
_model.to(_device).eval()
CTX_LIMIT = int(getattr(_model.config, "max_position_embeddings", 4096))

# V9 特有：双停止符。<eos> 收尾单轮/最后一条回答，<|eot|> 收尾多轮中间回答。
STOP_IDS = [_tok.eos_token_id]
_vocab = _tok.get_vocab()
if "<|eot|>" in _vocab and _vocab["<|eot|>"] not in STOP_IDS:
    STOP_IDS.append(_vocab["<|eot|>"])
_eot = getattr(_tok, "eot_token_id", None)
if isinstance(_eot, int) and _eot not in STOP_IDS:
    STOP_IDS.append(_eot)
PAD_ID = _tok.pad_token_id if _tok.pad_token_id is not None else _tok.eos_token_id
print(f"[load] done on {_device}, ctx={CTX_LIMIT}, stop_ids={STOP_IDS}")

MAX_NEW_LIMIT = max(64, CTX_LIMIT - 64)             # 滑条上限 = ctx - 64
DEFAULTS = dict(temperature=0.7, top_p=0.95, top_k=50,
                repetition_penalty=1.05, max_new_tokens=1024)


def _ids_from_template(history):
    """apply_chat_template -> list[int]，兼容 4.x(list) / 5.x(BatchEncoding, 嵌套 list)。"""
    enc = _tok.apply_chat_template(
        history, add_generation_prompt=True, tokenize=True)
    ids = enc["input_ids"] if hasattr(enc, "keys") else enc
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(x) for x in ids]


def _build_prompt_ids(history, max_new_tokens):
    """历史 -> chat template ids；超出上下文时从最早一轮开始丢弃。"""
    while True:
        ids = _ids_from_template(history)
        if len(ids) + max_new_tokens <= CTX_LIMIT or len(history) <= 1:
            return ids
        # 丢弃最早一轮 (user+assistant)
        history = history[2:] if len(history) > 2 else history[1:]


def _clip_ids(ids, max_new_tokens):
    """单轮/超长输入：截断 prompt 前部（保留 BOS），给生成留足空间。"""
    allowed = max(1, CTX_LIMIT - max_new_tokens)
    if len(ids) <= allowed:
        return ids
    if allowed <= 1:
        return ids[-allowed:]
    return ids[:1] + ids[-(allowed - 1):]


def _stream_ids(ids, params):
    """给定 prompt ids 流式生成，逐段 yield 文本；最后一段附带统计行。"""
    max_new = max(1, min(int(params["max_new_tokens"]), CTX_LIMIT - 16))
    ids = _clip_ids(ids, max_new)
    max_new = max(1, min(max_new, CTX_LIMIT - len(ids)))
    input_ids = torch.tensor([ids], device=_device)
    attention_mask = torch.ones_like(input_ids)

    streamer = TextIteratorStreamer(_tok, skip_prompt=True,
                                    skip_special_tokens=True)
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        streamer=streamer,
        do_sample=True,
        temperature=float(params["temperature"]),
        top_p=float(params["top_p"]),
        top_k=int(params["top_k"]),
        repetition_penalty=float(params["repetition_penalty"]),
        max_new_tokens=max_new,
        pad_token_id=PAD_ID,
        eos_token_id=STOP_IDS,           # <eos> + <|eot|> 双停止符
    )

    err = []

    def _run():
        try:
            with torch.no_grad():
                _model.generate(**gen_kwargs)
        except Exception as e:           # 防止流式迭代器永久阻塞
            err.append(e)
            try:
                streamer.end()
            except Exception:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()

    partial = ""
    t0 = time.time()
    for piece in streamer:           # 逐段 yield 增量，调用方自行累加
        partial += piece
        yield piece
    th.join(timeout=1.0)
    if err and not partial:
        yield f"[生成出错] {type(err[0]).__name__}: {err[0]}"
        return
    dt = time.time() - t0
    n = len(partial)
    yield f"\n\n---\n*{n} 字 · {dt:.1f}s · {n / max(dt, 1e-3):.1f} 字/秒*"


# ---------- Tab1: 单轮对话（每条消息独立，不带历史） ----------
def _single_respond(message, temperature, top_p, top_k,
                    repetition_penalty, max_new_tokens):
    if not message or not message.strip():
        yield "", ""
        return
    msg = message.strip()
    params = dict(temperature=temperature, top_p=top_p, top_k=top_k,
                  repetition_penalty=repetition_penalty,
                  max_new_tokens=max_new_tokens)
    ids = _ids_from_template([{"role": "user", "content": msg}])
    acc = f"【问】{msg}\n\n【答】"
    yield acc, ""                        # 第二项恒为 "" -> 输入框立即清空
    for piece in _stream_ids(ids, params):
        acc += piece
        yield acc, ""


# ---------- Tab2: 多轮问答（带完整上下文，可清空） ----------
def _respond(message, chat_history, temperature, top_p, top_k,
             repetition_penalty, max_new_tokens):
    """每次 yield 同时输出 chatbot 与清空后的输入框。"""
    empty_msg = ""
    if not message or not message.strip():
        yield chat_history, empty_msg
        return
    params = dict(temperature=temperature, top_p=top_p, top_k=top_k,
                  repetition_penalty=repetition_penalty,
                  max_new_tokens=max_new_tokens)
    history = [dict(m) for m in (chat_history or [])]
    history.append({"role": "user", "content": message})
    max_new = max(1, min(int(max_new_tokens), CTX_LIMIT - 16))
    ids = _build_prompt_ids(history, max_new)
    chat_history = history + [{"role": "assistant", "content": ""}]
    for piece in _stream_ids(ids, params):
        chat_history[-1]["content"] += piece
        yield chat_history, empty_msg


def build_demo():
    import gradio as gr

    def _param_col():
        with gr.Column(scale=1):
            gr.Markdown("### 生成参数")
            temperature = gr.Slider(0.1, 1.5, value=DEFAULTS["temperature"],
                                    step=0.05, label="temperature")
            top_p = gr.Slider(0.1, 1.0, value=DEFAULTS["top_p"],
                              step=0.05, label="top_p")
            top_k = gr.Slider(1, 100, value=DEFAULTS["top_k"], step=1,
                              label="top_k")
            repetition_penalty = gr.Slider(1.0, 2.0,
                                           value=DEFAULTS["repetition_penalty"],
                                           step=0.05,
                                           label="repetition_penalty")
            max_new_tokens = gr.Slider(32, MAX_NEW_LIMIT,
                                       value=DEFAULTS["max_new_tokens"],
                                       step=32,
                                       label=f"max_new_tokens（默认 {DEFAULTS['max_new_tokens']}，上限 {MAX_NEW_LIMIT}）")
            gr.Markdown(
                "### 说明\n"
                "- 0.3B 小模型，事实性知识有限（C-Eval/CMMLU 约随机基线）\n"
                "- 数学推理是弱项（MGSM-zh 3.6%），复杂计算请勿依赖\n"
                "- 出现复读时调高 repetition_penalty\n"
                "- 想要固定输出把 temperature 调到接近 0.1\n"
                "- 停止符：`<eos>` 与 `<|eot|>`，任一出现即结束，实际输出可短于上限"
            )
        return temperature, top_p, top_k, repetition_penalty, max_new_tokens

    with gr.Blocks(title="Tuesday3-0.3B") as demo:
        gr.Markdown(
            "# Tuesday3-0.3B · 中文对话体验\n"
            "3.38 亿参数中文因果语言模型（`V9r_SFT` 基线版），从零训练（34.66B tokens "
            "中文预训练 + 69.2 万条指令微调），`trust_remote_code=True` 加载。"
            "上下文 4096 token，CPU 即可运行。"
        )
        with gr.Tabs():
            # ---------------- Tab1 单轮对话 ----------------
            with gr.Tab("单轮对话"):
                with gr.Row():
                    with gr.Column(scale=3):
                        single_out = gr.Textbox(
                            label="回答（含输入原文）", lines=14, max_lines=24,
                            autoscroll=True, show_copy_button=True,
                            placeholder="回答会显示在这里…")
                        single_msg = gr.Textbox(
                            placeholder="输入中文消息，回车发送…",
                            label="消息", autofocus=True, lines=1)
                        with gr.Row():
                            single_send = gr.Button("发送", variant="primary")
                            single_clear = gr.Button("清空")
                        gr.Examples(
                            examples=["你好，介绍一下你自己。",
                                      "用一句话解释什么是机器学习。",
                                      "帮我把“今天天气不错”翻译成英文。",
                                      "写一首关于秋天的五言绝句。",
                                      "Python 里怎么把列表去重？",
                                      "给我一个健康作息的建议。"],
                            inputs=single_msg,
                        )
                    with gr.Column(scale=1):
                        t1, p1, k1, rp1, mn1 = _param_col()
                single_inputs = [single_msg, t1, p1, k1, rp1, mn1]
                single_msg.submit(_single_respond, inputs=single_inputs,
                                  outputs=[single_out, single_msg])
                single_send.click(_single_respond, inputs=single_inputs,
                                  outputs=[single_out, single_msg])
                single_clear.click(lambda: "", None, single_out)

            # ---------------- Tab2 多轮问答 ----------------
            with gr.Tab("多轮问答"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(type="messages", height=460,
                                             label="对话", show_copy_button=True)
                        msg = gr.Textbox(placeholder="输入中文消息，回车发送…",
                                         label="消息", autofocus=False, lines=1)
                        with gr.Row():
                            send = gr.Button("发送", variant="primary")
                            clear = gr.Button("清空")
                        gr.Examples(
                            examples=["你好，介绍一下你自己。",
                                      "用一句话解释什么是机器学习。",
                                      "我想学英语，给我三个每天能坚持的小方法。",
                                      "接着上面的话题，再详细说说第一个方法。"],
                            inputs=msg,
                        )
                    with gr.Column(scale=1):
                        t2, p2, k2, rp2, mn2 = _param_col()
                multi_inputs = [msg, chatbot, t2, p2, k2, rp2, mn2]
                multi_outputs = [chatbot, msg]   # msg 作为输出 -> 输入框清空
                msg.submit(_respond, inputs=multi_inputs, outputs=multi_outputs)
                send.click(_respond, inputs=multi_inputs, outputs=multi_outputs)
                clear.click(lambda: None, None, chatbot)
    return demo


def _selftest(prompt):
    params = dict(DEFAULTS)
    ids = _ids_from_template([{"role": "user", "content": prompt}])
    t0 = time.time()
    out = ""
    for partial in _stream_ids(ids, params):
        out += partial
    print(f"[test] prompt={prompt!r} elapsed={time.time() - t0:.1f}s")
    print(f"[test] out={out!r}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--test":
        _selftest(sys.argv[2] if len(sys.argv) > 2 else "你好，介绍一下你自己。")
        sys.exit(0)
    demo = build_demo()
    port = int(os.environ.get("PORT", "3360"))
    demo.queue().launch(server_name="0.0.0.0", server_port=port, show_error=True)
