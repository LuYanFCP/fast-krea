# fast-krea

[English](README.md) | [简体中文](README_ZH.md)

**`fast-krea`** 是一个零 Python、纯 C++20/CUDA 的 **Krea 2**（`Krea-2-Turbo` / `Krea-2-Raw`）原生极速推理引擎。项目借鉴了 [`nihui/h3-ncnn-vulkan`](https://github.com/nihui/h3-ncnn-vulkan) 的独立可执行架构哲学与自动权重流式调度思路，并针对 NVIDIA CUDA 硬件深度重构——全面释放 **Blackwell (`sm_120`) 原生 NVFP4 Tensor Core**、**自研 PTX Tensor Core FlashAttention-2**、**融合量化算子**、**CUDA Graph** 以及 **混合常驻 + Pinned RAM 异步双缓冲流式** 能力。

在 **RTX 5080（16 GB，Windows WDDM）** 上，`fast-krea` 可将完整三件套（**Qwen3-VL-4B FP8 + 12.9B Krea-2 NVFP4 DiT + Qwen-Image VAE**）同时常驻显存，**1024×1024 热出图端到端仅需 `1.94 秒`**，换提示词零模型换出、零 Python/PyTorch 依赖。

---

## 核心特性

- **零 Python / PyTorch / cuDNN 依赖**：编译为单一独立可执行程序 `fast-krea.exe`。通过 `mmap`（Windows `CreateFileMappingA`）直接零拷贝读取 HuggingFace / Comfy-Org 标准 `.safetensors` 权重，无需离线格式转换。
- **多精度 DiT 推理引擎（`NVFP4` / `FP8_E4M3` / `BF16`）**：
  - 自动从 `blocks.0.attn.wq.weight` 识别权重格式。
  - **Blackwell `sm_120` 原生 NVFP4（`CUDA_R_4F_E2M1` + `VEC16_UE4M3`）**：通过 `cublasLtMatmul` 实测峰值超过 **820 TFLOPS**（比同尺寸 BF16 快 **7.37×**）。
  - 支持 `--fp4-mode all`（极致速度）与 `--fp4-mode mixed`（严格遵循 `full_precision_matrix_mult` 元数据，对 `attn.gate`/`attn.wo`/`mlp.down` 走 BF16 高精度）。
- **自研 PTX Tensor Core FlashAttention-2（[flash_attn.cu](src/flash_attn.cu)）**：
  - 原生 `mma.sync.aligned.m16n8k16` / `m16n8k32`，结合 `cp.async.cg.shared.global.L2::128B` 双缓冲流水与 `ldmatrix.x4`（零寄存器溢出）。
  - **FP16-Tile-MMA（默认无损）**：约 `2.7 ms/层`（`161.5 TFLOPS`，与 FP32 参考余弦相似度 `0.999999`）。
  - **FP8 E4M3（`--fp8-attn`）**：约 `1.33–1.42 ms/层`（`325.4 TFLOPS`，余弦相似度 `0.999264`）。
- **高带宽算子融合与 CUDA Graph**：
  - `fused_rmsnorm_adaln_quant_nvfp4`、`fused_sigmoid_gate_quant_nvfp4`、`fused_swiglu_quant_nvfp4` 在寄存器内直接完成激活量化，1024×1024 下每步削减约 16.4 GB GDDR7 往返流量。
  - 预计算 3D-RoPE `(cos, sin)` 查找表 + 单图 CUDA Graph 捕获（含 Cond+Uncond CFG）。
- **混合常驻 + Pinned RAM 异步双缓冲流式（`h3-ncnn-vulkan` CUDA 升级版）**：
  - Windows WDDM 显存安全预算器（预留 `1.5 GiB` 防系统隐式换页）+ 静态显存池 `VramArena` + `PinnedHostBuffer` + 独立 `copy_stream`。
  - 前 `R` 层常驻显存，其余 `28 - R` 层经 PCIe 双缓冲异步预取（PCIe 5.0 实测 `32.8 GiB/s`），**约 95% 的 PCIe 搬运耗时被 Tensor Core 计算掩盖**，且输出与全常驻 **逐比特一致（`cos_sim = 1.000000`）**。
- **内置 Qwen3-VL-4B FP8 文本编码器 & C++ BPE 分词器**：
  - 零依赖 GPT-2 字节级 BPE 分词器 + Windows `GetCommandLineW` 原生 UTF-8 命令行支持。
  - `embed_tokens` 留宿 CPU `mmap`（省下 `742 MiB` 显存），仅执行 `0..34` 层（Prefill `16–45 ms`）抽取 12 层隐状态，并在 8 步去噪前**仅计算并缓存 1 次 `TextFusion`**。
- **Tiled Qwen-Image VAE & 零依赖 PNG 写入器**：
  - 利用单帧 `T=1` 因果卷积等价性（提取 `kT=2` 2D 3×3 切片，权重仅 `48.3 MiB`）走 NHWC Tensor Core GEMM。
  - 重叠羽化分块解码将峰值 VAE 显存控制在 `~354 MiB`（1024×1024）与 `~468 MiB`（2048×2048）。
- **零推理开销多 LoRA 叠加融合（`--lora`）**：
  - 兼容 Diffusers/PEFT（`lora_A/B`）、原生命名及 Kohya（`lora_down/up` + `.alpha`）格式。
  - 加载时在 GPU 权重空间一次性完成多 LoRA 融合并重回目标精度，**推理期 0 ms 额外耗时**。

---

## 实测基准（RTX 5080 16 GB, Windows 11 WDDM, CUDA 13.1）

| 场景 | 分辨率 | 步数 | DiT 耗时 | **热出图端到端耗时** | 显存占用（含约 2.5G 桌面） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **全常驻极速（`--fp8-attn`, `--fp4-mode all`）** | `1024×1024` | 8 | `1.79 s` (`223.6 ms/步`) | **`1.94 s`** | `14.29 / 15.89 GiB` |
| **混合异步流式（`14/28` 常驻 + `14/28` Pinned）** | `1024×1024` | 8 | `1.83 s` (`227.6 ms/步`) | **`1.99 s`** | **`10.87 / 15.89 GiB`** |
| **长提示词（243 有效 tokens）+ 单 LoRA** | `1024×1024` | 8 | `1.86 s` (`232.3 ms/步`) | **`2.04 s`** | `14.52 / 15.89 GiB` |
| **高清竖版 + 6× LoRA 叠加（1,584 对，Tiled VAE）** | `1152×1664` | 8 | `3.74 s` (`466.9 ms/步`) | **`4.04 s`** | `14.59 / 15.89 GiB` |
| **3:2 横版（`--fp8-attn`, Tiled VAE）** | `1440×960` | 8 | `2.64 s` (`330.6 ms/步`) | **`2.90 s`** | `14.49 / 15.89 GiB` |
| **3:2 横版高精度（`--fp4-mode mixed`, FP16-MMA）** | `1440×960` | 8 | `7.45 s` (`934.1 ms/步`) | **`7.71 s`** | `14.61 / 15.89 GiB` |

---

## 编译与模型准备

### 环境要求
- Windows 10/11（或 Linux），NVIDIA 显卡（默认编译 `sm_120` Blackwell；可通过 `-DFK_CUDA_ARCHS="89;120"` 兼容 40 系）。
- CUDA Toolkit 12.8+（实测 **CUDA 13.1**）、CMake 3.24+、Ninja、MSVC（VS 2022/2026）或支持 C++20 的 GCC/Clang。

### 编译命令
```powershell
cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

### 模型目录结构（`models/`）
权重可从 `Comfy-Org/Krea-2`（ModelScope / HuggingFace）与 `Qwen/Qwen3-VL-4B-Instruct`（仅需分词器 JSON）下载：
```text
models/
├── diffusion_models/
│   └── krea2_turbo_nvfp4.safetensors   （也支持 fp8_scaled / bf16）
├── text_encoders/
│   ├── qwen3vl_4b_fp8_scaled.safetensors
│   └── qwen3vl_tokenizer/              （vocab.json, merges.txt, tokenizer_config.json）
├── vae/
│   └── qwen_image_vae.safetensors
└── loras/                              （可选：任意数量 .safetensors LoRA）
```

---

## 快速上手

```powershell
# 1. 1024x1024 极速出图（热启动 ~1.94 秒）
.\build\fast-krea.exe --fp8-attn -p "a red fox sitting in fresh snow, golden hour, photorealistic" -o out.png

# 2. 交互常驻模式（模型只加载一次，后续每条提示词 ~2 秒出图）
.\build\fast-krea.exe --fp8-attn --interactive -o gen.png

# 3. 多 LoRA 叠加 + 1152x1664 Tiled VAE（推理期 0 ms 额外开销）
.\build\fast-krea.exe --fp8-attn `
  --lora models\loras\krea2_retroanime.safetensors:0.65 `
  --lora models\loras\krea2_softwatercolor.safetensors:0.65 `
  -W 1152 -H 1664 --steps 8 --seed 2026 -p "your prompt" -o out.png

# 4. 混合常驻 + Pinned RAM 异步流式（加载 24.5 GiB BF16 权重时自动启用，也可手动限流常驻层数）
.\build\fast-krea.exe --fp8-attn --max-resident-blocks 14 -p "your prompt" -o stream.png

# 5. 低显存分阶段模式（TE -> DiT -> Tiled VAE 串行驻留）
.\build\fast-krea.exe --staged --tiled-vae -p "your prompt" -o staged.png

# 6. Krea-2-Raw 开启 CFG 与分辨率自适应动态 mu
.\build\fast-krea.exe --dit models\diffusion_models\krea2_raw_bf16.safetensors --steps 28 --cfg 4.5 -p "your prompt" -o raw.png

# 7. JSON-lines 服务模式（ComfyUI 插件使用；模型常驻显存）
.\build\fast-krea.exe --fp8-attn --serve
```

### `--serve` 协议（JSON-lines）

**stdin** 每行一个 JSON 对象；**stdout** 中的应答行以 `@@FK@@` 前缀标识（其余内容仍为可读的引擎日志）。
模型加载完成后会先推送一条 `ready` 事件：

```jsonc
// stdin
{"id": 1, "prompt": "a red fox in snow", "out": "out.png", "width": 1024, "height": 1024, "steps": 8, "seed": 42, "cfg": 0.0, "mu": -1.0, "fp4_mode": "all", "fp8_attn": true, "cuda_graph": true, "tiled_vae": -1}
// stdout
@@FK@@{"id":1,"ok":true,"out":"out.png","width":1024,"height":1024,"steps":8,"seed":42,"tokens_in":49,"tokens_out":15,"mu":1.15,"cfg":0.0,"timings_ms":{"te":312.1,"textfusion":20.5,"dit":266.0,"vae":157.9,"total":757.3},"vram_free_gib":1.8}
```

可选字段：`neg_prompt`、`fp4_mode`（`all`|`mixed`）、`tiled_vae`（`-1` 自动 / `0` / `1`）、`cmd`（`ping` | `quit`）。
模型路径、LoRA、驻留策略等**加载期参数**仍通过命令行传入。

---

## ComfyUI 插件

`fast-krea` 同时是一个 ComfyUI 自定义节点包：节点通过 `--serve` 驱动同一个原生可执行文件，
模型在多次提示词之间**常驻显存**（首次加载后每张 1024×1024 约 **2 秒**，而不再是每次 ~14 秒的重新加载）。

### 安装

```powershell
git clone https://github.com/LuYanFCP/fast-krea ComfyUI/custom_nodes/fast-krea
cd ComfyUI/custom_nodes/fast-krea
cmd /c "`"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build"
```

重启 ComfyUI 即可，无需额外 Python 依赖（只用 ComfyUI 自带的 `torch`、`numpy`、`Pillow`）。
节点默认在插件目录下查找 `build/fast-krea.exe`，也可用环境变量 `FK_EXE` 或 Loader 节点的 `executable` 输入覆盖。

### 模型放置

将 Loader 节点的 `model_dir` 指向 ComfyUI 的 `models/` 目录（默认值），按标准结构放置：
`diffusion_models/`、`text_encoders/`（含 `qwen3vl_tokenizer/`）、`vae/`、`loras/`；
也可以直接指向本仓库自带的 `models/` 目录。

### 节点说明

| 节点 | 作用 |
| :--- | :--- |
| **Fast Krea 2 Model Loader** | 解析模型路径；驻留策略（`auto` / `resident` / `staged`）、`max_resident_blocks`、可执行文件路径、可选 LoRA 栈 |
| **Fast Krea 2 LoRA** / **LoRA Stack** | 从 `models/loras` 选择 LoRA 并设置强度，最多堆叠 6 个 |
| **Fast Krea 2 Sampler** | 提示词、负面提示词、尺寸、步数、seed、CFG、mu、FP4 模式、FP8/FP16 注意力、CUDA Graph、Tiled VAE → `IMAGE` |

### 运行行为

- Loader 会启动并复用**一个常驻引擎进程**；修改加载期参数（模型、LoRA、驻留策略、`max_resident_blocks`）会重启进程并重新加载权重。
- LoRA 在加载期融合进 DiT 权重（推理期 0 ms 额外开销），因此它是 Loader 的输入而不是 Sampler 的输入。
- 引擎日志会回显到 ComfyUI 控制台；设置 `FK_LOG=0` 可关闭。
- 环境变量：`FK_EXE`（引擎路径）、`FK_IDLE_TIMEOUT`（空闲 N 秒后释放显存，`0` = 一直常驻）、`FK_STARTUP_TIMEOUT`、`FK_REQUEST_TIMEOUT`。
- 16 GB 显卡上常驻引擎约占 13.5 GiB 显存；若同一张卡还要跑其他 ComfyUI 模型，请改用 `staged` 驻留或调小 `max_resident_blocks`。

---

## 实战经验与踩坑总结

1. **Comfy-Org NVFP4 权重的两个隐藏约定（`comfy-kitchen`）**：
   - `Comfy-Org/Krea-2` 的 `weight_scale` 在磁盘上**已经是 Blackwell 128×4 `to_blocked` 预重排格式**，加载时不可二次 swizzle；
   - 4-bit E2M1 打包顺序为 **`HiFirst = true`**（高 4 位存偶数列、低 4 位存奇数列），与默认低位优先相反，弄反会导致相邻列两两互换、输出纯噪点。
   - **NVFP4 上的 LoRA 融合必须沿用 checkpoint 原始的 block scale。** 若按融合后的 block amax 重新推导每个 16 元素 UE4M3 微缩放，会把「最大码值不是 6」的 block 重新归一化，使数值落在 E2M1 网格之外，注入与 LoRA 增量同量级的量化噪声（零强度融合就能让输出变化 `cos_sim = 0.91`）。`requantize_nvfp4_preserving_scales()` 保留原始全局 scale 与 block scale，仅在融合值真正溢出时放大对应 block 的 scale，因此无增量的往返是逐位无损的。
2. **Krea-2 架构与数学细节**：
   - DiT 的 `RMSNorm` 权重是 `scale + 1.0`（`eps = 1e-5`），而 Qwen3-VL（`eps = 1e-6`）与 Qwen-Image VAE（`eps = 1e-12`）直接乘以 `weight` / `gamma`；
   - `DoubleSharedModulation` 切分 `tproj + mod.lin` 的严格顺序为 `(prescale, preshift, pregate, postscale, postshift, postgate)`；
   - `TextFusion`（`layerwise_blocks` + `projector` + `refiner_blocks` + `txtmlp`）只依赖文本条件，应在去噪循环外**只算 1 次并缓存**，同时剔除无效 pad token；
   - `Qwen3-VL-4B` 抽取 HF `hidden_states` `{2,5,8,11,14,17,20,23,26,29,32,35}`，因此第 35 层、`model.norm` 与 `model.visual.*` 均无需加载或计算。
3. **采样参数、CFG 与提示词质感调优**：
   - `Krea-2-Turbo` 是 **CFG 蒸馏模型**（默认 `--cfg 0.0 --mu 1.15 --steps 8`），对其强开 `--cfg 4.0` 会导致色彩过饱和；`--cfg 3.5–4.5` 仅用于未蒸馏的 `Krea-2-Raw`；
   - 风格词对质感影响极大：`"crisp vibrant anime digital illustration"` 容易生成硬边平涂赛璐璐；改为 `"delicate thin linework, painterly shading, sunlight bloom and halation, backlit rim light, photorealistic lighting"` 可显著提升发丝通透度、光晕空气感与材质细腻度；
   - 若追求极致的细碎纹理与光影过渡，可去掉 `--fp8-attn` 并加上 `--fp4-mode mixed`。
4. **Windows WDDM 与编译环境避坑**：
   - Windows WDDM 下必须主动预留约 `1.5 GiB` 显存安全余量，否则接近满载时会触发系统 Shared GPU Memory 隐式换页导致速度断崖下跌；
   - MSVC 19.52（VS 2026）搭配 CUDA 13.1 需传入 `-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`，并开启 `/Z7` 避免 Ninja 并行编译时 `mspdbsrv.exe` 冲突；
   - Windows 下原生 `main(argc, argv)` 默认收到本地代码页（GBK），必须通过 `CommandLineToArgvW(GetCommandLineW())` 转成 UTF-8，才能正确传入中文、长破折号 `—` 与重音字符。

---

## 目录结构

- [CMakeLists.txt](CMakeLists.txt) — C++20 + CUDA 13.1 构建配置
- [docs/architecture.md](docs/architecture.md) — Krea-2 张量规范与显存规划文档
- [src/main.cpp](src/main.cpp) — 独立命令行入口（`fast-krea.exe`）
- [src/krea2_dit.cpp](src/krea2_dit.cpp) — 多精度 DiT 引擎、混合流式调度、CUDA Graph、CFG 与 FlowMatch 采样器
- [src/cuda_ops.cu](src/cuda_ops.cu) — cuBLASLt BF16/FP8/NVFP4 GEMM 与融合量化算子
- [src/flash_attn.cu](src/flash_attn.cu) — PTX Tensor Core FlashAttention-2（FP16-MMA 与 FP8 E4M3）
- [src/qwen3_tokenizer.cpp](src/qwen3_tokenizer.cpp) & [src/qwen3_encoder.cu](src/qwen3_encoder.cu) — 零 Python Qwen3-VL BPE 分词器与 FP8 文本编码器
- [src/qwen_vae.cu](src/qwen_vae.cu) & [src/png_writer.cpp](src/png_writer.cpp) — Tiled Qwen-Image VAE 解码器与纯 C++ PNG 编码器
- [src/lora.cpp](src/lora.cpp) — 多格式 LoRA 解析与 GPU 权重空间融合
- [src/safetensors.cpp](src/safetensors.cpp) & [src/memory.cpp](src/memory.cpp) — `mmap` 读取器、WDDM 显存预算器、`VramArena` 与 `AsyncWeightStreamer`
- [tests/](tests/) — 回归测试套件（`test_core`、`test_dit_e2e`、`test_encoder`、`test_vae`、`test_lora`）
- [src/json_mini.cpp](src/json_mini.cpp) & [include/fk/json_mini.h](include/fk/json_mini.h) — `--serve` 协议用的零依赖 JSON 解析/转义工具
- [__init__.py](__init__.py)、[nodes.py](nodes.py)、[fk_engine.py](fk_engine.py) — ComfyUI 自定义节点与常驻引擎进程管理器
- [tools/](tools/) — `--serve` 协议与 ComfyUI 节点的 Python 冒烟测试
