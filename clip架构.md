# CLIP 架构解析

根据提供的代码，CLIP (Contrastive Language-Image Pre-training) 是一个**双塔架构**，包含视觉编码器和文本编码器，通过对比学习将图像和文本映射到同一嵌入空间。

---

## 一、整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                         CLIP                                │
│                                                             │
│  图像 ──► Visual Encoder ──► image_features ─┐              │
│                                              ├─► 余弦相似度  │
│  文本 ──► Text Encoder   ──► text_features  ─┘              │
│                                              │              │
│                                    logit_scale * (I @ Tᵀ)   │
└─────────────────────────────────────────────────────────────┘
```

核心前向传播 (`CLIP.forward`)：
1. `encode_image(image)` → 图像特征
2. `encode_text(text)` → 文本特征
3. 两者 L2 归一化
4. 计算 `logit_scale * image_features @ text_features.T` 得到 `[B, B]` 相似度矩阵

---

## 二、视觉编码器（两种变体）

### 1. ModifiedResNet（RN50 / RN101 / RN50x4 / RN50x16 / RN50x64）

针对 CLIP 改造的 ResNet：

| 组件 | 说明 |
|------|------|
| **3层 Stem** | `conv3x3(s=2) → conv3x3 → conv3x3 → AvgPool2d(2)`，替代原版单层 7x7 conv + MaxPool |
| **Bottleneck** | 标准 ResNet bottleneck，但 stride>1 时用 **AvgPool2d 前置** 实现抗锯齿下采样 |
| **Downsample** | `AvgPool2d(stride) → Conv1x1 → BN` |
| **AttnPool2d** | 用 **QKV 注意力池化** 替代全局平均池化 |

**AttentionPool2d 细节**：
- 输入特征图 `[N, C, H, W]` → flatten 为 `[HW, N, C]`
- 拼接一个可学习的 **mean token**（作为 query）：`[HW+1, N, C]`
- 加位置编码 `positional_embedding[HW+1, C]`
- 用 `multi_head_attention_forward`，**query 只有 1 个 token**（mean token），key/value 是全部 HW+1 个 token
- 输出 `[N, output_dim]`

### 2. VisionTransformer（ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px）

| 组件 | 说明 |
|------|------|
| **Patch Embedding** | `Conv2d(3, width, kernel=patch_size, stride=patch_size)` |
| **Class Token** | 可学习 `class_embedding`，拼接到 patch 序列前 |
| **位置编码** | `positional_embedding[(H/p)²+1, width]` |
| **Transformer** | 标准 Pre-LN Transformer，使用 **QuickGELU** 激活 |
| **输出** | 取 class token 位置 → `ln_post` → `@ proj` 投影到 embed_dim |

**关键细节**：
- `QuickGELU(x) = x * sigmoid(1.702 * x)`（近似 GELU，更快）
- `LayerNorm` 子类处理 fp16：先转 fp32 计算再转回
- 视觉 Transformer **不使用 causal mask**（全注意力）

---

## 三、文本编码器（Transformer）

```
token_ids [B, 77]
   │
   ▼ token_embedding
[B, 77, width]
   │ + positional_embedding
   ▼ permute → [77, B, width]
Transformer (causal mask)
   │
   ▼ permute → [B, 77, width]
ln_final
   │
   ▼ 取 EOT token 位置 (argmax)
[B, width] @ text_projection
   │
   ▼
[B, embed_dim]
```

**关键细节**：
- **Causal attention mask**：`mask.triu_(1)` 填 `-inf`，保证文本自回归式注意力
- **EOT 特征提取**：`x[arange(B), text.argmax(dim=-1)]`，因为 EOT token id 在序列中最大
- `text_projection`：`[transformer_width, embed_dim]` 线性投影
- **Context length = 77**，所有 CLIP 模型统一

---

## 四、Transformer Block（ResidualAttentionBlock）

```
x ──► LayerNorm ──► MultiheadAttention ──► + x
                                              │
                                              ▼
                            LayerNorm ──► MLP(c_fc → QuickGELU → c_proj) ──► + x
```

- Pre-LN 结构
- `nn.MultiheadAttention(d_model, n_head)`
- MLP 扩展 4 倍：`d_model → 4*d_model → d_model`

---

## 五、模型配置一览

| 模型 | 视觉编码器 | 层数 | 宽度 | Patch | 分辨率 | Embed Dim |
|------|-----------|------|------|-------|--------|-----------|
| RN50 | ResNet | [3,4,6,3] | 64 | - | 224 | 1024 |
| RN101 | ResNet | [3,4,23,3] | 64 | - | 224 | 512 |
| RN50x4 | ResNet | [4,6,10,6] | 80 | - | 288 | 640 |
| RN50x16 | ResNet | [6,8,18,8] | 96 | - | 384 | 768 |
| RN50x64 | ResNet | [3,15,36,10] | 128 | - | 448 | 1024 |
| ViT-B/32 | ViT | 12 | 768 | 32 | 224 | 512 |
| ViT-B/16 | ViT | 12 | 768 | 16 | 224 | 512 |
| ViT-L/14 | ViT | 24 | 1024 | 14 | 224 | 768 |
| ViT-L/14@336 | ViT | 24 | 1024 | 14 | 336 | 768 |

文本 Transformer：宽度 512（B系列）/ 768（L系列），8 或 12 头，12 层。

---

## 六、模型构建（`build_model`）

从 `state_dict` 自动推断架构参数：

```python
vit = "visual.proj" in state_dict          # 判断 ViT 还是 ResNet
# ViT: 从 conv1.weight.shape 推 width/patch，从 positional_embedding 推 grid
# ResNet: 从 layer{b} 的 key 数量推每层 block 数，从 attnpool 推分辨率
embed_dim         = text_projection.shape[1]
context_length    = positional_embedding.shape[0]   # 77
vocab_size        = token_embedding.weight.shape[0] # 49408
transformer_width = ln_final.weight.shape[0]
transformer_heads = transformer_width // 64
transformer_layers= transformer.resblocks 的层数
```

`convert_weights` 将所有 Conv/Linear/MultiheadAttention 参数转为 **fp16**（ViT 模型默认半精度）。

---

## 七、预处理与分词

**图像预处理** (`_transform`)：
```
Resize(n_px, BICUBIC) → CenterCrop(n_px) → RGB
→ ToTensor → Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                        std =(0.26862954, 0.26130258, 0.27577711))
```

**文本分词** (`tokenize`)：
- 使用 BPE（`bpe_simple_vocab_16e6.txt.gz`）
- `basic_clean`（ftfy + HTML unescape）→ `whitespace_clean` → lowercase
- 正则切分 token → byte-level BPE 编码
- 首尾加 `<|startoftext|>` / `<|endoftext|>`，pad 到 77
- 超长时 `truncate=True` 则截断并把末位设为 EOT

---

## 八、训练/推理关键机制

1. **对比损失**：`logits_per_image = logit_scale * I @ Tᵀ`，对称交叉熵（图像→文本 / 文本→图像）
2. **可学习温度**：`logit_scale = log(1/0.07) ≈ 2.659` 可训练
3. **双塔独立编码**：图像和文本编码器无共享权重
4. **归一化特征**：推理时 L2 归一化后点积即余弦相似度

---

## 九、模块依赖关系

```
clip.py
 ├── model.py           → build_model, CLIP, VisionTransformer, ModifiedResNet, Transformer
 └── simple_tokenizer.py → SimpleTokenizer (BPE)
       └── bpe_simple_vocab_16e6.txt.gz
```

`clip.load()` 下载/加载 checkpoint → `build_model()` 构建 → 返回 `(model, preprocess)`，支持 JIT 和非 JIT 两种加载路径。