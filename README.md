# GPT-2 Small in Scratch

<p align="center">
  <strong>A complete GPT-2 Small forward pass, running inside a Scratch project.</strong>
</p>

This project packages GPT-2 Small's tokenizer, FP16 weights, transformer stack, sampler, and interface into a single `.sb3` file. Inference happens locally in [TurboWarp](https://turbowarp.org/): there is no API call, Python runtime, or model server behind the Scratch stage.

> [!WARNING]
> This is a deliberately extreme Scratch project. `GPT2.sb3` is about 270 MiB, startup expands more than 124 million packed values, and the browser may use several gigabytes of memory. Use a desktop browser and expect both startup and generation to take time.

## Run it

1. Install [Git LFS](https://git-lfs.com/) and clone the repository:

   ```bash
   git lfs install
   git clone https://github.com/liamnorm/gpt2-in-scratch.git
   cd gpt2-in-scratch
   ```

2. Go to [https://turbowarp.org/](https://turbowarp.org/).
3. Choose **File → Load from your computer** and upload [`GPT2.sb3`](GPT2.sb3).
4. Click the green flag. On the first run, wait for **Expanding weights** to reach 100%.
5. Enter a prompt when asked. The project will tokenize it and begin generating a continuation.

If you want to save the project again, stop it and press **C** first. This clears the expanded numeric weight lists and returns the project to its saveable packed state. The packed weights remain in the project and will expand again on the next green-flag run.

## What it looks like

<table>
  <tr>
    <td width="50%"><img src="assets/weight-expansion.png" alt="GPT-2 Small expanding its packed weights"></td>
    <td width="50%"><img src="assets/prompt-empty.png" alt="GPT-2 Small asking for a prompt"></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/prompt-hello-world.png" alt="Hello world entered as the prompt"></td>
    <td width="50%"><img src="assets/generated-continuation.png" alt="GPT-2 Small generating a continuation"></td>
  </tr>
</table>

## Model parameters

| Parameter | Value |
|---|---:|
| Model | GPT-2 Small (~124M parameters) |
| Transformer blocks | 12 |
| Attention heads | 12 |
| Head width | 64 |
| Hidden width | 768 |
| Feed-forward width | 3,072 |
| Vocabulary | 50,257 tokens |
| Maximum context | 1,024 tokens |
| Stored precision | IEEE FP16, three Scratch-safe characters per value |
| Runtime-expanded matrix and embedding values | 124,318,464 |
| Sampling | Random top-k (k = 10), temperature 0.7 |

The weights are GPT-2 Small values converted to FP16. Biases and layer-normalization vectors are stored directly as numbers; the much larger embedding and matrix tensors are packed into strings for storage and expanded into numeric lists at runtime.

## Inference flow

Everything below is implemented with Scratch blocks and lists:

1. **Expand the weights.** The green flag checks whether the numeric mirror lists are empty. If they are, it broadcasts to the dedicated **Weight Expander** sprite, which decodes each three-character FP16 value and reports progress on the stage.
2. **Tokenize the prompt.** The input is converted with GPT-2's byte-to-Unicode mapping, split into GPT-2-style text pieces, and reduced with byte-pair encoding (BPE) merges. Scratch's 1-based list positions are converted to the model's 0-based token IDs at the boundary.
3. **Build the input representation.** For each prompt token, the project looks up its token embedding, adds its positional embedding, and places the resulting 768-value vector into the residual stream.
4. **Run 12 transformer blocks.** Every block performs pre-layer normalization, Q/K/V projection, 12-head causal self-attention, attention projection, and a residual addition. A second layer normalization feeds the 768 → 3,072 → 768 MLP with GELU activation, followed by the second residual addition.
5. **Normalize and score.** Final layer normalization produces the last hidden state. Multiplying it by the transposed token-embedding matrix yields one logit for each of the 50,257 vocabulary entries.
6. **Sample the next token.** The project keeps the ten largest logits, applies temperature 0.7 and softmax, then samples one token from that distribution.
7. **Decode and continue.** The selected ID is converted back to text and appended on stage. Its transformer state is cached and the loop repeats until the end-of-text token, the stop button, or the 1,024-token context limit.

## Design choices and Scratch constraints

- **TurboWarp rather than the standard editor.** The archive, block graph, runtime memory, and compute load are far beyond a normal Scratch project's comfort zone. TurboWarp provides the performance needed to make the experiment practical.
- **Packed on disk, numeric in memory.** Directly saving every weight as a numeric Scratch list makes `project.json` too large for reliable browser import/save. Packing FP16 values keeps the saved archive manageable; expanding once makes repeated inference lookups much cheaper.
- **Separate workspaces.** Weight expansion lives in its own sprite instead of sharing one enormous script workspace with inference. The two sides synchronize with broadcast-and-wait.
- **Scratch-safe encoding.** Scratch comparisons and list lookups are case-insensitive, so the packed alphabet avoids relying on upper/lowercase pairs as distinct digits.
- **Explicit index conversion.** GPT-2 token IDs are 0-based, while Scratch lists are 1-based. Conversions happen only at the tokenizer/model and model/decoder boundaries to prevent off-by-one output errors.
- **Quality over minimum size.** FP16 preserves GPT-2 Small much better than the earlier 4-bit experiment, at the cost of a large archive, long startup, and high memory use.
- **Controlled sampling.** Top-k 10 at temperature 0.7 cuts off the model's noisy long tail without changing the weights.

## Known limitations

- Startup expansion is expensive and can push browser memory usage into multiple gigabytes.
- Generation is much slower than native machine-learning frameworks; this is an implementation experiment, not a practical chatbot.
- Saving with expanded mirror lists populated can exceed browser serialization limits. Stop the project and press **C** before saving.
- The full GPT-2 context window is represented, but long prompts and long generations become increasingly expensive because causal attention grows with sequence length.
- GPT-2 Small is an older base language model. Its continuations can be inaccurate, repetitive, biased, or otherwise inappropriate.

## Repository contents

```text
.
├── GPT2.sb3              # TurboWarp/Scratch project (stored with Git LFS)
├── README.md
└── assets/               # README screenshots
```

The repository intentionally ships the runnable artifact rather than a conventional application build. Open the `.sb3` in TurboWarp to inspect every block, list, sprite, and weight-storage path.
