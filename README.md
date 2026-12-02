# GPT-2 Small in Scratch

As a technical challenge, I decided to implement GPT-2 inference in Scratch. The smallest GPT-2 model has 124 million parameters, while a single Scratch list can only store 200,000 entries. Despite that limitation, I found a way to pack the full inference pipeline into a 283 MB Scratch project.

This project packages GPT-2 Small's tokenizer, FP16 weights, transformer stack, sampler, and interface into a single `.sb3` file. Inference happens locally in [TurboWarp](https://turbowarp.org/): there is no API call, Python runtime, or model server behind the Scratch stage.

## How to run

<table>
  <tr>
    <td width="33%"><strong>1. Load the project</strong><br>Go to <a href="https://turbowarp.org/">TurboWarp</a> and load <code>GPT2.sb3</code>. Wait for the weights to unpack.</td>
    <td width="33%"><strong>2. Enter a prompt</strong><br>Type the text you want GPT-2 to continue.</td>
    <td width="33%"><strong>3. Watch the results</strong><br>The generated continuation appears on the stage.</td>
  </tr>
  <tr>
    <td width="33%"><img src="assets/weight-expansion.png" alt="GPT-2 Small unpacking its weights"></td>
    <td width="33%"><img src="assets/prompt-hello-world.png" alt="Hello world entered as the prompt"></td>
    <td width="33%"><img src="assets/generated-continuation.png" alt="GPT-2 Small generating a continuation"></td>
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
