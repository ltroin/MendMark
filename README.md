# MendMark

MendMark writes and recovers 32- or 64-bit messages in token sequences. This implementation uses the eight parity bits, four edit chains, five guesses and two beam widths in Appendix A.

## Check the reported rates

Run `python tables.py` with Python 3.12. This step uses only the standard library. It calculates the percentages in Tables 1–4, 7, 10 and 12 from aggregate results.

| File | Contents |
| --- | --- |
| `recovery.csv` | Full-message recoveries by dataset, message length, condition and decoder |
| `baselines.csv` | Additional C4 comparisons in Table 1. CertMark uses the sum of per-text recovery probabilities as described in Appendix E. |
| `unseen.csv` | Recoveries under the eight edits in Table 3 |
| `exchange.csv` | Table 10 counts indexed by code then decoder. Sample sizes and the default row come from `recovery.csv`. |
| `claims.csv` | Right and wrong claims for each threshold in Table 12 |

The recovery tables average rates equally across conditions. In Table 12, each rate uses all 19,835 texts at that message length. The aggregate counts support point estimates. Paired confidence intervals require per-text outcomes.

## Run an offline example

Use a C compiler with GCC or Clang extensions and Make. Run these commands in the extracted directory.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1
make
python demo.py
```

The example generates 200 synthetic tokens from uniform distributions. It supplies the network with its training means and empty guess lists. The sent and recovered messages should match and the claim should be true.

## Decode a continuation

Install the text models' dependencies with `python -m pip install torch==2.11.0 transformers==5.5.0`. The first call loads the tokenizer of `unsloth/llama-3-8b`, `google/electra-small-discriminator` and `HuggingFaceTB/SmolLM2-135M` from Hugging Face. The arguments `tokenizer`, `electra` and `model` of `Reader` also accept local directories.

```python
from reader import Reader

reader = Reader()
result = reader.read(text=continuation, key=key, bits=64, alpha=0.01)
print(result["message"], result["claimed"])
```

Pass the continuation alone as a string or a list of Llama-3 token IDs without special tokens. Supply the same unsigned 64-bit integer key used by `watermark.Sampler`. At generation time, call `Sampler(key, message)` once per continuation with a binary string, then call `draw(ids, probabilities)` at each step. The experiments use the top 128 candidates at temperature 1.

`reader.npz` contains the convolutional network. `edits.npz` stores the fine-tuned ELECTRA parameter changes and two-output head. `counts.npz` stores unigram counts and bigrams seen at least twice in the first three C4 RealNewsLike training shards.

The default reader uses PyTorch on CPU. For the paper's SmolLM2 computation on Apple silicon, install `mlx==0.32.0` and `mlx-lm==0.31.3` and use `Reader(mlx=True)`. Pass token lists for one condition in prompt order to `prepare_batch` to match the encoder batches of 32 and language-model batches of 16. Precision and batch padding can change individual scores.
