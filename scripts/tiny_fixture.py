import torch, json
from pathlib import Path
from transformers import LlamaForCausalLM, LlamaConfig, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

torch.manual_seed(193)
v = {"<unk>": 0, "<eos>": 1, "<pad>": 2, **{"word" + str(i): i + 3 for i in range(61)}}
t = Tokenizer(models.WordLevel(v, unk_token="<unk>"))
t.pre_tokenizer = pre_tokenizers.Whitespace()
from tokenizers import decoders

t.decoder = decoders.WordPiece()
tok = PreTrainedTokenizerFast(
    tokenizer_object=t, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
)
tok.chat_template = "{% for msg in messages %}{{ msg['role'] + ' ' + msg['content'] + ' ' }}{% endfor %}"
import sys

path = Path(sys.argv[1])
path.mkdir(parents=True)
tok.save_pretrained(path)
m = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        eos_token_id=1,
        bos_token_id=0,
        pad_token_id=2,
    )
)
m.save_pretrained(path)
for name in ["train", "test"]:
    with open(path / (name + ".jsonl"), "w") as f:
        for i in range(7 if name == "train" else 3):
            print(
                json.dumps(
                    dict(
                        idx=i,
                        id=name + str(i),
                        code="word1 word" + str(i),
                        nl="word3 word4",
                    )
                ),
                file=f,
            )
print(
    "context: 512\ncodellama_context: 512\nmax_new_tokens: 16",
    file=(path / "comment.yaml").open("w"),
)
