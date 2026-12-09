"""Train a tiny BPE tokenizer with the Hugging Face `tokenizers` library, if it is installed."""

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
except ImportError:  # keep the snippet runnable without the optional dependency
    print("pip install tokenizers to run the library version")
else:
    corpus = ["low low low lower lower newest newest newest widest widest"] * 20
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=40, special_tokens=["[UNK]"], show_progress=False))
    out = tok.encode("lowest newest")
    print(out.tokens)
    assert "".join(t.replace("##", "") for t in out.tokens) == "lowestnewest"
