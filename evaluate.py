import torch
import argparse
import numpy as np
from tqdm import tqdm
from utils.io import load_json
from utils.metrics import recall
from transformers import set_seed
from components.models.module import colbert_similarity
from components.loaders.utils import convert_text_to_features
from utils.utils import MODEL_CLASSES, MODEL_PATH_MAP, load_tokenizer, logger


def main(args):
    logger.info("Args={}".format(str(args)))

    set_seed(args.seed)

    # Pre Setup
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f'Running on {args.device}')

    # Load tokenizer and model
    tokenizer = load_tokenizer(args)
    config_class, model_class, _ = MODEL_CLASSES[args.model_type]

    if args.pretrained:
        print("Loading model ....")
        model = model_class.from_pretrained(
            args.pretrained_path,
            torch_dtype=args.compute_dtype,
            device_map=args.device,
            args=args,
        )
    else:
        model_config = config_class.from_pretrained(
            args.model_name_or_path, finetuning_task=args.token_level
        )
        model = model_class.from_pretrained(
            args.model_name_or_path,
            torch_dtype=args.compute_dtype,
            config=model_config,
            device_map=args.device,
            args=args,
        )

    logger.info(model)
    logger.info(model.dtype)
    logger.info("Vocab size: {}".format(len(tokenizer)))

    top_k_results = [1, 5, 10]
    results = {}

    for pair in tqdm(args.benchmark_dir):
        name_benchmark = pair[0].split("/")[-1].split(".")[0]
        benchmark = load_json(pair[0])
        corpus = load_json(pair[1])

        input_ids_corpus, attention_mask_corpus = [], []
        ids_corpus = []

        for metadata in corpus:
            document = metadata['text']
            ids_corpus.append(metadata['meta']['id'])
            input_ids_document, attention_mask_document = convert_text_to_features(
                text=document,
                text_type="D",
                tokenizer=tokenizer,
                max_seq_len=args.max_seq_len_document
            )

            input_ids_corpus.append(input_ids_document)
            attention_mask_corpus.append(attention_mask_document)

        input_ids_corpus = torch.tensor(input_ids_corpus, dtype=torch.long, device=args.device)
        attention_mask_corpus = torch.tensor(attention_mask_corpus, dtype=torch.long, device=args.device)

        with torch.no_grad():
            inputs = {
                "input_ids": input_ids_corpus,
                "attention_mask": attention_mask_corpus,
            }

            embedding_corpus = model(**inputs)

        for metadata in benchmark:
            query = metadata['query']
            gts = metadata['gt']

            input_ids, attention_mask = convert_text_to_features(
                text=query,
                text_type="Q",
                max_seq_len=args.max_seq_len_query,
                tokenizer=tokenizer
            )

            input_ids = torch.tensor([input_ids], dtype=torch.long, device=args.device)
            attention_mask = torch.tensor([attention_mask], dtype=torch.long, device=args.device)

            inputs = {
                'input_ids': input_ids,
                'attention_mask': attention_mask
            }

            with torch.no_grad():
                embedding_query = model(**inputs)

            score = colbert_similarity(embedding_query, embedding_corpus, attention_mask_corpus)[0]

            for k in top_k_results:
                if f"recall_{name_benchmark}_{k}" not in results:
                    results[f"recall_{name_benchmark}_{k}"] = []
                ind = np.argsort(score.tolist())[-k:][::-1]
                pred = list(map(ids_corpus.__getitem__, ind))

                results[f"recall_{name_benchmark}_{k}"].append(recall(pred, gts))

    import statistics
    for k, v in results.items():
        results[k] = statistics.mean(v)

    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--token_level",
        type=str,
        default="word-level",
        help="Tokens are at syllable level or word level (Vietnamese) [word-level, syllable-level]",
    )
    parser.add_argument(
        "--model_type",
        default="phobert",
        type=str,
        help="Model type selected in the list: " + ", ".join(MODEL_CLASSES.keys()),
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Whether to initialize the model from a pretrained base model.",
    )
    parser.add_argument(
        "--pretrained_path",
        default=None,
        type=str,
        help="Path to the pretrained model.",
    )
    # CUDA Configuration
    parser.add_argument(
        "--no_cuda",
        action="store_true",
        help="Flag indicating whether to avoid using CUDA when available.",
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="ID of the GPU to be used for computation.",
    )

    # Hyperparameters for training
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for initialization.",
    )

    # Tokenizer Configuration
    parser.add_argument(
        "--max_seq_len_query",
        default=64,
        type=int,
        help="The maximum total input sequence length for query after tokenization.",
    )
    parser.add_argument(
        "--max_seq_len_document",
        default=256,
        type=int,
        help="The maximum total input sequence length for document after tokenization.",
    )
    parser.add_argument(
        "--use_fast_tokenizer",
        default=False,
        type=bool,
        help="Whether to use the fast tokenizer. If set to True, a faster tokenizer will be used for tokenizing the input data. This can improve the performance of tokenization but may sacrifice some tokenization quality. If set to False, a slower but more accurate tokenizer will be used. Default value is True.",
    )
    # Model Configuration
    parser.add_argument(
        "--compute_dtype",
        type=torch.dtype,
        default=torch.float,
        help="Used in quantization configs. Do not specify this argument manually.",
    )
    parser.add_argument(
        "--label_smoothing",
        default=0.00,
        type=float,
        help="Amount of label smoothing to apply (default: 0.0).",
    )
    parser.add_argument(
        "--out_features",
        default=32,
        type=int
    )

    args = parser.parse_args()
    args.model_name_or_path = MODEL_PATH_MAP[args.model_type]

    args.benchmark_dir = [
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_history_v400.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_history.json",
        # ],
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_history_v200.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_history.json",
        # ],
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_history_cttgt2.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_history.json",
        # ],
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_history_fqa.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_history.json",
        # ],
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_visquad_uit.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_visquad.json"
        # ],
        # [
        #     "/home/black/rank_encoder/data/benchmark/bm_geography_v100.json",
        #     "/home/black/rank_encoder/data/benchmark/corpus_geography.json"
        # ],
        [
            "/home/black/rank_encoder/data/benchmark/bm_legal_zalo.json",
            "/home/black/rank_encoder/data/benchmark/corpus_legal.json"
        ]
    ]
    main(args)
