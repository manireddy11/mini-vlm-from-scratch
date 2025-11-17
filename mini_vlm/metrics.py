"""Image-text retrieval metrics for contrastive embeddings."""
import torch

from .clip import normalize_embeddings


@torch.no_grad()
def retrieval_metrics(image_embeds, text_embeds):
    """Compute top-1, recall@5 and rank statistics for a batch of paired embeddings.

    Row i of image_embeds and row i of text_embeds are a positive pair.
    """
    if image_embeds.size(0) != text_embeds.size(0):
        raise ValueError("image and text batches must have the same size")
    n = int(image_embeds.size(0))
    if n == 0:
        raise ValueError("need at least one pair")
    similarity = normalize_embeddings(image_embeds) @ normalize_embeddings(text_embeds).transpose(0, 1)
    order_rows = similarity.argsort(dim=1, descending=True)
    targets_i = torch.arange(n, device=similarity.device).unsqueeze(1)
    ranks_i2t = (order_rows == targets_i).nonzero(as_tuple=False)[:, 1] + 1
    order_cols = similarity.argsort(dim=0, descending=True)
    targets_t = torch.arange(n, device=similarity.device).unsqueeze(0)
    ranks_t2i = (order_cols == targets_t).nonzero(as_tuple=False)[:, 0] + 1

    def summarize(ranks):
        ranks = ranks.float()
        return {
            "top1": float((ranks <= 1).float().mean()),
            "r5": float((ranks <= 5).float().mean()),
            "mean_rank": float(ranks.mean()),
            "median_rank": float(ranks.median()),
        }

    i2t = summarize(ranks_i2t)
    t2i = summarize(ranks_t2i)
    return {
        "batch_size": n,
        "image_to_text_top1": i2t["top1"],
        "image_to_text_r5": i2t["r5"],
        "image_to_text_mean_rank": i2t["mean_rank"],
        "image_to_text_median_rank": i2t["median_rank"],
        "text_to_image_top1": t2i["top1"],
        "text_to_image_r5": t2i["r5"],
        "text_to_image_mean_rank": t2i["mean_rank"],
        "text_to_image_median_rank": t2i["median_rank"],
    }
