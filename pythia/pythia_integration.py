import argparse
import csv
import gc
import math
import os
import sys

import torch
import torch.nn.functional as F

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from causal_attention import CausalAttention

MODEL_IDS = {
    "pythia-70m": "EleutherAI/pythia-70m",
    "pythia-410m": "EleutherAI/pythia-410m",
}
DTYPE_BY_NAME = {"fp32": torch.float32, "fp16": torch.float16}
CUSTOM_VERSIONS = ["v1", "v2", "v3"]
REFERENCE_IMPLEMENTATION = "reference_fp32"
PERPLEXITY_TOKENS = 2000
MASKED_THRESHOLD = -1e4

TIMING_STATE = {
    "enabled": False,
    "events": [],
    "call_index": 0,
    "mask_check": "all",
    "mask_checked": False,
}


def check_causal_mask(attention_mask, query_length, key_length):
    if attention_mask is None:
        return
    if attention_mask.dim() != 4:
        raise ValueError(f"expected a 4-D attention mask, got {attention_mask.dim()}-D")

    mask = attention_mask[:, :, :, :key_length]
    if mask.shape[-2] != query_length or mask.shape[-1] != key_length:
        raise ValueError(f"attention mask has shape {tuple(attention_mask.shape)}, expected [..., {query_length}, {key_length}]")
    if query_length != key_length:
        raise ValueError("only prefill without KV cache is supported")

    lower_triangle = torch.ones(query_length, key_length, dtype=torch.bool, device=mask.device).tril()
    upper_triangle = ~lower_triangle
    visible_part = mask[..., lower_triangle]
    blocked_part = mask[..., upper_triangle]
    if mask.dtype == torch.bool:
        lower_is_visible = bool(visible_part.all())
        upper_is_blocked = bool((~blocked_part).all())
    else:
        lower_is_visible = bool((visible_part == 0).all())
        upper_is_blocked = bool((blocked_part <= MASKED_THRESHOLD).all())
    if not lower_is_visible:
        raise ValueError("attention mask hides some causal positions (padding is not supported)")
    if not upper_is_blocked:
        raise ValueError("attention mask is not a standard causal mask")


def make_custom_attention(attention, version):
    version_method = getattr(attention, version)

    def custom_causal_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        timing_enabled = TIMING_STATE["enabled"]
        event_base = 0
        if timing_enabled:
            event_base = TIMING_STATE["call_index"] * 4
            TIMING_STATE["events"][event_base].record()

        if scaling is None or abs(float(scaling) - 0.125) > 1e-12:
            raise ValueError(f"custom attention expects scaling 0.125, got {scaling}")
        if dropout != 0.0:
            raise ValueError("custom attention does not support dropout")
        if kwargs.get("head_mask") is not None:
            raise ValueError("custom attention does not support head_mask")
        if TIMING_STATE["mask_check"] == "all" or not TIMING_STATE["mask_checked"]:
            check_causal_mask(attention_mask, query.shape[-2], key.shape[-2])
            TIMING_STATE["mask_checked"] = True

        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        if timing_enabled:
            TIMING_STATE["events"][event_base + 1].record()
        attention_output = version_method(query, key, value)
        if timing_enabled:
            TIMING_STATE["events"][event_base + 2].record()

        attention_output = attention_output.transpose(1, 2).contiguous()
        if timing_enabled:
            TIMING_STATE["events"][event_base + 3].record()
            TIMING_STATE["call_index"] += 1
        return attention_output, None

    custom_causal_attention.__name__ = f"custom_causal_attention_{version}"
    return custom_causal_attention


def reference_fp32_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        raise ValueError("reference attention expects an explicit scaling")
    query_length = query.shape[-2]
    key_length = key.shape[-2]

    query_fp32 = query.float()
    key_fp32 = key.float()
    value_fp32 = value.float()

    scores = torch.matmul(query_fp32, key_fp32.transpose(2, 3)) * scaling
    if attention_mask is None:
        future_positions = torch.ones(query_length, key_length, dtype=torch.bool, device=query.device).triu(1)
        scores = scores.masked_fill(future_positions, float("-inf"))
    else:
        causal_mask = attention_mask[:, :, :, :key_length]
        if causal_mask.dtype == torch.bool:
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        else:
            scores = scores + causal_mask.float()

    weights = torch.softmax(scores, dim=-1)
    attention_output = torch.matmul(weights, value_fp32)
    attention_output = attention_output.to(query.dtype)

    attention_output = attention_output.transpose(1, 2).contiguous()
    return attention_output, None


def register_custom_attention():
    from transformers import AttentionInterface

    attention = CausalAttention()
    for version in CUSTOM_VERSIONS:
        AttentionInterface.register(f"custom_causal_{version}", make_custom_attention(attention, version))
    AttentionInterface.register(REFERENCE_IMPLEMENTATION, reference_fp32_attention)


def load_model(model_id, dtype, attention_implementation):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation=attention_implementation)
    return model.cuda().eval()


PERPLEXITY_TEXT = """\
The town of Harlow Bend grew up around a single wooden bridge that crossed the river at its narrowest point. For most of the nineteenth century the bridge was the only reliable way to move grain from the farms on the eastern bank to the mill on the western side, and so the mill owners, the farmers, and the families who ran the inns along the road all depended on it in one way or another. Each spring the river rose with snowmelt from the hills, and each spring the townspeople gathered on the bank to watch the water climb toward the underside of the planks. Most years it stopped a hand's width short. In the years when it did not, the bridge had to be rebuilt, and the work fell to whoever could be persuaded to stand in cold water for three weeks.

The engineer who finally replaced the wooden bridge with a stone one was a quiet woman named Margaret Ellison, who had learned surveying from her father and arithmetic from a borrowed textbook. She spent most of a winter measuring the river at different points, recording its depth, its speed, and the height of the old flood marks scratched into the trees. Her notebooks, which still survive in the county library, are filled with small tables of numbers and careful sketches of the riverbed. What she noticed, and what nobody before her had written down, was that the river did not rise evenly. It rose fastest just downstream of a bend, where the water piled up against the outer bank before spilling across the shallows. A bridge placed a few hundred yards upstream, she argued, would see floods that were lower and slower.

The town council did not believe her at first. Moving the bridge meant moving the road, and moving the road meant that two of the inns would lose their customers. There were long meetings in the back room of the general store, and at least one of them ended with a chair being thrown. Ellison did not argue in those meetings. Instead she built a model of the river in a long trough behind the schoolhouse, with sand for the riverbed and a barrel of water at one end, and she invited anyone who wanted to come and watch. Children came first, then their parents, and eventually the members of the council themselves. When they saw the water pile up at the bend in the model exactly as it did in the real river, the argument was effectively over.

Construction began the following summer. The stone was cut from a quarry two miles to the north and hauled to the site on sledges pulled by oxen. The foundations were the hardest part. The workers had to build a cofferdam, a temporary wall of timber and clay that kept the river out while they dug down to bedrock. Twice the cofferdam failed, and twice they rebuilt it, each time a little stronger and a little wider. Ellison kept her notebooks through all of it, recording the number of men on site each day, the weather, the cost of the timber, and the depth reached by evening. By autumn the piers were finished, and by the next spring the arches were closed.

That spring the river rose higher than anyone could remember. The old wooden bridge, which had been left standing for foot traffic, was torn from its supports in a single night and carried downstream in pieces. The new stone bridge stood. The water reached the springing line of the arches and then stopped, exactly where Ellison's tables had said it would. People came from neighboring towns to look at it. Some of them came back the following year to ask her to design bridges for their own rivers, and she spent the rest of her working life doing exactly that, traveling from valley to valley with her notebooks and her measuring chain.

Historians who study the period sometimes point to Harlow Bend as an example of how practical knowledge spread before there were formal schools of engineering. Ellison never published a paper or held a title. What she had was patience, a habit of writing things down, and a willingness to show people what she meant instead of only telling them. Her model in the trough behind the schoolhouse was simple, but it turned an abstract argument about water into something that a farmer or a shopkeeper could watch with their own eyes. In that sense the most important thing she built may not have been the bridge at all, but the afternoon when the whole town stood around a wooden box full of sand and saw the river for the first time as she saw it.

Today the stone bridge still carries traffic, although the road has been paved and widened twice. A small plaque on the eastern abutment gives her name and the year the arches were closed. Most people who drive across it never stop to read it. The river still rises every spring, and every spring it stops short of the arches, as if it had agreed long ago to the terms she set for it."""


def build_perplexity_input(tokenizer):
    repeated_text = PERPLEXITY_TEXT
    token_ids = tokenizer(repeated_text, return_tensors="pt").input_ids
    while token_ids.shape[1] < PERPLEXITY_TOKENS:
        repeated_text = repeated_text + "\n\n" + PERPLEXITY_TEXT
        token_ids = tokenizer(repeated_text, return_tensors="pt").input_ids
    return token_ids[:, :PERPLEXITY_TOKENS]


def run_and_capture(model, input_ids):
    layer_outputs = []
    hook_handles = []
    for layer in model.gpt_neox.layers:
        def capture(module, inputs, outputs):
            attention_output = outputs[0] if isinstance(outputs, tuple) else outputs
            layer_outputs.append(attention_output.detach().float())
        hook_handles.append(layer.attention.register_forward_hook(capture))
    with torch.no_grad():
        logits = model(input_ids, use_cache=False).logits.detach().float()
    for handle in hook_handles:
        handle.remove()
    return layer_outputs, logits


def perplexity_from_logits(logits, input_ids):
    shifted_logits = logits[0, :-1]
    shifted_labels = input_ids[0, 1:]
    loss = F.cross_entropy(shifted_logits, shifted_labels)
    return torch.exp(loss).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "pythia_accuracy.csv"))
    parser.add_argument("--models", default="pythia-70m,pythia-410m")
    parser.add_argument("--dtypes", default="fp32,fp16")
    arguments = parser.parse_args()

    from transformers import AutoTokenizer

    register_custom_attention()
    TIMING_STATE["mask_check"] = "all"
    os.makedirs(os.path.dirname(arguments.output), exist_ok=True)
    csv_rows = []

    for model_name in arguments.models.split(","):
        model_id = MODEL_IDS[model_name]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        input_ids = build_perplexity_input(tokenizer).cuda()

        for dtype_name in arguments.dtypes.split(","):
            dtype = DTYPE_BY_NAME[dtype_name]

            eager_model = load_model(model_id, dtype, "eager")
            _, eager_logits = run_and_capture(eager_model, input_ids)
            eager_perplexity = perplexity_from_logits(eager_logits, input_ids)
            del eager_model, eager_logits
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{model_name} {dtype_name}] transformers eager perplexity = {eager_perplexity:.4f}", flush=True)

            reference_model = load_model(model_id, dtype, REFERENCE_IMPLEMENTATION)
            reference_layers, reference_logits = run_and_capture(reference_model, input_ids)
            reference_perplexity = perplexity_from_logits(reference_logits, input_ids)
            del reference_model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{model_name} {dtype_name}] reference_fp32 perplexity = {reference_perplexity:.4f}", flush=True)

            all_finite = math.isfinite(reference_perplexity)
            for tensor in reference_layers + [reference_logits]:
                if not torch.isfinite(tensor).all():
                    all_finite = False
            if not all_finite:
                raise RuntimeError(f"[{model_name} {dtype_name}] reference_fp32 produced NaN/Inf; comparison would be invalid")

            for version in CUSTOM_VERSIONS:
                implementation = f"custom_causal_{version}"
                custom_model = load_model(model_id, dtype, implementation)
                custom_layers, custom_logits = run_and_capture(custom_model, input_ids)
                del custom_model
                gc.collect()
                torch.cuda.empty_cache()

                layer_errors = []
                for layer in range(len(custom_layers)):
                    error = (custom_layers[layer] - reference_layers[layer]).abs().max().item()
                    layer_errors.append(error)
                    csv_rows.append([model_name, dtype_name, implementation, "layer_max_abs_err", layer, f"{error:.6e}"])

                logits_error = (custom_logits - reference_logits).abs().max().item()
                top1_agreement = (custom_logits.argmax(dim=-1) == reference_logits.argmax(dim=-1)).float().mean().item()
                custom_perplexity = perplexity_from_logits(custom_logits, input_ids)
                relative_difference = abs(custom_perplexity - reference_perplexity) / reference_perplexity
                worst_layer_error = max(layer_errors)
                csv_rows.append([model_name, dtype_name, implementation, "logits_max_abs_err", "", f"{logits_error:.6e}"])
                csv_rows.append([model_name, dtype_name, implementation, "top1_agreement", "", f"{top1_agreement:.6f}"])
                csv_rows.append([model_name, dtype_name, implementation, "perplexity_eager_transformers", "", f"{eager_perplexity:.6f}"])
                csv_rows.append([model_name, dtype_name, implementation, "perplexity_reference", "", f"{reference_perplexity:.6f}"])
                csv_rows.append([model_name, dtype_name, implementation, "perplexity_custom", "", f"{custom_perplexity:.6f}"])
                csv_rows.append([model_name, dtype_name, implementation, "perplexity_rel_diff", "", f"{relative_difference:.6e}"])
                print(f"[{model_name} {dtype_name}] {implementation}: worst layer err {worst_layer_error:.3e}, "
                      f"logits err {logits_error:.3e}, top-1 agreement {top1_agreement * 100:.2f}%, "
                      f"ppl {custom_perplexity:.4f} (rel diff {relative_difference * 100:.4f}%)", flush=True)
                del custom_layers, custom_logits
                torch.cuda.empty_cache()

            del reference_layers, reference_logits
            torch.cuda.empty_cache()

    with open(arguments.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "dtype", "implementation", "metric", "layer", "value"])
        writer.writerows(csv_rows)
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
