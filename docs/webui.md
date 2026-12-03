# Model inspection WebUI

[English](webui.md) | [中文](webui_ZH.md)

Inspect a base model using a completed experiment's manifest. The English interface recollects states for one original sample; it does not replay saved tensors or execute the experiment steps.

## Install and start

Run from the repository root in your MIWeave environment:

```bash
python -m pip install -e ".[webui]"
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
mi webui --manifest /absolute/path/to/manifest.json
```

Use the manifest path printed by the run command. Without `--manifest`, enter the path in the page. Paths refer to the server machine. The quickstart uses the built-in toy model; it needs no downloads or GPU and its attention values are synthetic. For model inspection, use the manifest from an experiment with a supported model.

The default address is `http://127.0.0.1:7860`. Options include `--host`, `--port`, and `--device`. For a remote server, forward its local port:

```bash
ssh -N -L 7860:127.0.0.1:7860 user@server
```

This service shares one user's model and selection state. Keep it local or use SSH forwarding; it provides no authentication or session isolation.

## Explore outputs

Use **Open experiment** in the header to enter a manifest path. Select a dataset, sample, and paired member in the sidebar, then click **Collect**. Switch output tabs and use the layer/head grids; indices start at zero. Expand **Values** to see the complete vector values.

Hover over a token to inspect its complete signed output vector. Click to pin; click again or press Esc to release. Tab and Enter/Space also work. Color represents overall magnitude RMS, not importance or internal MLP neuron scores. In attention view, hover selects a query; after pinning, hover over keys to inspect weights. Masked positions are excluded; valid zero weights remain visible.

**Attention weights** also displays the complete heatmap for the selected layer and head, with query positions on rows and key positions on columns. Hover a cell for token text and weight; click to pin its query in the inspector. Press Esc to release. The color scale is fixed at 0–1; masked cells are blank and valid zero weights are white.

View changes reuse tensors in memory. **Change input** preserves the current result; **Resume inspection** returns to it. Selecting another input or **Reset** releases the result. Switching experiments releases the loaded model. No observation tensors are saved to the experiment directory.

Text alignment uses verified tokenizer offsets or falls back to native token pieces. Chinese, special tokens, padding and truncation retain the actual capture layout. Pretokenized paired members keep their own IDs, masks and spans; no text is reconstructed or re-encoded.

## Resources and limits

The original YAML can be absent, but the manifest's resolved model and data paths must remain accessible. Model and tokenizer identities are checked. Declared dataset checksums are verified; without a recorded checksum, the page reports that consistency with the original experiment cannot be verified. Changes after selection require reopening the dataset.

The original network and remote-code policies apply. Device defaults to the recorded device; a multi-device run uses its first device, or an explicit `--device` override. Precision and resource identities must still match. Cross-machine resource path mapping is not provided.

Attention capture is available for supported Llama, Mistral and Phi Transformers adapters. TransformerLens offers activation views; toy attention is synthetic. Attention uses a separate temporary eager forward, and settings are restored afterward. It may differ numerically from activation collection.

Only the base model and original inputs are inspected. Edited/trained models, interventions, generation states, A/B comparison and multi-chunk inputs are outside this version. All layers and supported attention heads are collected in memory; attention storage grows quadratically with sequence length. Use short samples for large models.
