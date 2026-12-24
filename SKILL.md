---
name: film-recap-autopilot
description: Ultra-lean, reusable V6 film & TV recap autopilot workflow. Use when the user asks to create original movie/TV commentary episodes, deep-dive film analysis collections, or fixed-length highlight clips from authorized local video sources with minimal LLM token consumption.
---

# Film Recap Autopilot (V6)

Use `scripts/v6_pipeline.py` to produce high-quality original movie/TV recap series or pure highlight clips with ~99% lower LLM token cost compared to manually writing per-episode storyboards.

## Core Rules (Strictly Follow)

1. **Zero wasteful reads**: Never read full `transcripts/*.json` or `shots/*_scenes.json` into context. Extract compact evenly spaced timeline anchors (~1–2K tokens per episode) and write **one single** compact `v6_scripts.json` per album.
2. **Originality & VO ratio**: For commentary/analysis albums, keep voiceover (VO) ratio at **70%+** and write from an independent analytical angle (avoid plot-summary wording that collides with pure highlight clips).
3. **Exact naming consistency**: Every episode title MUST contain the exact full `album` name verbatim (no typos, no half/full-width space mismatches, no Chinese/Arabic numeral drift). Never reuse the exact same `album` name across different accounts.
4. **No watermark on pure clips**: Highlight clip (`chaitiao`) albums should stay clean without custom watermarks (only crop source TV logos/edges if needed via `--crop-edge`).
5. **Secrets hygiene**: Never hardcode or commit API keys, personal account IDs, or local cookies. Load credentials from `.env` (`FISH_AUDIO_API_KEY`).

## Standard 5-Step Workflow

1. **Init**:
   `python scripts/v6_pipeline.py init <project_dir> --album "<album_name>" --title "<drama_title>" --lang <zh|en|ja|ko>`
2. **Prepare sources**:
   Place authorized videos at `<project_dir>/_tv_cache/tv01.mp4`, `tv02.mp4`, ... (or run `download` where supported).
3. **Index**:
   `python scripts/v6_pipeline.py index <project_dir> --cases 1 2 3`
   Extract compact anchors from `transcripts/tvNN.json` (10–12 evenly spaced snippets skipping OP/ED).
4. **Write & Compile**:
   Write `<project_dir>/v6_scripts.json` following `templates/v6_scripts.example.json` and `docs/WRITER_GUIDE.md`, then run:
   `python scripts/v6_pipeline.py compile <project_dir>`
5. **Render & QA**:
   `python scripts/v6_pipeline.py render-qa <project_dir>`
   Verify every episode passes `-16 LUFS`, `TP <= -1.0 dBTP`, `black=0`, `sil=0`. If any episode reports `hcuts>0`, run `scripts/v5_hidden_cut_repair.py`.

## References

- `docs/WORKFLOW_SOP.md` — full CLI flow & troubleshooting
- `docs/WRITER_GUIDE.md` — pacing, hook, and orig-clip guidelines
- `docs/AUDIO_AND_BGM_SPEC.md` — TTS, ducking, and subtitle specs
- `docs/NAMING_AND_COMPLIANCE.md` — naming & anti-duplication checklist
