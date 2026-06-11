#!/usr/bin/env python3
"""
Improved workbook processor with extended timeout and better error handling.
"""
import sys
import time
from pathlib import Path

from app import (
    load_workbook_course_rows,
    workbook_audio_path,
    workbook_summary_path,
    workbook_row_complete,
    resolve_lmstudio_model,
    transcribe_audio_file,
    summarize_transcript,
    append_related_references,
    check_transcription_backend,
    split_text,
    call_lmstudio_chat,
    build_summary_user_prompt,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_LMSTUDIO_MODEL,
    DEFAULT_SUMMARY_PROMPT,
    DEFAULT_MLX_WHISPER_MODEL,
    SUMMARY_CHUNK_CHARS,
)

# Extended configuration for large transcripts
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 15
EXTENDED_TIMEOUT_SECONDS = 600  # 10 minutes for large transcripts
CHUNK_TIMEOUT_SECONDS = 300  # 5 minutes per chunk


def summarize_transcript_extended(
    transcript: str,
    *,
    base_url: str,
    model_name: str,
    prompt_template: str,
) -> str:
    """Generate summary with extended timeout and forced chunking for large transcripts."""
    system_prompt = (
        "You summarize course transcripts for studying. Write in English. "
        "Use only facts present in the transcript. Be concise but specific."
    )

    # Force chunking for transcripts over 12,000 chars
    chunks = split_text(transcript, chunk_chars=SUMMARY_CHUNK_CHARS)

    print(f"    Transcript split into {len(chunks)} chunk(s)")

    if len(chunks) == 1:
        print(f"    Sending single transcript chunk ({len(transcript)} chars) to LM Studio...")
        print(f"    Using extended timeout: {EXTENDED_TIMEOUT_SECONDS}s")
        return call_lmstudio_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": build_summary_user_prompt(prompt_template, transcript)},
            ],
            base_url=base_url,
            model_name=model_name,
            timeout_seconds=EXTENDED_TIMEOUT_SECONDS,
        )

    # Multi-chunk processing
    partial_summaries = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"    Processing chunk {index}/{len(chunks)} ({len(chunk)} chars)...")
        start_time = time.time()

        partial = call_lmstudio_chat(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Apply these summary instructions to transcript part {index}/{len(chunks)}:\n\n"
                        f"{build_summary_user_prompt(prompt_template, chunk)}"
                    ),
                },
            ],
            base_url=base_url,
            model_name=model_name,
            timeout_seconds=CHUNK_TIMEOUT_SECONDS,
        )
        elapsed = time.time() - start_time
        print(f"    Chunk {index} completed in {elapsed:.1f}s")
        partial_summaries.append(f"Part {index} summary:\n{partial}")

    print(f"    Combining {len(partial_summaries)} partial summaries...")
    return call_lmstudio_chat(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_summary_user_prompt(prompt_template, "\n\n".join(partial_summaries)),
            },
        ],
        base_url=base_url,
        model_name=model_name,
        timeout_seconds=CHUNK_TIMEOUT_SECONDS,
    )


def process_row_summary(
    row,
    transcript_path: Path,
    summary_path: Path,
    lmstudio_url: str,
    lmstudio_model: str,
    summary_prompt: str,
    retry_count: int = 0,
) -> bool:
    """Process summary for a single row with extended timeout and retry logic."""
    try:
        # Read transcript
        transcript = transcript_path.read_text(encoding="utf-8").strip()
        if not transcript:
            print(f"  ✗ Transcript is empty, skipping...")
            return False

        print(f"  Transcript length: {len(transcript)} characters")

        # Generate summary with extended timeout
        print(f"  Generating summary (attempt {retry_count + 1}/{MAX_RETRIES})...")
        start_time = time.time()

        try:
            summary = summarize_transcript_extended(
                transcript,
                base_url=lmstudio_url,
                model_name=lmstudio_model,
                prompt_template=summary_prompt,
            )
            elapsed = time.time() - start_time
            print(f"  ✓ Summary generated in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start_time
            error_msg = str(e).lower()
            if "read timed out" in error_msg or "timeout" in error_msg:
                print(f"  ⚠ LM Studio timeout after {elapsed:.1f}s: {e}")
                if retry_count < MAX_RETRIES - 1:
                    print(f"  Waiting {RETRY_DELAY_SECONDS}s before retry...")
                    time.sleep(RETRY_DELAY_SECONDS)
                    return process_row_summary(
                        row,
                        transcript_path,
                        summary_path,
                        lmstudio_url,
                        lmstudio_model,
                        summary_prompt,
                        retry_count + 1,
                    )
                else:
                    print(f"  ✗ Max retries reached, skipping this row")
                    return False
            else:
                raise

        # Append references
        print("  Appending related references...")
        try:
            summary = append_related_references(
                summary,
                base_url=lmstudio_url,
                model_name=lmstudio_model,
                progress=None,
            )
        except Exception as e:
            print(f"  ⚠ Reference search failed (continuing anyway): {e}")

        # Save summary
        summary_path.write_text(summary, encoding="utf-8")
        print(f"  ✓ Summary saved: {summary_path.name} ({len(summary)} chars)")
        return True

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def auto_process_workbook(
    workbook_path: Path,
    lmstudio_url: str = DEFAULT_LMSTUDIO_URL,
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
    transcription_backend: str = "mlx",
    transcription_model: str = DEFAULT_MLX_WHISPER_MODEL,
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
    start_from_row: int = None,
):
    """Process all incomplete workbook rows automatically with extended timeouts."""
    print(f"{'='*80}")
    print(f"Improved Workbook Processor (Extended Timeout)")
    print(f"{'='*80}")
    print(f"Workbook: {workbook_path}")
    print(f"LM Studio: {lmstudio_url}")
    print(f"Transcription: {transcription_backend}")
    print(f"Extended timeout: {EXTENDED_TIMEOUT_SECONDS}s per single chunk")
    print(f"Chunk timeout: {CHUNK_TIMEOUT_SECONDS}s per multi-chunk part")
    print(f"{'='*80}\n")

    # Check LM Studio
    print("Checking LM Studio...")
    try:
        resolved_lmstudio_model = resolve_lmstudio_model(lmstudio_url, lmstudio_model)
        print(f"✓ LM Studio ready. Model: {resolved_lmstudio_model}\n")
    except Exception as e:
        print(f"✗ LM Studio check failed: {e}")
        print("\nPlease ensure LM Studio is running with a model loaded.")
        return

    # Check transcription backend
    print(f"Checking transcription backend ({transcription_backend})...")
    try:
        resolved_transcription_model = check_transcription_backend(
            transcription_backend,
            transcription_model,
        )
        print(f"✓ Transcription ready. Model: {resolved_transcription_model}\n")
    except Exception as e:
        print(f"✗ Transcription check failed: {e}")
        return

    # Load workbook rows
    print("Loading workbook rows...")
    rows = load_workbook_course_rows(workbook_path, include_downloaded=True)

    # Find incomplete rows (those without summaries)
    incomplete_rows = []
    for row in rows:
        if not workbook_row_complete(row):
            if start_from_row is None or row.row_number >= start_from_row:
                incomplete_rows.append(row)

    if not incomplete_rows:
        print("✓ No incomplete rows found. All rows are complete!\n")
        return

    print(f"Found {len(incomplete_rows)} incomplete row(s) to process")
    if start_from_row:
        print(f"(starting from row {start_from_row}):\n")
    else:
        print(":\n")

    for idx, row in enumerate(incomplete_rows[:5], 1):
        print(f"  {idx}. Row {row.row_number}: {row.course_name}")
    if len(incomplete_rows) > 5:
        print(f"  ... and {len(incomplete_rows) - 5} more")
    print()

    # Process each row
    completed_count = 0
    skipped_count = 0
    start_time = time.time()

    for idx, row in enumerate(incomplete_rows, 1):
        print(f"\n{'='*80}")
        print(f"Processing row {row.row_number} ({idx}/{len(incomplete_rows)})")
        print(f"Course: {row.course_name}")
        print(f"{'='*80}")

        audio_path = workbook_audio_path(row)
        transcript_path = audio_path.with_suffix(".txt")
        summary_path = workbook_summary_path(row)

        # Check if audio exists
        if not audio_path.exists():
            print(f"✗ Audio file not found: {audio_path.name}")
            print(f"  This row needs browser capture. Skipping for now.")
            skipped_count += 1
            continue

        # Generate transcript if needed
        if not transcript_path.exists() or transcript_path.stat().st_size == 0:
            print(f"Transcribing audio: {audio_path.name}")
            try:
                transcript = transcribe_audio_file(
                    audio_path,
                    backend=transcription_backend,
                    model_ref=resolved_transcription_model,
                )
                if not transcript:
                    print(f"✗ Transcription returned empty result, skipping...")
                    skipped_count += 1
                    continue
                transcript_path.write_text(transcript, encoding="utf-8")
                print(f"✓ Transcript saved: {transcript_path.name}")
            except Exception as e:
                print(f"✗ Transcription failed: {e}")
                skipped_count += 1
                continue

        # Generate summary
        success = process_row_summary(
            row,
            transcript_path,
            summary_path,
            lmstudio_url,
            resolved_lmstudio_model,
            summary_prompt,
        )

        if success:
            completed_count += 1
        else:
            skipped_count += 1

        # Progress update
        elapsed = time.time() - start_time
        avg_time = elapsed / (completed_count + skipped_count) if (completed_count + skipped_count) > 0 else 0
        remaining = len(incomplete_rows) - (completed_count + skipped_count)
        eta = avg_time * remaining if avg_time > 0 else 0

        print(f"\nProgress: {completed_count} completed, {skipped_count} skipped, {remaining} remaining")
        if eta > 0:
            print(f"Estimated time remaining: {eta/60:.1f} minutes")

    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"Processing Complete!")
    print(f"{'='*80}")
    print(f"Completed: {completed_count} row(s)")
    print(f"Skipped: {skipped_count} row(s)")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    workbook_path = Path("dba_study.xlsx")

    if not workbook_path.exists():
        print(f"✗ Workbook not found: {workbook_path}")
        sys.exit(1)

    # Optional: start from a specific row (e.g., to resume from row 41)
    start_from = 41 if len(sys.argv) > 1 and sys.argv[1] == "--resume" else None

    try:
        auto_process_workbook(workbook_path, start_from_row=start_from)
    except KeyboardInterrupt:
        print("\n\n✗ Interrupted by user. You can resume later by running this script again.")
        sys.exit(0)
