#!/usr/bin/env python3
"""
Resume workbook processing from where it failed.
This script picks up incomplete rows and generates summaries for existing transcripts.
"""
import sys
from pathlib import Path

# Import the necessary functions from app.py
from app import (
    load_workbook_course_rows,
    workbook_summary_path,
    workbook_row_complete,
    resolve_lmstudio_model,
    summarize_transcript,
    append_related_references,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_LMSTUDIO_MODEL,
    DEFAULT_SUMMARY_PROMPT,
)

def resume_workbook_summaries(
    workbook_path: Path,
    lmstudio_url: str = DEFAULT_LMSTUDIO_URL,
    lmstudio_model: str = DEFAULT_LMSTUDIO_MODEL,
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
):
    """Process rows that have transcripts but no summaries."""
    print(f"Loading workbook: {workbook_path}")

    # Load all rows that need processing (include downloaded ones)
    rows = load_workbook_course_rows(workbook_path, include_downloaded=True)

    # Filter to rows that have transcripts but no summaries
    incomplete_rows = []
    for row in rows:
        transcript_path = Path(f"outputs/{row.output_stem}.txt")
        summary_path = workbook_summary_path(row)

        if transcript_path.exists() and not (summary_path.exists() and summary_path.stat().st_size > 0):
            incomplete_rows.append((row, transcript_path, summary_path))

    if not incomplete_rows:
        print("✓ No incomplete rows found. All transcripts have summaries.")
        return

    print(f"\nFound {len(incomplete_rows)} row(s) with transcripts but no summaries:")
    for row, transcript_path, summary_path in incomplete_rows:
        print(f"  - Row {row.row_number}: {row.course_name}")

    # Check LM Studio
    print(f"\nChecking LM Studio at {lmstudio_url}...")
    try:
        resolved_model = resolve_lmstudio_model(lmstudio_url, lmstudio_model)
        print(f"✓ LM Studio is ready. Using model: {resolved_model}")
    except Exception as e:
        print(f"✗ LM Studio check failed: {e}")
        print("\nPlease ensure LM Studio is running with a model loaded.")
        return

    # Process each incomplete row
    for idx, (row, transcript_path, summary_path) in enumerate(incomplete_rows, 1):
        print(f"\n{'='*80}")
        print(f"Processing row {row.row_number} ({idx}/{len(incomplete_rows)}): {row.course_name}")
        print(f"{'='*80}")

        try:
            # Read transcript
            print(f"Reading transcript: {transcript_path}")
            transcript = transcript_path.read_text(encoding="utf-8").strip()

            if not transcript:
                print(f"✗ Transcript is empty, skipping...")
                continue

            print(f"Transcript length: {len(transcript)} characters")

            # Generate summary
            print("Generating summary with LM Studio...")
            summary = summarize_transcript(
                transcript,
                base_url=lmstudio_url,
                model_name=resolved_model,
                prompt_template=summary_prompt,
                progress=None,
            )

            print("Appending related references...")
            summary = append_related_references(
                summary,
                base_url=lmstudio_url,
                model_name=resolved_model,
                progress=None,
            )

            # Save summary
            summary_path.write_text(summary, encoding="utf-8")
            print(f"✓ Summary saved to: {summary_path}")
            print(f"  Summary length: {len(summary)} characters")

        except KeyboardInterrupt:
            print("\n\n✗ Interrupted by user. You can resume later.")
            sys.exit(0)
        except Exception as e:
            print(f"✗ Failed to process row {row.row_number}: {e}")
            print("\nStopping at first failure. Fix the issue and run again to resume.")
            sys.exit(1)

    print(f"\n{'='*80}")
    print(f"✓ Successfully processed {len(incomplete_rows)} row(s)!")
    print(f"{'='*80}")


if __name__ == "__main__":
    workbook_path = Path("dba_study.xlsx")

    if not workbook_path.exists():
        print(f"✗ Workbook not found: {workbook_path}")
        sys.exit(1)

    resume_workbook_summaries(workbook_path)
