# Example templates (not experimental data)

Copy the examples into your ignored `evaluation_data/` directory. Replace
every fictional recording identifier, file path and annotation with your
actual anonymized data. Do not evaluate the example values as real results.
Use one answer per row, including both associated files in that row.
See the complete protocol in `docs/PAKISTANI_STUDENT_EVALUATION.md`.

## Paired Pakistani student protocol (20 participants, three raters)

`paired_protocol_manifest_20.csv` is an **unlabeled** 40-row template for
20 students with one baseline and one interview apiece. It contains intended
file names only, not real participant data. Copy into evaluation_data/ and fill
only the three rater columns on interview rows; leave baseline label fields blank.
Change paths to match actual recordings; blank audio_path if using embedded audio.
Set test only for genuinely untouched participants; mark exposed students development
or train. Leave sync_confirmed=no unless manually verified. Alternatively use
the generator with --protocol paired-interview. See docs/PAIRED_PAKISTANI_PROTOCOL.md.
