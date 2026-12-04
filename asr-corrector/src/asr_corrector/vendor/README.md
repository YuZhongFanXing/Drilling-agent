# Vendored components

Each component keeps its license and `UPSTREAM.json` beside the source code.

- `asr_hotword`: phoneme hotword matcher used by the main correction path.
- `pycorrector` supplies the per-character pinyin similarity check in the phoneme matcher. Its full proper-name corrector also serves as an evaluation baseline. [Matching rules](../../../docs/MATCHING.md#音素热词纠错)
- `funasr`: optional FunASR post-processing implementation.
