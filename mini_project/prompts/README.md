# Prompts Directory

All prompts sent to the Groq API (`openai/gpt-oss-20b`) live in this folder.

## Files
- `transcript_analysis_v1.txt`: Initial baseline prompt requesting 3-bullet summary, 5-item checklist JSON with quotes, and one coaching tip.
- `transcript_analysis_v2.txt`: Active production prompt after **documented prompt improvements**:
  - Added explicit negative constraints for `greeting` (bare queue prompts without welcome/name/company score `"No"`) and `verification` (`"without opening private account verification/details"` or uncompleted audio-drop checks score `"No"`).
  - Added strict character-for-character single-line verbatim quote instructions (no paraphrasing, no `"..."` line-joining, preserve speaker labels and `[Crosstalk]` tags as written).
  - Added explicit handling instructions for edge cases (`[Crosstalk]` tags, missing speaker labels, and very short/disconnected calls).
