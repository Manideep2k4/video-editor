# LLM planner (free tiers only)

The planner turns "cut the dead air and make it a reel" into tool calls. Without configuration the editor uses a keyword planner, which is free and offline. With a provider set, an LLM plans and the keyword planner is the fallback, so a rate limit never breaks the editor.

The model only chooses from the registered tools and their parameters. Every reply is validated against the tool registry before anything runs, then the resulting patch goes through the EDL validator. The model never writes ffmpeg commands.

## Set up (about two minutes)

Pick one provider, create an API key on its site, and export the variables (see `.env.example`).

| Provider | Variables | Notes |
| --- | --- | --- |
| Google Gemini | `EDITOR_LLM_PROVIDER=gemini`, `GEMINI_API_KEY` | Key from Google AI Studio. Check its current free-tier terms. |
| Groq | `EDITOR_LLM_PROVIDER=groq`, `GROQ_API_KEY` | Free plan exists; limits change, check the console. |
| OpenRouter | `EDITOR_LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY` | Only models ending in `:free` are accepted. Free models are rate limited, and the daily ceiling depends on the account's purchase history. |
| Ollama (local) | `EDITOR_LLM_PROVIDER=ollama` | No key and no rate limit. Run `ollama pull qwen2.5:7b-instruct` first. Needs enough RAM for the model. |

Free-tier limits and model names change. Nothing in the code hardcodes a limit. If a provider answers "model not found", set `EDITOR_LLM_MODEL` to a model it currently offers.

**Cost guard.** OpenRouter paid models are refused in code. For Gemini and Groq, the key is only free while the account has no billing enabled, so do not enable it.

## Test it in one command

```bash
export EDITOR_LLM_PROVIDER=groq GROQ_API_KEY=...
python -m editor.agent "cut the dead air and make it a reel" --verbose
```

It prints which planner answered, each tool step, and the timeline before and after. `--verbose` also shows the model's raw reply. No video is needed.

The running API reports the active planner at `GET /health`, and every `POST /projects/{id}/chat` response has a `planner` field.

## What the `planner` field means

| Value | Meaning |
| --- | --- |
| `rules` | No provider configured; keyword planner. |
| `llm:<provider>/<model>` | The LLM produced the plan. |
| `rules (fallback: <reason>)` | The LLM failed and the keyword planner stepped in. The reason says why. |

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `fallback: ... rate limited` | Free-tier limit hit | Wait, switch provider, or use Ollama. Retries honor `Retry-After` up to 30 s. |
| `model or endpoint not found` | Model name retired or wrong | Set `EDITOR_LLM_MODEL`. |
| `authentication failed` | Bad or missing key | Check the key and that it belongs to the chosen provider. |
| `no valid plan after 2 attempts` | The model keeps returning bad JSON or unknown tools | Try a larger model. Run with `--verbose` to see the replies. |
| Always `rules` | `EDITOR_LLM_PROVIDER` not exported in the API's shell | Export it in the same shell that starts `uvicorn`. |
| `ConfigError` at startup | Missing key, unknown provider, or non-free OpenRouter model | The message says which. |

## Behavior and limits

- One model call per request, plus one retry only when the reply is invalid, with the error fed back.
- Temperature 0. The model sees a summary (durations, counts, whether a transcript exists), not the transcript itself.
- If no transcript exists, the model skips `add_captions` and `remove_fillers` but still calls every other tool the request needs. It may mention the missing input in `clarification`.
- A rejected patch or a preview finding is fed back for one repair attempt. Not built yet: VLM checking of preview frames, importance scoring over the transcript ("make it 30 seconds"), and multi-turn context.
- Live calls to Gemini, Groq and OpenRouter have not been run from the build environment, which has no access to them. The HTTP client is tested against a local server that mimics the API, and the planner is tested against fake model replies. Run the smoke test above once with your key to confirm your provider.

## Using a .env file

Copy `.env.example` to `.env` in the repo root (or the folder you run from), set `EDITOR_LLM_PROVIDER` and the matching key. It is loaded automatically and wins over stale shell variables. `.env` is git-ignored; never put real keys in `.env.example`.
