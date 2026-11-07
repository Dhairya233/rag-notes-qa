# Security policy

## Reporting a problem

If you find a security problem in this project, please open an issue on this repository and describe it
without posting working exploit details or any secrets. I will read it and reply when I can. This is a
personal project, so there is no guaranteed response time.

## Scope

I only support the latest commit on `main`. The protections I implemented, and the tests that check them,
are listed in the README under **Security and privacy**.

## Known limitations

- **Prompt injection cannot be fully prevented.** I treat notes as untrusted data (escaped, wrapped in
  tags and declared non-instructions), but a language model makes the final decision. Do not let a RAG system
  that reads untrusted notes take actions.
- With `--llm`, the question and the retrieved passages are sent to the LLM provider.
- The API key is read from the `ANTHROPIC_API_KEY` environment variable only. Never commit it.
