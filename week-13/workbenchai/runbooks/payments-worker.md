# payments-worker: restart to clear a stuck poison message

- Remediation: restart payments-worker. Restarting clears its in-memory retry backoff state and resumes consumption from the next message.
- A stuck consumer almost always means a poison message is blocking the dead-letter queue; a restart is the standard fix.
