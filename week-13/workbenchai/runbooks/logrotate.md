# Recurring disk-full within 1h

- Inspect the logrotate config; a misconfigured rotation schedule can refill the disk right after it's cleared.
- Confirm the logrotate cron entry is actually running - a silently-failed cron job looks identical to a misconfig from the disk-usage graph alone.

When billing-api readiness checks keep failing once the logs are cleared, this recurring rotation bug is the usual cause.
