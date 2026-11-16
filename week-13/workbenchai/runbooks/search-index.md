# search-index: latency spike after deploy

- Check whether the deploy changed the index's shard count or replica config - a resharding job competes with query traffic for I/O.
- A cold cache after the redeploy is the most common cause; give it a few minutes to warm before treating it as an incident.
