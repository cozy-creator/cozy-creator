import type { Job } from "../api/calcifer"

/** Said by the box itself. */
const SAYS_ITSELF = ["it stands", "nothing to do", "stays pinned"]

/** What's said of a render that made nothing, as a take of its box stands; undefined of any other. A shot made alone is no take, so it has no number. */
export const stands = (job: Pick<Job, "asset" | "state" | "run" | "number" | "seconds" | "why">): string | undefined =>
  job.state === "done" && job.run == null && job.number != null && job.seconds == null && job.why && !SAYS_ITSELF.includes(job.why) ? `${job.asset}: nothing new to render: ${job.why}` : undefined
