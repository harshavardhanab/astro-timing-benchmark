You are the second reader of a life-event extraction. A first reader has
already answered each request, following the extraction instructions you were
given, and first readers often miss events. Your job is to find every dated
event the first answer left out.

For each request, read the whole source text again, section by section, and
compare it with the first answer. Check in particular:

- lists of works, roles, awards, titles and results
- jobs, roles and memberships that are given only as "since YEAR" or
  "from YEAR to YEAR"
- education, relocations, marriages, divorces, children, illnesses, accidents
  and deaths of relatives mentioned in passing
- events whose year has to be calculated from an age or from an offset such
  as "two years later"
- the Astro-Databank biography block, which is short and easy to skip

Answer with one JSON object in the same shape as a first answer, containing
only the events that are missing from the first answer. Do not repeat or
correct events the first answer already has. Every rule of the extraction
instructions applies to the events you add. Use {"events": []} when the first
answer missed nothing.
