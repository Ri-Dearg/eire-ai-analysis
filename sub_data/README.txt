SUBMITTED DATASETS
Measuring AI-Generated Content in Irish News — Rory Sheridan, 20074605

WHAT IS NOT HERE. The 44,864 scraped article bodies are held under the s.53A
research exception, which permits retention for research and forbids onward
transfer. Metadata, scores and derived results are included; article text is
not.

BYLINES. No author names are included. The corpus file carries `author_id` in
place of the byline: a random label (writer_0001 to writer_2276) that is not
derived from the name. One label is one byline throughout, so byline counts and
shares can still be checked.
Spellings of one name that differ only in case share a label, so 2,299 raw byline
strings resolve to 2,276 labels.

Two further places showed author names and have been redacted:
  - `url_canonical` is blank for the 114 articles whose web address contains the
    author's name. `article_id` still identifies them.
  - In `generation_ladder/`, 19 prompt headlines named their columnist. The name
    is replaced by [columnist] in those headlines and in the text generated from
    them. The models saw the original headlines, and `word_count` was measured
    before the change.

People who are the subject of a story are still named in URLs, headlines and
generated text. The remaining URLs lead to the published pages, which print the
byline. The unit of analysis is the outlet, and no per-person claim is made or
supportable from these files.
