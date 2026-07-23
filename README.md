# token-log-probabilities
LLMs assign probabilities to generated tokens.

This is Assignment 3 for my Prompt Engineering coursework. The goal was to 
understand how LLMs decide which word to generate next, and how confident 
they actually are about each choice.
## What the program does
You give it a prompt, and it uses GPT-2 to generate a response. But instead 
of just printing the response, it also shows how sure the model was about 
every single word it picked.
For each generated word it shows:
- the word itself
- its log probability (raw confidence score)
- the probability (0 to 1, easier to read)
- the cumulative probability (how likely the whole sentence is so far)
- a color - green if the model was confident, yellow if so-so, red if it 
  was basically guessing
## Running it
It'll ask you for a prompt, then print the table.
## What I noticed
Words that were obvious next choices (like completing "20" with "th" to 
make "20th") got green with near 100% confidence. Random or unexpected 
words got red. The cumulative probability drops really fast because it's 
multiplying a bunch of numbers less than 1 together - so even a normal 
sounding sentence turns out to be very "unlikely" overall if you look at 
the exact combination of words.

## Files
- `token_logprobs.py` - the code
- `Assignment3_TokenLogProbabilities.docx` - write-up with output and explanation

