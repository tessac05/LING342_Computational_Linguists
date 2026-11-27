# Error analysis: BERT (context + response) + logistic regression, perceived labels, test set

## Confusion matrix

| outcome   |   count |
|:----------|--------:|
| TP        |     133 |
| FP        |     116 |
| FN        |      55 |
| TN        |     368 |


## Examples

### Correct: confidently sarcastic (true positives)
- **"Well, that's two types done. How many more types left to compare ?"**  
  Context (non_neutral, best_friend): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.99 | evaluator scores: 5 4 4 6 (mean 4.75) | speaker's own score: 5
- **"Ah - it was laundry day today?"**  
  Context (non_neutral, best_friend): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  P(sarcastic)=0.99 | evaluator scores: 6 4 4 5 (mean 4.75) | speaker's own score: 4
- **"Yeah, I can imagine."**  
  Context (non_neutral, colleague): Steve has a friend Bill. Bill often feels annoyed by his colleague. The reasons that Bill finds his colleague annoying are the same as the …  
  P(sarcastic)=0.98 | evaluator scores: 4 6 6 5 (mean 5.25) | speaker's own score: 6
- **"You look like a traffic light"**  
  Context (non_neutral, best_friend): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  P(sarcastic)=0.98 | evaluator scores: 3 2 3 6 6 1 (mean 3.50) | speaker's own score: 5
- **"Almost as shiny as the first time!"**  
  Context (non_neutral, colleague): Steve recently inherited a fancy watch from his dead grandfather. And he keeps showing it to you and talking about it. For the fifth time, …  
  P(sarcastic)=0.97 | evaluator scores: 6 6 6 6 (mean 6.00) | speaker's own score: 6
- **"How many tries of tasting that will it take for you to invent a name for it."**  
  Context (non_neutral, colleague): You are having a small party at your house. Steve, a little tipsy, starts mixing ketchup, mustard, potato chips, and orange juice and says …  
  P(sarcastic)=0.97 | evaluator scores: 5 4 2 6 (mean 4.25) | speaker's own score: 4


### Correct: confidently literal (true negatives) in sarcasm-prompting contexts
- **"Sorry Steve, this is a bit out of the question as I have other plans."**  
  Context (non_neutral, best_friend): Steve shows up at your door with his dog and says, "I have to go out of town for 3 days. Can you please watch my dog?" You are not particul…  
  P(sarcastic)=0.00 | evaluator scores: 1 4 1 1 (mean 1.75) | speaker's own score: 2
- **"let's talk about something else, dinosaurs is a topic that doesn't matter much to me"**  
  Context (non_neutral, best_friend): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.00 | evaluator scores: 1 1 3 1 3 1 (mean 1.67) | speaker's own score: 1
- **"I told you man I don't care about this. You're now just disrespecting my time."**  
  Context (non_neutral, colleague): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.00 | evaluator scores: 1 1 3 1 (mean 1.50) | speaker's own score: 1
- **"I would have appreciated a warning ste, but of course I will look after your dog we are long time friends after all."**  
  Context (non_neutral, best_friend): Steve shows up at your door with his dog and says, "I have to go out of town for 3 days. Can you please watch my dog?" You are not particul…  
  P(sarcastic)=0.01 | evaluator scores: 2 1 1 3 (mean 1.75) | speaker's own score: 3
- **"There's no difference in cost and these cabs are right here, so let's just take one."**  
  Context (non_neutral, best_friend): Steve wants to take a cab to go home. He asks you to call a taxi for him. When you say "There are several cabs right there. Why not just ge…  
  P(sarcastic)=0.01 | evaluator scores: 1 2 5 4 (mean 3.00) | speaker's own score: 1
- **"Nothing at all. It has no impact on me."**  
  Context (non_neutral, colleague): You are watching TV with Steve. Whenever you set the volume to an odd number, Steve takes the remote control away from you and sets the vol…  
  P(sarcastic)=0.01 | evaluator scores: 6 4 1 1 (mean 3.00) | speaker's own score: 1


### Wrong: false positives (model says sarcastic, evaluators did not)
- **"They are probably getting the same amount of caffeine as you do from your coffee - neither can be good for you!"**  
  Context (non_neutral, colleague): Steve says to you, "have you noticed that kids these days drink energy drinks all the time? That can't be healthy." At the same time, you n…  
  P(sarcastic)=0.99 | evaluator scores: 2 4 4 2 (mean 3.00) | speaker's own score: 4
- **"Were you just at a pride event? You almost got all the colors of the rainbow on man!"**  
  Context (non_neutral, best_friend): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  P(sarcastic)=0.98 | evaluator scores: 1 6 4 1 5 2 (mean 3.17) | speaker's own score: 6
- **"Yeah you guys are pretty similiar"**  
  Context (non_neutral, colleague): Steve has a friend Bill. Bill often feels annoyed by his colleague. The reasons that Bill finds his colleague annoying are the same as the …  
  P(sarcastic)=0.95 | evaluator scores: 4 2 1 6 (mean 3.25) | speaker's own score: 5
- **"Damn man, can we talk about something else other than fricking dinosaurs?"**  
  Context (non_neutral, best_friend): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.95 | evaluator scores: 2 6 4 1 4 2 (mean 3.17) | speaker's own score: 2
- **"Time to take up gardening!"**  
  Context (non_neutral, best_friend): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single plant.  
  P(sarcastic)=0.94 | evaluator scores: 5 4 1 5 1 4 (mean 3.33) | speaker's own score: 2
- **"Like me"**  
  Context (non_neutral, colleague): Steve has a friend Bill. Bill often feels annoyed by his colleague. The reasons that Bill finds his colleague annoying are the same as the …  
  P(sarcastic)=0.94 | evaluator scores: 1 4 5 3 (mean 3.25) | speaker's own score: 5


### Wrong: false negatives (evaluators said sarcastic, model did not)
- **"Hello sir"**  
  Context (neutral, colleague): You walk into the room and Steve is there and Steve says "hi!"  
  P(sarcastic)=0.04 | evaluator scores: 5 5 3 1 (mean 3.50) | speaker's own score: 1
- **"Sure, but how many have you got ?"**  
  Context (neutral, best_friend): Steve and you are hanging out, and he wants to invite his other friends. Steve says, "Mind if some of my friends join?"  
  P(sarcastic)=0.04 | evaluator scores: 4 5 2 3 (mean 3.50) | speaker's own score: 4
- **"Sure Steve sorry, I think maybe you should take the heavier ones"**  
  Context (non_neutral, colleague): You are helping Steve move into a new apartment. While carrying a heavy box, you accidentally broke some of Steve's glasses. Steve sighs an…  
  P(sarcastic)=0.05 | evaluator scores: 1 3 5 5 (mean 3.50) | speaker's own score: 1
- **"Don't worry about it, but you can give me some money if you like."**  
  Context (neutral, best_friend): You and Steve applied for the same part-time job and only he got it. You didn't care about getting the job too much, but then you see that …  
  P(sarcastic)=0.06 | evaluator scores: 6 4 4 6 6 1 (mean 4.50) | speaker's own score: 5
- **"Ha ha no, more than one time, but, fine."**  
  Context (non_neutral, best_friend): You and Steve are having some beers at a pub. Steve says that he left his wallet at his place and asks you to pay for him. When you say "th…  
  P(sarcastic)=0.12 | evaluator scores: 2 4 5 4 (mean 3.75) | speaker's own score: 2
- **"nothing i'd probably pay"**  
  Context (non_neutral, best_friend): You and Steve are having some beers at a pub. Steve says that he left his wallet at his place and asks you to pay for him. When you say "th…  
  P(sarcastic)=0.12 | evaluator scores: 3 6 5 4 (mean 4.50) | speaker's own score: 1


## Trends

### By evaluator disagreement (sd of the 4-6 evaluator scores)

| evaluator disagreement   |   n |   % truly sarcastic |   % predicted sarcastic |   accuracy % |   false-pos rate % |   false-neg rate % |
|:-------------------------|----:|--------------------:|------------------------:|-------------:|-------------------:|-------------------:|
| low (sd<=0.75)           | 146 |                23.3 |                    26.7 |         88.4 |                9.8 |               17.6 |
| medium (0.75-1.25)       | 146 |                28.1 |                    33.6 |         78.1 |               19   |               29.3 |
| high (1.25-1.75)         | 208 |                25.5 |                    38   |         69.2 |               29   |               35.8 |
| very high (>1.75)        | 172 |                34.9 |                    47.7 |         66.3 |               35.7 |               30   |


### By how far the mean evaluator score is from the 3.5 cut-off

| distance from cut-off   |   n |   % truly sarcastic |   % predicted sarcastic |   accuracy % |   false-pos rate % |   false-neg rate % |
|:------------------------|----:|--------------------:|------------------------:|-------------:|-------------------:|-------------------:|
| <=0.5 from cut-off      | 188 |                47.9 |                    55.9 |         54.8 |               51   |               38.9 |
| 0.5-1.0                 | 137 |                27   |                    43.1 |         69.3 |               32   |               27   |
| 1.0-1.5                 | 137 |                30.7 |                    38.7 |         80.3 |               20   |               19   |
| >1.5                    | 210 |                 9   |                    15.2 |         91.9 |                7.9 |               10.5 |


### By response length

| length    |   n |   % truly sarcastic |   % predicted sarcastic |   accuracy % |   false-pos rate % |   false-neg rate % |
|:----------|----:|--------------------:|------------------------:|-------------:|-------------------:|-------------------:|
| 1-4 words | 183 |                26.8 |                    38.3 |         75.4 |               24.6 |               24.5 |
| 5-9       | 193 |                31.6 |                    42.5 |         75.6 |               25.8 |               21.3 |
| 10-15     | 145 |                31.7 |                    39.3 |         71.7 |               26.3 |               32.6 |
| 16+       | 151 |                21.2 |                    26.5 |         74.8 |               19.3 |               46.9 |


### By context type and relationship

| context type   |   n |   % truly sarcastic |   % predicted sarcastic |   accuracy % |   false-pos rate % |   false-neg rate % |
|:---------------|----:|--------------------:|------------------------:|-------------:|-------------------:|-------------------:|
| neutral        | 192 |                 9.4 |                     7.3 |         87.5 |                5.7 |               77.8 |
| non_neutral    | 480 |                35.4 |                    49   |         69.4 |               34.2 |               24.1 |


| relationship   |   n |   % truly sarcastic |   % predicted sarcastic |   accuracy % |   false-pos rate % |   false-neg rate % |
|:---------------|----:|--------------------:|------------------------:|-------------:|-------------------:|-------------------:|
| best_friend    | 432 |                26.9 |                    35.4 |         73.4 |               24.1 |               33.6 |
| colleague      | 240 |                30   |                    40   |         76.7 |               23.8 |               22.2 |


### Surface cues: how often the model says 'sarcastic' when a cue is present

| cue                                  | cue present?   |   n |   % truly sarcastic |   % predicted sarcastic |   false-pos rate % |   false-neg rate % |
|:-------------------------------------|:---------------|----:|--------------------:|------------------------:|-------------------:|-------------------:|
| exclamation mark                     | present        |  87 |                28.7 |                    48.3 |               38.7 |               28   |
| exclamation mark                     | absent         | 585 |                27.9 |                    35.4 |               21.8 |               29.4 |
| question mark                        | present        | 129 |                34.9 |                    45.7 |               29.8 |               24.4 |
| question mark                        | absent         | 543 |                26.3 |                    35   |               22.8 |               30.8 |
| ellipsis                             | present        |  23 |                34.8 |                    56.5 |               53.3 |               37.5 |
| ellipsis                             | absent         | 649 |                27.7 |                    36.4 |               23   |               28.9 |
| interjection (oh/wow/ah/well)        | present        |  43 |                32.6 |                    39.5 |               17.2 |               14.3 |
| interjection (oh/wow/ah/well)        | absent         | 629 |                27.7 |                    36.9 |               24.4 |               30.5 |
| positive evaluative word             | present        |  78 |                25.6 |                    35.9 |               20.7 |               20   |
| positive evaluative word             | absent         | 594 |                28.3 |                    37.2 |               24.4 |               30.4 |
| laughter (haha/lol)                  | present        |  11 |                54.5 |                    63.6 |               60   |               33.3 |
| laughter (haha/lol)                  | absent         | 661 |                27.5 |                    36.6 |               23.6 |               29.1 |
| intensifier (so/really/totally/sure) | present        |  93 |                24.7 |                    28   |               18.6 |               43.5 |
| intensifier (so/really/totally/sure) | absent         | 579 |                28.5 |                    38.5 |               24.9 |               27.3 |


## Did adding the context help?

Context model fixed 95 errors of the response-only model and introduced 60 new ones.


### Fixed by context
- **"wow looking sharp man!"**  
  Context (neutral, best_friend): Steve bought a really expensive pair of shoes as a treat to himself for having finished a big project at work. The shoes go very well with …  
  P(sarcastic)=0.12 | evaluator scores: 1 1 1 1 1 1 (mean 1.00) | speaker's own score: 1
- **"(Ignores what he's wearing)"**  
  Context (non_neutral, colleague): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  P(sarcastic)=0.47 | evaluator scores: 1 1 1 1 (mean 1.00) | speaker's own score: 1
- **"Watch where you go first time out - new shoes attract trouble."**  
  Context (neutral, colleague): Steve bought an expensive pair of shoes after having finished a big project at work. The shoes go very well with his outfit today.  
  P(sarcastic)=0.16 | evaluator scores: 3 3 3 3 (mean 3.00) | speaker's own score: 1
- **"Nethertheless, I'm sorry for being clumsy."**  
  Context (neutral, colleague): You spilled coffee on Steve's shirt. When you apologize to him, Steve says "it's alright. I didn't even like this shirt anyway."  
  P(sarcastic)=0.23 | evaluator scores: 1 1 1 1 (mean 1.00) | speaker's own score: 1
- **"Being back my charger and toaster back first."**  
  Context (non_neutral, best_friend): Steve borrowed your spare phone charger two months ago. Then he took your toaster a month ago. He did not return any of them. And now, Stev…  
  P(sarcastic)=0.49 | evaluator scores: 1 1 1 2 1 1 (mean 1.17) | speaker's own score: 4


### Broken by context
- **"Change conversation mate"**  
  Context (non_neutral, colleague): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.59 | evaluator scores: 1 1 1 1 (mean 1.00) | speaker's own score: 2
- **"If you don't need it now, don't think about it now."**  
  Context (non_neutral, best_friend): Steve has recently been interested in trendy hairstyles. He keeps showing you pictures of different hairstyles and asks for your opinion. W…  
  P(sarcastic)=0.56 | evaluator scores: 2 2 1 2 (mean 1.75) | speaker's own score: 1
- **"Well no then"**  
  Context (non_neutral, colleague): Steve asks you to get him some coffee from a coffee shop nearby. But he doesn't seem to be particularly busy right now. When you say "why c…  
  P(sarcastic)=0.52 | evaluator scores: 1 1 2 1 (mean 1.25) | speaker's own score: 1
- **"She is quite similar to your last girlfriend though don't you think? I just hope you did look for a direct replacement for her because will only lead to more h…"**  
  Context (neutral, best_friend): Steve started seeing someone a while ago. He introduced her to you tonight. You think she is very similar to his ex-girlfriend that he was …  
  P(sarcastic)=0.59 | evaluator scores: 1 2 1 2 1 1 (mean 1.33) | speaker's own score: 2
- **"Yeah im not really bothered about shoes"**  
  Context (non_neutral, colleague): Steve is very opinionated about shoes. He thinks that black shoes are boring. Your shoes happen to be black. Though you don't have strong o…  
  P(sarcastic)=0.59 | evaluator scores: 1 2 2 1 (mean 1.50) | speaker's own score: 1


## Intended vs perceived

| label_intended         |   evaluators: not sarcastic |   evaluators: sarcastic |
|:-----------------------|----------------------------:|------------------------:|
| speaker: not sarcastic |                         392 |                      86 |
| speaker: sarcastic     |                          92 |                     102 |


Of the 92 responses the speaker meant as sarcastic but evaluators did not, the model called 49% sarcastic.


### Speaker meant sarcasm, evaluators missed it
- **"That is okay steve I am sure there will be other opportunities."**  
  Context (neutral, best_friend): You and Steve applied for the same part-time job and only he got it. You didn't care about getting the job too much, but then you see that …  
  P(sarcastic)=0.07 | evaluator scores: 1 1 1 1 (mean 1.00) | speaker's own score: 4
- **"Being back my charger and toaster back first."**  
  Context (non_neutral, best_friend): Steve borrowed your spare phone charger two months ago. Then he took your toaster a month ago. He did not return any of them. And now, Stev…  
  P(sarcastic)=0.49 | evaluator scores: 1 1 1 2 1 1 (mean 1.17) | speaker's own score: 4
- **"Lets change the subject please"**  
  Context (non_neutral, best_friend): Steve talks about the differences between two types of dinosaurs for an hour. You absolutely don't care about the topic.  
  P(sarcastic)=0.30 | evaluator scores: 3 1 1 1 (mean 1.50) | speaker's own score: 4
- **"haha! you're not wrong... on the point of borrowing things, I don't suppose you have the money you owe me for the lunch the other day?"**  
  Context (non_neutral, colleague): Yesterday you had lunch with Steve at a cash-only restaurant. You had to pay for him because he didn't have any cash. He said he would pay …  
  P(sarcastic)=0.79 | evaluator scores: 1 2 2 1 (mean 1.50) | speaker's own score: 5
- **"No problem man. Those people are going to bore me anyway so at least I will have something to look forward to."**  
  Context (neutral, best_friend): You are going to an office party that happens every year at a wine bar. Steve asks you how long the party is going to last. Steve says, "I …  
  P(sarcastic)=0.08 | evaluator scores: 5 1 1 1 1 1 (mean 1.67) | speaker's own score: 5


## Per-speaker spread (test speakers)

|   speaker_id |   n |   accuracy |   pct_sarcastic |   pct_pred |
|-------------:|----:|-----------:|----------------:|-----------:|
|         1034 |  32 |       65.6 |            28.1 |       25   |
|         1039 |  32 |       65.6 |            34.4 |       43.8 |
|         2073 |  40 |       67.5 |            27.5 |       50   |
|         2111 |  40 |       67.5 |            25   |       52.5 |
|         2123 |  40 |       67.5 |            27.5 |       45   |
|         2017 |  40 |       70   |            32.5 |       47.5 |
|         1038 |  32 |       71.9 |            15.6 |       31.2 |
|         2063 |  40 |       72.5 |            37.5 |       55   |
|         2101 |  40 |       75   |            27.5 |       37.5 |
|         2028 |  40 |       75   |            37.5 |       32.5 |
|         2053 |  40 |       75   |            62.5 |       52.5 |
|         2021 |  40 |       77.5 |            45   |       37.5 |
|         2005 |  40 |       77.5 |            12.5 |       30   |
|         1013 |  32 |       78.1 |            25   |       28.1 |
|         1026 |  32 |       78.1 |             3.1 |       25   |
|         1021 |  32 |       84.4 |             9.4 |       12.5 |
|         2032 |  40 |       85   |            17.5 |       22.5 |
|         2076 |  40 |       87.5 |            25   |       27.5 |


Correlation between a speaker's true sarcasm rate and the model's predicted rate: r = 0.64
