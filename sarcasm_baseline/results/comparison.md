# Milestone 5 comparison: frozen-BERT baseline vs fine-tuned DistilRoBERTa

## Main results (perceived labels, threshold 0.5)

| test setting   | model                       |    n |   precision |   recall |   f1_sarcastic |   macro_f1 |   accuracy |   roc_auc |   spearman_vs_mean_score |
|:---------------|:----------------------------|-----:|------------:|---------:|---------------:|-----------:|-----------:|----------:|-------------------------:|
| speaker        | situation-type rule         |  672 |       0.354 |    0.904 |          0.509 |      0.512 |      0.512 |     0.632 |                  nan     |
| speaker        | baseline (frozen BERT + LR) |  672 |       0.534 |    0.707 |          0.609 |      0.71  |      0.746 |     0.809 |                    0.624 |
| speaker        | fine-tuned DistilRoBERTa    |  672 |       0.527 |    0.665 |          0.588 |      0.699 |      0.74  |     0.806 |                    0.627 |
| situation      | situation-type rule         | 1571 |       0.351 |    0.902 |          0.506 |      0.528 |      0.53  |     0.648 |                  nan     |
| situation      | baseline (frozen BERT + LR) | 1571 |       0.369 |    0.389 |          0.379 |      0.572 |      0.659 |     0.597 |                    0.21  |
| situation      | fine-tuned DistilRoBERTa    | 1571 |       0.432 |    0.418 |          0.425 |      0.61  |      0.698 |     0.71  |                    0.382 |


## Paired comparison (bootstrap resamples whole speakers / scenarios)

| test setting   |   baseline C | baseline F1 95% CI   | fine-tuned F1 95% CI   | F1 difference 95% CI   |   share of resamples with no gain |   only baseline right |   only fine-tuned right |   McNemar p |
|:---------------|-------------:|:---------------------|:-----------------------|:-----------------------|----------------------------------:|----------------------:|------------------------:|------------:|
| speaker        |        0.03  | 0.547-0.662          | 0.531-0.639            | -0.058 to +0.019       |                             0.85  |                    57 |                      53 |  0.775003   |
| situation      |        0.003 | 0.139-0.533          | 0.284-0.527            | -0.057 to +0.220       |                             0.209 |                   166 |                     227 |  0.00243035 |


### speaker setting, by context_type

| group       |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:------------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| neutral     | 192 |           9.4 |         87.5 |                5.7 |          77.8 |       90.1 |              1.7 |        88.9 |
| non_neutral | 480 |          35.4 |         69.4 |               34.2 |          24.1 |       67.5 |             35.2 |        27.6 |


### speaker setting, by disagreement

| group     |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:----------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| low       | 146 |          23.3 |         88.4 |                9.8 |          17.6 |       85.6 |             11.6 |        23.5 |
| medium    | 146 |          28.1 |         78.1 |               19   |          29.3 |       77.4 |             17.1 |        36.6 |
| high      | 208 |          25.5 |         69.2 |               29   |          35.8 |       70.7 |             28.4 |        32.1 |
| very high | 172 |          34.9 |         66.3 |               35.7 |          30   |       65.1 |             33   |        38.3 |


### speaker setting, by length

| group     |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:----------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| 1-4 words | 183 |          26.8 |         75.4 |               24.6 |          24.5 |       71.6 |             26.1 |        34.7 |
| 5-9       | 193 |          31.6 |         75.6 |               25.8 |          21.3 |       74.6 |             24.2 |        27.9 |
| 10-15     | 145 |          31.7 |         71.7 |               26.3 |          32.6 |       73.8 |             23.2 |        32.6 |
| 16+       | 151 |          21.2 |         74.8 |               19.3 |          46.9 |       76.2 |             18.5 |        43.8 |


### speaker setting, by intensity

| group        |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:-------------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| low (<0.33)  | 225 |          26.2 |         76.4 |               19.9 |          33.9 |       75.1 |             22.3 |        32.2 |
| mid          | 139 |          30.9 |         77.7 |               20.8 |          25.6 |       77   |             16.7 |        37.2 |
| high (>0.67) | 308 |          27.9 |         71.8 |               28.4 |          27.9 |       71.8 |             26.6 |        32.6 |


### speaker setting, by top_emotion

| group    |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:---------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| anger    |  70 |          24.3 |         74.3 |               22.6 |          35.3 |       71.4 |             26.4 |        35.3 |
| disgust  |  52 |          30.8 |         61.5 |               47.2 |          18.8 |       59.6 |             50   |        18.8 |
| fear     |  15 |          26.7 |         66.7 |                9.1 |         100   |       66.7 |              9.1 |       100   |
| joy      |  89 |          28.1 |         73   |               29.7 |          20   |       73   |             21.9 |        40   |
| neutral  | 343 |          27.1 |         76.1 |               20.8 |          32.3 |       75.8 |             20.4 |        34.4 |
| sadness  |  41 |          14.6 |         95.1 |                0   |          33.3 |       95.1 |              0   |        33.3 |
| surprise |  62 |          43.5 |         67.7 |               42.9 |          18.5 |       67.7 |             40   |        22.2 |


### situation setting, by context_type

| group       |    n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:------------|-----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| neutral     |  495 |           8.3 |         75.6 |               18.5 |          90.2 |       75.4 |             20.5 |        70.7 |
| non_neutral | 1076 |          35.1 |         61.5 |               27.9 |          57.9 |       67.3 |             19.6 |        56.9 |


### situation setting, by intensity

| group        |   n |   % sarcastic |   base acc % |   base false-pos % |   base miss % |   ft acc % |   ft false-pos % |   ft miss % |
|:-------------|----:|--------------:|-------------:|-------------------:|--------------:|-----------:|-----------------:|------------:|
| low (<0.33)  | 408 |          35   |         61.5 |               24.5 |          64.3 |       65   |             21.9 |        59.4 |
| mid          | 345 |          24.1 |         68.4 |               22.9 |          59   |       74.8 |             15.3 |        56.6 |
| high (>0.67) | 818 |          23.6 |         67.1 |               24.6 |          59.6 |       70.2 |             21.1 |        58   |


## Emotion hypothesis (instructor feedback)

| test setting   | model   |   intensity: false positives |   intensity: true negatives |   intensity: missed sarcasm |   intensity: caught sarcasm |   spearman(model prob, intensity) |   spearman(gold mean, intensity) |   spearman(model prob, intensity | not sarcastic) |
|:---------------|:--------|-----------------------------:|----------------------------:|----------------------------:|----------------------------:|----------------------------------:|---------------------------------:|--------------------------------------------------:|
| speaker        | base    |                        0.609 |                       0.546 |                       0.51  |                       0.588 |                             0.08  |                            0.05  |                                             0.081 |
| speaker        | ft      |                        0.593 |                       0.552 |                       0.548 |                       0.574 |                             0.049 |                            0.05  |                                             0.058 |
| situation      | base    |                        0.639 |                       0.639 |                       0.553 |                       0.586 |                            -0.008 |                           -0.101 |                                            -0.024 |
| situation      | ft      |                        0.642 |                       0.638 |                       0.562 |                       0.571 |                            -0.031 |                           -0.101 |                                            -0.031 |


## Examples (speaker setting)

### Fine-tuned right, baseline wrong: sarcasm caught only by fine-tuned

- **"Look after the pennies and the pounds will look after themselves, thanks Steve"**  
  Situation (non_neutral): Steve wants to take a cab to go home. He asks you to call a taxi for him. When you say "There are several cabs right there. Why n…  
  Gold: sarcastic (evaluators 5 2 5 4, mean 4.00) | baseline P=0.22 | fine-tuned P=0.87 | top emotion: neutral (0.13 intensity)
- **"act your age"**  
  Situation (non_neutral): Steve says he wants to be young and cool, so he impulsively tries to post a picture on social media, but fails because he doesn't…  
  Gold: sarcastic (evaluators 4 6 3 2, mean 3.75) | baseline P=0.25 | fine-tuned P=0.85 | top emotion: neutral (0.09 intensity)
- **"We're getting old man. We used to laugh at our parents when they did not know how to operate things. Now we are the old geysers who even struggle to …"**  
  Situation (non_neutral): Steve says he wants to be young and cool, so he impulsively tries to post a picture on social media, but fails because he doesn't…  
  Gold: sarcastic (evaluators 4 4 5 4 1 4, mean 3.67) | baseline P=0.37 | fine-tuned P=0.89 | top emotion: neutral (0.37 intensity)
- **"I'm following by example, steve."**  
  Situation (non_neutral): Quite often, Steve's boss asks Steve to run errands that are possibly unrelated to work. A few days ago, your boss asked you to r…  
  Gold: sarcastic (evaluators 6 4 6 4, mean 5.00) | baseline P=0.15 | fine-tuned P=0.64 | top emotion: neutral (0.07 intensity)
- **"Yes, we should all work on all our languages."**  
  Situation (non_neutral): Steve is learning French. Whenever Steve meets a French person, he speaks French to them but he is very bad at it. You and Steve …  
  Gold: sarcastic (evaluators 4 6 4 5, mean 4.75) | baseline P=0.47 | fine-tuned P=0.89 | top emotion: neutral (0.10 intensity)
- **"I know, I've seen it, it's so shiny"**  
  Situation (non_neutral): Steve recently inherited a fancy watch from his dead grandfather. And he keeps showing it to you and talking about it. For the fi…  
  Gold: sarcastic (evaluators 4 5 5 4, mean 4.50) | baseline P=0.32 | fine-tuned P=0.74 | top emotion: surprise (0.78 intensity)


### Fine-tuned right, baseline wrong: false alarm removed by fine-tuning

- **"Well luckily there aren't that many of them - so lets talk about a good one ?"**  
  Situation (non_neutral): Steve has a very strong opinion about the recent political scandal. You are not interested in it and would rather talk about some…  
  Gold: not sarcastic (evaluators 4 3 1 3, mean 2.75) | baseline P=0.89 | fine-tuned P=0.18 | top emotion: neutral (0.45 intensity)
- **"This is why I love you Steve"**  
  Situation (non_neutral): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  Gold: not sarcastic (evaluators 1 4 4 1, mean 2.50) | baseline P=0.88 | fine-tuned P=0.27 | top emotion: joy (0.99 intensity)
- **"Hey man what happened to your new year's resolution? I thought you were going to keep studying french and going to the gym every day?"**  
  Situation (non_neutral): Steve's new year's resolution was to learn French and go to the gym every day. That was three weeks ago. At the moment, instead o…  
  Gold: not sarcastic (evaluators 1 1 2 1 4 3, mean 2.00) | baseline P=0.89 | fine-tuned P=0.28 | top emotion: surprise (0.90 intensity)
- **"Bro I once played for my varsity residence team. I started the game and could not make it past 5 minutes because I was unfit so trust me you'll defin…"**  
  Situation (neutral): Steve has to play soccer for a fundraising event he is a part of. He has always been bad at sports. He is complaining about havin…  
  Gold: not sarcastic (evaluators 5 2 5 2 1 1, mean 2.67) | baseline P=0.75 | fine-tuned P=0.18 | top emotion: neutral (0.39 intensity)
- **"This study is absolutely boring."**  
  Situation (non_neutral): Steve says he wants to be young and cool, so he impulsively tries to post a picture on social media, but fails because he doesn't…  
  Gold: not sarcastic (evaluators 3 4 1 2, mean 2.50) | baseline P=0.65 | fine-tuned P=0.13 | top emotion: disgust (0.98 intensity)
- **"I've just been telling you about it for the last 10 minutes"**  
  Situation (non_neutral): You are at a party with Steve and he keeps smiling at some girl as you are trying to talk to him about your work. Totally distrac…  
  Gold: not sarcastic (evaluators 1 4 1 1 6 6, mean 3.17) | baseline P=0.89 | fine-tuned P=0.38 | top emotion: neutral (0.07 intensity)


### Baseline right, fine-tuned wrong: sarcasm missed by fine-tuned

- **"the time it starts"**  
  Situation (neutral): You are going to a party later today. You ask if Steve wants to join. He says, "I'm interested. When does the party start?"  
  Gold: sarcastic (evaluators 1 5 4 5, mean 3.75) | baseline P=0.78 | fine-tuned P=0.05 | top emotion: neutral (0.20 intensity)
- **"Hey Steve! No work to do today?"**  
  Situation (non_neutral): You walk into the office and Steve is wearing his shoes on his hands. When you see him, he says "look at me! I'm Mr. Shoehand!"  
  Gold: sarcastic (evaluators 6 5 5 5, mean 5.25) | baseline P=0.79 | fine-tuned P=0.08 | top emotion: surprise (0.90 intensity)
- **"Hello ste, i Hope everything is alright?"**  
  Situation (non_neutral): You walk into the room and Steve is wearing his shoes on his hands. When you see him, he says "look at me! I'm Mr. Shoehand!"  
  Gold: sarcastic (evaluators 4 5 2 4, mean 3.75) | baseline P=0.64 | fine-tuned P=0.07 | top emotion: neutral (0.50 intensity)
- **"Piss off"**  
  Situation (non_neutral): Steve asks you to get him some coffee from a coffee shop nearby. But he doesn't seem to be particularly busy right now. When you …  
  Gold: sarcastic (evaluators 1 6 2 5, mean 3.50) | baseline P=0.67 | fine-tuned P=0.16 | top emotion: anger (0.98 intensity)
- **"Least its not 120 on something i dont want"**  
  Situation (non_neutral): Steve recently ended up paying 120 dollars for something he bought on Amazon because he forgot to send it back and missed the fre…  
  Gold: sarcastic (evaluators 1 4 6 5, mean 4.00) | baseline P=0.75 | fine-tuned P=0.24 | top emotion: neutral (0.19 intensity)
- **"I really like this coffee so for me its a good purchase. Did you get the money from that purchase from amazon?"**  
  Situation (non_neutral): Steve recently ended up paying 120 dollars for something he bought on Amazon because he forgot to send it back and missed the fre…  
  Gold: sarcastic (evaluators 5 5 4 5, mean 4.75) | baseline P=0.56 | fine-tuned P=0.05 | top emotion: joy (0.89 intensity)


### Baseline right, fine-tuned wrong: new false alarms

- **"When I said dress code was casual this is not what i meant steve we cannot go out like this!"**  
  Situation (non_neutral): Steve and you are hanging out tonight. He shows up wearing a red tank top, green shorts, and yellow sneakers.  
  Gold: not sarcastic (evaluators 3 2 4 2, mean 2.75) | baseline P=0.07 | fine-tuned P=0.61 | top emotion: neutral (0.50 intensity)
- **"Oh yeah I can think about 4"**  
  Situation (non_neutral): You and Steve are having some beers at a pub. Steve says that he left his wallet at his place and asks you to pay for him. When y…  
  Gold: not sarcastic (evaluators 1 1 6 1, mean 2.25) | baseline P=0.30 | fine-tuned P=0.78 | top emotion: neutral (0.09 intensity)
- **"Are they laid back though because for me procrastination was about fear. I used to put the task off because when I faced it it didn't feel good but I…"**  
  Situation (non_neutral): You know that Steve does almost everything at the last minute. Today Steve tells you that he has to submit a group assignment by …  
  Gold: not sarcastic (evaluators 1 1 2 1, mean 1.25) | baseline P=0.28 | fine-tuned P=0.76 | top emotion: fear (0.95 intensity)
- **"It's annoying the hell outta me man, you know that's my biggest pet peeve now shut your damn mouth while you eat."**  
  Situation (neutral): Steve is eating a burger and is noisily chewing with his mouth open. When you tell him what he's doing, he says, "jeez, sorry, I …  
  Gold: not sarcastic (evaluators 1 1 5 1 3 1, mean 2.00) | baseline P=0.13 | fine-tuned P=0.60 | top emotion: disgust (0.91 intensity)
- **"English is not easy to learn, it's hard than you think"**  
  Situation (non_neutral): Steve is learning French. Whenever Steve meets a French person, he speaks French to them but he is very bad at it. You and Steve …  
  Gold: not sarcastic (evaluators 3 4 1 1, mean 2.25) | baseline P=0.38 | fine-tuned P=0.83 | top emotion: neutral (0.60 intensity)
- **"Sure, I'll come round to collect it when you get back"**  
  Situation (non_neutral): Steve borrowed your spare phone charger two months ago. Then he took your toaster a month ago. He did not return any of them. And…  
  Gold: not sarcastic (evaluators 1 1 4 5, mean 2.75) | baseline P=0.21 | fine-tuned P=0.61 | top emotion: neutral (0.14 intensity)


### Both wrong: missed by both (most confident)

- **"Do you want me to watch anything else? A child? Go to your job for you? Some notice would have been nice"**  
  Situation (non_neutral): Steve shows up at your door with his dog and says, "I have to go out of town for 3 days. Can you please watch my dog?" You are no…  
  Gold: sarcastic (evaluators 5 6 6 5, mean 5.50) | baseline P=0.12 | fine-tuned P=0.15 | top emotion: neutral (0.53 intensity)
- **"perfectly justifiable"**  
  Situation (non_neutral): You are watching TV with Steve. Whenever you set the volume to an odd number, Steve takes the remote control away from you and se…  
  Gold: sarcastic (evaluators 5 4 5 6, mean 5.00) | baseline P=0.39 | fine-tuned P=0.30 | top emotion: anger (0.69 intensity)
- **"I am glad they like you steve. I am sure they will love you even know when they know what you are really like."**  
  Situation (neutral): You've just introduced Steve to your work colleagues and everybody seems to love him because he is funny, witty, and charming. St…  
  Gold: sarcastic (evaluators 4 6 4 5, mean 4.75) | baseline P=0.39 | fine-tuned P=0.28 | top emotion: joy (0.99 intensity)
- **"Careful! Don't let the burgers and fries infect eachother"**  
  Situation (non_neutral): You go to a restaurant with Steve. He orders a hamburger and French fries. They are served on the same plate. Whenever a French f…  
  Gold: sarcastic (evaluators 5 4 5 5, mean 4.75) | baseline P=0.31 | fine-tuned P=0.41 | top emotion: fear (0.60 intensity)
- **"Can I have it back this time"**  
  Situation (non_neutral): Steve borrowed your spare phone charger two months ago. Then he took your toaster a month ago. He did not return any of them. And…  
  Gold: sarcastic (evaluators 5 6 4 4, mean 4.75) | baseline P=0.33 | fine-tuned P=0.44 | top emotion: neutral (0.15 intensity)
- **"Yes thanks Steve. I think my work colleagues like you more than they do me!"**  
  Situation (neutral): You've just introduced Steve to your work colleagues and everybody seems to love him because he is funny, witty, and charming. St…  
  Gold: sarcastic (evaluators 4 5 5 5, mean 4.75) | baseline P=0.43 | fine-tuned P=0.26 | top emotion: surprise (0.91 intensity)


### Both wrong: false alarm by both

- **"Yeah you guys are pretty similiar"**  
  Situation (non_neutral): Steve has a friend Bill. Bill often feels annoyed by his colleague. The reasons that Bill finds his colleague annoying are the sa…  
  Gold: not sarcastic (evaluators 4 2 1 6, mean 3.25) | baseline P=0.95 | fine-tuned P=0.94 | top emotion: neutral (0.11 intensity)
- **"Like me"**  
  Situation (non_neutral): Steve has a friend Bill. Bill often feels annoyed by his colleague. The reasons that Bill finds his colleague annoying are the sa…  
  Gold: not sarcastic (evaluators 1 4 5 3, mean 3.25) | baseline P=0.94 | fine-tuned P=0.92 | top emotion: neutral (0.06 intensity)
- **"clean your poop stains"**  
  Situation (non_neutral): When Steve comes over to your house, he frequently forgets to flush the toilet after using the bathroom. You have complained to h…  
  Gold: not sarcastic (evaluators 3 6 2 1, mean 3.00) | baseline P=0.83 | fine-tuned P=0.92 | top emotion: disgust (0.88 intensity)
- **"That's interesting!"**  
  Situation (non_neutral): About two years ago, Steve spent half a year in Japan, where he learned a lot about Japanese food culture. Ever since then, whene…  
  Gold: not sarcastic (evaluators 3 1 1 6, mean 2.75) | baseline P=0.88 | fine-tuned P=0.92 | top emotion: surprise (0.91 intensity)
- **"Yes, you always say this. Will you be going back to Japan then ?"**  
  Situation (non_neutral): About two years ago, Steve spent half a year in Japan, where he learned a lot about Japanese food culture. Ever since then, whene…  
  Gold: not sarcastic (evaluators 4 3 2 3, mean 3.00) | baseline P=0.91 | fine-tuned P=0.91 | top emotion: neutral (0.13 intensity)
- **"Yeah it's not good at such a young age"**  
  Situation (non_neutral): Steve says to you, "have you noticed that kids these days drink energy drinks all the time? That can't be healthy." At the same t…  
  Gold: not sarcastic (evaluators 4 1 1 6, mean 3.00) | baseline P=0.70 | fine-tuned P=0.90 | top emotion: disgust (0.87 intensity)


## Examples (unseen situations)

### Fine-tuned right, baseline wrong

- **"Thanks a lot but did I miss something?"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 1 5 3 6 1 4, mean 3.33) | baseline P=0.95 | fine-tuned P=0.10 | top emotion: sadness (0.88 intensity)
- **"hmm thank you but what is this for?"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 1 1 1 5 4 4, mean 2.67) | baseline P=0.94 | fine-tuned P=0.11 | top emotion: surprise (0.70 intensity)
- **"i say thank you but what am i supposed to do with that"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 3 4 4 2 4 2, mean 3.17) | baseline P=0.95 | fine-tuned P=0.14 | top emotion: sadness (0.87 intensity)
- **"you are silly - but I will keep it."**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 3 1 2 5 4 4, mean 3.17) | baseline P=0.96 | fine-tuned P=0.17 | top emotion: anger (0.82 intensity)
- **"Oh, thanks. I don really have plants though, guess it's a sign to get a few. Thank you."**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 1 3 1 1 2 5, mean 2.17) | baseline P=0.84 | fine-tuned P=0.07 | top emotion: neutral (0.55 intensity)
- **"Is this a prank?"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: not sarcastic (evaluators 2 4 4 1 1 2, mean 2.33) | baseline P=0.97 | fine-tuned P=0.21 | top emotion: neutral (0.53 intensity)


### Baseline right, fine-tuned wrong

- **"Thank you"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 6 2 2 2 6 4, mean 3.67) | baseline P=0.97 | fine-tuned P=0.06 | top emotion: neutral (0.18 intensity)
- **"thank you"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 6 4 3 5 1 5, mean 4.00) | baseline P=0.97 | fine-tuned P=0.07 | top emotion: neutral (0.46 intensity)
- **"Wooooooow okay thank you I guess"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 6 4 4 5 5 4, mean 4.67) | baseline P=0.95 | fine-tuned P=0.16 | top emotion: surprise (0.92 intensity)
- **"Thank you so much, my friend, you know I don't have a plant but I will start searching for one."**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 2 2 6 5 2 4, mean 3.50) | baseline P=0.89 | fine-tuned P=0.12 | top emotion: joy (0.62 intensity)
- **"oh well, thanks for the gift, I'll buy some plants so I can use my gift"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 6 5 4 6 6 5, mean 5.33) | baseline P=0.86 | fine-tuned P=0.11 | top emotion: joy (0.94 intensity)
- **"Does this come with instructions?"**  
  Situation (non_neutral): Steve gives you a watering can on your birthday while smiling at you with a strange expression. But you don't even have a single …  
  Gold: sarcastic (evaluators 4 5 5 6 5 4, mean 4.83) | baseline P=0.92 | fine-tuned P=0.21 | top emotion: neutral (0.36 intensity)